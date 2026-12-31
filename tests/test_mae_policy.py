"""Policy acceptance, exact score preservation and separate forward observations."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

import signal_bot as bot
import paper_review as paper
import production_policy as prod
from model_registry import paired_shadow_scoreboard
from ml_ranker import MLMetaRanker, FEATURE_NAMES
from signal_core import PortfolioRiskConfig


def signal(setup="Volume Breakout", edge=.04):
    return SimpleNamespace(model_version=prod.MAE_VERSION, setup_type=setup, timeframe="1h", direction="LONG",
                           ml_active=True, ml_task="regression", grade="A", score=85,
                           expected_r=edge, ml_prob=edge, model_preds={"xgb":edge},
                           model_gates={}, tp1_r=1.2)


def hourly():
    end = 1800000000
    frame = pd.DataFrame(dict(timestamp=pd.date_range(end=pd.Timestamp(end, unit="s", tz="UTC"),
                        periods=170, freq="1h"), close=100+np.sin(np.arange(170))))
    return frame, end


def test_snapshot_and_original_entry_scorer():
    base = MLMetaRanker.load()
    model = prod.select_model(base, prod.MAE_POLICY)
    assert model.metadata["model_version"] == prod.MAE_VERSION
    assert model.metadata["ml_enabled"] and len(model.excursion["trees"]) == 80
    x = np.zeros(len(FEATURE_NAMES))
    assert model.predict_expected_r(x) == prod.select_model(base,"xgb-12-v1").predict_expected_r(x)
    sig = signal()
    prod.score_policy(sig, model, x, *hourly())
    assert np.isfinite(sig.mae_r)
    assert sig.model_gates["mae"] == (sig.mae_r < .75)
    assert sig.model_label == "VECTOR Guard 2.0"
    assert "VECTOR Guard" in bot._ml_status_badge(sig)
    assert "Est. adverse move" in bot._ml_status_badge(sig)
    assert prod.MAE_FP != prod.XGB_FP


def test_missing_and_changed_snapshot(monkeypatch):
    monkeypatch.setattr("guard2_shadow.SHA", "incorrect")
    base = MLMetaRanker.load()
    assert not prod.select_model(base,prod.MAE_POLICY).metadata["ml_enabled"]
    assert prod.select_model(base,"xgb-12-v1").metadata["ml_enabled"]


@pytest.mark.parametrize("estimate,accept", [(.74999,True),(.75,False),(.9,False)])
def test_cutoff(monkeypatch,estimate,accept):
    monkeypatch.setattr("guard2.forecast",lambda *_: (estimate,.5))
    sig=signal()
    prod.score_policy(sig,SimpleNamespace(excursion={}),[])
    assert sig.model_gates == dict(xgb=True,mae=accept)
    assert (not bot._entry_veto(sig,.01)) == accept
    assert sig.model_preds["mae"] == sig.model_preds["xgb"] == .04


def test_invalid_features_and_non_breakout():
    model = prod.select_model(MLMetaRanker.load(),prod.MAE_POLICY)
    sig = signal()
    prod.score_policy(sig,model,[np.nan]*len(FEATURE_NAMES))
    assert bot._entry_veto(sig,.01) == "missing_mae"
    for edge, accept in ((.01,True),(.009,False)):
        sig = signal("Trend Pullback",edge)
        prod.score_policy(sig,model,None)
        assert sig.mae_r is None
        assert (not bot._entry_veto(sig,.01)) == accept


def test_declined_setup_is_a_real_challenger_observation():
    t = 1800000000
    fp = dict(mae=prod.MAE_FP,xgb=prod.XGB_FP)
    row = dict(sym="ETHUSDT", tf="1h", dir="LONG", entry=100, sl=90, tp2=125,
               bar_ts=pd.Timestamp(t-3600,unit="s",tz="UTC"), score=85, grade="A",
               funding_rate_8h=.0001, funding_z=.1, expiry_s=172800, fill_window_s=3600,
               setup="Volume Breakout", mae_r=.79, model_fingerprints=fp,
               model_preds=dict(mae=.04,xgb=.04),model_gates=dict(mae=False,xgb=True))
    books=paper.paired_books({},[row],{},t,fp,"mae",.01,PortfolioRiskConfig(),600,t,
                             match=paper.MAE_MATCH)
    live,rival=paper.MAE_MATCH
    assert live not in books and books[rival]["rows"][0]["tp1"] == 112
    closed=dict(row,full_minutes_only=True,status="LOSS",filled=True,r=-1.02,resolved_at=t+600)
    state={"__shadow_ledger__":[closed]}
    def board():
        return paired_shadow_scoreboard(state,("mae",prod.MAE_FP,.01),("xgb",prod.XGB_FP,.01))
    assert board()["live"]["taken_n"] == 0
    assert board()["candidate"]["taken_n"] == 1
    closed.pop("mae_r")
    assert not board()["candidate"].get("taken_n")


def test_live_retest_requires_unbroken_closed_hourly_history():
    model = prod.select_model(MLMetaRanker.load())
    frame, end = hourly()
    x = np.zeros(len(FEATURE_NAMES))
    for data in (None, frame.drop(index=100), frame.iloc[:-2]):
        sig = signal("Breakout Retest")
        prod.score_policy(sig, model, x, data, end)
        assert bot._entry_veto(sig,.01) == "missing_mae"
    sig = signal("Breakout Retest")
    prod.score_policy(sig, model, x, frame, end)
    assert np.isfinite(sig.mae_r)
    assert 0 <= sig._loss_probability <= 1
    assert prod.LEGACY_FP != prod.MAE_FP
