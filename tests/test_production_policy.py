"""Production entry selection and concurrent exit policies."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import signal_bot as bot
from ml_ranker import MLMetaRanker, FEATURE_NAMES
from model_registry import target_cohort
from production_policy import (select_model, LIVE_POLICY, LIVE_TP1_R, CONTROL_FP,
                               XGB_FP, XGB_VERSION)


def test_frozen_component_and_rollback():
    base = MLMetaRanker.load()
    live = select_model(base, "xgb-12-v1")
    assert select_model(base, "registered") is base
    assert base.active_model_name == "ensemble"
    assert base.metadata["model_version"] == "v20261225_0929"
    assert live.active_model_name == "xgb"
    assert live.metadata["model_version"] == XGB_VERSION
    assert live.model_fingerprints() == base.model_fingerprints()
    assert live.model_fingerprints()["ensemble"] == CONTROL_FP
    assert live.model_fingerprints()["xgb"] == XGB_FP
    x = np.zeros(len(FEATURE_NAMES))
    assert live.predict_expected_r(x) == base.predict_all_models(x)["xgb"]
    assert (select_model(base).active_model_name, LIVE_TP1_R) == {
        "mae-12-v1": ("xgb", 1.2), "mae-12-v2": ("xgb", 1.2), "xgb-12-v1": ("xgb", 1.2), "registered": ("ensemble", 1.5)}[LIVE_POLICY]


@pytest.mark.parametrize("damage", ["version", "weights", "absent", "disabled"])
def test_no_silent_fallback(damage):
    base = MLMetaRanker.load()
    if damage == "version":
        base.metadata["model_version"] = "different"
    elif damage == "weights":
        base.model_thresholds["xgb"] = .02
    elif damage == "absent":
        base.xgb = None
    else:
        base.metadata["ml_enabled"] = False
    assert select_model(base, "xgb-12-v1").metadata["ml_enabled"] is False


@pytest.mark.parametrize("xgb,blend,accept", [(.01, -.1, True), (.009, .09, False), (None, .08, False)])
def test_only_xgb_can_clear_the_entry_floor(monkeypatch, xgb, blend, accept):
    model = select_model(MLMetaRanker.load(), "xgb-12-v1")
    monkeypatch.setattr(bot, "_build_ml_features_from_eval", lambda *a, **kw: None)
    scores = {"ensemble": blend}
    if xgb is not None:
        scores["xgb"] = xgb
    monkeypatch.setattr(model, "predict_all_models", lambda *a, **kw: scores)
    out = bot._score_all_ml_models({}, ml_model=model, utc_hour=1, htf_bias_int=1,
                                   btc_bias_int=1, funding_rate_8h=0., funding_z=0.)
    sig = SimpleNamespace(**out, score=85, grade="A", tp1_r=1.2)
    assert (not bot._entry_veto(sig, .01)) == accept
    if accept:
        assert sig.ml_prob == sig.expected_r == .01
        assert "VECTOR Edge · entry score" in bot._ml_status_badge(sig)


@pytest.mark.parametrize("direction,sign", [("LONG", 1), ("SHORT", -1)])
def test_open_rows_settle_on_original_terms(direction, sign):
    start = 1800000000
    old = dict(sym="BTCUSDT", tf="1h", dir=direction, sent_at=start, status="OPEN",
               entry=100., sl=100-2*sign, tp1=100+3*sign, tp2=100+5*sign, filled=True)
    new = dict(old, tp1_r=1.2, tp1=100+2.4*sign)
    rows = [old, new]
    state = {"__ledger__": rows, "__shadow_ledger__": rows}
    for key in state:
        assert target_cohort(state, 1.5)[key] == [old]
        assert target_cohort(state, 1.2)[key] == [new]
    def replay(offset, peak):
        frame = pd.DataFrame([dict(timestamp=pd.Timestamp(start+offset, unit="s", tz="UTC"),
                                   open=100+sign, high=max(100+sign*peak, 100.),
                                   low=min(100+sign*peak, 100.), close=100+sign)])
        bot._replay_ledger_list(rows, {}, start+offset+60, {"BTCUSDT": frame})
    replay(0, 2.7)
    assert new["hit_tp1"] and not old.get("hit_tp1")
    replay(60, 3.5)
    assert new["status"] == "WIN1" and old["hit_tp1"]
    replay(120, 1.)
    assert old["status"] == "WIN1"
    assert old["r"] - new["r"] == pytest.approx(.15)

