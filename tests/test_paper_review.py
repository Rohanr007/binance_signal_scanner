from copy import deepcopy

import pandas as pd
import pytest

import paper_review as paper
from signal_core import PortfolioRiskConfig

T = int(pd.Timestamp("2026-12-01T00:00Z").timestamp())
ID = ["light", "ridge"]


def idea(sym="ETHUSDT", tf="1h", d=1, score=.02):
    return dict(sym=sym, tf=tf, dir="LONG" if d==1 else "SHORT", entry=100,
                sl=100-10*d, tp1=100+15*d, tp2=100+25*d, score=85,
                funding_z=.1, funding_rate_8h=.0001, fill_window_s=3600, expiry_s=172800,
                bar_ts=pd.Timestamp(T, unit="s", tz="UTC") - pd.Timedelta(tf),
                model_preds={"lgbm":score, "ridge_refit":.02})


def step(book, candidates, now=T, bars=None, identity=ID):
    return paper.advance(book, candidates, bars or {}, now, identity, PortfolioRiskConfig(), 600)


def frame():
    return pd.DataFrame(dict(timestamp=pd.date_range(start=pd.Timestamp(T, unit="s", tz="UTC"),
                             periods=3, freq="min"), open=[100,102,110], high=[112,110,126],
                             low=[99,101,108], close=[102,109,125]))


def test_frozen_paper_has_no_access_to_live_budget_and_rejects_duplicates():
    signals = [idea(), idea(tf="4h"), idea("BTCUSDT", "4h", -1)]
    before = deepcopy(signals)
    book = step({}, signals)
    assert signals == before
    assert step(book, signals) == book
    by = {r["sym"]: r for r in book["rows"]}
    assert by["ETHUSDT"]["tf"] == "1h+4h" and by["ETHUSDT"]["tp1"] == 109
    assert by["BTCUSDT"]["tp1"] == 91 and by["BTCUSDT"]["risk_pct"] == .125
    assert by["ETHUSDT"]["risk_pct"] == .25
    assert paper.pending(book) == {"ETHUSDT": T, "BTCUSDT": T}
    changed = step(book, [idea("SOLUSDT")], identity=["new","ridge"])
    assert changed["model_changed"] and len(changed["rows"]) == 2


@pytest.mark.parametrize("score", [0, -.1, .009, float("inf"), float("nan"), None])
def test_missing_or_weak_evidence(score):
    assert not step({}, [idea(score=score)])
    assert not step({}, [idea()], T+601)


def test_gap_recovery_completed_minutes_only_and_no_duplicate_outcome():
    first = step({}, [idea()])
    gap = step(first, [idea("SOLUSDT")], T+180, {"ETHUSDT":frame().iloc[1:]})
    assert gap["gap"] and gap["rows"] == first["rows"]
    fill = step(first, [], T+60, {"ETHUSDT":frame()})
    assert fill["rows"][0]["filled"] and not fill["rows"][0].get("hit_tp1")
    win = step(fill, [], T+180, {"ETHUSDT":frame()})
    assert win["stats"] == step(gap, [], T+180, {"ETHUSDT":frame()})["stats"]
    assert win["rows"][0]["status"] == "WIN2"
    assert 1.6 < win["stats"]["avg_r"] < 1.7
    assert win["stats"]["fills"] == win["stats"]["wins"] == 1
    assert win == step(win, [idea()], T+180)


def test_short_stop_on_fill_bar_is_a_net_loss():
    book = step({}, [idea(d=-1)])
    done = step(book, [], T+60, {"ETHUSDT":frame()})
    assert done["rows"][0]["status"] == "LOSS"
    assert done["stats"]["max_dd_pct"] > .25
    assert done["stats"]["wins"] == 0 and done["stats"]["fills"] == 1
