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


def paired_idea(**overrides):
    row = dict(idea(), grade="A", model_preds={"ensemble":.02,"xgb":.04},
               model_fingerprints={"ensemble":"e","xgb":"x"})
    return dict(row, **overrides)


def match(state, ideas, bars=None, now=T, xgb="x"):
    return paper.paired_books(state, ideas, bars or {}, now, {"ensemble":"e","xgb":xgb},
                              "ensemble", .01, PortfolioRiskConfig(), 600, now)


def test_independent_forward_exits_and_model_change():
    original = paired_idea()
    first = match({}, [original])
    assert first[paper.CONTROL]["rows"][0]["tp1"] == 115
    assert first[paper.XGB]["rows"][0]["tp1"] == 112
    assert first[paper.XGB]["rows"][0]["risk_pct"] == .5
    assert first == match(first, [original])
    assert first[paper.XGB]["rows"] is not first[paper.CONTROL]["rows"]
    other = paired_idea(sym="BTCUSDT")
    changed = match(first, [other], xgb="new")
    assert all(b["model_changed"] and len(b["rows"]) == 1 for b in changed.values())
    gap = match(first, [other], now=T+120)
    assert all(b["gap"] and len(b["rows"]) == 1 for b in gap.values())
    bars = frame()
    bars.loc[1,"high"] = 113
    bars.loc[1,"low"] = 102
    snapshot = match(first, [], {"ETHUSDT":bars}, T+120)
    assert snapshot[paper.XGB]["rows"][0]["hit_tp1"]
    assert not snapshot[paper.CONTROL]["rows"][0].get("hit_tp1")
    assert original["tp1"] == 115


def test_paired_models_can_decline_but_both_must_score():
    assert not match({},[paired_idea(grade="C+",score=69)])
    assert not match({},[paired_idea(model_preds={"ensemble":.03})])
    assert not match({},[paired_idea(model_fingerprints={"ensemble":"old","xgb":"x"})])
    single = paired_idea(model_preds={"ensemble":-.05,"xgb":.03})
    assert set(match({},[single])) == {paper.XGB}


def test_matched_context_changes_rank_only_and_cannot_waive_mae():
    cfg = PortfolioRiskConfig(max_total_open_risk_pct=.005)
    def row(symbol, edge, count, blocked=False):
        return dict(idea(symbol), grade="A", setup="Volume Breakout", confirmations=count,
                    model_preds={"mae":edge,"xgb":edge}, model_gates={"mae":not blocked},
                    model_fingerprints={"mae":"v","xgb":"x"}, mae_r=.85 if blocked else .3)
    ideas = [row("A",.039,0),row("B",.031,4),row("C",.2,4,True),row("D",.005,4)]
    def pair(state, ideas):
        return paper.paired_books(state, ideas, {}, T, {"mae":"v","xgb":"x"}, "mae", .01,
                                  cfg, 600, T, match=paper.CONTEXT_MATCH)
    control, rival = paper.CONTEXT_MATCH
    books = pair({}, ideas)
    assert [r["sym"] for r in books[control]["rows"]] == ["A"]
    assert [r["sym"] for r in books[rival]["rows"]] == ["B"]
    assert books[rival]["rows"][0]["edge"] == .031
    assert pair({}, [dict(ideas[0],confirmations=None)]) == {}
    assert pair(books, ideas) == books
