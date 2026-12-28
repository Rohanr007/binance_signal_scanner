"""Promotion is decided by matched net outcomes, costs and risk."""
import numpy as np

from model_registry import GateConfig, evaluate_promotion_gate, paired_shadow_scoreboard
from train_ml import _matched_replay


def evidence():
    cp = dict(trades=250, filled_trades=200, filled_wins=110, portfolio_dd_unrounded_pct=8.,
              avg_r_per_filled=.08, profit_factor=1.15, portfolio_return_pct=11., sharpe=1.3,
              stress_fills=180, stress_return_pct=3., stress_dd_pct=10., stress_profit_factor=1.04, stress_avg_r=.02,
              comparison_window=[100, 200, 500])
    ch = dict(cp, filled_wins=95, portfolio_return_pct=15., avg_r_per_filled=.11,
              stress_return_pct=6., sharpe=1.28, profit_factor=1.22)
    return cp, ch


def vote(cp, ch, **kwargs):
    pf = dict(taken_n=25, avg_r=.06, profit_factor=1.1, filled_wins=11)
    board = {"live":pf, "candidate":dict(pf, avg_r=.07)}
    return evaluate_promotion_gate(cp, ch, dict(valid=True, pred_psi=kwargs.get("psi", .03), mean_feature_psi=.02,
                                    max_feature_psi=.1), config=GateConfig(require_profit_targets=True),
                                   shadow_scoreboard=kwargs.get("board", board), candidate_model="candidate",
                                   wf_positive_frac=kwargs.get("wf", .75))


def test_sub_51_profitability_can_beat_higher_win_rate_in_both_windows():
    cp, ch = evidence()
    decision = vote(cp, ch)
    assert decision.promoted and decision.deltas["win_target_gap_pp"] == -3.5
    assert not vote(cp, dict(cp, filled_wins=190)).promoted
    assert not vote(cp, dict(cp, sharpe=5.)).promoted
    # Better ratios and lower drawdown alone cannot justify sacrificing both returns.
    assert not vote(cp, dict(ch, sharpe=2., portfolio_dd_unrounded_pct=5.,
                             portfolio_return_pct=7., stress_return_pct=1.)).promoted


def test_cost_risk_alignment_and_missing_evidence():
    cp, ch = evidence()
    for changes in (dict(stress_return_pct=-.01), dict(stress_avg_r=-.01),
                    dict(stress_profit_factor=.99), dict(stress_dd_pct=12.00001),
                    dict(portfolio_dd_unrounded_pct=12.00001), dict(profit_factor=np.nan),
                    dict(comparison_window=[101,200,500]), dict(filled_trades=101),
                    dict(stress_profit_factor=None), dict(stress_fills=119), dict(filled_trades=251)):
        assert not vote(cp, dict(ch, **changes)).promoted
    assert not vote(None, ch).promoted
    assert not vote(dict(cp, stress_fills=None), ch).promoted
    assert not vote(cp, ch, wf=np.nan).promoted
    assert not vote(cp, ch, wf=None).promoted
    assert not vote(cp, ch, psi=False).promoted
    assert not vote(cp, ch, board={}).promoted


def test_joint_forward_cohort_filters_wrong_id_missing_gate_and_unfilled():
    row = dict(grade="B", score=70, sym="TEST", dir="LONG", tf="1h", bar_ts="x", status="WIN2", resolved_at=5000,
               full_minutes_only=True, filled=True, r=1., model_fingerprints=dict(ensemble="A", tcn="B"),
               model_preds=dict(ensemble=.02, tcn=.2), model_gates=dict(ensemble=True, tcn=True))
    sample = [row, row, dict(row, bar_ts="c", score=69, grade="C+"), dict(row, bar_ts="y", model_fingerprints=dict(ensemble="X", tcn="B")),
              dict(row, bar_ts="z", model_gates=dict(ensemble=True)),
              dict(row, bar_ts="u", status="UNFILLED", filled=False, r=0.),
              dict(row, bar_ts="t", model_preds=dict(ensemble=-.05, tcn=.2),
                   model_gates=dict(ensemble=False,tcn=True))]
    b = paired_shadow_scoreboard({"__shadow_ledger__":sample}, ("ensemble","A",.01), ("tcn","B",.01))
    assert b["live"]["taken_n"] == 1 and b["candidate"]["taken_n"] == 2
    assert b["live"]["unfilled_n"] == b["candidate"]["unfilled_n"] == 1


def test_same_window_stress_reserves_cost_only_for_fills():
    rows = [dict(entry_ts=i*10**12, exit_ts=i*10**12+1, symbol="TEST", dir="LONG",
                 score=70, y=1 if i else 0, r=1. if i else 0., filled=bool(i)) for i in range(5)]
    stressed = [dict(t, r=t["r"]-.05) if t["filled"] else t for t in rows]
    result = _matched_replay(rows, np.ones(5), .01, stressed)["metrics"]
    assert result["stress_fills"] == result["filled_trades"] == 4
    assert result["stress_avg_r"] == .95 and result["avg_r_per_filled"] == 1.


def test_one_economic_gain_requires_two_points_and_no_other_regression():
    cp, _ = evidence()
    ch = dict(cp, filled_wins=116, portfolio_return_pct=13.)
    assert vote(cp, ch).promoted
    assert not vote(cp, dict(ch, filled_wins=111)).promoted
    assert not vote(cp, dict(ch, stress_dd_pct=10.01)).promoted
    assert not vote(cp, dict(ch, stress_return_pct=2.99)).promoted
    assert not vote(cp, dict(ch, portfolio_return_pct=11.)).promoted
    assert not vote(cp, ch, board={}).promoted
