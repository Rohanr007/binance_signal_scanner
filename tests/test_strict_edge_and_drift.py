"""Regression tests for the strict live edge and model drift contract."""
from types import SimpleNamespace
import numpy as np
import pytest
from ml_ranker import FEATURE_NAMES, build_reference_profile, compute_psi, compute_psi_against_profile
from model_registry import GateConfig, evaluate_promotion_gate
from signal_bot import _passes_stage2_quality_gate, entry_grade, _entry_veto
from win_study import probability_review
from train_ml import run_portfolio_simulation

def candidate(edge, active=True, task="regression", tf="1h"):
    return SimpleNamespace(score=70, grade="B", timeframe=tf, direction="LONG", htf_bias="BULL", btc_bias="BULL",
                           setup_type="Volume Breakout", sr_room_r=2., vol_ratio=2.,
                           atr_pct=.5, ml_active=active, ml_task=task, ml_prob=edge, expected_r=edge)

@pytest.mark.parametrize("tf", ["1h", "4h", "1h+4h"])
@pytest.mark.parametrize("edge", [-.04, -0.0, float("nan"), float("inf"), -float("inf")])
def test_non_positive_or_nonfinite_edge_is_rejected(tf, edge):
    assert not _passes_stage2_quality_gate(candidate(edge, tf=tf), min_ml_prob=-.05222)[0]

def test_no_fallback_and_full_precision():
    assert not _passes_stage2_quality_gate(candidate(.1, active=False))[0]
    assert not _passes_stage2_quality_gate(candidate(.1, task="classification"))[0]
    assert not _passes_stage2_quality_gate(candidate(1e-10), min_ml_prob=-.05222)[0]
    assert not _passes_stage2_quality_gate(candidate(.009999), min_ml_prob=-.05222)[0]
    assert _passes_stage2_quality_gate(candidate(.01), min_ml_prob=-.05222)[0]
    assert not _passes_stage2_quality_gate(candidate(.01), min_ml_prob=.02)[0]

def test_backtest_cannot_accept_non_positive_scores():
    # Empty dicts are deliberately unprocessable: each must be filtered before simulation.
    scores = np.array([-.01, 0., np.nan, np.inf, .009999])
    result = run_portfolio_simulation([{} for _ in scores], scores=scores, threshold=-.1)
    assert result["taken"] == []

def test_profile_handles_constants_and_missing_data():
    x = np.zeros((100, len(FEATURE_NAMES)))
    p = np.zeros(100)
    assert np.isnan(compute_psi(p[:2], p))
    assert compute_psi(p, p) == 0.
    assert compute_psi(p, p+100.) > .5
    profile = build_reference_profile(x, p)
    same = compute_psi_against_profile(profile, x, p)
    assert same["valid"] and same["max_feature_psi"] == 0.
    assert len(same["feature_psi"]) == len(FEATURE_NAMES)
    shifted = x.copy()
    shifted[:, 0] += 1.
    drift = compute_psi_against_profile(profile, shifted, p)
    assert drift["valid"] and drift["max_feature_psi"] > .5
    assert not compute_psi_against_profile(None, x, p)["valid"]
    assert not compute_psi_against_profile(profile, x[:0], p[:0])["valid"]
    bad = dict(profile, pred_pcts=[float("nan")] * len(profile["pred_pcts"]))
    assert not compute_psi_against_profile(bad, x, p)["valid"]

def test_promotion_requires_valid_drift():
    metrics = {"trades": 200, "sharpe": 1.2, "profit_factor": 1.3, "portfolio_max_dd_pct": 5., "avg_r": .1}
    cfg = GateConfig()
    good = {"valid": True, "pred_psi": .01, "mean_feature_psi": .02, "max_feature_psi": .10}
    assert evaluate_promotion_gate(None, metrics, psi_stats=good, config=cfg).promoted
    for bad in [None, {}, dict(good, valid=False), dict(good, pred_psi=float("nan")),
                dict(good, max_feature_psi=1.), dict(good, mean_feature_psi=None)]:
        assert not evaluate_promotion_gate(None, metrics, psi_stats=bad, config=cfg).promoted


@pytest.mark.parametrize("score,grade", [(65,None),(69,None),(70,"B"),(74,"B"),(75,"B+"),
    (79,"B+"),(80,"A"),(89,"A"),(90,"A+"),(100,"A+"),(101,None),(None,None),
    (True,None),(70.5,None),(np.nan,None)])
def test_grade_guard(score, grade):
    assert entry_grade(score) == grade
    sig = SimpleNamespace(score=score, grade=grade, ml_active=True, ml_task="regression",
                          expected_r=.2, ml_prob=.2)
    assert bool(_entry_veto(sig, .01)) == (grade is None)
    sig.grade = "C+"
    assert _entry_veto(sig, .01)


def test_win_study_only_uses_filled_development_labels():
    dev = [dict(feat=[i%2], r=1 if i%2 else -1, exit_ts=i, filled=True) for i in range(220)]
    valid = [dict(r, entry_ts=500) for r in dev[:2]]
    a, stats = probability_review(dev, valid, [.1,.1])
    assert stats["brier"] < stats["constant_brier"]
    assert list(a) == [0., .1]
    b, _ = probability_review(dev+[dict(dev[0], filled=False)],
                              [dict(r, r=-r["r"]) for r in valid], [.1,.1])
    np.testing.assert_equal(a, b)
    with pytest.raises(ValueError):
        probability_review(dev+[dict(dev[0], exit_ts=500)], valid, [.1,.1])
