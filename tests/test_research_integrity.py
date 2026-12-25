"""Research-policy regression tests; independent of credentials or market connectivity."""
import numpy as np
import pandas as pd
from train_ml import _prepare_funding_features, run_portfolio_simulation

def test_strict_historical_funding_missing_and_stale():
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=48, freq="1h", tz="UTC")})
    r, z, _, _ = _prepare_funding_features(df, None, strict=True)
    assert np.isnan(r).all() and np.isnan(z).all()
    fd = pd.DataFrame({"calc_time": pd.date_range("2026-01-01", periods=28, freq="8h", tz="UTC"),
                       "last_funding_rate": np.linspace(.0001, .0002, 28)})
    r, z, _, _ = _prepare_funding_features(df, fd, strict=True)
    assert np.isfinite(r[0]) and np.isfinite(z[0])
    assert np.isnan(r[-1]) and np.isnan(z[-1])

def test_unfilled_opportunity_has_zero_r_and_distinct_fill_statistics():
    day = 86_400_000_000_000
    recs = [
        {"symbol":"BTCUSDT", "tf":"1h", "dir":"LONG", "score":80, "entry_ts":day, "exit_ts":day+1, "r":0., "y":0, "status":"UNFILLED", "filled":False},
        {"symbol":"BTCUSDT", "tf":"1h", "dir":"LONG", "score":80, "entry_ts":day*2, "exit_ts":day*2+1, "r":1., "y":1, "status":"WIN2", "filled":True},
    ]
    m = run_portfolio_simulation(recs, scores=np.array([.1,.1]), threshold=0.)["metrics"]
    assert m["alerts"] == 2 and m["filled_trades"] == 1
    assert m["fill_rate_pct"] == 50. and m["filled_win_rate_pct"] == 100.
    assert m["avg_r"] == .5 and m["avg_r_per_filled"] == 1.

def test_drift_requires_matching_reference_and_resets_on_model_change():
    from drift_monitor import observe_candidate
    from ml_ranker import FEATURE_NAMES, build_reference_profile
    x = np.zeros((50, len(FEATURE_NAMES)))
    p = np.zeros(50)
    ref = {"fingerprint": "model-a", "profile": build_reference_profile(x, p)}
    state = {}
    assert observe_candidate(state, "1h", "a", "model-b", x[0], 0., ref)["status"] == "unavailable"
    for i in range(50):
        result = observe_candidate(state, "1h", str(i), "model-a", x[i], 0., ref)
    assert result["status"] == "valid" and result["max_feature_psi"] == 0.
    assert observe_candidate(state, "1h", "next", "model-c", x[0], 0., ref)["samples"] == 1

def test_exact_shadow_filters_legacy_and_other_model_weights():
    from model_registry import compute_live_shadow_scoreboard
    base = {"sym": "BTCUSDT", "tf": "1h", "dir": "LONG", "status": "WIN2", "r": 1.,
            "model_preds": {"tcn": .1}, "model_gates": {"tcn": True}}
    rows = [dict(base, bar_ts="1", model_fingerprints={"tcn": "exact"}),
            dict(base, bar_ts="2", model_fingerprints={"tcn": "other"}),
            dict(base, bar_ts="3")]
    board = compute_live_shadow_scoreboard({"__ledger__": rows}, exact_model=("tcn", "exact"))
    assert board["tcn"]["taken_n"] == 1 and board["live"]["taken_n"] == 1
