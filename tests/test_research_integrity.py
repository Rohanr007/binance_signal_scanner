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
