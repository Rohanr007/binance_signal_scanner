import numpy as np
from signal_core import simulate_trade_path
from train_ml import _outcome_coverage, run_portfolio_simulation


def test_bar_after_expiry_cannot_stop_trade():
    price = np.full(49, 100.)
    low = price.copy()
    low[48] = 90.
    fill, _, last, outcome, _ = simulate_trade_path(price, price, low, price, 0, 48, 100., 2., 1)
    assert fill and last == 47 and outcome == "EXPIRED"


def test_coverage_requires_full_horizon_without_candle_or_funding_gaps():
    h = 3600 * 10**9
    ts = np.arange(40) * h
    f = np.arange(0, 33, 8) * h
    ok = _outcome_coverage(ts, h, 8, f)
    assert ok[23] and not ok[24]
    assert not _outcome_coverage(ts, h, 8, np.delete(f, 2))[8]
    assert not _outcome_coverage(np.delete(ts, 5), h, 8, None)[0]


def test_max_five_per_decision_regardless_of_risk():
    rows = [dict(entry_ts=1, exit_ts=2, symbol=str(i), dir="LONG" if i%2 else "SHORT",
                 tf="4h", score=90, y=1, r=1., filled=True) for i in range(8)]
    result = run_portfolio_simulation(rows, np.ones(8), .01)
    assert len(result["taken"]) == 5
