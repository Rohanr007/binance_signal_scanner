import numpy as np
import pandas as pd
import pytest
from universe_review import DAY, HOUR, WEEK, LOOKBACK, feedback, rank_weeks, sunday, weekly_scores

START = pd.Timestamp("2026-12-20T00:00Z").value


def test_liquidity_does_not_see_this_weeks_turnover():
    assert sunday(START) == START and sunday(START-1) == START-WEEK
    idx = pd.date_range(pd.Timestamp(START-LOOKBACK*HOUR, unit="ns", tz="UTC"),
                        periods=LOOKBACK+1, freq="h")
    def bars(v):
        return pd.DataFrame(dict(timestamp=idx, quote_volume=v))
    b = bars(100.)
    b.iloc[-1,1] = 1e20
    missing = bars(2000.).drop(index=LOOKBACK-1)
    duplicate = pd.concat([b, b])
    assert rank_weeks(dict(A=bars(101.), B=b, C=missing, D=duplicate), [START])[START] == ["A","B"]


def test_weekly_refit_excludes_late_and_unresolved_results():
    def observation(i, r, end):
        return dict(entry_ts=START-i*DAY, feat=[1.,1.], exit_variants={.9:dict(exit_ts=end, r=r)})
    records = [observation(i, .1, START-(i-1)*DAY) for i in range(10,210)]
    records.extend([observation(2, -100, START-DAY), observation(9, 100, START)])
    pred, log = weekly_scores(records, np.array([START]), np.array([[1.,1.]]))
    assert log[0]["n"] == 200 and pred[0] == pytest.approx(.1)


def test_only_completed_delivered_fills_train_error_estimate_once():
    r = dict(watch_enabled=True, filled=True, status="LOSS", r=-1., expected_r=.2,
             resolved_at=START/1e9-100, sym="BTCUSDT", bar_ts="x", tf="1h", dir="LONG")
    rows = [r, r, dict(r, sym="A", watch_enabled=False), dict(r, sym="B", resolved_at=START/1e9),
            dict(r, sym="C", status="OPEN"), dict(r, sym="D", expected_r=np.nan)]
    out = feedback({"__ledger__":rows}, START)
    assert out["last_week_fills"] == out["trailing_fills"] == 1
    assert -.04 < out["experimental_bias_r"] < 0
    assert feedback({}, START)["experimental_bias_r"] is None
