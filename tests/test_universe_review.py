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
             resolved_at=START/1e9-100, sym="BTCUSDT", bar_ts="x", tf="1h", dir="LONG",
             model_fingerprints={"ensemble":"same"})
    rows = [r, r, dict(r, sym="A", watch_enabled=False), dict(r, sym="B", resolved_at=START/1e9),
            dict(r, sym="C", status="OPEN"), dict(r, sym="D", expected_r=np.nan)]
    assert feedback({"__ledger__":rows}, START)["trailing_fills"] == 0
    out = feedback({"__ledger__":rows}, START, "same")
    assert out["last_week_fills"] == out["trailing_fills"] == 1
    assert -.04 < out["experimental_bias_r"] < 0
    assert feedback({}, START)["experimental_bias_r"] is None


def test_error_correction_only_uses_information_known_before_alert():
    from universe_review import previous_week
    def row(sym, sent, end, outcome, model="same"):
        return dict(sym=sym, bar_ts=sym, tf="1h", dir="LONG", status="EXPIRED",
                    filled=True, watch_enabled=True, sent_at=sent/1e9, resolved_at=end/1e9,
                    r=outcome, expected_r=.2, model_fingerprints={"ensemble":model})
    prior = row("A", START-10*DAY, START-9*DAY, -.8)
    current = row("B", START-6*DAY, START-DAY, -.8)
    different = row("C", START-10*DAY, START-9*DAY, 100, model="other")
    assert previous_week({"__ledger__":[current]}, START, "same")["n"] == 0
    result = previous_week({"__ledger__":[current, current, different, prior]}, START, "same")
    assert result["n"] == 1 and .96 < result["adjusted_mae_r"] < result["raw_mae_r"] == 1


def test_next_snapshot_has_the_same_forecasts_as_the_walk_forward_model():
    from universe_review import fit_next, FEATURE_NAMES, PureNumpyLinear
    rng = np.random.default_rng(47)
    x = rng.normal(size=(260,len(FEATURE_NAMES)))
    records = [dict(entry_ts=START-i*DAY, feat=feat,
                    exit_variants={.9:dict(exit_ts=START-(i-2)*DAY, r=float(feat[0]))})
               for i,feat in enumerate(x)]
    artifact = fit_next(records, START)
    assert artifact["training_rows"] == 251 and artifact["research_only"]
    model = PureNumpyLinear.from_dict(artifact["model"])
    expected, _ = weekly_scores(records, np.array([START]), x[:1])
    np.testing.assert_allclose(model.predict_raw_batch(x[:1]), expected, rtol=0, atol=1e-12)


def test_public_summary_never_includes_positions_or_invents_wins():
    from universe_review import forward_books
    state = {"__paper_top5_v1__": {"gap": True, "rows": [{"private": "value"}],
                                  "stats": {"fills": 3, "win_pct": 33.33, "extra": "value"}}}
    report = forward_books(state)
    assert report["Top 5"]["status"] == "Missing minutes"
    assert report["All pairs"]["stats"] == {}
    assert report["Top 5"]["stats"] == {"fills": 3, "win_pct": 33.33}
    assert "value" not in str(report)
