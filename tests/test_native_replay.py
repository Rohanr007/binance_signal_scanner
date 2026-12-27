"""Offline fixtures for independent archive experiments."""
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from market_signals import FEATURES, fit
from native_replay import (DAY, EMBARGO, HOUR, aligned, clean_grid, funding_cost, label_rows,
                           moving_fits, portfolio, risk_fraction)

T = pd.Timestamp("2025-12-01T00:00Z").value


def frame():
    ts = pd.date_range(pd.Timestamp(T, unit="ns", tz="UTC"), periods=9, freq="h")
    b = pd.DataFrame(dict(open=100., close=100., high=101., low=99., timestamp=ts,
                          decision=ts+pd.Timedelta("1h")))
    b["htf_decision"] = b.decision.dt.floor("4h")
    b[list(FEATURES)] = 0.
    b["atr_pct"] = .01
    return b


def funding():
    return pd.DataFrame(dict(calc_time=pd.date_range(pd.Timestamp(T, unit="ns", tz="UTC"),
                                                     periods=6, freq="4h"),
                             funding_interval_hours=4., last_funding_rate=.0001))


def row(i=0, **kwargs):
    return SimpleNamespace(**dict(dict(decision=T+i*DAY, end=T+i*DAY+HOUR,
                                       side=1, rank_no=1, r=1., stress_r=.95, edge=.1,
                                       atr_pct=.01), **kwargs))


class NativeReplayTests(unittest.TestCase):
    def test_grid_rejects_corruption_and_risk_throttles(self):
        b = frame()
        b["volume"] = 1.
        b.loc[4,"high"] = 98.
        b.loc[5,"timestamp"] += pd.Timedelta("1min")
        data = pd.concat([b,b.iloc[:1]])
        self.assertEqual(len(clean_grid(data, "1h")), 6)
        self.assertEqual([risk_fraction(dd) for dd in (0,.06,.08)], [.0025,.00125,.000625])

    def test_settlement_excludes_entry_and_requires_continuity(self):
        start = np.array([T, T+1, T+4*HOUR])
        end = start+4*HOUR
        np.testing.assert_allclose(funding_cost(funding(), start, end), .0001)
        # A missing 4-hour payment must fail even when a generic 12h limit would pass.
        self.assertTrue(np.isnan(funding_cost(funding().drop(index=1), start, end)).all())
        self.assertTrue(np.isnan(funding_cost(funding(), start, end+24*HOUR)).all())

    def test_fee_and_side_specific_funding(self):
        def net(market, side, fee, rate):
            result = label_rows(frame(), "1h", market, side, funding(), "BTCUSDT").iloc[0]
            expected = (-.1 - 200*fee - side*rate*(100+side*.05))/2.
            self.assertAlmostEqual(result.r, expected)
            self.assertAlmostEqual(result.stress_r, expected-.05)
        net("spot", 1, .001, 0)
        net("futures", 1, .0005, .0001)
        net("futures", -1, .0005, .0001)
        with self.assertRaises(ValueError):
            net("spot", -1, .001, 0)

    def test_open_gap_stop_and_missing_outcome(self):
        candles = frame()
        candles.loc[2, ["open", "low"]] = [96., 95.]
        r = label_rows(candles, "1h", "spot", 1, None, "BTCUSDT")
        self.assertLess(r.iloc[0].r, -2.)
        self.assertEqual(r.iloc[0].end, T+3*HOUR)
        gapped = label_rows(candles.drop(index=2), "1h", "spot", 1, None, "BTCUSDT")
        self.assertEqual(gapped.iloc[0].decision, T+HOUR)
        self.assertTrue(np.isnan(gapped.iloc[0].r))

    def test_purged_regression_matches_direct_ridge_and_ignores_future_returns(self):
        rng = np.random.default_rng(27)
        data = pd.DataFrame(rng.normal(size=(600,len(FEATURES))), columns=FEATURES)
        data["funding"] = 0.
        data["decision"] = T + np.arange(-400,200)*HOUR
        data["end"] = data.decision + 6*HOUR
        data["r"] = data.r24 + rng.normal(size=len(data))
        boundary = [T, T+100*HOUR, T+200*HOUR]
        scored, fits = moving_fits(data, boundary)
        self.assertEqual(len(fits), 2)
        for left,right in zip(boundary, boundary[1:]):
            eligible = data.decision < left-EMBARGO
            mask = (data.decision>=left) & (data.decision<right)
            pred = fit(data[eligible]).predict(data.loc[mask, list(FEATURES)])
            np.testing.assert_allclose(scored.loc[mask, "edge"], pred, atol=1e-10)
        data.loc[data.decision>=T-EMBARGO, "r"] = 1000.
        other, _ = moving_fits(data, boundary)
        np.testing.assert_allclose(scored.edge.iloc[400:500], other.edge.iloc[400:500])

    def test_confluence_requires_two_finite_same_close_forecasts(self):
        h = label_rows(frame(), "1h", "spot", 1, None, "BTCUSDT")
        h["edge"] = .1
        other = h.iloc[:4].copy()
        other["edge"] = [.01, np.inf, .009, -.1]
        result = aligned(h, other, 1)
        self.assertEqual(result.edge.tolist(), [.01])

    def test_no_overlap_missing_labels_and_stress(self):
        rows = [row(0, rank_no=10), row(0, r=-.1, stress_r=-.2), row(0), row(1, edge=0.)]
        self.assertEqual(portfolio(rows,5,"spot")["avg_r"], -.1)
        self.assertEqual(portfolio(rows,10,"spot",True)["avg_r"], .95)
        result = portfolio([row(0,r=np.nan),row(0),row(1)],5,"spot")
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["unpriced"], 1)
        self.assertEqual(result["fills"], 1)
        with self.assertRaises(ValueError):
            portfolio([row(side=-1)],5,"spot")

    def test_dd_halts_entries_without_clipping_gap_loss(self):
        drops = [row(i, r=-1.) for i in range(200)]
        out = portfolio(drops, 30, "futures")
        self.assertGreater(out["skipped_risk"], 0)
        self.assertLess(out["max_dd_pct"], 12.)
        self.assertTrue(portfolio([row(r=-60.)], 30, "futures")["dd_exceeded"])


def test_response_age_alone_cannot_validate_a_feed():
    from feed_review import diagnose
    t = 1735689600000
    current = dict(exchange="binance",baseAsset="BTC",markPrice=10,openInterest=100)
    payload = dict(updatedAt=t, data=dict(current=[current],history=[]))
    stats = diagnose(payload,"BTC",None,t)
    assert stats["response_age_s"] == 0 and not stats["usable_for_trading"]
    assert not stats["event_time_provided"] and not stats["contract_id_match"]


def test_shared_end_is_exclusive_and_buffer_is_decided_before_outcome():
    from native_replay import matched_results
    # 1% ATR and a 2 ATR stop imply an extra 0.05R round trip.
    choices = [row(-1), row(0, edge=.05), row(1, edge=.061, r=-1.), row(2)]
    books = {"spot": (T+5*DAY, choices), "futures": (T+2*DAY, choices)}
    result = matched_results(books, [5])
    assert result["promotion_allowed"] is False
    for market in result["markets"].values():
        assert market["standard"][5]["base"]["fills"] == 2
        assert market["buffered"][5]["base"]["fills"] == 1
        assert market["buffered"][5]["base"]["avg_r"] == -1.
        assert market["buffered"][5]["stress"]["fills"] == 1
    with unittest.TestCase().assertRaises(ValueError):
        matched_results({"spot": books["spot"]})
