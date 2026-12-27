import json
import unittest

import numpy as np

from gate_summary import summarize
from signal_core import simulate_trade_path
from train_ml import _outcome_coverage


class CostTests(unittest.TestCase):
    def test_shorter_funding_gap_cannot_pass_as_an_eight_hour_contract(self):
        step = 3600 * 10**9
        time = np.arange(30) * step
        funding = np.array([0, 4, 12, 16, 20, 24]) * step
        ok = _outcome_coverage(time, step, 8, funding, np.full(6, 4.))
        self.assertFalse(ok[3])
        self.assertTrue(ok[11])
        self.assertFalse(_outcome_coverage(time, step, 8, funding, np.full(6, np.nan)).any())

    def test_funding_only_on_remaining_notional_after_partial_exit(self):
        px = np.array([100., 103., 104.])
        args = dict(start_idx=0, max_hold_bars=3, entry=100., stop_dist=2., d_sign=1,
                    tp1_r=1.5, tp2_r=2.5, tp1_weight=.5, bar_ts_ns=np.arange(3), tf_ns=1)
        def result(rates):
            return simulate_trade_path(px, px, px, px, **args, fund_ts=np.array([2,3]),
                                       fund_csum=np.r_[0., np.cumsum(rates)])
        for sign in (1., -1.):
            _, base, _, _, hit = result([0., 0.])
            self.assertTrue(hit)
            self.assertAlmostEqual(base-result([sign*.001, sign*.001])[1], sign*.075)

    def test_aggregate_summary_drops_model_and_ledger(self):
        report = {"weights": ["SECRET"], "psi": {"feature_psi": "SECRET", "valid": False},
                  "challenger_oos_metrics": {"avg_r_per_filled": float("nan"), "foo": "SECRET",
                                             "comparison_window": [1, 2, 30]}}
        out = summarize(report)
        self.assertEqual(out["challenger"]["comparison_window"], [1, 2, 30])
        self.assertNotIn("SECRET", json.dumps(out, allow_nan=False))
        self.assertIsNone(out["challenger"]["avg_r_per_filled"])
