import unittest
import numpy as np
import pandas as pd
from market_signals import FEATURES, Model, outcomes, robust_edge
from market_benchmark import positive_portfolio, run_benchmarks


class OpportunityTests(unittest.TestCase):
    def test_stressed_eligibility(self):
        model = Model([0.]*8, [1.]*8, [0.]*8, .1)
        x = np.full(8, .02)
        self.assertAlmostEqual(robust_edge(model, x, 1, .1), .075)
        self.assertIsNone(robust_edge(model, x, 1, .02))
        self.assertIsNone(robust_edge(model, x, -1, .1))
        x[1] = x[6] = -.02
        self.assertAlmostEqual(robust_edge(model, x, -1, .1), .075)
        x[5] = 5
        self.assertIsNone(robust_edge(model, x, -1, .1))

    def test_cooldown_is_local_and_starts_at_exit(self):
        t = pd.Timestamp("2025-01-01", tz="UTC")
        rows = pd.DataFrame([
            dict(symbol=sym, market="spot", tf="1h", side=1, edge=.1, r=-1,
                 decision=t+pd.Timedelta(hours=h), end=t+pd.Timedelta(hours=h+1))
            for sym, h in [("A",0), ("A",1), ("B",2), ("A",4), ("A",5)]
        ])
        self.assertEqual([r.decision.hour for r in positive_portfolio(rows, cooldown=True)], [0,2,5])

    def test_prior_policy_diagnostic_never_enters_current_portfolio(self):
        t = pd.Timestamp("2025-01-01", tz="UTC")
        rows = pd.DataFrame([dict(symbol="A", market="spot", tf="1h", side=1, edge=.001,
                                  r=.2, entry=100., exit_px=101., risk=2.,
                                  decision=t, end=t+pd.Timedelta(hours=1))])
        report = run_benchmarks(rows.iloc[:0], rows)
        self.assertEqual(report["prior_positive_only"]["n"], 1)
        self.assertEqual(report["baseline"]["n"], 0)
        self.assertFalse(report["promotion_allowed"])

    def test_first_stop_gap_and_time_exit(self):
        t = pd.date_range("2025-01-01", periods=15, freq="1h", tz="UTC")
        b = pd.DataFrame(dict(timestamp=t, decision=t+pd.Timedelta(hours=1),
                              open=100., close=100., low=99., high=101.))
        for f in FEATURES:
            b[f] = .02
        b.loc[2,["open","low"]] = [90.,89.]
        result = outcomes(b, "1h", "spot", None, "TEST")
        self.assertEqual(result.iloc[0].reason, "protective_stop")
        self.assertAlmostEqual(result.iloc[0].exit_px, 90*.9995)
        self.assertEqual(result.iloc[-1].reason, "time_exit")
        result = outcomes(b.drop(5), "1h", "spot", None, "TEST")
        self.assertEqual(result.decision.min(), t[7])
