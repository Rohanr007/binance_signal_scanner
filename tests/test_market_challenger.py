import unittest
import json
import numpy as np
import pandas as pd

from market_challenger import FEATURES, RandomFeatureNet, split, experiment, MAX_HOLD


class ResearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame(rng.normal(size=(1200,len(FEATURES))), columns=FEATURES)
        x["r"] = x.r1*x.r6
        x["decision"] = pd.date_range("2025-01-01", periods=len(x), freq="1h", tz="UTC")
        x["end"] = x.decision + pd.Timedelta(hours=6)
        x["tf"], x["market"], x["symbol"], x["side"] = "1h","spot","TESTUSDT",1
        x["entry"], x["exit_px"], x["risk"], x["stop"], x["reason"] = 100.,101.,5.,95.,"time_exit"
        self.data = x
        self.start = x.decision.iloc[600]

    def test_purge(self):
        train, test = split(self.data, self.start, self.start, self.data.decision.max())
        self.assertTrue((train.decision + MAX_HOLD < self.start).all())
        self.assertTrue((test.decision >= self.start).all())
        self.assertTrue((test.decision + MAX_HOLD <= self.data.decision.max()).all())
        with self.assertRaises(ValueError):
            split(self.data, self.start+MAX_HOLD, self.start, self.start+2*MAX_HOLD)

    def test_deterministic_and_invalid(self):
        x = self.data
        pred = RandomFeatureNet(x).predict(x[list(FEATURES)])
        np.testing.assert_array_equal(pred, RandomFeatureNet(x).predict(x[list(FEATURES)]))
        with self.assertRaises(ValueError):
            RandomFeatureNet(x.assign(r=np.nan))

    def test_holdout_returns_cannot_change_weights_or_signals(self):
        data = pd.concat([self.data, self.data.assign(tf="4h")], ignore_index=True)
        def run():
            return experiment(data,"spot",self.start,self.start,data.decision.max())
        before = run()
        data.loc[data.decision >= self.start,"r"] = -9.
        after = run()
        self.assertFalse(before["promotion_allowed"])
        for name in ("ridge","neural"):
            self.assertEqual(before[name]["fingerprint"],after[name]["fingerprint"])
            self.assertEqual(before[name]["events"],after[name]["events"])
        json.dumps(after, allow_nan=False)
        self.assertEqual(experiment(data,"futures",self.start,self.start,data.decision.max())["status"],"insufficient")
