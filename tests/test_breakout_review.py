import importlib.util
import unittest
import numpy as np
from breakout_review import HOUR, adverse, path, retest, touched


class TestBreakout(unittest.TestCase):
    def setUp(self):
        self.row = dict(dir="LONG", tf="1h", limit=100., channel=101., distance=5.)
        self.bars = (np.full(48, 102.), np.full(48, 103.), np.full(48, 99.),
                     np.full(48, 102.), np.arange(48)*HOUR)
        self.fund = (np.array([], dtype=int), np.array([0.]))

    def test_cross_venue(self):
        self.assertFalse(touched(1, 100, 103, 101))
        self.assertTrue(touched(1, 100, 103, 100))
        self.assertFalse(touched(-1, 100, 99, 98))

    def test_reclaim_and_stop(self):
        self.assertTrue(retest(-1, 99, 100, 5, 101, 95, 98))
        self.assertFalse(retest(-1, 99, 100, 5, 105, 95, 98))
        self.assertFalse(retest(1, 101, 100, 5, 103, 99, 100))
        self.bars[2][0] = 95
        self.assertIsNone(path(self.row,self.bars,0,self.fund,True))
        now = path(self.row,self.bars,0,self.fund)
        self.assertEqual(now["status"], "LOSS")
        self.assertNotIn("state",now)

    def test_no_retroactive_fill(self):
        self.bars[2][1] = 101
        later = path(self.row,self.bars,0,self.fund,True)
        self.assertEqual(later["entry_ts"], HOUR)
        self.assertFalse(later["filled"])
        self.assertEqual(later["exit_ts"], 2*HOUR)

    def test_future_bar_only_changes_label(self):
        before = path(self.row,self.bars,0,self.fund)
        self.bars[2][2] = 94
        after = path(self.row,self.bars,0,self.fund)
        self.assertEqual(before["state"],after["state"])
        self.assertEqual(before["early"],after["early"])
        self.assertGreater(after["mae"],before["mae"])
        self.assertEqual(adverse(-1, 100, 5, [109], [93]), 1.)

class TestContext(unittest.TestCase):
    def test_touch_precedes_deterioration(self):
        from breakout_context import pending, FIVE
        row = dict(dir="LONG", tf="1h", entry_ts=0, limit=100., channel=102., filled=True)
        self.assertIs(pending(row,{0:(103,99,101)}),False)
        self.assertEqual(pending(row,{0:(103,101,101),FIVE:(102,99,100)}),FIVE)
        self.assertIsNone(pending(row,{FIVE:(103,101,101)}))

    def test_missing_peer_abstains(self):
        from breakout_context import relative
        values = dict(UNIUSDT=.03,BTCUSDT=.02,ETHUSDT=.01,AAVEUSDT=.02)
        self.assertIsNone(relative("UNIUSDT",1,values))
        values["INJUSDT"] = .03
        self.assertTrue(relative("UNIUSDT",1,values))
        self.assertFalse(relative("UNIUSDT",-1,values))

class TestTraining(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("xgboost"),
                         "XGBoost is installed in the replay job")
    def test_train_both_objectives(self):
        from breakout_review import predict
        rows = [dict(feat=[i%5], state=[i%3], value=i%2) for i in range(120)]
        for binary in (True, False):
            output = predict(rows, rows[:2], lambda r:r["value"], binary=binary, state=not binary)
            self.assertEqual(len(output),2)
            self.assertTrue(np.isfinite(output).all())

class TestExport(unittest.TestCase):
    def test_numpy_metrics_are_strict_json(self):
        import json
        from breakout_review import encode
        report = dict(losses=np.int64(12), cap=np.bool_(True), edge=np.float32(.25))
        self.assertEqual(json.loads(encode(report)), dict(losses=12, cap=True, edge=.25))
        with self.assertRaises(ValueError):
            encode({"metric":np.float32("nan")})


class TestFrozenGuard(unittest.TestCase):
    def test_missing_history_cannot_inherit_legacy_decision(self):
        from guard2_review import guard_decisions
        from guard2 import TYPES, SCHEMA
        legacy = dict(base=.6, trees=[], features=list(range(36)))
        current = dict(features=SCHEMA, base=.75, trees=[], calibration=[0, 1])
        for setup in TYPES:
            row = dict(setup=setup, feat=np.zeros(36))
            self.assertEqual(guard_decisions(row, legacy, current), (True, False, None))
            row["x2"] = np.zeros(41)
            self.assertEqual(guard_decisions(row, legacy, current)[:2], (True, False))
            self.assertEqual(guard_decisions(row, legacy, dict(current, base=.74))[:2], (True, True))
        self.assertEqual(guard_decisions(dict(setup="Liquidity Sweep"), legacy, current)[:2], (True, True))
