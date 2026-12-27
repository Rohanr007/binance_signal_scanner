import unittest
import numpy as np
import pandas as pd
from signal_core import (ENTRY_TAKER_COST, STOP_TAKER_COST, replay_open_signal_bars,
                         simulate_trade_path)
from universe_review import feedback, WEEK


class GapTests(unittest.TestCase):
    def test_full_and_partial_stop_gaps_both_directions(self):
        for d in (-1, 1):
            for partial in (False, True):
                start = 1800000000
                opening = 100. - 4*d
                o = np.array([100., opening])
                h = np.array([101.6 if partial and d==1 else 100.3, opening+.2])
                l = np.array([98.4 if partial and d==-1 else 99.7, opening-.2])
                bars = pd.DataFrame(dict(timestamp=pd.date_range(start=pd.Timestamp(start, unit="s", tz="UTC"),
                                                                   periods=2, freq="min"),
                                         open=o, high=h, low=l, close=o))
                row = dict(status="OPEN", sym="ETHUSDT", dir="LONG" if d==1 else "SHORT", entry=100.,
                           sl=100.-d, tp1=100.+1.5*d, tp2=100.+2.5*d, filled=True, sent_at=start)
                replay_open_signal_bars(row, bars, start+120)
                _, net, idx, _, hit = simulate_trade_path(o,h,l,o,0,2,100.,1.,d)
                self.assertEqual(idx, 1)
                self.assertEqual(hit, partial)
                self.assertEqual(row["exit_price"], opening)
                self.assertAlmostEqual(row["r"], net, places=3)
                if not partial:
                    self.assertAlmostEqual(net, -4.-100.*(STOP_TAKER_COST+ENTRY_TAKER_COST))
                else:
                    self.assertLess(net, -1.25)
                    self.assertGreater(net, -1.5)

    def test_better_open_does_not_improve_stop(self):
        prices = np.array([100.])
        _, net, *_ = simulate_trade_path(prices,prices,prices-2,prices,0,1,100.,1.,1)
        self.assertAlmostEqual(net, -1.-100.*(STOP_TAKER_COST+ENTRY_TAKER_COST))

    def test_feedback_tracks_calling_slot_only(self):
        t = 3000*WEEK
        row = dict(watch_enabled=True, filled=True, status="LOSS", resolved_at=t/1e9-3600, expected_r=.3,
                   sym="BTCUSDT", bar_ts="1", tf="1h", dir="LONG", r=-1., model_fingerprints={"linear":"f"})
        state = {"__ledger__":[row, dict(row,bar_ts="2",status="INVALIDATED")]}
        self.assertEqual(feedback(state,t,"f","linear")["trailing_fills"],1)
        self.assertEqual(feedback(state,t,"f","ensemble")["trailing_fills"],0)
