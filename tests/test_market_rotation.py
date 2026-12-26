import unittest
import pandas as pd
from market_rotation import confirmed, replay, compare


def pair(market="spot", side=1, hour=0):
    t = pd.Timestamp("2025-01-01", tz="UTC")+pd.Timedelta(hours=hour)
    return [dict(market=market, symbol="BTCUSDT", side=side, tf=tf, decision=t,
                 end=t+pd.Timedelta(hours=6), edge=.02, entry=100., stop=100-5*side,
                 exit_px=95., risk=5., r=-1., reason="protective_stop") for tf in ("1h","4h")]


class RotationTests(unittest.TestCase):
    def test_futures_off_and_independent_sell(self):
        book = confirmed(pd.DataFrame(pair()+pair("futures",-1)))
        self.assertEqual(replay(book)["events"], {"SHORT":1})
        self.assertEqual(replay(book,futures=False)["events"], {"BUY":1,"SELL":1})
        self.assertEqual(replay(book,futures=False,spot=False)["n"], 0)

    def test_no_forced_entry(self):
        rows = pair()
        rows[0]["edge"] = .009
        self.assertEqual(replay(confirmed(pd.DataFrame(rows)))["n"], 0)
        rows = pair()+pair("futures",1)+pair("futures",-1)
        self.assertEqual(replay(confirmed(pd.DataFrame(rows)))["n"], 0)

    def test_one_shared_slot_and_no_lookahead(self):
        book = confirmed(pd.DataFrame(pair()+pair("futures",1,1)+pair("futures",-1,6)))
        self.assertEqual(replay(book)["events"], {"BUY":1,"SELL":1,"SHORT":1})

    def test_common_window(self):
        result = compare(pd.DataFrame(pair()+pair(hour=96)),
                         pd.DataFrame(pair("futures",1,12)+pair("futures",-1,96)))
        self.assertFalse(result["promotion_allowed"])
        self.assertEqual(result["rotation"]["events"], {"LONG":1})
        self.assertEqual(result["futures_off"]["n"],0)
