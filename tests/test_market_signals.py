import math
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from market_signals import (FEATURES, features, outcomes, entry_action, spot_exit, event_id,
    telegram_card, DeliveryClaims, deliver_once, FundingIndex, fit, confluence, combined_candidates, PaperSpotPosition, paper_spot_exit)

def candles(periods=240,tf="1h"):
    t=pd.date_range("2024-01-01",periods=periods,freq=tf, tz="UTC")
    c=np.linspace(100,125,periods)
    return pd.DataFrame({"timestamp":t,"open":c,"high":c*1.01,"low":c*.99,"close":c,"volume":1000.})

class TestMarkets(unittest.TestCase):
    def test_entry_and_exit(self):
        for edge in (0,-1,math.nan,math.inf,-math.inf):
            self.assertIsNone(entry_action("spot",1,edge))
            self.assertIsNone(entry_action("futures",-1,edge))
        self.assertEqual(entry_action("spot",1,.01),"BUY")
        self.assertIsNone(entry_action("spot",-1,.5))
        self.assertEqual(entry_action("futures",1,.01),"LONG")
        self.assertEqual(entry_action("futures",-1,.01),"SHORT")
        self.assertEqual(spot_exit(open_signal=True,stop_hit=True,expired=False),"SELL")
        self.assertIsNone(spot_exit(open_signal=False,stop_hit=True,expired=True))

    def test_causal_higher_bar_and_spot_funding(self):
        low=candles(600); high=candles(160,"4h")
        a=features(low,high,"1h",None,"spot")
        self.assertTrue((a.htf_decision.dropna()<=a.loc[a.htf_decision.notna(),"decision"]).all())
        self.assertTrue((a.funding==0).all())
        high.loc[high.timestamp>=pd.Timestamp("2024-01-15",tz="UTC"),"close"]*=1.001
        b=features(low,high,"1h",None,"spot")
        mask=a.decision<pd.Timestamp("2024-01-15",tz="UTC")
        np.testing.assert_allclose(a.loc[mask,list(FEATURES)],b.loc[mask,list(FEATURES)],equal_nan=True)
        self.assertTrue(features(low,high,"1h",None,"futures").funding.isna().all())

    def test_market_labels_and_model(self):
        low=candles(600); high=candles(160,"4h")
        a=features(low,high,"1h",None,"spot")
        rows=outcomes(a,"1h","spot",None,"BTCUSDT")
        self.assertGreater(len(rows),200)
        self.assertEqual(set(rows.side),{1})
        self.assertTrue((rows.end>rows.decision).all())
        self.assertTrue(np.isfinite(fit(rows).predict(rows[list(FEATURES)])).all())
        self.assertTrue(outcomes(features(low,high,"1h",None,"futures"),"1h","futures",None,"BTCUSDT").empty)

    def test_funding_coverage_and_cost_direction(self):
        f=pd.DataFrame({"calc_time":pd.date_range("2024-01-01",periods=10,freq="8h",tz="UTC"),"last_funding_rate":.001})
        ix=FundingIndex(f); start=f.calc_time.iloc[1]; end=f.calc_time.iloc[3]
        self.assertAlmostEqual(ix.cost(start,end,1),.003)
        self.assertAlmostEqual(ix.cost(start,end,-1),-.003)
        self.assertIsNone(FundingIndex(f.drop([2,3])).cost(start,end,1))

    def test_routing(self):
        buy,buttons=telegram_card("spot","BTCUSDT","BUY","1h",price=100,edge=.1,stop=95)
        self.assertIn("SPOT BUY",buy)
        self.assertIn("/trade/BTC_USDT",buttons["inline_keyboard"][0][0]["url"])
        self.assertNotIn("leverage",buy.lower())
        sell,_=telegram_card("spot","BTCUSDT","SELL","1h",price=90,position_id="p",reason="stop")
        self.assertIn("SPOT SELL",sell)
        with self.assertRaises(ValueError): telegram_card("spot","BTCUSDT","SELL","1h",price=90)
        for action,stop in (("LONG",95),("SHORT",105)):
            msg,buttons=telegram_card("futures","BTCUSDT",action,"4h",price=100,edge=.1,stop=stop)
            self.assertIn(action,msg); self.assertIn("/futures/",buttons["inline_keyboard"][0][0]["url"])
        self.assertEqual(confluence("1h",1,.03),"1H+4H trend")

    def test_true_confluence_and_independent_exit(self):
        base={"market":"spot","symbol":"BTCUSDT","decision":"2024-01-01T04:00:00Z","side":1,"edge":.1}
        aligned=combined_candidates([dict(base,tf="1h"),dict(base,tf="4h",edge=.2)])
        self.assertEqual(len(aligned),1)
        self.assertEqual(aligned[0]["label"],"1H+4H")
        self.assertEqual(combined_candidates([dict(base,tf="1h"),dict(base,tf="4h",edge=-.1)])[0]["label"],"1H")
        pos=PaperSpotPosition("paper-1","BTCUSDT","2024-01-01T01:00:00Z","2024-01-01T04:00:00Z",101,100)
        b=candles(600)
        b.loc[2,"low"]=99
        exit=paper_spot_exit(pos,b)
        self.assertEqual(exit["action"],"SELL")
        self.assertEqual(exit["reason"],"protective_stop")
        self.assertEqual(exit["position_id"],"paper-1")

    def test_durable_claims_cross_instance_and_market(self):
        t="2025-01-01T01:00:00Z"
        key=event_id("spot","BTCUSDT","BUY","1h",t)
        self.assertEqual(key,event_id("spot","btcusdt","BUY","1H","2025-01-01T06:30:00+05:30"))
        self.assertNotEqual(key,event_id("futures","BTCUSDT","LONG","1h",t))
        self.assertEqual(key,event_id("spot","BTCUSDT","BUY","4h",t))
        self.assertEqual(event_id("futures","BTCUSDT","LONG","1h",t),event_id("futures","BTCUSDT","SHORT","4h",t))
        self.assertEqual(event_id("spot","BTCUSDT","SELL","1h",t,position_id=key),
                         event_id("spot","BTCUSDT","SELL","4h","2025-01-01T04:00:00Z",position_id=key))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"outbox.db"; DeliveryClaims(path)
            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(sum(pool.map(lambda _:DeliveryClaims(path).claim(key),range(16))),1)
            self.assertFalse(DeliveryClaims(path).claim(key))
            calls=[]
            other=event_id("spot","BTCUSDT","SELL","1h",t,position_id=key)
            self.assertEqual(deliver_once(DeliveryClaims(path),other,("test",{}),lambda *a:calls.append(a) or False),"needs_reconciliation")
            self.assertEqual(deliver_once(DeliveryClaims(path),other,("test",{}),lambda *a:True),"duplicate")
            self.assertEqual(len(calls),1)

if __name__=="__main__": unittest.main()
