import unittest
import numpy as np
import pandas as pd
from market_benchmark import positive_portfolio, summarize, run_benchmarks
from market_signals import FEATURES

def row(hour,market="spot",symbol="BTCUSDT",tf="1h",side=1,edge=.1,r=.2,end=2):
    start=pd.Timestamp("2026-01-01",tz="UTC")+pd.Timedelta(hours=hour)
    return dict(market=market,symbol=symbol,tf=tf,side=side,edge=edge,r=r,
                decision=start,end=start+pd.Timedelta(hours=end),entry=100,exit_px=101,risk=2)

class BenchmarkTests(unittest.TestCase):
    def test_confluence_before_selection(self):
        rows=pd.DataFrame([row(0,edge=.9,end=10),row(1,tf="1h"),row(1,tf="4h",edge=.2)])
        self.assertEqual(len(positive_portfolio(rows)),1)
        found=positive_portfolio(rows,True)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0].decision.hour,1)

    def test_independent_side_and_market(self):
        rows=pd.DataFrame([row(0,market="futures",tf="1h",side=1),
                           row(0,market="futures",tf="4h",side=-1),
                           row(0,market="spot",tf="4h")])
        self.assertEqual(positive_portfolio(rows,True),[])

    def test_positive_only_and_overlap(self):
        rows=pd.DataFrame([row(0,edge=0),row(1,edge=-1),row(2,edge=float("nan")),
                           row(3,edge=float("inf")),row(4),row(5),row(6)])
        self.assertEqual([x.decision.hour for x in positive_portfolio(rows)],[4,6])

    def test_stress_and_small_sample(self):
        selected=positive_portfolio(pd.DataFrame([row(0)]))
        r=summarize(selected)
        self.assertAlmostEqual(r["stressed_net_r"],.2-.0005*201/2)
        self.assertIsNone(r["monthly_block_ci95_avg_r"])
        self.assertEqual(r["ci_status"],"insufficient")

    def test_empty(self):
        self.assertEqual(summarize([])["net_r"],0)

    def test_ablated_without_holdout_fit(self):
        rows=pd.DataFrame([row(i,edge=.1,r=.3) for i in range(220)])
        for f in FEATURES: rows[f]=np.arange(len(rows),dtype=float)/1000
        result=run_benchmarks(rows.iloc[:200],rows.iloc[200:])
        self.assertFalse(result["promotion_allowed"])
        self.assertGreater(result["volume_ablated_portfolio"]["n"],0)

if __name__=="__main__": unittest.main()
