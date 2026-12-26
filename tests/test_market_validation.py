import unittest
import numpy as np
import pandas as pd
from market_signals import FEATURES, fit
from market_validation import drift, archive_parity

class TestMarketValidation(unittest.TestCase):
    def test_psi_missing_and_shift(self):
        rng=np.random.default_rng(42)
        a=pd.DataFrame(rng.normal(size=(600,len(FEATURES))),columns=FEATURES)
        a["r"]=a.r1
        m=fit(a)
        self.assertTrue(drift(a,a,m)["pass"])
        self.assertFalse(drift(a,a.iloc[:4],m)["valid"])
        b=a.copy(); b["r1"]+=10
        self.assertFalse(drift(a,b,m)["pass"])
        b=a.copy(); b["r1"]=np.nan
        self.assertFalse(drift(a,b,m)["valid"])
    def test_native_parity(self):
        a=pd.DataFrame({"timestamp":pd.date_range("2026-01-01",periods=30,freq="h",tz="UTC"),
                       "open":100.,"close":100.,"high":101.,"low":99.,"volume":50.})
        self.assertEqual(archive_parity(a,a,"1h")["overlap"],30)
        with self.assertRaises(RuntimeError): archive_parity(a,a.iloc[:5],"1h")
        b=a.copy(); b.loc[3,"close"]=101.
        with self.assertRaises(RuntimeError): archive_parity(a,b,"1h")
    def test_send_exception_never_retries(self):
        from market_signals import DeliveryClaims, deliver_once
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            store=DeliveryClaims(Path(d)/"claims.db")
            def fail(*_): raise TimeoutError()
            self.assertEqual(deliver_once(store,"a",("test",{}),fail),"needs_reconciliation")
            self.assertEqual(deliver_once(store,"a",("test",{}),lambda *_:self.fail()),"duplicate")
