import unittest
from unittest.mock import Mock
from market_access import guarded_market_scan, public_status, AccessDenied, research_summary, parity_summary

class TestCloudAccess(unittest.TestCase):
    def test_futures_never_network(self):
        scan=Mock()
        report=guarded_market_scan("futures",["BTCUSDT","ETHUSDT"],scan)
        scan.assert_not_called()
        self.assertEqual(report["status"],"blocked")
        self.assertTrue(all(s["status"]=="not_attempted" for s in report["summary"].values()))
    def test_first_access_denial_halts_market(self):
        for status in (401,403,418,429,451):
            scan=Mock(side_effect=AccessDenied("spot",status))
            report=guarded_market_scan("spot",["BTCUSDT","ETHUSDT"],scan)
            scan.assert_called_once_with("BTCUSDT")
            self.assertEqual(report["summary"]["ETHUSDT"]["status"],"not_attempted")
            with self.assertRaises(AccessDenied): public_status("spot",status)
    def test_public_summary_no_models_or_signals(self):
        fold={"portfolio":{"n":4},"models":{"secret":123},"preview_only":"signal"}
        report={"markets":{"spot":{"historical_gate_pass":False,"folds":[fold],"frozen":fold}}}
        s=str(research_summary(report))
        self.assertNotIn("secret",s); self.assertNotIn("signal",s)
        r=parity_summary({"spot":{"status":"ok","bars":[{"price":123}]},"futures":{"status":"blocked"}})
        self.assertNotIn("price",str(r)); self.assertEqual(r["futures"]["status"],"blocked")
