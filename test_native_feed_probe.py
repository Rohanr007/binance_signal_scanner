import unittest
from unittest.mock import patch
from decimal import Decimal
from urllib.error import HTTPError
import native_feed_probe as p

class Tests(unittest.TestCase):
    def test_451_stops_live_and_ws(self):
        with patch.object(p,"archive_candles",return_value={1:(Decimal(1),)}),patch.object(p,"rest",side_effect=HTTPError("https://fapi.binance.com",451,"Unavailable",{},None)) as rest,patch.object(p,"websocket_probe") as ws:
            report=p.run()
            self.assertEqual(rest.call_count,1)
            ws.assert_not_called()
            self.assertEqual(report["live"]["ping"]["http_status"],451)
            self.assertEqual(report["live"]["websocket"]["status"],"not_attempted")
            self.assertFalse(report["native_gate_pass"])
    def test_midstream_denial_stops(self):
        with patch.object(p,"archive_candles",return_value={1:(Decimal(1),)}),patch.object(p,"rest",return_value={}),patch.object(p,"latest_candles",side_effect=HTTPError("https://fapi.binance.com",403,"Forbidden",{},None)) as candles,patch.object(p,"websocket_probe") as ws:
            report=p.run(); self.assertEqual(candles.call_count,1); ws.assert_not_called()
            self.assertFalse(report["native_gate_pass"])
    def test_parity(self):
        a=p.candle_map([[1,"1","2","1","2","0"]])
        self.assertEqual(p.parity(a,a),{"matched_rows":1})
        with self.assertRaises(ValueError): p.parity(a,{2:a[1]})
        with self.assertRaises(ValueError): p.parity(a,{1:(Decimal("9"),)})
    def test_nonfinite_candles(self):
        with self.assertRaises(ValueError): p.candle_map([[1,"NaN","2","1","2","0"]])

if __name__=="__main__": unittest.main()
