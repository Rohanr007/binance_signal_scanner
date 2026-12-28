import math
import unittest
from types import SimpleNamespace

from entry_policy import entry_veto
from market_signals import entry_action, telegram_card


class EntryPolicyTests(unittest.TestCase):
    def test_invalid_and_weak_predictions(self):
        for edge in (True, None, "0.1", math.nan, math.inf, -math.inf, -1, 0,
                     1e-8, math.nextafter(.01, 0)):
            with self.subTest(edge=edge):
                self.assertTrue(entry_veto(edge, edge, -.1))
                for market, side, action in (("spot", 1, "BUY"), ("futures", 1, "LONG"),
                                             ("futures", -1, "SHORT")):
                    self.assertIsNone(entry_action(market, side, edge))
                    with self.assertRaises(ValueError):
                        telegram_card(market, "BTCUSDT", action, "1h", price=100,
                                      edge=edge, stop=105 if side < 0 else 95)

    def test_champion_threshold_and_consistency(self):
        self.assertFalse(entry_veto(.01, .01, -.1))
        self.assertFalse(entry_veto(.06, .06, .06))
        self.assertTrue(entry_veto(.06, .05, .01))
        for threshold in (.07, math.nan, math.inf, None, True):
            self.assertTrue(entry_veto(.06, .06, threshold))

    def test_protective_exit(self):
        card, _ = telegram_card("spot", "BTCUSDT", "SELL", "1h", price=90,
                                edge=-1, position_id="p1", reason="protective_stop")
        self.assertIn("SELL", card)

    def test_live_gate(self):
        from signal_bot import _entry_veto, _passes_stage2_quality_gate
        sig = SimpleNamespace(score=70, grade="B", timeframe="1h", direction="LONG", htf_bias="BULL",
                              btc_bias="BULL", setup_type="Volume Breakout", vol_ratio=5,
                              atr_pct=.1, ml_active=True, ml_task="regression")
        for edge, accepted in ((.00999, False), (.01, True), (.05, True)):
            sig.ml_prob = sig.expected_r = edge
            self.assertEqual(_passes_stage2_quality_gate(sig, min_ml_prob=-.1)[0], accepted)
            self.assertEqual(not _entry_veto(sig, -.1), accepted)
        sig.expected_r = .001
        self.assertTrue(_entry_veto(sig, -.1))

    def test_funding_window(self):
        from market_intel import _funding_window
        now = 1_800_000_000_000
        rows = [{"fundingTime": str(now - i * 28_800_000), "fundingRate": str(i / 1e5)}
                for i in range(15)]
        self.assertEqual(_funding_window(rows, now)[-1], 0.)
        self.assertEqual(_funding_window(rows[::-1], now), _funding_window(rows, now))
        self.assertFalse(_funding_window(rows, now + 43_200_001))
        self.assertFalse(_funding_window(rows, now - 1))
        self.assertFalse(_funding_window(rows[:-1], now))
        self.assertFalse(_funding_window(rows + rows[:1], now))
        self.assertFalse(_funding_window([dict(rows[0], fundingRate="nan")] + rows[1:], now))
