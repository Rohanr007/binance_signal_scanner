"""Exercise presentation and monitoring without any delivery."""
from unittest import TestCase
from unittest.mock import patch
import xml.etree.ElementTree as ET

import signal_bot as bot
from setup_watch import update_for


class TestAlertReview(TestCase):
    def test_card_is_balanced_and_risk_is_precise(self):
        card, _ = bot.build_verification_test_card()
        ET.fromstring("<card>" + card + "</card>")
        self.assertLess(card.index("STOP"), card.index("TARGETS"))
        self.assertLess(card.index("Margin"), card.index("TARGETS"))
        self.assertNotIn("Check venue price", card)
        self.assertNotIn("spot reference", card.lower())
        self.assertNotIn("simulated", card.lower())
        self.assertEqual(bot._risk_label(.0625), "0.0625")
        self.assertEqual(bot._risk_label(.125), "0.125")

    def test_footer_uses_setup_timestamp_and_current_session(self):
        with (patch.object(bot, "_format_ist", return_value="29 Dec · 09:30"),
              patch.object(bot, "_active_session_label", return_value="Asia Session")):
            card, _ = bot.build_verification_test_card()
        self.assertTrue(card.endswith("📅 29 Dec · 09:30 · Asia Session"))

    def test_update_is_a_review_and_retains_original_setup(self):
        row = dict(market="futures", dir="LONG", entry=100., sl=98., status="LOSS",
                   watch_enabled=True, sym="ETHUSDT", filled=True, sent_at=1000., resolved_at=1900.)
        msg = update_for(row, {}, 2000.)[2]
        self.assertIn("Stop touched", msg)
        self.assertIn("Original stop", msg)
        self.assertNotIn("simulated", msg.lower())
        self.assertIn("Check your position", msg)
        ET.fromstring("<card>" + msg + "</card>")

    def test_monitor_keeps_all_minutes_and_skips_full_minute_shadow_trends(self):
        now = 1800000000 // 3600 * 3600 + 1800
        def rec(sym, strict=True):
            return dict(status="OPEN", sym=sym, sent_at=now-3600, full_minutes_only=strict,
                        dir="LONG", tf="1h", entry=100., sl=99., tp1=101.2, tp2=102.5, risk_pct=.5)
        state = {"__ledger_version__": bot.LEDGER_SCHEMA_VERSION,
                 "__ledger__": [rec("ETHUSDT")],
                 "__shadow_ledger__": [rec("SOLUSDT"),rec("XRPUSDT", False)]}
        with (patch.object(bot,"load_state",return_value=state), patch.object(bot,"save_state"),
              patch.object(bot.time,"time",return_value=now), patch.object(bot,"_update_live_ledger"),
              patch.object(bot,"fetch_klines_batch",return_value={}) as bars,
              patch.object(bot,"fetch_1m_klines_batch",return_value={}) as minutes,
              patch.object(bot,"fetch_macro_intel") as macro):
            bot.scan_market_once(send_telegram=False)
        self.assertEqual(set(minutes.call_args.args[0]), {"ETHUSDT", "SOLUSDT", "XRPUSDT"})
        self.assertEqual(set(bars.call_args.kwargs["pairs"]), bot._monitor_pairs(["ETHUSDT","XRPUSDT"]))
        macro.assert_not_called()
