"""Offline regression checks for the production entry path."""
from unittest import TestCase
from unittest.mock import patch, Mock
from types import SimpleNamespace
import os
import pandas as pd

import signal_bot as bot
import market_intel as intel

T = 1800000000 // 14400 * 14400


def candles(step=3600):
    index = pd.date_range(end=pd.Timestamp(T, unit="s", tz="UTC"), periods=220,
                          freq=pd.Timedelta(seconds=step))
    return pd.DataFrame(dict(timestamp=index, low=99., high=101., close=100., open=100., volume=1.))


class ExposureTests(TestCase):
    def test_tp1_and_duplicate_legacy_rows_hold_full_risk(self):
        row = dict(sym="ETHUSDT", status="OPEN", dir="LONG", risk_pct=.5)
        state = {"__ledger__": [row, dict(row, hit_tp1=True), dict(row, sym="BTCUSDT"),
                                dict(row, status="WIN2")]}
        locked, directions, risk = bot._open_exposure(state)
        self.assertEqual(locked, {"ETHUSDT", "BTCUSDT"})
        self.assertEqual(risk, [.005]*3)
        self.assertFalse(bot.check_portfolio_risk_gate("LONG", directions, 0, open_pre_tp1_risks=risk)[0])
        self.assertTrue(bot.check_portfolio_risk_gate("SHORT", directions, 0, open_pre_tp1_risks=risk)[0])
        row.update(status="UNFILLED")
        self.assertIn("ETHUSDT", bot._open_exposure(state)[0])
        state["__ledger__"][1].update(status="WIN1")
        self.assertNotIn("ETHUSDT", bot._open_exposure(state)[0])

    def test_corrupt_reservation_blocks_new_risk(self):
        for x in (None, -1, float("nan"), True, 0, "bad"):
            _, side, risk = bot._open_exposure({"__ledger__": [dict(sym="X", dir="SHORT", risk_pct=x)]})
            self.assertFalse(bot.check_portfolio_risk_gate("LONG", side, 0, open_pre_tp1_risks=risk)[0])

    def test_shadow_capacity_never_forgets_an_open_outcome(self):
        rows = [dict(status="OPEN", sym=str(n)) for n in range(bot.MAX_SHADOW_OPEN)]
        st = {"__shadow_ledger__": rows}
        sig = SimpleNamespace(symbol="BTCUSDT", timeframe="1h", bar_ts="t", direction="LONG")
        self.assertTrue(bot._record_shadow_entry(st, sig, T, "active_position"))
        self.assertEqual(st["__shadow_capacity_skips__"], 1)
        self.assertEqual(bot._prune_shadow_ledger(rows), rows)

    def test_forming_bar_does_not_mask_a_gap(self):
        frame = candles()
        self.assertTrue(bot._fresh_context(frame, "1h", T+60))
        self.assertFalse(bot._fresh_context(frame.drop(index=218), "1h", T+60))
        self.assertFalse(bot._fresh_context(None, "1h", T+60))

    def test_limit_touched_during_delivery_delay(self):
        for tf, step in (("1h",3600), ("4h",14400), ("1h+4h",3600)):
            frame = candles(step)
            for side, good, touched in (("LONG",98.,99.), ("SHORT",102.,101.)):
                sig = SimpleNamespace(direction=side, entry=good, timeframe=tf, bar_ts=str(frame.timestamp.iloc[-2]))
                self.assertTrue(bot._untouched_limit(sig, frame, T+40))
                self.assertFalse(bot._untouched_limit(sig, frame.iloc[:-1], T+40))
                sig.entry = touched
                self.assertFalse(bot._untouched_limit(sig, frame, T+40))
            frame.loc[219,"close"] = float("nan")
            sig.entry = 102.
            self.assertFalse(bot._untouched_limit(sig, frame, T+40))

    def test_local_preview_never_printed_to_actions(self):
        with patch("builtins.print") as printer, patch.dict(os.environ, clear=True):
            bot._local_preview("secret", True)
            os.environ["GITHUB_ACTIONS"] = "true"
            bot._local_preview("secret", False)
            printer.assert_not_called()
            del os.environ["GITHUB_ACTIONS"]
            bot._local_preview("sample", False)
            printer.assert_called_once()

    def test_no_substitution_for_denied_depth(self):
        with patch.object(intel, "_get_session") as session:
            session.return_value.get.return_value = Mock(status_code=403)
            self.assertEqual(intel.fetch_orderbook_imbalance("BTCUSDT"), (None, None))
            session.return_value.get.assert_called_once()
            self.assertFalse(session.return_value.get.call_args.kwargs["allow_redirects"])
