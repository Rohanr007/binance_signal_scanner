"""Regression coverage for live and shadow minute replay. No network or delivery."""
import unittest
from unittest.mock import patch

import pandas as pd

import signal_bot as bot
from setup_watch import update_for
from signal_core import replay_open_signal_bars


T = int(pd.Timestamp("2026-12-25T07:56Z").timestamp())


def position(**changes):
    return dict(dict(sym="ETHUSDT", tf="1h", dir="LONG", status="OPEN", entry=100.,
                     sl=98., tp1=103., tp2=105., full_minutes_only=True,
                     limit_entry=True, filled=True, filled_at=T, sent_at=T,
                     expiry_s=180, funding_rate_8h=.001), **changes)


def minutes(n=6):
    return pd.DataFrame(dict(timestamp=pd.date_range(pd.Timestamp(T, unit="s", tz="UTC"),
                                                    periods=n, freq="min"),
                             open=100., high=101., low=99., close=100.))


class MinuteReplayTests(unittest.TestCase):
    def test_late_scan_uses_expiry_close_for_live_and_shadow(self):
        bars = minutes()
        bars.loc[2, "close"] = 101.
        bars.loc[3, "low"] = 90.  # Stop and 08:00 settlement both fall after expiry.
        live, shadow = position(), position(shadow_reason="ml_gate")
        state = {"__ledger__": [live], "__shadow_ledger__": [shadow]}
        bot._update_live_ledger(state, {}, T+360, bars_1m_by_symbol={"ETHUSDT": bars})
        for row in (live, shadow):
            self.assertEqual((row["status"], row["exit_price"], row["resolved_at"]),
                             ("EXPIRED", 101., T+180))
            self.assertAlmostEqual(row["r"], .5-50*(bot.ENTRY_MAKER_COST+bot.EXPIRY_TAKER_COST), places=3)

    def test_exact_deadline_after_restart_and_inside_window_gap(self):
        row = position()
        bars = minutes()
        bot._replay_ledger_list([row], {}, T+120, {"ETHUSDT": bars})
        self.assertEqual(row["last_checked_ts"], T+60)
        bot._replay_ledger_list([row], {}, T+360, {"ETHUSDT": bars.drop(2)})
        self.assertEqual(row["status"], "OPEN")
        # Post-expiry candles are not required to price an expired position.
        bot._replay_ledger_list([row], {}, T+360, {"ETHUSDT": bars.iloc[:3]})
        self.assertEqual(row["status"], "EXPIRED")
        self.assertEqual(row["resolved_at"], T+180)

    def test_no_partial_final_minute_or_post_deadline_fill(self):
        row = position(sent_at=T+12, filled=False, fill_window_s=120, expiry_s=240)
        bars = minutes()
        bars.loc[:1, ["open","low","close"]] = 101.
        bot._replay_ledger_list([row], {}, T+300, {"ETHUSDT": bars})
        self.assertEqual(row["status"], "UNFILLED")
        self.assertEqual(row["resolved_at"], T+120)

    def test_late_scan_does_not_charge_a_pre_fill_settlement(self):
        row = position(filled=False, expiry_s=360)
        bars = minutes()
        bars.loc[:3, ["open","low","close"]] = 101.
        bot._replay_ledger_list([row], {}, T+360, {"ETHUSDT": bars})
        self.assertEqual(row["filled_at"], T+300)
        self.assertEqual(row["status"], "EXPIRED")
        self.assertAlmostEqual(row["r"], -50*(bot.ENTRY_MAKER_COST+bot.EXPIRY_TAKER_COST), places=3)

    def test_settlement_after_partial_exit_charges_remaining_size(self):
        row = position(expiry_s=360)
        bars = minutes()
        bars.loc[1, "high"] = 103.
        bars.loc[2:, ["open","low","close"]] = 101.
        zero = dict(row, funding_rate_8h=0.)
        for r in (row, zero):
            replay_open_signal_bars(r, bars, T+360, expiry_seconds=360)
        self.assertEqual(row["status"], "WIN1")
        self.assertAlmostEqual(zero["r"] - row["r"], .025, places=3)

    def test_stale_open_observation_cannot_send_review(self):
        row = position(watch_enabled=True, market="futures", hit_tp1=True,
                       hit_tp1_at=T+120, last_checked_ts=T+60)
        self.assertIsNone(update_for(row, {}, T+240))
        row.update(status="EXPIRED", resolved_at=T+180)
        self.assertEqual(update_for(row, {}, T+240)[0], "exit_notified")

    def test_minute_progress_alone_triggers_durable_checkpoint(self):
        state = {"__ledger_version__": bot.LEDGER_SCHEMA_VERSION,
                 "__ledger__": [position(expiry_s=3600)], "__shadow_ledger__": []}
        with (patch.object(bot, "load_state", return_value=state),
              patch.object(bot, "save_state"), patch.object(bot.time, "time", return_value=T+120),
              patch.object(bot, "fetch_klines_batch", return_value={}),
              patch.object(bot, "fetch_1m_klines_batch", return_value={"ETHUSDT": minutes()}),
              patch.object(bot, "_flag_ledger_upload_if_needed") as upload):
            bot.scan_market_once(symbols=["ETHUSDT"], send_telegram=False)
            upload.assert_called_once()
