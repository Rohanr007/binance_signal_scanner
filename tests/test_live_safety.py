import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from live_safety import OWNER, completed_minutes, delivery_store, send_once, setup_key, timely


class SafetyTests(unittest.TestCase):
    def test_common_close(self):
        t = pd.Timestamp("2026-12-26T04:00Z")
        one = str(t - pd.Timedelta(hours=1))
        four = str(t - pd.Timedelta(hours=4))
        sig = SimpleNamespace(bar_ts=one, timeframe="1h+4h", _merged_4h_bar_ts=four)
        self.assertEqual(setup_key("btcusdt","1h",one),setup_key("BTCUSDT","4h",four))
        for offset in (-1, 601):
            self.assertFalse(timely(sig, t.timestamp()+offset, 600))
        self.assertTrue(timely(sig, t.timestamp()+20, 600))
        sig._merged_4h_bar_ts = one
        self.assertFalse(timely(sig,t.timestamp(),600))
        sig.bar_ts = "NaT"
        self.assertFalse(timely(sig,t.timestamp(),600))

    def test_claim_once_across_restart_and_lost_ack(self):
        claimed = set()
        def claim(key):
            if key in claimed:
                return False
            claimed.add(key)
            return True
        send = Mock(return_value=False)
        for _ in range(2):
            store = Mock()
            store.claim.side_effect = claim
            self.assertFalse(send_once(store,"entry",send))
        send.assert_called_once()
        store.claim.side_effect = RuntimeError()
        self.assertFalse(send_once(store,"exit",send))
        send.assert_called_once()
        store.claim.side_effect = claim
        store.delivered.side_effect = RuntimeError()
        self.assertTrue(send_once(store,"review",lambda: True))

    def test_scope(self):
        env = dict(GITHUB_ACTIONS="true", GITHUB_REPOSITORY=OWNER, GITHUB_REF="refs/heads/main",
                   GITHUB_EVENT_NAME="workflow_dispatch", SIGNAL_CLAIM_TOKEN="dummy")
        self.assertEqual(delivery_store(env).branch,"signal-delivery-claims")
        with self.assertRaises(RuntimeError):
            delivery_store(dict(env, GITHUB_REPOSITORY="some/other"))
        with self.assertRaises(ValueError):
            delivery_store(dict(env, SIGNAL_CLAIM_TOKEN=""))

    def test_closed_minutes(self):
        t = pd.Timestamp("2026-12-26T04:00Z")
        bars = pd.DataFrame(dict(timestamp=pd.date_range(t,periods=5,freq="min"),
                                 open=100.,high=102.,low=99.,close=101.))
        rec = dict(sent_at=t.timestamp()+15)
        now = t.timestamp()+245
        self.assertEqual(list(completed_minutes(rec,bars,now).index), [1,2,3])
        self.assertIsNone(completed_minutes(rec,bars.drop(2),now))
        rec["last_checked_ts"] = t.timestamp()+120
        self.assertEqual(list(completed_minutes(rec,bars,now).index), [3])
        bars.loc[3,"close"] = float("nan")
        self.assertIsNone(completed_minutes(rec,bars,now))

    def test_uncertain_telegram_never_retried(self):
        import requests
        import signal_bot
        with patch("signal_bot._get_tg_session") as session:
            session.return_value.post.side_effect = requests.Timeout("sensitive_url")
            with self.assertLogs(level="ERROR") as logs:
                self.assertFalse(signal_bot.send_telegram_alert("dummy","dummy","dummy"))
            session.return_value.post.assert_called_once()
            self.assertNotIn("sensitive_url", str(logs.output))
