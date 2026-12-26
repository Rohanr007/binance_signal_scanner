import json
import unittest
import pandas as pd
from setup_watch import update_for, notify_updates

END = pd.Timestamp("2026-12-24 12:00", tz="UTC")
NOW = END.timestamp() + 100


def position(**kw):
    return dict(dict(market="futures", sym="TESTUSDT", dir="LONG", status="OPEN",
                     entry=100., sl=95., filled=True, watch_enabled=True,
                     sent_at=NOW-20000, filled_at=NOW-15000), **kw)


def bars(hours=1, direction=1):
    return pd.DataFrame({"timestamp": pd.date_range(end=END, periods=32, freq=f"{hours}h"),
                         "close": [100.] * 29 + [100-direction, 100-2*direction, 1000.]})


class WatchTests(unittest.TestCase):
    def test_both_directions_and_spot(self):
        for market, side, d in (("futures","LONG",1), ("futures","SHORT",-1), ("spot","BUY",1)):
            r = position(market=market, dir=side, sl=100-5*d)
            cache = {(r["sym"],"1h"): bars(1,d)}
            self.assertEqual(update_for(r,cache,NOW)[1], 1)
            r["review_level"] = 1
            self.assertIsNone(update_for(r,cache,NOW))
            cache[(r["sym"],"4h")] = bars(4,d)
            self.assertEqual(update_for(r,cache,NOW)[1], 2)
            r["review_level"] = 2
            self.assertIsNone(update_for(r,cache,NOW))

    def test_ignore_invalid_or_untracked(self):
        for kw in (dict(filled=False), dict(watch_enabled=False), dict(shadow_reason="risk"),
                   dict(filled_at=NOW-500), dict(status="UNFILLED"), dict(status="UNKNOWN")):
            self.assertIsNone(update_for(position(**kw), {("TESTUSDT","1h"):bars()}, NOW))
        for df in (bars().iloc[:-2], bars().drop(20), bars(direction=-1), bars().iloc[:20]):
            self.assertIsNone(update_for(position(), {("TESTUSDT","1h"):df}, NOW))

    def test_success_receipt_survives_restart_and_failure_retries(self):
        r = position(hit_tp1=True, hit_tp1_at=NOW-180, expected_r=-.2)
        sent = []
        def deliver(card):
            sent.append(card)
            return True
        self.assertFalse(notify_updates([r], {}, NOW, lambda _: False))
        self.assertTrue(notify_updates([r], {}, NOW, deliver))
        r = json.loads(json.dumps(r))
        self.assertFalse(notify_updates([r], {}, NOW, deliver))
        r.update(status="LOSS", resolved_at=NOW-60)
        self.assertTrue(notify_updates([r], {}, NOW, deliver))
        self.assertFalse(notify_updates([r], {}, NOW, deliver))
        self.assertEqual(len(sent), 2)
        self.assertIn("Stop touched", sent[-1])

    def test_safety_events_ignore_entry_score(self):
        r = position(market="spot", dir="BUY", status="EXPIRED", resolved_at=NOW-60, expected_r=None)
        self.assertIn("SELL review", update_for(r, {}, NOW)[2])
        self.assertIsNone(update_for(r, {}, NOW+3601))
