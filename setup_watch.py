"""Read-only setup monitoring. No account, order or model access."""
from datetime import datetime, timezone, timedelta
import html
import logging
import math

import pandas as pd
from live_safety import send_once

LOG = logging.getLogger(__name__)
IST = timezone(timedelta(hours=5, minutes=30))
CLOSED = {"WIN1": "First target, then exit", "WIN2": "Second target reached",
          "LOSS": "Stop touched", "EXPIRED": "Time limit reached",
          "INVALIDATED": "Setup replaced"}


def _trend(frame, hours, now):
    """Use only contiguous, completed candles ending at the latest UTC boundary."""
    if frame is None or len(frame) < 21:
        return None
    step = pd.Timedelta(hours=hours)
    end = pd.Timestamp(now, unit="s", tz="UTC").floor(step)
    stamp = pd.to_datetime(frame.timestamp, utc=True)
    closed = frame.loc[stamp < end].tail(50)
    times = pd.DatetimeIndex(pd.to_datetime(closed.timestamp, utc=True))
    if len(times) < 21 or not times.equals(pd.date_range(end=end-step, periods=len(times), freq=step)):
        return None
    prices = closed.close.astype(float)
    if not all(math.isfinite(p) and p > 0 for p in prices):
        return None
    ema = prices.ewm(span=20, adjust=False).mean()
    return prices.iloc[-1], prices.iloc[-2], ema.iloc[-1], ema.iloc[-2], end.timestamp()


def _momentum(row, cache, now, entry, stop, sign):
    symbol = row["sym"]
    fast = _trend(cache.get((symbol, "1h")), 1, now)
    if not fast:
        return None
    price, prev, avg, prev_avg, end = fast
    fill = float(row["filled_at"])
    if not 0 < fill <= end - 7200:
        return None
    if min(sign*(price-stop), sign*(prev-stop)) <= 0:
        return None  # Leave stop events to the ledger.
    if any(sign*move >= 0 for move in (price-prev, price-avg, prev-prev_avg)):
        return None
    slow = _trend(cache.get((symbol, "4h")), 4, now)
    confirmed = slow and slow[-1] > fill and sign*(slow[0]-slow[2]) < 0
    level = 2 if confirmed else 1
    if level <= row.get("review_level", 0):
        return None
    move = sign*(price-entry)/abs(entry-stop)
    title = "🟠 4H confirms weakness" if confirmed else "🟡 Momentum weakening"
    why = "Two adverse 1H closes beyond EMA20."
    if confirmed:
        why += " The 4H close is also against the setup."
    detail = (f"{why}\n1H close <code>{price:.8g}</code> · gross move {move:+.2f}R"
              "\nReview the thesis and your stop. Do not widen risk.")
    return "review_level", level, title, detail, end


def update_for(row, cache, now):
    """Return a proposed notification and receipt. Never mutate the trade."""
    if not row.get("watch_enabled") or row.get("shadow_reason") or row.get("filled") is not True:
        return None
    market, side = row["market"], row["dir"]
    if (market, side) not in {("spot","BUY"), ("futures","LONG"), ("futures","SHORT")}:
        return None
    sign = -1 if side == "SHORT" else 1
    entry, stop = float(row["entry"]), float(row["sl"])
    if not (0 < entry < math.inf and 0 < stop < math.inf and sign*(entry-stop) > 0):
        return None
    status = row["status"]
    if status in CLOSED:
        if row.get("exit_notified"):
            return None
        ts = float(row["resolved_at"])
        label = "SELL review" if market == "spot" else "Exit review"
        event = ("exit_notified", True, f"🔔 {label} · {CLOSED[status]}",
                 "Tracking ended. Check any remaining position and open orders.", ts)
    elif status != "OPEN":
        return None
    elif row.get("full_minutes_only") and row.get("last_checked_ts") != int(now // 60) * 60 - 60:
        return None  # Missing closed minutes could hide a stop or expiry.
    elif row.get("hit_tp1") and not row.get("target_notified"):
        event = ("target_notified", True, "🎯 First target reached",
                 "Review remaining size and stop protection. Check fees before assuming breakeven.",
                 float(row["hit_tp1_at"]))
    else:
        event = _momentum(row, cache, now, entry, stop, sign)
    if not event:
        return None
    field, value, title, detail, ts = event
    if not 0 <= now-ts <= 3600:
        return None
    symbol = html.escape(row["sym"])
    stamp = datetime.fromtimestamp(ts, IST).strftime("%d %b %H:%M IST")
    sent = datetime.fromtimestamp(row["sent_at"], IST).strftime("%d %b %H:%M")
    card = (f"<b>{title}</b>\n<b>{symbol} · {market.upper()} {side}</b> · {stamp}\n"
            f"Setup {sent} IST · Entry <code>{entry:.8g}</code> · Original stop <code>{stop:.8g}</code>\n"
            f"{detail}\n<i>Spot reference · simulated fill · no order placed</i>")
    return field, value, card


def notify_updates(ledger, cache, now, send, *, claims=None):
    """Only acknowledge successful delivery. Receipt lives on the original ledger row."""
    changed = False
    for row in ledger:
        try:
            event = update_for(row, cache, now)
            if not event:
                continue
            key = f"update/{row['market']}/{row['sym']}/{row['sent_at']}/{event[0]}/{event[1]}"
            if send_once(claims, key, lambda: send(event[2])):
                row[event[0]] = event[1]
                changed = True
        except (KeyError, ValueError, TypeError, OverflowError, AttributeError, OSError):
            LOG.warning("Skipped invalid setup update")
    return changed
