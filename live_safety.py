"""Fail-closed entry timing, closed-minute replay and durable delivery receipts."""
from __future__ import annotations

import hashlib
import logging
import math

import numpy as np
import pandas as pd

from delivery_claims import GitHubDeliveryClaims

LOG = logging.getLogger(__name__)
OWNER = "Rohanr007/binance_signal_scanner"


def delivery_store(env):
    repo = env.get("GITHUB_REPOSITORY")
    if env.get("GITHUB_ACTIONS") != "true":
        return None
    if (repo != OWNER or env.get("GITHUB_REF") != "refs/heads/main"
            or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"):
        raise RuntimeError("Live delivery requires the production scanner on main")
    return GitHubDeliveryClaims(repo=repo, branch="signal-delivery-claims",
                                token=env.get("SIGNAL_CLAIM_TOKEN", ""))


def close_time(open_time, tf):
    seconds = {"1h":3600, "1h+4h":3600, "4h":14400}[tf]
    ts = pd.Timestamp(open_time)
    if pd.isna(ts) or ts.tzinfo is None or ts.value % (seconds * 10**9):
        raise ValueError("Invalid UTC candle boundary")
    return ts.timestamp() + seconds


def timely(sig, now, cap):
    try:
        close = close_time(sig.bar_ts, sig.timeframe)
        if sig.timeframe == "1h+4h" and close_time(sig._merged_4h_bar_ts, "4h") != close:
            return False
        return 0 <= now - close <= cap
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return False


def setup_key(symbol, tf, bar_ts):
    # Direction and timeframe revisions at one decision cannot produce a second entry.
    return f"futures/{symbol.upper()}/{int(close_time(bar_ts, tf))}"


def send_once(store, key, send):
    if store is None:
        return send()
    digest = hashlib.sha256(key.encode()).hexdigest()
    try:
        if not store.claim(digest):
            LOG.warning("Duplicate or pending notification suppressed %s", digest[:12])
            return False
    except RuntimeError:
        LOG.error("Could not confirm shared claim %s. Delivery suppressed.", digest[:12])
        return False
    if not send():
        LOG.error("Unconfirmed Telegram delivery %s requires reconciliation", digest[:12])
        return False
    try:
        store.delivered(digest)
    except RuntimeError:
        LOG.error("Telegram accepted %s but receipt persistence failed", digest[:12])
    return True


def completed_minutes(rec, frame, now):
    """Require every full minute since the last checkpoint, never a partial fill bar."""
    if frame is None or frame.empty:
        return None
    first = math.ceil(float(rec["sent_at"])/60)*60
    start = max(first, float(rec.get("last_checked_ts") or 0)+60)
    stop = int(now//60)*60
    if start >= stop:
        return None
    ts = pd.to_datetime(frame.timestamp, utc=True, errors="coerce")
    mask = (ts >= pd.Timestamp(start, unit="s", tz="UTC")) & (ts < pd.Timestamp(stop, unit="s", tz="UTC"))
    index = pd.DatetimeIndex(ts[mask])
    if not index.equals(pd.date_range(start=pd.Timestamp(start, unit="s", tz="UTC"),
                                      periods=int((stop-start)/60), freq="min")):
        return None
    data = frame.loc[mask]
    prices = data[["open","high","low","close"]].to_numpy(dtype=float)
    o,h,l,c = prices.T
    if (not np.isfinite(prices).all() or (prices <= 0).any()
            or (l > np.minimum(o,c)).any() or (h < np.maximum(o,c)).any()):
        return None
    return data
