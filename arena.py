"""Forward comparisons only. No access to dispatch, active weights or promotion."""
from datetime import datetime
from email.utils import parsedate_to_datetime
import re
from zoneinfo import ZoneInfo

import numpy as np

from entry_policy import MIN_ENTRY_R, finite_real
from model_registry import paired_shadow_scoreboard

KEY = "__arena_v1__"
CONTEXT = "context_v1"
MIN_FITS = 60
# Federal Reserve revised tentative calendar, 12 Nov 2026. October is strategy only.
# https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm
DECISIONS = ("2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
             "2027-07-28", "2027-09-15", "2027-11-17", "2028-01-26")
TOPICS = {
    "rates": r"\b(fomc|federal reserve|fed|rate cuts?|rate hikes?|cpi|payrolls?)\b",
    "policy": r"\b(tariffs?|white house|sanctions?|executive order|congress|sec complaint)\b",
    "conflict": r"\b(war|airstrikes?|missiles?|invasion|ceasefire|military strikes?)\b",
    "security": r"\b(exploit|hack|hacked|breach|depeg|withdrawals paused)\b",
}


def fed_window(now):
    """None means outside calendar coverage. Include the statement and press conference."""
    eastern = ZoneInfo("America/New_York")
    if not "2026-12-29" <= datetime.fromtimestamp(now, eastern).date().isoformat() <= DECISIONS[-1]:
        return None
    for day in DECISIONS:
        ts = datetime.fromisoformat(day+"T14:00").replace(tzinfo=eastern).timestamp()
        if -3600 <= now-ts <= 5400:
            return True
    return False


def topics(headlines, now):
    tags = set()
    recent = False
    for h in headlines or ():
        try:
            stamp = parsedate_to_datetime(h["pubDate"])
            if stamp.tzinfo is None or not 0 <= now-stamp.timestamp() <= 7200:
                continue
            title = h["title"][:300]
            recent |= bool(title)
            tags.update(k for k, pattern in TOPICS.items() if re.search(pattern, title, re.I))
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    return sorted(tags), recent


def capture(sig, cd, macro, now):
    """Bounded features at observation time. Preserve provider gaps explicitly."""
    side = 1 if sig.direction == "LONG" else -1
    labels, recent = topics(getattr(macro, "headlines", []), now)
    fed = fed_window(now)
    vector = []

    def feature(value, center=0., scale=1., directional=False):
        if not finite_real(value):
            vector.extend((0., 1.))
            return
        x = (value-center)/scale * (side if directional else 1)
        vector.extend((round(max(-3., min(3., x)), 4), 0.))

    feature(sig.expected_r, scale=.1)
    feature(sig.score, 85, 15)
    feature(sig.atr_pct, scale=2)
    feature(sig.funding_z, scale=2, directional=True)
    feature(sig.mkt_breadth, .5, .25, True)
    feature(cd.oi_4h_pct, scale=5)
    feature(cd.top_pos_ls, 1, .5, True)
    feature(cd.taker_buy_pct, 50, 10, True)
    feature(cd.book_imbalance, scale=.3, directional=True)
    feature(cd.basis_bps, scale=20, directional=True)
    feature(cd.spread_bps, scale=5)
    feature(getattr(macro, "vix_level", None), 20, 10)
    feature(getattr(macro, "dxy_chg_pct", None), scale=.5)
    feature(int(fed) if fed is not None else None)
    vector.extend([int(sig.timeframe == "4h"), side, int(sig.btc_bias != sig.btc_1h_bias)])
    vector.extend(int(k in labels) for k in TOPICS)
    vector.append(int(not recent))
    return dict(x=vector, tags=labels, fed=fed, news_seen=recent, seen=int(now))


def matured(state, now, slot, fingerprint):
    """Only unique filled outcomes observed before this scan for the same Champion."""
    seen = set()
    for key in ("__ledger__", "__shadow_ledger__"):
        for row in state.get(key, []):
            if (not isinstance(row, dict) or row.get("rule_vetoed") or row.get("full_minutes_only") is not True
                or row.get("filled") is not True or row.get("status") not in
                ("WIN1", "WIN2", "LOSS", "INVALIDATED", "EXPIRED")
                or not fingerprint or (row.get("model_fingerprints") or {}).get(slot) != fingerprint
                or not finite_real(row.get("r")) or not finite_real(row.get("resolved_at"))):
                continue
            key_id = tuple(row.get(k) for k in ("sym", "tf", "bar_ts", "dir"))
            obs = row.get(CONTEXT) or {}
            if (not all(key_id) or key_id in seen or not finite_real(obs.get("seen"))
                    or not obs["seen"] <= row["resolved_at"] < now):
                continue
            x = obs.get("x")
            if not isinstance(x, list) or len(x) != 36 or not all(finite_real(v) and abs(v)<=3 for v in x):
                continue
            seen.add(key_id)
            yield row


def forecast(rows, obs):
    """Recency-weighted kernel regression for conditional wins and Net-R, shadow only."""
    n = len(rows)
    if n < MIN_FITS:
        return
    r = np.array([row["r"] for row in rows], float)
    wins = r > 0
    if min(wins.sum(), (~wins).sum()) < 10:
        return
    x = np.array([row[CONTEXT]["x"] for row in rows])
    age = np.array([obs["seen"]-row["resolved_at"] for row in rows])
    if age.min() <= 0:
        return
    # Fourteen-day half-life. Abstain if effective sample size is too small.
    w = np.exp2(-age/(14*86400)) * np.exp(-np.square(x-obs["x"]).sum(axis=1)/16)
    if w.sum() < 1e-6 or w.sum()**2 < 25 * (w @ w):
        return
    obs.update(p=round(float(w @ wins / w.sum()), 6), edge=round(float(w @ r / w.sum()), 6),
               base=round(float(wins.mean()), 6), n=n)


def diagnostics(rows):
    trials = [r for r in rows if all(finite_real(r[CONTEXT].get(k)) for k in ("p","edge","base"))]
    result = dict(matured=len(rows), forecasts=len(trials))
    if trials:
        for k in ("p", "base"):
            result[k+"_brier"] = round(sum((r[CONTEXT][k] - (r["r"]>0))**2 for r in trials)/len(trials), 5)
        taken = [r["r"] for r in trials if r[CONTEXT]["p"] >= .5 and r[CONTEXT]["edge"] >= MIN_ENTRY_R]
        result.update(selected=len(taken), avg_r=round(sum(taken)/len(taken), 4) if taken else None)
    return result


def scoreboard(state, incumbent, rivals):
    """Each matchup uses its own paired opportunities. Counts are fills, not votes."""
    pairs = {}
    for name, fp, floor in rivals:
        if not fp or fp == incumbent[1] or not finite_real(floor):
            continue
        board = paired_shadow_scoreboard(state, incumbent, (name, fp, max(floor, MIN_ENTRY_R)))
        pair = {}
        for side in ("live", "candidate"):
            stats = board.get(side, {})
            n = stats.get("taken_n", 0)
            pair[side] = dict(fills=n, wins=stats.get("filled_wins", 0),
                              mean=stats["avg_r"] if n else None)
        pairs[name] = pair
    return pairs
