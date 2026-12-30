"""VECTOR Confluence diagnostics. Closed hourly returns, no additional API calls."""
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from entry_policy import finite_real


def history(frame, now):
    """Require 168 co-timed hourly returns through the last completed hour."""
    if frame is None or len(frame) < 169:
        return None
    end = int(now // 3600) * 3600
    t = pd.to_datetime(frame["timestamp"].tail(170), utc=True)
    closed = frame.tail(170).loc[t < pd.Timestamp(end, unit="s", tz="UTC")].tail(169)
    expected = pd.date_range(end=pd.Timestamp(end-3600, unit="s", tz="UTC"), periods=169, freq="1h")
    if not pd.DatetimeIndex(pd.to_datetime(closed["timestamp"], utc=True)).equals(expected):
        return None
    prices = closed["close"].to_numpy(float)
    if not np.all(np.isfinite(prices) & (prices > 0)):
        return None
    x = np.diff(np.log(prices))
    return x if x.std() > 1e-10 else None


def features(x, direction):
    """Two-state Gaussian volatility filter. Fixed priors, no lookahead or fitting on outcomes."""
    if x is None:
        return {}
    d = 1 if direction == "LONG" else -1
    loss = -d * np.expm1(x)
    count = int(np.ceil(.05 * len(x)))
    out = {"es95_pct": round(float(np.sort(loss)[-count:].mean()*100), 5)}
    if min(x[:-1].std(), x[1:].std()) > 1e-10:
        out["lag1"] = round(float(np.corrcoef(x[:-1], x[1:])[0, 1]), 4)
    sigma = x[:120].std()
    if sigma > 1e-10:
        p = .2
        for z in np.clip(x[120:] / sigma, -10, 10):
            prior = .95*p + .0125*(1-p)
            ratio = .4*np.exp(.42*z*z)  # density ratio, sigma_high = 2.5 sigma
            p = prior*ratio / (1-prior + prior*ratio)
        out["high_vol"] = round(float(p), 5)
    return out


def execution(sig, cd):
    """Additional half-spread stress in stop units, separate from modeled net R."""
    out = {}
    spread = getattr(cd, "spread_bps", None)
    dist = abs(sig.entry - sig.stop_loss)
    if finite_real(spread) and 0 <= spread < 20000 and dist > 0 and sig.entry > 0:
        cost = spread * sig.entry / (20000 * dist)
        out["half_spread_r"] = round(cost, 6)
        if finite_real(sig.expected_r):
            out["stress_r"] = round(sig.expected_r-cost, 6)
        tilt = getattr(cd, "micro_bps", None)
        if finite_real(tilt) and abs(tilt) <= spread/2 + .01:
            out["micro_bps"] = tilt
    return out


def overlap(sig, positions, histories):
    """Largest correlation of signed returns. Never count missing data as diversification."""
    x = histories.get(sig.symbol)
    if x is None or not positions:
        return None
    values = []
    for sym, side in positions:
        y = histories.get(sym)
        if y is None or side not in ("LONG", "SHORT"):
            return None
        rho = float(np.corrcoef(x, y)[0, 1])
        values.append(rho if side == sig.direction else -rho)
    return round(max(values), 4)


def choose(pending, positions, histories, priority):
    """Break ties inside the same score band and confirmation count only."""
    best = max(pending, key=priority)
    peers = [s for s in pending if priority(s)[:2] == priority(best)[:2]]
    for s in peers:
        corr = overlap(s, positions, histories)
        s._quant["max_corr"] = corr
    compare_corr = all(finite_real(s._quant["max_corr"]) for s in peers)
    compare_cost = all(finite_real(s._quant.get("stress_r")) for s in peers)
    def rank(s):
        concentrated = compare_corr and s._quant["max_corr"] >= .8
        return (not concentrated, s._quant["stress_r"] if compare_cost else s.expected_r, priority(s))
    return max(peers, key=rank)


def note(q):
    parts = []
    if "high_vol" in q:
        parts.append(f"High-vol state {q['high_vol']:.0%}")
    if "es95_pct" in q:
        parts.append(f"1H ES95 {q['es95_pct']:.2f}%")
    if finite_real(q.get("max_corr")):
        parts.append(f"Peak correlation {q['max_corr']:+.2f}")
    if "micro_bps" in q:
        parts.append(f"OKX weighted mid {q['micro_bps']:+.2f}bp vs mid")
    if "stress_r" in q:
        parts.append(f"Spread stress {q['stress_r']:+.3f}R")
    return " · ".join(parts)


def evidence(rows, now, release):
    """Illustrative deflated Sharpe sensitivity on daily realized modeled wallet P&L."""
    end = int(now // 86400)
    days = {}
    for row in rows:
        if row.get("engine_release") != release or not row.get("watch_enabled"):
            continue
        ts, r, risk = (row.get(k) for k in ("resolved_at","r","risk_pct"))
        if row.get("filled") is not True or not all(map(finite_real, (ts, r, risk))) or risk <= 0:
            continue
        day = int(ts // 86400)
        if end-180 <= day < end:
            days[day] = days.get(day, 0.) + r*risk
    out = {"active_days": len(days)}
    if len(days) < 30 or end-min(days) < 60:
        return out
    x = np.array([days.get(i, 0.) for i in range(min(days), end)])
    if not x.std() > 1e-10:
        return out
    z = (x-x.mean())/x.std()
    n = len(x)
    sr = x.mean()/x.std(ddof=1)
    var = 1 - np.mean(z**3)*sr + (np.mean(z**4)-1)*sr**2/4
    if var <= 0:
        return out
    normal = NormalDist()
    for k in (5, 20, 50):
        # Sensitivity scenarios, not a claim about the actual number of trials.
        ref = (.422784*normal.inv_cdf(1-1/k)+.577216*normal.inv_cdf(1-1/(k*np.e)))/sqrt(n-1)
        out[f"dsr_{k}"] = round(normal.cdf((sr-ref)*sqrt((n-1)/var)), 5)
    return out
