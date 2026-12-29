"""Confirmed swings and first retests. All inputs end at closed bar i."""
from dataclasses import dataclass
import math

import numpy as np
from signal_core import MIN_STOP_PCT, MAX_STOP_PCT, signal_expiry_seconds, signal_fill_window_seconds

BOOK = "__paper_retest_v1__"


@dataclass(frozen=True)
class Structure:
    trend: int
    floor: float | None
    ceiling: float | None
    rising_line: float | None
    falling_line: float | None

    def note(self, side, entry, stop):
        trend = {1: "Higher highs and lows", -1: "Lower highs and lows", 0: "Mixed swings"}[self.trend]
        line = self.rising_line if side == 1 else self.falling_line
        level = self.ceiling if side == 1 else self.floor
        label = "Resistance" if side == 1 else "Support"
        parts = [trend]
        if line is not None:
            parts.append(f"Trendline {line:.7g}")
        if level is not None and entry != stop:
            parts.append(f"{label} {level:.7g} ({side*(level-entry)/abs(entry-stop):.2f}R)")
        return " · ".join(parts)


def read(ind, i):
    if i < 60:
        return None
    high, low = (np.asarray(ind[k][i-60:i+1], dtype=float) for k in ("high", "low"))
    price = float(ind["close"][i])
    if not (math.isfinite(price) and np.all(np.isfinite(high) & (high >= low) & (low > 0))
            and low[-1] <= price <= high[-1]):
        return None

    def swings(values):
        # Two completed candles on either side. Count a plateau once.
        return [j for j in range(2, 59) if values[j] > max(values[j-2:j])
                and values[j] >= max(values[j+1:j+3])]

    tops, bottoms = swings(high), swings(-low)
    trend = 0
    if min(len(tops), len(bottoms)) >= 2:
        a = np.sign(high[tops[-1]] - high[tops[-2]])
        b = np.sign(low[bottoms[-1]] - low[bottoms[-2]])
        if a == b:
            trend = int(a)

    def project(points, values, side):
        if len(points) < 2:
            return None
        x, y = points[-2:]
        slope = (values[y] - values[x]) / (y-x)
        if side*slope <= 0:
            return None
        line = values[x] + slope * (np.arange(x, 61)-x)
        if np.any(side*(values[x:]-line) < -price*1e-10):
            return None
        return float(line[-1])

    return Structure(trend, max((float(low[j]) for j in bottoms if low[j] < price), default=None),
                     min((float(high[j]) for j in tops if high[j] > price), default=None),
                     project(bottoms, low, 1), project(tops, high, -1))


def retest(ind, i, chart, htf, btc, symbol, tf, stamp):
    """Buy/sell the first defended retest of a prior 20-bar break."""
    if not chart or not chart.trend or chart.trend != htf or chart.trend*btc < 0:
        return None
    d = chart.trend
    c, o, h, l, vol = (ind[k] for k in ("close", "open", "high", "low", "volume"))
    atr = float(ind["atr"][i])
    avg = ind["vol_avg"]
    if not (0 < atr < math.inf and d*(c[i]-o[i]) > 0 and h[i] > l[i]
            and d*(ind["e20"][i]-ind["e50"][i]) > 0 and 0 < avg[i] <= vol[i]
            and d*(c[i]-(h[i]+l[i])/2) >= .15*(h[i]-l[i])):
        return None
    if not all(np.all(np.isfinite(x[i-5:i+1])) for x in (vol, c, avg)):
        return None
    extreme, touch = (h, l) if d == 1 else (l, h)
    for j in range(i-1, i-6, -1):
        level = float(d * max(d*extreme[j-20:j]))
        if not (d*(c[j]-level) > 0 and 0 < 1.25*avg[j] <= vol[j]):
            continue
        band = .25*atr
        if (not all(d*(x-level) > band for x in touch[j+1:i])
                or abs(touch[i]-level) > band or not 0 < d*(c[i]-level) <= atr):
            return None
        entry = level + d*.1*atr
        stop = min(d*level, d*touch[i])*d - d*.4*atr
        risk = d*(entry-stop)
        wall = chart.ceiling if d == 1 else chart.floor
        if not (0 < d*(c[i]-entry) and MIN_STOP_PCT*entry <= risk <= MAX_STOP_PCT*entry
                and (wall is None or d*(wall-entry) >= 1.2*risk)):
            return None
        return dict(sym=symbol, tf=tf, dir="LONG" if d == 1 else "SHORT", bar_ts=str(stamp),
                    entry=entry, sl=stop, tp2=entry+d*2.5*risk, level=level,
                    strength=float(vol[i]/avg[i]), expiry_s=signal_expiry_seconds(tf),
                    fill_window_s=signal_fill_window_seconds(tf))
    return None
