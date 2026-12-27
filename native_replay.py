"""Archive diagnostics for distinct spot and USD-M books. No trade or model writes.

Quarterly fits use only matured historical examples. The final interval has
been studied previously and is held out from model fitting, not model design.
The symbol set is today's configured list, so survivor bias is possible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import SIGNAL_SYMBOLS
from entry_policy import MIN_ENTRY_R
from market_signals import COSTS, FEATURES, HORIZON, RISK_ATR, TF_H, Model, features, market_sides
from universe_review import DAY, HOUR, WEEK, at, rank_weeks, sunday

FREEZE = pd.Timestamp("2025-12-01T00:00Z").value
MAX_HOLD = HORIZON * max(TF_H.values()) * HOUR
# Even a six-bar 4H time exit has a confirming funding record before a refit.
EMBARGO = MAX_HOLD + 12 * HOUR
SIZES = (5, 10, 15, 20, 30)
STRESS = .0005
MAX_DD = .12
RESERVE = 1.25
SOURCE = {"provider": "Binance Vision", "url": "https://data.binance.vision/",
          "use": "Derived non-commercial research on archived candles and funding",
          "license": "CC BY-NC-SA 4.0", "terms": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}



def nanos(times):
    return pd.DatetimeIndex(pd.to_datetime(times, utc=True)).as_unit("ns").asi8


def clean_grid(frame, tf):
    """Keep only internally consistent exchange candles. Gaps remain visible."""
    if frame is None or frame.empty:
        return frame
    t = nanos(frame.timestamp)
    o, h, l, c, v = frame[["open", "high", "low", "close", "volume"]].to_numpy(float).T
    valid = np.isfinite([o, h, l, c, v]).all(axis=0)
    valid &= (l > 0) & (v >= 0) & (h >= np.maximum(o,c)) & (l <= np.minimum(o,c))
    valid &= (t % (TF_H[tf] * HOUR)) == 0
    valid &= ~frame.timestamp.duplicated(keep=False).to_numpy()
    return frame.loc[valid].sort_values("timestamp").reset_index(drop=True)


def risk_fraction(dd):
    return .000625 if dd >= .08 else (.00125 if dd >= .06 else .0025)


def funding_cost(funding, start, end):
    """Sum rates in (entry, exit]. Require coverage bracketing the entire trade."""
    if funding is None or funding.empty:
        return np.full(len(start), np.nan)
    ts = nanos(funding.calc_time)
    rate = funding.last_funding_rate.to_numpy(float)
    hours = funding.funding_interval_hours.to_numpy(float)
    if (ts <= 0).any() or (np.diff(ts) <= 0).any() or not np.isfinite(rate).all():
        raise ValueError("Invalid funding history")
    # Permit settlement timestamp jitter, but never bridge a missing payment.
    gaps = np.diff(ts)
    invalid = (~np.isfinite(hours[1:]) | (hours[1:] <= 0) |
               (gaps > np.minimum(hours[1:], 12) * HOUR + 60 * 10**9))
    bad = np.r_[0, invalid.cumsum()]
    total = np.r_[0., rate.cumsum()]
    left = ts.searchsorted(start, "right")
    right = ts.searchsorted(end, "left")
    ok = (left > 0) & (right < len(ts)) & (end > start)
    out = np.full(len(start), np.nan)
    valid = np.flatnonzero(ok)
    valid = valid[bad[right[valid]] == bad[left[valid]-1]]
    out[valid] = total[ts.searchsorted(end[valid], "right")] - total[left[valid]]
    return out


def label_rows(bars, tf, market, side, funding, symbol):
    """Vectorized next-open fills and gap-aware stops. Keep unknown outcomes
    in the scoring pool so missing future data cannot improve entry selection.
    """
    if side not in market_sides(market):
        raise ValueError("Invalid side")
    fee, slip = COSTS[market]
    o, hi, lo, close, atr = bars[["open", "high", "low", "close", "atr_pct"]].to_numpy(float).T
    t = nanos(bars.decision)
    step = TF_H[tf] * HOUR
    if (np.diff(t) <= 0).any() or (t % step).any():
        raise ValueError("Unsorted, duplicated or off-grid candles")
    x = bars[list(FEATURES)].to_numpy(float)
    valid = np.isfinite(x).all(axis=1) & (atr > 0) & (atr * RISK_ATR < 1)
    # A stale higher candle at an exact 4H boundary is not confluence.
    valid &= nanos(bars.htf_decision) == t // (4*HOUR) * (4*HOUR)
    idx = np.flatnonzero(valid)
    out = bars.iloc[idx][list(FEATURES)].reset_index(drop=True)
    out["symbol"], out["decision"] = symbol, t[idx]
    out["r"], out["stress_r"], out["end"] = np.nan, np.nan, 0
    complete = idx[idx+HORIZON < len(bars)]
    i = complete[t[complete+HORIZON] - t[complete] == HORIZON * step]
    if not len(i):
        return out
    entry = o[i+1] * (1 + side * slip)
    risk = RISK_ATR * atr[i] * close[i]
    stop = entry - side*risk
    exit_bar = i + HORIZON
    price = close[exit_bar].copy()
    # Walk backwards so the first stop replaces any later stop.
    for k in range(HORIZON, 0, -1):
        j = i + k
        hit = lo[j] <= stop if side == 1 else hi[j] >= stop
        exit_bar[hit] = j[hit]
        price[hit] = side * np.minimum(side * o[j[hit]], side * stop[hit])
    end = t[exit_bar]
    price *= 1 - side * slip
    funding_r = 0. if market == "spot" else side * funding_cost(funding, t[i], end) * entry / risk
    net = (side * (price-entry) - fee * (entry+price)) / risk - funding_r
    net[stop <= 0] = np.nan
    rows = idx.searchsorted(i)
    out.loc[rows, "end"] = end
    out.loc[rows, "r"] = net
    out.loc[rows, "stress_r"] = net - STRESS * (entry+price) / risk
    return out


def moving_fits(data, boundaries):
    """Expand standardized Ridge using sufficient statistics, one pass per group.
    Equivalent to market_signals.fit, with its fixed L2 penalty of 10.
    """
    frame = data.sort_values("decision", kind="stable").reset_index(drop=True)
    ts = frame.decision.to_numpy(np.int64)
    ends = frame.end.to_numpy(np.int64)
    x, y = frame[list(FEATURES)].to_numpy(float), frame.r.to_numpy(float)
    size = len(FEATURES)
    moments = np.zeros((size+2, size+2))
    predictions = np.full(len(frame), np.nan)
    cursor = 0
    fits = []
    for left, right in zip(boundaries, boundaries[1:]):
        split = ts.searchsorted(left-EMBARGO)
        block = slice(cursor, split)
        use = np.isfinite(y[block]) & (ends[block] < left) & (ends[block] > ts[block])
        # Regular cadence plus a six-bar horizon bounds all labels.
        if (ends[block][use] > ts[block][use] + MAX_HOLD).any():
            raise ValueError("Outcome exceeds embargo")
        z = np.column_stack((x[block][use], y[block][use], np.ones(use.sum())))
        moments += z.T @ z
        cursor = split
        count = moments[-1, -1]
        if count < 200:
            continue
        mean = moments[-1, :-1] / count
        centered = moments[:-1, :-1] - count*np.outer(mean, mean)
        scale = np.sqrt(np.maximum(0., centered.diagonal()[:-1] / count))
        scale[scale < 1e-9] = 1.
        gram = centered[:-1, :-1] / np.outer(scale, scale)
        weights = np.linalg.solve(gram + 10*np.eye(size), centered[:-1, -1] / scale)
        model = Model(mean[:-1], scale, weights, float(mean[-1]))
        target = slice(ts.searchsorted(left), ts.searchsorted(right))
        predictions[target] = model.predict(x[target])
        fits.append({"fit_at": at(left), "training_rows": int(count)})
    frame["edge"] = predictions
    return frame, fits


def aligned(hourly, four, side):
    """Both forecasts independently clear the floor. Execute only the 1H plan."""
    identity = ["symbol", "decision"]
    short = hourly.loc[np.isfinite(hourly.edge) & (hourly.edge >= MIN_ENTRY_R), identity+["edge","end","r","stress_r","atr_pct"]]
    long = four.loc[np.isfinite(four.edge) & (four.edge >= MIN_ENTRY_R), identity+["edge"]]
    joined = short.merge(long, on=identity, suffixes=("", "_4h"), validate="one_to_one")
    joined["edge"] = np.minimum(joined.edge, joined.edge_4h)
    joined["side"] = side
    return joined


def portfolio(choices, size, market, stress=False):
    """One open trade per book. The extra-cost scenario reruns the risk checks."""
    equity = peak = 1.
    worst = 0.
    taken = []
    busy = day = last = -1
    daily = 0.
    blocked = gaps = longs = 0
    fee, slip = COSTS[market]
    for row in choices:
        if row.side not in market_sides(market):
            raise ValueError("Invalid market direction")
        if (not np.isfinite(row.edge) or row.edge < MIN_ENTRY_R or row.rank_no > size
                or row.decision < busy):
            continue
        if row.decision // DAY != day:
            day, daily = row.decision // DAY, 0.
        dd = 1 - equity / peak
        # Sizing uses only the closed ATR, never realized exit price or costs.
        fraction = min(risk_fraction(dd), RISK_ATR * row.atr_pct)
        friction = 2 * (fee + slip + (STRESS if stress else 0)) / (RISK_ATR * row.atr_pct)
        reserve = fraction * max(RESERVE, 1 + friction)
        if daily <= -3 or dd + (1-dd)*reserve > MAX_DD:
            blocked += 1
            continue
        result = row.stress_r if stress else row.r
        if not np.isfinite(result) or row.end <= row.decision:
            # Keep a visible invalidation and reserve the full horizon, never
            # substitute a better-looking runner-up or treat a missing fill as a win.
            gaps += 1
            busy = row.decision + HORIZON * HOUR
            continue
        last, busy = row.decision, row.end
        if row.end // DAY != day:
            day, daily = row.end // DAY, 0.
        daily += result
        taken.append(result)
        longs += int(row.side == 1)
        equity *= max(0., 1 + fraction*result)
        peak = max(peak, equity)
        worst = max(worst, 1 - equity / peak)
    r = np.asarray(taken)
    loss = -r[r < 0].sum()
    return dict(fills=len(r), longs=longs, shorts=len(r)-longs, skipped_risk=blocked,
                valid=bool(taken and not gaps and worst <= MAX_DD),
                unpriced=gaps, status="incomplete" if gaps else ("observed" if len(r) else "empty"),
                last_entry=at(last) if taken else None,
                win_pct=round(float((r > 0).mean()*100), 2) if taken else None,
                avg_r=round(float(r.mean()), 5) if taken else None,
                pf=round(float(r[r > 0].sum() / loss), 4) if loss else None,
                return_pct=round((equity-1)*100, 3) if taken else None,
                max_dd_pct=round(100*worst, 3) if taken else None,
                dd_exceeded=bool(worst > MAX_DD))


def matched_results(books, sizes=SIZES):
    """Use only the common, fully mature calendar. Never optimize on these rows."""
    if set(books) != {"spot", "futures"}:
        raise ValueError("Both independent markets are required")
    end = min(cutoff for cutoff, _ in books.values())
    if end <= FREEZE:
        raise ValueError("No shared evaluation window")
    out = {"start": at(FREEZE), "decision_end_exclusive": at(end),
           "promotion_allowed": False, "markets": {}}
    for market, (_, choices) in books.items():
        base = [r for r in choices if FREEZE <= r.decision < end]
        # Reserve the incremental round trip in R using only the last closed
        # 1H ATR and price. No realized exit or next open enters this filter.
        buffered = [r for r in base if np.isfinite(r.atr_pct) and r.atr_pct > 0 and
                    r.edge >= MIN_ENTRY_R + 2 * STRESS / (RISK_ATR * r.atr_pct)]
        out["markets"][market] = {
            policy: {n: {mode: portfolio(rows, n, market, mode == "stress")
                         for mode in ("base", "stress")} for n in sizes}
            for policy, rows in (("standard", base), ("buffered", buffered))}
        print("MATCHED", market, out["start"], out["decision_end_exclusive"],
              len(base), len(buffered), flush=True)
    return out


def replay(lake, symbols, market, *, books=None, matched_only=False):
    volumes, coverage, groups, ends = {}, {}, {}, []
    for symbol in symbols:
        h = clean_grid(lake.load_klines(symbol, "1h"), "1h")
        f = clean_grid(lake.load_klines(symbol, "4h"), "4h")
        funding = lake.load_funding(symbol) if market == "futures" else None
        if h is None or h.empty or f is None or f.empty:
            coverage[symbol] = {"status":"missing_candles"}
            continue
        volumes[symbol] = h[["timestamp","quote_volume"]]
        if market == "futures" and (funding is None or funding.empty):
            coverage[symbol] = {"status":"missing_funding"}
            continue
        end = min(h.timestamp.iloc[-1].value+HOUR, f.timestamp.iloc[-1].value+4*HOUR)
        if funding is not None:
            end = min(end, funding.calc_time.iloc[-1].value)
        ends.append(end)
        coverage[symbol] = {"usable_through":at(end)}
        for tf, frame in (("1h",h), ("4h",f)):
            b = features(frame, f, tf, funding, market)
            missing = int(np.sum(np.diff(nanos(frame.timestamp)) // (TF_H[tf]*HOUR) - 1))
            coverage[symbol][tf] = dict(bars=len(frame), missing_bars=missing, first=at(frame.timestamp.iloc[0].value),
                                        last=at(frame.timestamp.iloc[-1].value))
            for side in market_sides(market):
                data = label_rows(b, tf, market, side, funding, symbol)
                groups.setdefault((tf,side), []).append(data)
    if not ends or max(ends) <= FREEZE + MAX_HOLD:
        raise ValueError(f"No mature {market} holdout")
    end = max(ends) // HOUR * HOUR - MAX_HOLD
    start = min(int(g.decision.min()) for g in groups["1h",1] if len(g)) + 365 * DAY
    boundaries = [FREEZE]
    while not matched_only and boundaries[0] > start:
        boundaries.insert(0, (pd.Timestamp(boundaries[0], unit="ns", tz="UTC")
                              - pd.DateOffset(months=3)).value)
    boundaries.append(end)
    ranks = rank_weeks(volumes, range(sunday(boundaries[0]), sunday(end)+WEEK, WEEK))
    fits, signals = {}, []
    for side in market_sides(market):
        scored = {}
        for tf in ("1h", "4h"):
            data = pd.concat(groups.pop((tf, side)), ignore_index=True)
            scored[tf], fits[f"{tf}/{side}"] = moving_fits(data, boundaries)
        signals.append(aligned(scored["1h"], scored["4h"], side))
    rows = pd.concat(signals, ignore_index=True)
    # Conflicting same-symbol directions fail closed.
    rows = rows[~rows.duplicated(["decision","symbol"], keep=False)].copy()
    positions = {w: {s:n for n,s in enumerate(order, 1)} for w,order in ranks.items()}
    rows["rank_no"] = [positions[sunday(ts)].get(sym, 999)
                       for ts,sym in zip(rows.decision, rows.symbol, strict=True)]
    rows = rows.sort_values(["decision","edge","symbol"], ascending=[True,False,True])
    out = dict(start=at(boundaries[0]), freeze=at(FREEZE), decision_end_exclusive=at(end),
               coverage=coverage, fits=fits, promotion_allowed=False)
    if books is not None:
        if len(ends) != len(symbols):
            raise ValueError(f"Incomplete {market} universe for paired comparison")
        # The earliest usable end across all symbols and both books controls
        # this comparison. Market-specific studies still show the longer tail.
        books[market] = (min(ends) // HOUR * HOUR - MAX_HOLD,
                         list(rows.loc[rows.decision >= FREEZE].itertuples(index=False)))
    if matched_only:
        return out
    for phase, mask in (("rolling", rows.decision < FREEZE-MAX_HOLD),
                        ("held", rows.decision >= FREEZE)):
        choices = list(rows.loc[mask].itertuples(index=False))
        out[phase] = {}
        for n in SIZES:
            result = {mode:portfolio(choices, n, market, mode == "stress") for mode in ("base", "stress")}
            out[phase][n] = result
            print("NATIVE", market, phase, n, json.dumps(result, allow_nan=False), flush=True)
    print("COVERAGE", market, "eligible", len(ends), "configured", len(symbols),
          "rolling_from", out["start"], "holdout_from", out["freeze"],
          "end_exclusive", out["decision_end_exclusive"], flush=True)
    return out


def main():
    from data_lake import BinanceVisionDataLake
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("spot", "futures", "both"), default="both")
    parser.add_argument("--lake-dir", type=Path, default=Path("data_lake"))
    parser.add_argument("--output", type=Path, default=Path("native_replay.json"))
    parser.add_argument("--matched-only", action="store_true",
                        help="Fit only the final frozen models, keeping all pre-freeze history")
    args = parser.parse_args()
    if args.matched_only and args.market != "both":
        parser.error("--matched-only needs both markets")
    books = {} if args.market == "both" else None
    print("SOURCE", json.dumps(SOURCE), flush=True)
    result = dict(source=SOURCE, promotion_allowed=False, fee_slippage_per_leg=COSTS,
                  extra_stress_per_leg=STRESS, sizes=SIZES, risk_fraction=.0025,
                  halve_at_dd_pct=[6,8], max_dd_budget=MAX_DD, reserve=RESERVE,
                  funding="Settlement rates on entry notional. Mark prices unavailable.",
                  scope="Current symbols only. Closed equity. Already observed historical windows.",
                  markets={})
    for market in (("spot","futures") if args.market == "both" else (args.market,)):
        lake = BinanceVisionDataLake(lake_dir=args.lake_dir, market=market, use_rest_tail=False)
        result["markets"][market] = replay(
            lake, SIGNAL_SYMBOLS, market, books=books, matched_only=args.matched_only)
    if books is not None:
        result["matched"] = matched_results(books)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
