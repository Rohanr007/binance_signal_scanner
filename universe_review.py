"""Point-in-time liquidity screens and paper learning. No delivery or promotion code."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R, finite_real
from ml_ranker import PureNumpyLinear

HOUR = 3_600_000_000_000
DAY = 24 * HOUR
WEEK = 7 * DAY
SUNDAY = 3 * DAY  # Unix epoch was Thursday
LOOKBACK = 28 * 24
HORIZON = 192 * HOUR


def sunday(ns):
    return (ns - SUNDAY) // WEEK * WEEK + SUNDAY


def at(ns):
    return pd.Timestamp(int(ns), unit="ns", tz="UTC").isoformat()


def rank_weeks(frames, weeks):
    """Rank by median hourly quote turnover in the preceding 28 UTC days."""
    volumes = {}
    for sym, frame in frames.items():
        if frame is None or frame.empty or "quote_volume" not in frame:
            continue
        times = pd.DatetimeIndex(pd.to_datetime(frame.timestamp, utc=True))
        if times.has_duplicates or not times.is_monotonic_increasing:
            continue
        values = pd.to_numeric(frame.quote_volume, errors="coerce").to_numpy(dtype=float)
        volumes[sym] = pd.Series(np.where(np.isfinite(values) & (values > 0), values, np.nan),
                                 index=times)
    if not volumes:
        raise ValueError("No historical quote turnover")
    table = pd.DataFrame(volumes)
    result = {}
    for week in sorted(set(weeks)):
        # Exclude the candle opening at the ranking instant, including live partial bars.
        boundary = pd.Timestamp(int(week), unit="ns", tz="UTC")
        expected = pd.date_range(end=boundary - pd.Timedelta("1h"), periods=LOOKBACK, freq="h")
        hist = table.reindex(expected)
        med = hist.median()
        keep = (hist.count() >= .99 * LOOKBACK) & hist.iloc[-1].notna()
        result[int(week)] = sorted(med[keep].index, key=lambda s: (-med[s], s))
    return result


def weekly_scores(records, dates, features):
    """Refit on matured 0.90R exit outcomes. Purge the full 192h horizon before each week."""
    ts = np.array([r["entry_ts"] for r in records], dtype=np.int64)
    outcomes = [r["exit_variants"][.9] for r in records]
    xt = np.array([r["exit_ts"] for r in outcomes], dtype=np.int64)
    target = np.array([r["r"] for r in outcomes], dtype=float)
    train = np.array([r["feat"] for r in records], dtype=float)
    if not np.isfinite(train).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite research data")
    weeks = sunday(dates)
    out = np.full(len(dates), np.nan)
    fits = []
    for week in np.unique(weeks):
        usable = (ts < week - HORIZON) & (xt < week)
        if usable.sum() < 200:
            raise ValueError("Too little mature training history")
        mask = weeks == week
        weights = np.exp2((ts[usable] - week) / (180 * DAY))
        reg = PureNumpyLinear().fit(train[usable], target[usable], sample_weight=weights)
        out[mask] = reg.predict_raw_batch(features[mask])
        fits.append(dict(week=at(week), n=int(usable.sum()), last_exit=at(xt[usable].max())))
    if not np.isfinite(out).all():
        raise ValueError("Invalid weekly scores")
    return out, fits


def feedback(state, boundary):
    """Shrink recent live forecast errors toward zero. Do not mix paper and delivered rows."""
    residuals = []
    latest = 0
    seen = set()
    for r in state.get("__ledger__", []):
        if not isinstance(r, dict) or not r.get("watch_enabled") or r.get("filled") is not True:
            continue
        if r.get("status") not in {"WIN1", "WIN2", "LOSS", "EXPIRED", "INVALIDATED"}:
            continue
        ts, actual, forecast = r.get("resolved_at"), r.get("r"), r.get("expected_r")
        if not all(finite_real(v) for v in (ts, actual, forecast)) or forecast < MIN_ENTRY_R:
            continue
        k = (r.get("sym"), r.get("bar_ts"), r.get("tf"), r.get("dir"))
        if k in seen or not all(k) or not boundary-12*WEEK <= ts*1e9 < boundary:
            continue
        seen.add(k)
        age = (boundary-ts*1e9) / WEEK
        latest += int(age <= 1)
        residuals.append((actual-forecast, 2**(-age/4)))
    # 30 zero-error prior observations temper unstable small samples.
    offset = sum(err*w for err,w in residuals)/(30+sum(w for _,w in residuals))
    return dict(last_week_fills=latest, trailing_fills=len(residuals),
                experimental_bias_r=round(offset, 5) if residuals else None)


def study(records, valid, x, champion, fixed, light, half, baseline, simulate, lake, symbols, state,
          output=Path("universe_report.json"), now=None):
    dates = np.array([r["entry_ts"] for r in valid], dtype=np.int64)
    boundary = sunday((pd.Timestamp.now(tz="UTC") if now is None else now).value)
    weeks = sunday(dates)
    ranks = rank_weeks({s:lake.load_klines(s, "1h") for s in symbols}, [*np.unique(weeks), boundary])
    weekly, fits = weekly_scores(records, dates, x)
    alt = [{**r, **r["exit_variants"][.9]} for r in valid]
    report = dict(week=at(boundary), ranked=ranks[boundary], latest_entry=at(dates.max()),
                  fits=fits, feedback=feedback(state, boundary), paper=state.get("__paper_agreement_v1__", {}).get("stats"),
                  results={})
    print("WEEKLY", json.dumps({k:v for k,v in report.items() if k not in ("fits", "results")}), flush=True)
    split = pd.Timestamp("2026-05-01T00:00Z").value
    masks = {n:np.array([t["symbol"] in ranks[w][:n] for t,w in zip(valid,weeks)])
             for n in (5, 10, 15, 30)}
    # Keep the original, unfiltered 30-pair universe as the matched control.
    masks["all"] = np.ones(len(dates), dtype=bool)
    for name, rows, values, risk in (
        ("incumbent", valid, champion, baseline),
        ("agreement", alt, np.minimum(fixed, light), half),
        ("weekly_ridge", alt, weekly, half),
        ("weekly_agreement", alt, np.minimum(weekly, light), half),
    ):
        for n, member in masks.items():
            result = {}
            for label, period in (("full", member), ("early", member & (dates < split-HORIZON)),
                                  ("later", member & (dates >= split)), ("stress", member)):
                subset = [rows[i] for i in np.flatnonzero(period)]
                if label == "stress":
                    subset = [dict(r, r=r["r"]-.05, y=int(r["r"]>.05)) if r["filled"] else r for r in subset]
                run = simulate(subset, values[period], threshold=MIN_ENTRY_R, risk_cfg=risk)
                m = run["metrics"]
                result[label] = {k:m.get(k) for k in ("filled_trades","filled_wins","filled_win_rate_pct",
                    "portfolio_return_pct","portfolio_max_dd_pct","profit_factor","avg_r_per_filled")}
            report["results"][f"{name}_{n}"] = result
            print("UNIVERSE", name, n, json.dumps(result, allow_nan=False), flush=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
