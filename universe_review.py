"""Point-in-time liquidity screens and paper learning. No delivery or promotion code."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R, finite_real
from ml_ranker import FEATURE_NAMES, PureNumpyLinear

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


def training_arrays(records):
    ts = np.array([r["entry_ts"] for r in records], dtype=np.int64)
    outcomes = [r["exit_variants"][.9] for r in records]
    xt = np.array([r["exit_ts"] for r in outcomes], dtype=np.int64)
    target = np.array([r["r"] for r in outcomes], dtype=float)
    train = np.array([r["feat"] for r in records], dtype=float)
    if not np.isfinite(train).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite research data")
    return ts, xt, target, train


def refit(arrays, week):
    """Use one fit policy in the historical test and the next weekly snapshot."""
    ts, xt, target, train = arrays
    usable = (ts < week - HORIZON) & (xt < week)
    if usable.sum() < 200:
        raise ValueError("Too little mature training history")
    weights = np.exp2((ts[usable] - week) / (180 * DAY))
    model = PureNumpyLinear().fit(train[usable], target[usable], sample_weight=weights)
    return model, usable


def weekly_scores(records, dates, features):
    """Refit on matured 0.90R exit outcomes with a full 192h embargo."""
    arrays = training_arrays(records)
    weeks = sunday(dates)
    out = np.full(len(dates), np.nan)
    fits = []
    for week in np.unique(weeks):
        reg, usable = refit(arrays, week)
        mask = weeks == week
        out[mask] = reg.predict_raw_batch(features[mask])
        fits.append(dict(week=at(week), n=int(usable.sum()), last_exit=at(arrays[1][usable].max())))
    if not np.isfinite(out).all():
        raise ValueError("Invalid weekly scores")
    return out, fits


def feedback(state, boundary, fingerprint=None, slot="ensemble"):
    """Shrink recent live forecast errors toward zero. Do not mix paper and delivered rows."""
    residuals = []
    latest = 0
    seen = set()
    for r in state.get("__ledger__", []):
        if not isinstance(r, dict) or not r.get("watch_enabled") or r.get("filled") is not True:
            continue
        if not fingerprint or (r.get("model_fingerprints") or {}).get(slot) != fingerprint:
            continue
        if r.get("status") not in {"WIN1", "WIN2", "LOSS", "EXPIRED"}:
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


def previous_week(state, boundary, fingerprint, slot="ensemble"):
    """Evaluate the correction known before each alert, using no future resolutions."""
    totals = []
    seen = set()
    for row in state.get("__ledger__", []):
        if not isinstance(row, dict) or not row.get("watch_enabled") or row.get("filled") is not True:
            continue
        if not fingerprint or (row.get("model_fingerprints") or {}).get(slot) != fingerprint:
            continue
        if row.get("status") not in {"WIN1","WIN2","LOSS","EXPIRED"}:
            continue
        sent, end = row.get("sent_at"), row.get("resolved_at")
        pred, net = row.get("expected_r"), row.get("r")
        if not all(finite_real(v) for v in (sent, end, pred, net)) or pred < MIN_ENTRY_R:
            continue
        if not boundary-WEEK <= end*1e9 < boundary or sent > end:
            continue
        key = tuple(row.get(k) for k in ("sym", "bar_ts", "tf", "dir"))
        if key in seen or not all(key):
            continue
        seen.add(key)
        frozen = feedback(state, sunday(int(sent*1e9)), fingerprint, slot)["experimental_bias_r"]
        if frozen is not None:
            totals.append((abs(pred-net), abs(pred+frozen-net)))
    return dict(n=len(totals), raw_mae_r=round(float(np.mean([x for x,y in totals])), 5) if totals else None,
                adjusted_mae_r=round(float(np.mean([y for x,y in totals])), 5) if totals else None)


def fit_next(records, boundary):
    """Export an independent weekly snapshot, never write to the active registry."""
    arrays = training_arrays(records)
    model, usable = refit(arrays, boundary)
    x = arrays[3][usable]
    params = dict(family="ridge_linear", l2_reg=model.l2_reg, bias=float(model.bias),
                  weights=model.weights.tolist(), mean=model.mean.tolist(), std=model.std.tolist())
    check = PureNumpyLinear.from_dict(json.loads(json.dumps(params, allow_nan=False)))
    np.testing.assert_allclose(model.predict_raw_batch(x[-100:]), check.predict_raw_batch(x[-100:]),
                               rtol=0, atol=1e-12)
    return dict(week=at(boundary), training_rows=len(x), latest_training_entry=at(arrays[0][usable].max()),
                features=list(FEATURE_NAMES), first_target_r=.9, model=params, research_only=True)


def render(report):
    feedback_info = report["feedback"]
    rows = ["## Weekly scanner research", "",
            f'Week starting {report["week"][:10]} UTC · Latest archive entry {report["latest_entry"][:10]}',
            "", f'**{feedback_info["last_week_fills"]}** delivered fills resolved in the prior week. '
            f'**{len(report["ranked"])}** pairs have complete enough volume history.',
            "", "The comparison uses historical candles. No deployment or order was requested by this job.",
            "", "| Model and universe | Fills | Wins | Return | Max DD | Later return | Extra cost return |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def pct(val):
        return "—" if val is None else f"{val:.2f}%"
    for name, result in report["results"].items():
        m = result["full"]
        rows.append(f'| {name.replace("_", " ")} | {m["filled_trades"] or 0} | '
                    f'{pct(m["filled_win_rate_pct"])} | {pct(m["portfolio_return_pct"])} | '
                    f'{pct(m["portfolio_max_dd_pct"])} | {pct(result["later"]["portfolio_return_pct"])} | '
                    f'{pct(result["stress"]["portfolio_return_pct"])} |')
    rows += ["", "The all-pairs control uses every available symbol without a liquidity screen. Numeric sizes use lagged volume ranks. "
             "The extra cost test charges an additional 0.05R per fill. The later window begins May 2026."]
    rows.append("Earlier exit uses unchanged Champion forecasts, half risk and a 1.20R first target. Research only.")
    rows.append(f'Last mature training entry {report["next_fit"]["latest_training_entry"][:10]} UTC. '
                'The research snapshot cannot publish alerts or replace active weights.')
    rows += ["", "### Forward paper tracking", "",
             "| Universe | Resolved fills | Net win rate | Return | Max DD | Status |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for label, book in report["forward_books"].items():
        m = book["stats"]
        rows.append(f'| {label} | {m.get("fills", 0)} | {pct(m.get("win_pct"))} | '
                    f'{pct(m.get("return_pct"))} | {pct(m.get("max_dd_pct"))} | {book["status"]} |')
    rows.append("\nSource · [Binance Vision](https://data.binance.vision/) · Derived statistics · "
                "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)")
    return "\n".join(rows) + "\n"


def forward_books(state):
    output = {}
    for name, key in (("All pairs", "__paper_agreement_v1__"), ("Top 5", "__paper_top5_v1__")):
        book = state.get(key, {})
        stats = book.get("stats") or {}
        if book.get("gap"):
            status = "Missing minutes"
        elif book.get("model_changed"):
            status = "Model changed"
        elif not stats.get("fills"):
            status = "Awaiting outcomes"
        else:
            status = "Paper only"
        output[name] = dict(stats={k:stats[k] for k in ("fills", "win_pct", "return_pct", "max_dd_pct",
                                                       "profit_factor", "avg_r", "open", "unfilled")
                                   if finite_real(stats.get(k))}, status=status)
    return output


def study(records, valid, x, champion, fixed, light, half, baseline, simulate, lake, symbols, state,
          fingerprint=None,
          output=Path("universe_report.json"), now=None, slot="ensemble"):
    dates = np.array([r["entry_ts"] for r in valid], dtype=np.int64)
    boundary = sunday((pd.Timestamp.now(tz="UTC") if now is None else now).value)
    weeks = sunday(dates)
    ranks = rank_weeks({s:lake.load_klines(s, "1h") for s in symbols}, [*np.unique(weeks), boundary])
    weekly, fits = weekly_scores(records, dates, x)
    alt = [{**r, **r["exit_variants"][.9]} for r in valid]
    medium = [{**r, **r["exit_variants"][1.2]} for r in valid]
    report = dict(week=at(boundary), ranked=ranks[boundary], first_entry=at(dates.min()), latest_entry=at(dates.max()),
                  fits=fits, feedback=feedback(state, boundary, fingerprint, slot) if fingerprint else
                  dict(last_week_fills=0, trailing_fills=0, experimental_bias_r=None),
                  forward_error=previous_week(state, boundary, fingerprint, slot),
                  forward_books=forward_books(state),
                  results={})
    print("WEEKLY", json.dumps({k:v for k,v in report.items() if k not in ("fits", "results")}), flush=True)
    split = pd.Timestamp("2026-05-01T00:00Z").value
    masks = {n:np.array([t["symbol"] in ranks[w][:n] for t,w in zip(valid,weeks)])
             for n in (5, 10, 15, 20, 30, 50)}
    # Keep the unfiltered universe as the matched control.
    masks["all"] = np.ones(len(dates), dtype=bool)
    for name, rows, values, risk in (
        ("incumbent", valid, champion, baseline),
        ("lower_risk", valid, champion, half),
        ("earlier_exit", medium, champion, half),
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
                result[label] = {k:m.get(k) for k in ("alerts","filled_trades","filled_wins","filled_win_rate_pct",
                    "portfolio_return_pct","portfolio_max_dd_pct","profit_factor","avg_r_per_filled")}
                result[label]["last_entry"] = at(run["taken"][-1]["entry_ts"]) if run["taken"] else None
            report["results"][f"{name}_{n}"] = result
            print("UNIVERSE", name, n, json.dumps(result, allow_nan=False), flush=True)
    # Do not distribute fitted models, features or weights in a public artifact.
    fit = fit_next(records, boundary)
    report["next_fit"] = {k:fit[k] for k in ("week", "training_rows", "latest_training_entry", "research_only")}
    report["source"] = "Binance Vision historical data. Derived research statistics. CC BY-NC-SA 4.0."
    report["license"] = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as file:
            file.write(render(report))
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report
