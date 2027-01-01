"""Offline paired study. Never writes a model, reads a ledger or sends alerts."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R
from signal_core import (DEFAULT_MAX_HOLD_BARS, ENTRY_MAKER_COST,
                         compute_market_exit_r, simulate_trade_path)

HOUR = 3600 * 10**9
BREAKOUT = "Volume Breakout"


def encode(data, **options):
    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    return json.dumps(data, default=scalar, allow_nan=False, **options)


def touched(direction, limit, high, low):
    return bool(low <= limit if direction == 1 else high >= limit)


def retest(direction, channel, limit, distance, high, low, close):
    # Only place a resting order after a completed retest and reclaim.
    extreme = low if direction == 1 else high
    return (touched(direction, channel, high, low)
            and direction * (close - channel) > 0
            and direction * (close - limit) > 0
            and direction * (extreme - limit) > -distance)


def adverse(direction, entry, distance, highs, lows):
    """Stop-capped price excursion, including the exit bar. Label only."""
    worst = np.min(lows) if direction == 1 else np.max(highs)
    return float(np.clip(direction * (entry - worst) / distance, 0., 1.))


def path(row, bars, start, fund, wait=False):
    o, h, l, c, times = bars
    step = HOUR if row["tf"] == "1h" else 4 * HOUR
    d = 1 if row["dir"] == "LONG" else -1
    entry, distance = row["limit"], row["distance"]
    j = start + int(wait)
    result = dict(row, entry_ts=int(times[j]), month=str(pd.Timestamp(times[j], unit="ns"))[:7])
    if wait and not retest(d, row["channel"], entry, distance, h[start], l[start], c[start]):
        return None
    ft, sums = fund
    filled, r, end, status, hit = simulate_trade_path(
        o, h, l, c, j, DEFAULT_MAX_HOLD_BARS - int(wait), entry, distance, d,
        tp1_r=1.2, limit_entry=True, bar_ts_ns=times, tf_ns=step, fund_ts=ft, fund_csum=sums)
    result.update(filled=bool(filled), r=float(r), y=int(r > 0), status=status,
                  hit_tp1=bool(hit), exit_ts=int(times[end]+step))
    if not filled:
        return result
    result["mae"] = adverse(d, entry, distance, h[j:end+1], l[j:end+1])
    # Exit decision at the first completed fill candle, executed next open.
    # Stops on the fill candle always take precedence.
    if end > j:
        change = d * (c[j]-entry)/distance
        result["state"] = [change, d*(c[j]-row["channel"])/distance,
                           (h[j]-l[j])/distance, d*(c[j]-o[j])/distance]
        a, b = np.searchsorted(ft, [times[j], times[j+1]], side="right")
        result["early"] = compute_market_exit_r(
            entry, o[j+1], distance, d, entry_cost_rate=ENTRY_MAKER_COST,
            funding_sum=sums[b]-sums[a])
    return result


def as_bars(frame):
    return (*(frame[k].to_numpy(float) for k in ("open", "high", "low", "close")),
            frame.timestamp.astype("datetime64[ns, UTC]").astype("int64").to_numpy())


def paired(records, lake, spot):
    """Match whole windows, never choose coverage from realised fills or profits."""
    from train_ml import _prepare_funding_features
    groups = defaultdict(list)
    for row in records:
        groups[row["symbol"], row["tf"]].append(row)
    pairs = []
    for (symbol, tf), group in groups.items():
        frame = lake.load_klines(symbol, tf)
        if frame is None or frame.empty:
            continue
        step = HOUR if tf == "1h" else 4*HOUR
        bars = as_bars(frame)
        times = bars[-1]
        fund = _prepare_funding_features(frame, spot.load_funding(symbol), strict=True)[2:]
        if not len(fund[0]):
            continue
        for row in group:
            t = row["entry_ts"]
            i = int(times.searchsorted(t))
            if i < 2 or i+DEFAULT_MAX_HOLD_BARS > len(times):
                continue
            if times[i] != t or not np.all(np.diff(times[i-2:i+DEFAULT_MAX_HOLD_BARS]) == step):
                continue
            now = path(row, bars, i, fund)
            later = path(row, bars, i, fund, True) if row["setup"] == BREAKOUT else None
            direction = 1 if row["dir"] == "LONG" else -1
            confirm = direction * (bars[3][i-1] - bars[3][i-2]) > 0
            pairs.append((row, now, later, bool(confirm)))
    return sorted(pairs, key=lambda p: p[0]["entry_ts"])


def predict(train, test, target, *, binary=False, state=False, freeze=False):
    import xgboost as xgb

    def matrix(rows):
        return np.asarray([list(r["feat"]) + (r["state"] if state else []) for r in rows], float)

    y = np.array([target(r) for r in train], float)
    if len(y) < 100 or not np.isfinite(y).all() or np.unique(y).size < 2:
        raise ValueError("Insufficient development labels")
    params = dict(objective="binary:logistic" if binary else "reg:squarederror",
                  max_depth=3, eta=.05, min_child_weight=12, nthread=2, seed=29)
    model = xgb.train(params, xgb.DMatrix(matrix(train), label=y), num_boost_round=80)
    out = model.predict(xgb.DMatrix(matrix(test)))
    if freeze:
        from excursion_model import export
        export(model, matrix(test), out, len(train))
    if not np.isfinite(out).all():
        raise ValueError("Invalid challenger output")
    return out


def plans(dev, test):
    train = [n for _, n, _, _ in dev if n["setup"] == BREAKOUT]
    filled = [n for n in train if n["filled"]]
    active = [n for n in filled if "state" in n]
    train_wait = [dict(n, delta=(w["r"] if w else 0.) - n["r"])
                  for _, n, w, _ in dev if n["setup"] == BREAKOUT]
    now = [p[1] for p in test]
    fail = predict(filled, now, lambda n: n["status"] == "LOSS", binary=True)
    mae = predict(filled, now, lambda n: n["mae"], freeze=True)
    delay = predict(train_wait, now, lambda n: n["delta"])
    exit_rows = [r for r in now if r["setup"] == BREAKOUT and "state" in r]
    exit_edge = predict(active, exit_rows, lambda n: n["early"]-n["r"], state=True)
    exits = {id(r): v for r, v in zip(exit_rows, exit_edge)}
    result = defaultdict(list)
    for i, (s, n, w, confirm) in enumerate(test):
        bo = n["setup"] == BREAKOUT
        close = n
        if bo and exits.get(id(n), 0.) > .05:
            close = dict(n, r=n["early"], y=int(n["early"] > 0), status="EARLY",
                         hit_tp1=False, exit_ts=n["entry_ts"]+(HOUR if n["tf"]=="1h" else 4*HOUR))
        safe = fail[i] < .55 and mae[i] < .75
        choices = {"spot_reference": s, "perp_control": n,
                   "failure": n if fail[i] < .55 else None,
                   "excursion": n if mae[i] < .75 else None,
                   "confirmation": n if confirm else None,
                   "retest": w, "timing": w if delay[i] > .05 else n,
                   "exit": close, "combined": (w if delay[i] > .05 else close) if safe else None}
        for name, item in choices.items():
            if not bo and name != "spot_reference":
                item = n
            if item is not None:
                result[name].append(item)
    return result


def summary(rows, stress):
    from signal_bot import PORTFOLIO_RISK_CFG
    from train_ml import run_portfolio_simulation
    portfolio = sorted(rows, key=lambda r: r["entry_ts"])
    if stress:
        portfolio = [dict(r, r=r["r"]-.05, y=int(r["r"] > .05)) if r["filled"] else r
                     for r in portfolio]
    run = run_portfolio_simulation(portfolio, np.array([r["edge"] for r in portfolio]),
                                   threshold=MIN_ENTRY_R, risk_cfg=PORTFOLIO_RISK_CFG)
    m = run["metrics"]
    fills = [r for r in run["taken"] if r["filled"]]
    stats = {k:m.get(k) for k in ("portfolio_return_pct", "portfolio_max_dd_pct",
                                  "filled_win_rate_pct", "profit_factor", "avg_r_per_filled")}
    # Pair returns by calendar month of exit, retaining flat months in the comparison.
    monthly = defaultdict(float)
    for r in fills:
        month = str(pd.Timestamp(r["exit_ts"], unit="ns"))[:7]
        monthly[month] += float(np.log(max(1e-8, 1+r["r"]*r["eff_risk_pct"]/100)))
    stats["monthly"] = dict(monthly)
    stats.update(portfolio_dd_unrounded_pct=m.get("portfolio_dd_unrounded_pct"),
                 fills=len(fills), losses=sum(bool(r["r"] < 0) for r in fills),
                 stops=sum(r["status"] == "LOSS" for r in fills),
                 breakout_fills=sum(r["setup"] == BREAKOUT for r in fills),
                 within_cap=bool(fills and m["portfolio_dd_unrounded_pct"] <= 12))
    return stats


def main():
    from data_lake import BinanceVisionDataLake
    from model_registry import MODELS_DIR, load_registry
    from signal_bot import entry_grade
    from train_ml import _load_champion_eval_model, load_spot_lake_and_build_records
    reg = load_registry()
    model, end = _load_champion_eval_model(MODELS_DIR, reg)
    meta = next(v for v in reg["versions"] if v["version"] == reg["active_version"])
    cutoff = max(int(meta["holdout_start_ts"]), end+192*HOUR)
    records, _, _ = load_spot_lake_and_build_records(years=10, use_rest_tail=False,
                                                       research_levels=True, include_retests=True, tp1_r=1.2)
    records = [r for r in records if entry_grade(r["score"])]
    from production_policy import XGB_FP, CONTROL_FP
    fp = model.model_fingerprints()
    if fp.get("xgb") != XGB_FP or fp.get("ensemble") != CONTROL_FP:
        raise ValueError("Replay requires the pinned evaluation snapshot")
    scores = model.xgb.predict_raw_batch(np.array([r["feat"] for r in records]))
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite baseline")
    for r, score in zip(records, scores, strict=True):
        r["edge"] = float(score)
    from guard2_review import evaluate
    guard2 = evaluate(records, BinanceVisionDataLake(market="spot", use_rest_tail=False),
                      BinanceVisionDataLake(lake_dir=Path("futures_archive"), market="futures", use_rest_tail=False),
                      end, cutoff)
    records = [r for r in records if r["setup"] != "Breakout Retest"]
    pool = [r for r in records if (r["entry_ts"] < end-192*HOUR and r["setup"] == BREAKOUT)
            or (r["entry_ts"] >= cutoff and r["edge"] >= MIN_ENTRY_R)]
    pairs = paired(pool, BinanceVisionDataLake(lake_dir=Path("futures_archive"), market="futures", use_rest_tail=False),
                   BinanceVisionDataLake(market="spot", use_rest_tail=False))
    dev = [p for p in pairs if p[0]["entry_ts"] < end-192*HOUR]
    test = [p for p in pairs if p[0]["entry_ts"] >= cutoff]
    if not test or not dev:
        raise ValueError("Missing matched development or holdout data")
    coverage = dict(version=reg["active_version"], dev=len(dev), paired=len(test),
                    eligible=sum(r["entry_ts"] >= cutoff for r in pool),
                    first=str(pd.Timestamp(test[0][0]["entry_ts"], unit="ns")),
                    last=str(pd.Timestamp(test[-1][0]["entry_ts"], unit="ns")),
                    perp_only=sum(n["filled"] and not s["filled"] for s,n,_,_ in test),
                    spot_only=sum(s["filled"] and not n["filled"] for s,n,_,_ in test))
    print("COVERAGE", json.dumps(coverage), flush=True)
    report = dict(guard2=guard2, coverage=coverage, promotion=False, policies={})
    from breakout_context import context
    policies = plans(dev, test)
    counts, extra = context(test, BinanceVisionDataLake(market="spot", use_rest_tail=False))
    report["context"] = counts
    print("CONTEXT", json.dumps(counts), flush=True)
    policies.update(extra)
    reference = {k:summary(policies["perp_control"], flag)["monthly"]
                 for k,flag in (("base", False), ("stress", True))}
    calendar = pd.period_range(coverage["first"], coverage["last"], freq="M").astype(str).tolist()
    for name, rows in policies.items():
        stats = {key:summary(rows, stress) for key, stress in (("base",False),("stress",True))}
        for key, result in stats.items():
            monthly = result.pop("monthly")
            months = sorted(set(calendar) | set(monthly) | set(reference[key]))
            delta = [monthly.get(m,0.)-reference[key].get(m,0.) for m in months]
            result["months_ahead"] = sum(v > 1e-10 for v in delta)
            result["months_behind"] = sum(v < -1e-10 for v in delta)
            result["months"] = len(months)
        report["policies"][name] = stats
        print("POLICY", name, encode(stats), flush=True)
    Path("breakout_report.json").write_text(encode(report, indent=2))


if __name__ == "__main__":
    main()
