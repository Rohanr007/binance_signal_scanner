"""Read-only diagnostics on previously observed history. No model selection or writes."""
import json

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R
from production_policy import load_excursion, estimate_mae, mae_pass, XGB_FP
from ml_ranker import FEATURE_NAMES
from signal_core import DEFAULT_LIMIT_ENTRY_ATR_OFFSET


def evidence(features):
    """Count independent confirmations, never add to predicted return."""
    f = dict(zip(FEATURE_NAMES, features, strict=True))
    trend = f["htf_aligned"] > 0 and f["ema_spread_atr"] > 0
    flow = f["taker_delta_5"] > 0 and f["taker_delta_1"] > 0
    participation = f["mkt_breadth"] > 0 and f["btc_aligned"] >= 0
    relative = f["rs_btc_6"] > 0 and f["rs_btc_24"] > 0
    crowded = f["funding_level"] < 0 and f["funding_z"] <= -1.5
    return sum(map(int, (trend, flow, participation, relative))) - int(crowded)


def priority(edge, confirmations):
    # Stable buckets only for sorting candidates already through the original gate.
    return int(edge / .02), confirmations, edge


def review(legacy, live, summarize):
    if live.model_fingerprints().get("xgb") != XGB_FP:
        return
    model = load_excursion()
    edges = live.xgb.predict_raw_batch(np.asarray([r["feat"] for r in legacy]))
    sample = []
    for r, edge in zip(legacy, edges, strict=True):
        if not np.isfinite(edge) or edge < MIN_ENTRY_R:
            continue
        x = r["feat"]
        mae = estimate_mae(model, x) if r["setup"] in ("Volume Breakout", "Breakout Retest") else None
        if not mae_pass(r["setup"], mae):
            continue
        f = dict(zip(FEATURE_NAMES, x, strict=True))
        room = f["sr_room_r"]
        adjusted = room + DEFAULT_LIMIT_ENTRY_ATR_OFFSET/f["stop_atr_ratio"]
        recovered = (r["setup"] == "Trend Pullback" and .9 <= room < 1.1
                     and adjusted >= 1.2 and .4 < f["stop_atr_ratio"] < 4)
        if r["score"] < 70 and not recovered:
            continue
        row = dict(r, **r["exit_variants"][1.2])
        sample.append((row, float(edge), evidence(x), r["score"] < 70))
    split = pd.Timestamp("2026-05-01T00:00Z").value
    for label, window in (("all", sample), ("early", [t for t in sample if t[0]["entry_ts"] < split-pd.Timedelta("192h").value]),
                          ("later", [t for t in sample if t[0]["entry_ts"] >= split])):
        for name in ("baseline", "limit", "context", "both"):
            rows = [t for t in window if not t[3] or name in ("limit", "both")]
            if not rows:
                continue
            # Encode rank order for the existing simulator only. No synthetic return estimates.
            keys = sorted(set(priority(e, c) for _, e, c, _ in rows))
            ranks = {k:i+1 for i,k in enumerate(keys)}
            values = np.asarray([ranks[priority(e,c)] if name in ("context","both") else e
                                 for _,e,c,_ in rows])
            for cost in (0., .05):
                trades = [dict(t, r=t["r"]-cost) if t["filled"] else t for t,*_ in rows]
                stats = summarize(trades, values, MIN_ENTRY_R)
                print("CONTEXT_AUDIT", label, name, cost, json.dumps({k:stats[k] for k in
                      ("alerts","filled_trades","filled_win_rate_pct","portfolio_return_pct",
                       "portfolio_max_dd_pct","profit_factor","avg_r_per_filled")}, allow_nan=False), flush=True)
