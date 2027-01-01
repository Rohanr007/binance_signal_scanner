"""Extended-history Binance Spot weekly Net-R trainer (Ridge, LightGBM, XGBoost, MLP, 1D TCN).

Guarantees:
  - Uses Binance Spot (`market="spot"`, `spot_klines/`) identically to the live scanner,
    plus Binance Vision `funding/` for historical perpetual funding cost & feature context.
  - Routes 100% of indicator, entry, filter, stop/target, exit, and cost logic through
    `signal_core.py` (no duplicate simulator, no same-bar TP1->TP2 bug).
  - Trains all 5 viable model families (Ridge Linear, LightGBM, XGBoost, MLP, 1D TCN) in
    Net-R regression mode every weekly cycle; picks the best single model or ensemble
    strictly on DEV purged walk-forward CV.
  - Never switches automatically to rules-only: keeps `ml_enabled=True` and flags clearly
    inside the weekly Telegram scoreboard if ML trails the rules baseline.
  - Never compares models on data either trained on: compares Champion vs Challenger
    after both training windows and a 192h embargo with 4h bars, plus forward confirmation.
  - Never overwrites private `best_config.json`.
"""

from __future__ import annotations

import argparse
import heapq
import html
import json
import logging
import os
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chart_read
import numpy as np
from entry_policy import MIN_ENTRY_R, finite_real
import pandas as pd

from config import (
    BASE_DIR,
    DEFAULT_SLIPPAGE_RATE,
    MAKER_FEE_RATE,
    SIGNAL_SYMBOLS as TRAIN_SYMBOLS,
    TAKER_FEE_RATE,
    TIMEFRAME_TO_MS,
)
from data_lake import DEFAULT_LAKE_DIR, BinanceVisionDataLake
from indicators import ema
from logger_setup import setup_logger
from ml_ranker import (
    BASE_MODEL_ORDER,
    FEATURE_NAMES,
    MODEL_DISPLAY_NAMES,
    WEIGHTS_PATH,
    MLMetaRanker,
    PureNumpyGBDT,
    PureNumpyLinear,
    PureNumpyMLP,
    PureNumpyTCN,
    build_reference_profile,
    compute_psi_against_profile,
    export_lightgbm_booster,
    export_xgboost_booster,
    extract_feature_vector,
    extract_sequence_features,
)
from model_registry import (
    DEFAULT_HALF_LIFE_DAYS,
    MODELS_DIR,
    GateConfig,
    GateDecision,
    check_live_drawdown_rollback,
    clamp_parameters,
    compute_live_shadow_scoreboard,
    compute_live_timeframe_breakdown,
    compute_oos_metrics,
    compute_time_decay_weights,
    evaluate_promotion_gate,
    load_registry,
    paired_shadow_scoreboard, target_cohort,
    promote_champion,
    purged_walk_forward_folds,
    record_rejection,
)
from regime import MarketRegimeDetector
from production_policy import (LIVE_POLICY, LIVE_TP1_R, POLICIES, GUARDS, LEGACY_POLICY,
                               MAE_POLICY, CONTROL_FP, XGB_FP, select_model, mae_pass)
from signal_core import (
    MIN_PULLBACK_SCORE,
    DEFAULT_LIMIT_ENTRY_ATR_OFFSET,
    DEFAULT_MAX_HOLD_BARS,
    DEFAULT_RISK_PER_TRADE_PCT,
    DEFAULT_STOP_ATR_MULT,
    DEFAULT_TP1_R,
    DEFAULT_TP1_WEIGHT,
    DEFAULT_TP2_R,
    DEFAULT_TP3_R,
    MAX_ATR_PCT_BY_TF,
    MAX_ALERTS_PER_SCAN,
    PortfolioRiskConfig,
    check_portfolio_risk_gate,
    compute_indicator_frame,
    compute_mean_r_ci95,
    evaluate_bar_signal,
    resample_closed_1d_from_4h,
    simulate_trade_path,
    timestamps_to_ns as _timestamps_to_ns,
)

logger = logging.getLogger("binance_futures_bot.train_ml")
SCHEMA_VERSION: int = 6
TIMEFRAMES: list[str] = ["1h", "4h"]
LOOKBACK_YEARS: int = 10
MAX_PARAM_REL_SHIFT: float = 0.20
DEFAULT_CANDIDATE_BLENDS: dict[str, dict[str, float]] = {
    "linear": {"linear": 1.0},
    "lgbm": {"lgbm": 1.0},
    "xgb": {"xgb": 1.0},
    "mlp": {"mlp": 1.0},
    "tcn": {"tcn": 1.0},
    "ens_lgb_xgb": {"lgbm": 0.50, "xgb": 0.50},
    "ens_trees_tcn": {"lgbm": 0.40, "xgb": 0.40, "tcn": 0.20},
    "ens_trees_mlp": {"lgbm": 0.40, "xgb": 0.40, "mlp": 0.20},
    "ens_trees_nn": {"lgbm": 0.35, "xgb": 0.35, "mlp": 0.15, "tcn": 0.15},
    "ens_all5_eq": {"linear": 0.20, "lgbm": 0.20, "xgb": 0.20, "mlp": 0.20, "tcn": 0.20},
}

try:
    import lightgbm as lgb  # type: ignore[import-untyped]

    HAS_LGBM = True
except Exception:
    lgb = None
    HAS_LGBM = False

try:
    import xgboost as xgb  # type: ignore[import-untyped]

    HAS_XGB = True
except Exception:
    xgb = None
    HAS_XGB = False


def _logloss(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    vals = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    if sample_weight is None:
        return float(np.mean(vals))
    return float(np.average(vals, weights=sample_weight))


def _align_bias(
    df: pd.DataFrame,
    ref_df: pd.DataFrame | None,
    df_tf: str = "1h",
    ref_tf: str = "4h",
) -> np.ndarray:
    """Strictly causal close-to-close alignment: match ref_close_ts <= df_close_ts."""
    if ref_df is None or len(ref_df) < 55 or df.empty:
        return np.zeros(len(df), dtype=np.int8)
    h = ref_df[["timestamp", "close"]].sort_values("timestamp").copy()
    he20, he50 = ema(h["close"], 20), ema(h["close"], 50)
    h["bias"] = np.where(he20 > he50, 1, np.where(he20 < he50, -1, 0))
    ref_ns = int(TIMEFRAME_TO_MS.get(ref_tf, 14_400_000)) * 1_000_000
    df_ns = int(TIMEFRAME_TO_MS.get(df_tf, 3_600_000)) * 1_000_000
    h["_close_ts"] = _timestamps_to_ns(h["timestamp"]) + ref_ns
    left = pd.DataFrame(
        {"_close_ts": _timestamps_to_ns(df["timestamp"]) + df_ns, "_pos": np.arange(len(df))}
    ).sort_values("_close_ts")
    m = pd.merge_asof(left, h[["_close_ts", "bias"]], on="_close_ts", direction="backward")
    return m.sort_values("_pos")["bias"].fillna(0).to_numpy(dtype=np.int8)


def _build_breadth_series(data: dict[tuple[str, str], pd.DataFrame], symbols: list[str]) -> pd.DataFrame | None:
    """Build 4H EMA20>EMA50 market breadth stamped at 4H bar CLOSE time (zero lookahead)."""
    frames = []
    for s in symbols:
        h = data.get((s, "4h"))
        if h is None or len(h) < 55:
            continue
        hs = h[["timestamp", "close"]].sort_values("timestamp").copy()
        he20, he50 = ema(hs["close"], 20), ema(hs["close"], 50)
        hs[s] = np.where(he20 > he50, 1., np.where(he20 < he50, 0., .5))
        hs.loc[~(he20.notna() & he50.notna()), s] = np.nan
        hs["timestamp"] = pd.to_datetime(hs["timestamp"], utc=True) + pd.Timedelta(hours=4)
        frames.append(hs[["timestamp", s]].set_index("timestamp"))
    if not frames:
        return None
    panel = pd.concat(frames, axis=1).sort_index()
    breadth = panel.mean(axis=1).fillna(0.5).reset_index()
    breadth.columns = ["timestamp", "breadth"]
    return breadth


def _align_series(df: pd.DataFrame, ref_df: pd.DataFrame | None, col: str, default: float = 0.0) -> np.ndarray:
    if ref_df is None or ref_df.empty:
        return np.full(len(df), default, dtype=np.float64)
    r = ref_df[["timestamp", col]].dropna().sort_values("timestamp").copy()
    if r.empty:
        return np.full(len(df), default, dtype=np.float64)
    r["_ts"] = _timestamps_to_ns(r["timestamp"])
    left = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(len(df))}).sort_values("_ts")
    m = pd.merge_asof(left, r[["_ts", col]], on="_ts", direction="backward")
    return m.sort_values("_pos")[col].fillna(default).to_numpy(dtype=np.float64)


def _prepare_funding_features(
    df: pd.DataFrame,
    funding_df: pd.DataFrame | None,
    *,
    asof_shift_ns: int = 0,
    strict: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align causal funding rate level + 30d z-score and return raw funding prefix sums.

    When `strict=True`, missing/stale funding (>12h old relative to bar close) returns NaN
    instead of silent zeros so pre-perpetual history cannot contaminate feature distributions.
    """
    n = len(df)
    if funding_df is None or funding_df.empty:
        fill = np.nan if strict else 0.0
        return (
            np.full(n, fill, dtype=np.float64),
            np.full(n, fill, dtype=np.float64),
            np.array([], dtype=np.int64),
            np.array([0.0], dtype=np.float64),
        )
    f = funding_df[["calc_time", "last_funding_rate"]].dropna().sort_values("calc_time").copy()
    f["f_mean"] = f["last_funding_rate"].rolling(90, min_periods=15).mean()
    f["f_std"] = f["last_funding_rate"].rolling(90, min_periods=15).std(ddof=0).replace(0.0, np.nan)
    z = ((f["last_funding_rate"] - f["f_mean"]) / f["f_std"]).clip(-4.0, 4.0)
    f["funding_z"] = z.where(z.notna(), 0.0).where(f["f_mean"].notna()) if strict else z.fillna(0.0)
    f["_ts"] = _timestamps_to_ns(f["calc_time"])

    left = pd.DataFrame(
        {"_ts": _timestamps_to_ns(df["timestamp"]) + int(asof_shift_ns), "_pos": np.arange(n)}
    ).sort_values("_ts")
    m = pd.merge_asof(
        left,
        f[["_ts", "last_funding_rate", "funding_z"]],
        on="_ts",
        direction="backward",
        tolerance=43_200_000_000_000 if strict else None,
    ).sort_values("_pos")

    fund_ts = f["_ts"].to_numpy(dtype=np.int64)
    fund_rates = f["last_funding_rate"].to_numpy(dtype=np.float64)
    fund_csum = np.concatenate(([0.0], np.cumsum(fund_rates)))
    return (
        (m["last_funding_rate"] if strict else m["last_funding_rate"].fillna(0.0)).to_numpy(dtype=np.float64),
        (m["funding_z"] if strict else m["funding_z"].fillna(0.0)).to_numpy(dtype=np.float64),
        fund_ts,
        fund_csum,
    )


def _outcome_coverage(ts, interval, horizon, settlements, funding_hours=None):
    """Check all outcome bars and funding coverage independently of predictions."""
    if horizon < 1:
        raise ValueError("Expected positive holding horizon")
    start = ts[:-horizon] + interval
    end = ts[horizon:] + interval
    gaps = np.r_[0, np.cumsum(np.diff(ts) != interval)]
    ok = gaps[horizon:] == gaps[:-horizon]
    if settlements is None:
        return ok
    if not len(settlements):
        return np.zeros_like(ok)
    left = np.searchsorted(settlements, start, side="right") - 1
    right = np.searchsorted(settlements, end, side="left")
    # Some historical contracts settle more often than every eight hours.
    diff = np.diff(settlements)
    if funding_hours is None:
        funding_hours = np.full(len(settlements), 8.)
    hours = np.asarray(funding_hours, dtype=float)
    if hours.shape != settlements.shape:
        raise ValueError("Funding intervals do not align with settlements")
    limit = np.minimum(12., hours[1:]) * 3600 * 10**9 + 60 * 10**9
    bad = np.r_[0, np.cumsum((diff <= 0) | ~np.isfinite(limit) |
                             (hours[1:] <= 0) | (diff > limit))]
    valid = (left >= 0) & (right < len(settlements))
    return ok & valid & (bad[np.minimum(right, len(bad)-1)] == bad[np.maximum(left, 0)])


def compute_uniqueness_weights(
    entry_ts_ns: np.ndarray,
    exit_ts_ns: np.ndarray,
    symbols: np.ndarray | list[str] | None = None,
) -> np.ndarray:
    """Compute Lopez de Prado style average uniqueness weights (`1 / mean_concurrency`).

    Uses an `O(N log N)` sweep-line grouped by symbol (or globally if `symbols` is None)
    so clusters of consecutive overlapping `i += 1` pullback labels on the same asset are
    down-weighted without penalizing independent cross-asset setups.
    """
    n = len(entry_ts_ns)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    starts = np.asarray(entry_ts_ns, dtype=np.int64)
    ends = np.maximum(starts + 1, np.asarray(exit_ts_ns, dtype=np.int64))
    groups: dict[str, list[int]] = defaultdict(list)
    if symbols is None:
        groups["__all__"] = list(range(n))
    else:
        for idx, sym in enumerate(symbols):
            groups[str(sym)].append(idx)

    weights = np.ones(n, dtype=np.float64)
    for idxs in groups.values():
        if len(idxs) <= 1:
            continue
        # Sweep-line events: (timestamp, +1 start / -1 end); process ends before starts at ties
        events: list[tuple[int, int]] = []
        for idx in idxs:
            events.append((int(starts[idx]), 1))
            events.append((int(ends[idx]), -1))
        events.sort(key=lambda e: (e[0], e[1]))

        seg_ts: list[int] = []
        seg_ends: list[int] = []
        seg_inv_c: list[float] = []
        conc = 0
        for pos in range(len(events) - 1):
            t_cur, delta = events[pos]
            conc += delta
            t_nxt = events[pos + 1][0]
            if t_nxt > t_cur and conc > 0:
                seg_ts.append(t_cur)
                seg_ends.append(t_nxt)
                seg_inv_c.append(1.0 / float(conc))
        if not seg_ts:
            continue
        seg_arr = np.asarray(seg_ts, dtype=np.int64)
        seg_end_arr = np.asarray(seg_ends, dtype=np.int64)
        inv_arr = np.asarray(seg_inv_c, dtype=np.float64)
        seg_dur = (seg_end_arr - seg_arr).astype(np.float64)
        dur_cs = np.concatenate(([0.0], np.cumsum(seg_dur)))
        u_cs = np.concatenate(([0.0], np.cumsum(seg_dur * inv_arr)))
        for idx in idxs:
            s_i = int(starts[idx])
            e_i = int(ends[idx])
            p0 = int(np.searchsorted(seg_arr, s_i, side="left"))
            p1 = int(np.searchsorted(seg_end_arr, e_i, side="right"))
            if p1 <= p0:
                weights[idx] = float(inv_arr[min(max(0, p0), len(inv_arr) - 1)])
                continue
            tot_dur = max(1.0, float(dur_cs[p1] - dur_cs[p0]))
            weights[idx] = max(1e-6, float((u_cs[p1] - u_cs[p0]) / tot_dur))

    mean_w = float(np.mean(weights))
    return weights / mean_w if mean_w > 1e-12 else np.ones(n, dtype=np.float64)


def compute_sample_weights(
    entry_ts_ns: np.ndarray,
    exit_ts_ns: np.ndarray,
    symbols: np.ndarray | list[str] | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> np.ndarray:
    """Multiply exponential time-decay weights by symbol-level uniqueness weights (mean 1.0)."""
    n = len(entry_ts_ns)
    if n == 0:
        return np.array([], dtype=np.float64)
    w_time = compute_time_decay_weights(entry_ts_ns, half_life_days=half_life_days)
    w_uniq = compute_uniqueness_weights(entry_ts_ns, exit_ts_ns, symbols=symbols)
    w = w_time * w_uniq
    mean_w = float(np.mean(w))
    return w / mean_w if mean_w > 1e-12 else np.ones(n, dtype=np.float64)


def _build_btc_returns(btc_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if btc_df is None or len(btc_df) < 30:
        return None
    b = btc_df[["timestamp", "close"]].sort_values("timestamp").copy()
    b["btc_r6"] = b["close"].pct_change(6) * 100.0
    b["btc_r24"] = b["close"].pct_change(24) * 100.0
    return b[["timestamp", "btc_r6", "btc_r24"]]


def build_dataset_for_pair(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    htf_df: pd.DataFrame | None,
    btc_4h: pd.DataFrame | None,
    btc_tf_ret: pd.DataFrame | None,
    breadth_df: pd.DataFrame | None,
    funding_df: pd.DataFrame | None = None,
    *,
    max_hold: int = DEFAULT_MAX_HOLD_BARS,
    stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
    tp1_r: float = DEFAULT_TP1_R,
    research_targets: tuple[float, ...] = (),
    include_retests: bool = False,
    research_levels: bool = False,
    research_score_floor: int = MIN_PULLBACK_SCORE,
    tp2_r: float = DEFAULT_TP2_R,
    tp3_r: float = DEFAULT_TP3_R,
    use_structural_stop: bool = True,
    limit_offset_atr: float = DEFAULT_LIMIT_ENTRY_ATR_OFFSET,
    exit_mode: str = "fixed_tp",
    trail_atr_mult: float = 2.0,
    apply_live_filters: bool = True,
    include_funding_features: bool = True,
    taker_fee: float = TAKER_FEE_RATE,
    maker_fee: float = MAKER_FEE_RATE,
    slippage: float = DEFAULT_SLIPPAGE_RATE,
) -> list[dict[str, Any]]:
    """Build strictly causal candidate records using canonical `signal_core`."""
    if len(df) < 230:
        return []
    ind = compute_indicator_frame(df)
    htf_tf = "1d" if timeframe == "4h" else "4h"
    htf_bias = _align_bias(df, htf_df, df_tf=timeframe, ref_tf=htf_tf)
    btc_bias = _align_bias(df, btc_4h, df_tf=timeframe, ref_tf=htf_tf) if symbol != "BTCUSDT" else htf_bias
    mb_tmp = df[["timestamp"]].copy()
    mb_tmp["timestamp"] = pd.to_datetime(mb_tmp["timestamp"], utc=True) + pd.Timedelta(
        int(TIMEFRAME_TO_MS.get(timeframe, 3_600_000)), unit="ms"
    )
    mkt_breadth = _align_series(mb_tmp, breadth_df, "breadth", 0.5)
    r6_a = ind["r6"]
    r24_a = ind["r24"]
    btc_r6 = _align_series(df, btc_tf_ret, "btc_r6", 0.0) if symbol != "BTCUSDT" else r6_a
    btc_r24 = _align_series(df, btc_tf_ret, "btc_r24", 0.0) if symbol != "BTCUSDT" else r24_a
    tf_ns = int(TIMEFRAME_TO_MS.get(timeframe, 3_600_000)) * 1_000_000
    fund_rate_a, fund_z_a, fund_ts, fund_csum = _prepare_funding_features(
        df, funding_df, asof_shift_ns=tf_ns, strict=include_funding_features
    )

    ts_ns = _timestamps_to_ns(df["timestamp"])
    hours = df["timestamp"].dt.hour.to_numpy()
    limit_entry = limit_offset_atr > 0.0
    entry_cost = maker_fee if limit_entry else (taker_fee + slippage)
    stop_cost = taker_fee + slippage
    tp_cost = maker_fee
    max_atr_pct = MAX_ATR_PCT_BY_TF.get(timeframe, 1.9 * 1.4)

    records: list[dict[str, Any]] = []
    n = len(df)
    i = 205
    # Reject the whole observation window if its outcome could run past
    # the funding archive or encounter a candle gap. Never filter by realized exit.
    funding_hours = None
    if include_funding_features and funding_df is not None and "funding_interval_hours" in funding_df:
        ordered = funding_df.dropna(subset=["calc_time", "last_funding_rate"]).sort_values("calc_time")
        funding_hours = ordered.funding_interval_hours.to_numpy(float)
    coverage = _outcome_coverage(ts_ns, tf_ns, max_hold, fund_ts if include_funding_features else None,
                                 funding_hours)
    # Training opts in. Keep historical comparison universes reproducible.
    if include_retests and limit_entry:
        gaps = np.r_[0, np.cumsum(np.diff(ts_ns) != tf_ns)]
        breaks = ((ind["close"] > ind["dc_u"]) | (ind["close"] < ind["dc_l"])) & (
            ind["volume"] >= 1.25 * ind["vol_avg"])
        prior = np.r_[0, np.cumsum(breaks)]
    while i + max_hold < n:
        if not coverage[i]:
            i += 1
            continue
        # Reserve a complete outcome window and require current funding features.
        if include_funding_features and not np.isfinite([fund_rate_a[i], fund_z_a[i]]).all():
            i += 1
            continue
        raw_open_next = float(ind["open"][i + 1])
        anchor = float(ind["close"][i])
        if raw_open_next <= 0 or not np.isfinite(anchor) or anchor <= 0:
            i += 1
            continue
        retest = None
        if (include_retests and limit_entry and htf_bias[i] and gaps[i] == gaps[i-60]
                and prior[i] > prior[i-5] and ind["volume"][i] >= ind["vol_avg"][i]):
            retest = chart_read.retest(ind, i, chart_read.read(ind, i), int(htf_bias[i]),
                                       int(btc_bias[i]), symbol, timeframe, df["timestamp"].iloc[i])
        raw_ev = evaluate_bar_signal(
            retest=retest,
            ind=ind,
            i=i,
            symbol=symbol,
            timeframe=timeframe,
            htf_bias=int(htf_bias[i]),
            btc_bias=int(btc_bias[i]),
            mkt_breadth=float(mkt_breadth[i]),
            btc_r6=float(btc_r6[i]),
            btc_r24=float(btc_r24[i]),
            entry_price=anchor,
            max_atr_pct=max_atr_pct,
            stop_atr_mult=stop_atr_mult,
            tp1_r=tp1_r,
            tp2_r=tp2_r,
            tp3_r=tp3_r,
            use_structural_stop=use_structural_stop,
            apply_live_filters=apply_live_filters,
            min_pullback_score=research_score_floor,
        )
        if raw_ev is None:
            i += 1
            continue

        d = int(raw_ev["d_sign"])
        entry_px = anchor - d * limit_offset_atr * raw_ev["atr"] if limit_entry else raw_open_next
        if raw_ev["setup_type"] == "Breakout Retest":
            entry_px = raw_ev["entry"]
        if entry_px <= 0:
            i += 1
            continue

        def replay(first_target):
            return simulate_trade_path(
                ind["open"],
                ind["high"],
                ind["low"],
                ind["close"],
                start_idx=i + 1,
                max_hold_bars=max_hold,
                entry=entry_px,
                stop_dist=raw_ev["stop_dist"],
                d_sign=d,
                tp1_r=first_target,
                tp2_r=tp2_r,
                tp1_weight=DEFAULT_TP1_WEIGHT,
                entry_cost_rate=entry_cost,
                stop_cost_rate=stop_cost,
                tp_cost_rate=tp_cost,
                exit_mode=exit_mode,
                trail_atr_arr=ind["atr"] if exit_mode == "trailing_atr" else None,
                trail_atr_mult=trail_atr_mult,
                fund_ts=fund_ts,
                fund_csum=fund_csum,
                bar_ts_ns=ts_ns,
                tf_ns=tf_ns,
                limit_entry=limit_entry,
            )

        filled, net_r, exit_idx, status, hit_tp1 = replay(tp1_r)
        if not filled and status != "UNFILLED":
            i += 1
            continue

        # Unfilled alerts are zero-R opportunities, not hindsight exclusions.

        feat = extract_feature_vector(
            direction=raw_ev["direction"],
            close=raw_ev["close"],
            open_=raw_ev["open"],
            high=raw_ev["high"],
            low=raw_ev["low"],
            e20=raw_ev["e20"],
            e50=raw_ev["e50"],
            e200=raw_ev["e200"],
            adx_v=raw_ev["adx"],
            pdi=raw_ev["pdi"],
            mdi=raw_ev["mdi"],
            rsi_v=raw_ev["rsi"],
            rsi_prev3=raw_ev["rsi_prev3"],
            mh=raw_ev["mh"],
            mh_prev=raw_ev["mh_prev"],
            atr_v=raw_ev["atr"],
            atr_med=raw_ev["atr_med"],
            bb_width=raw_ev["bb_bw"],
            bb_width_avg=raw_ev["bb_avg"],
            vol_ratio=raw_ev["vol_ratio"],
            htf_bias=int(htf_bias[i]),
            btc_bias=int(btc_bias[i]) if symbol != "BTCUSDT" else int(htf_bias[i]),
            stop_dist=raw_ev["stop_dist"],
            utc_hour=int(hours[i]),
            sweep_flag=1.0 if raw_ev["sweep_detected"] else 0.0,
            setup_type=raw_ev["setup_type"],
            rs_btc_6=raw_ev["rs_btc_6"],
            rs_btc_24=raw_ev["rs_btc_24"],
            mkt_breadth=float(mkt_breadth[i]),
            vwap_val=raw_ev["vwap"],
            sr_room_r=raw_ev["sr_room_r"],
            taker_delta_1=raw_ev["td1"],
            taker_delta_5=raw_ev["td5"],
            efficiency_ratio=raw_ev["er"],
            adx_slope=raw_ev["adx_slope"],
            rsi_z=raw_ev["rsi_z"],
            log_ret_6=raw_ev["log_r6"],
            funding_rate_8h=float(fund_rate_a[i]) if include_funding_features else 0.0,
            funding_z=float(fund_z_a[i]) if include_funding_features else 0.0,
        )
        seq = extract_sequence_features(ind, i, raw_ev["direction"])
        entry_t_ns = int(ts_ns[i + 1])
        exit_t_ns = int(ts_ns[exit_idx] + tf_ns)
        records.append(
            {
                "feat": feat,
                "seq": seq,
                "y": 1 if net_r > 0 else 0,
                "r": float(net_r),
                "entry_ts": entry_t_ns,
                "exit_ts": exit_t_ns,
                "symbol": symbol,
                "tf": timeframe,
                "dir": raw_ev["direction"],
                "setup": raw_ev["setup_type"],
                "score": int(raw_ev["score"]),
                "regime": raw_ev["regime_label"],
                "status": status,
                "filled": bool(filled),
                "hit_tp1": bool(hit_tp1),
                "month": str(df["timestamp"].iloc[i + 1])[:7],
            }
        )
        if research_levels:
            channel = ind["dc_u" if d == 1 else "dc_l"][i]
            records[-1].update(limit=float(entry_px), distance=float(raw_ev["stop_dist"]),
                               channel=float(channel))
        # Optional exit-only sensitivity study. No re-fit, label or feature changes.
        if research_targets:
            variants = {}
            for first in research_targets:
                alt_fill, alt_r, alt_idx, alt_status, alt_hit = replay(first)
                if alt_fill != filled:
                    raise ValueError("An exit variant changed entry eligibility")
                variants[first] = dict(r=float(alt_r), y=int(alt_r > 0), status=alt_status,
                                       hit_tp1=bool(alt_hit), exit_ts=int(ts_ns[alt_idx] + tf_ns))
            records[-1]["exit_variants"] = variants
        # Candidate discovery must not depend on the hypothetical exit of an earlier setup.
        # Portfolio simulation applies actual exposure locks after model selection.
        i += 1

    return records


def merge_confluence_records(
    records: list[dict[str, Any]],
    scores: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Merge simultaneous same-symbol same-direction `1h`+`4h` signals into `1h+4h`; resolve conflicts by conviction."""
    by_slot: dict[tuple[int, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_slot[(int(rec["entry_ts"]), str(rec["symbol"]))].append(idx)
    out_recs: list[dict[str, Any]] = []
    out_scores: list[float] = []
    for key in sorted(by_slot):
        idxs = by_slot[key]
        if len(idxs) == 1:
            k = idxs[0]
            out_recs.append(records[k])
            if scores is not None:
                out_scores.append(float(scores[k]))
            continue
        dirs = {str(records[k]["dir"]) for k in idxs}
        if len(dirs) == 1:
            k1 = next((k for k in idxs if str(records[k].get("tf", "1h")) == "1h"), idxs[0])
            merged = dict(records[k1])
            merged["tf"] = "1h+4h"
            out_recs.append(merged)
            if scores is not None:
                out_scores.append(float(scores[k1]))
        else:
            def rank(k):
                return (float(scores[k]) if scores is not None else float(records[k]["score"]),
                        float(records[k]["score"]))
            best_k = max(idxs, key=rank)
            if any(records[k]["dir"] != records[best_k]["dir"] and rank(k) == rank(best_k)
                   for k in idxs):
                continue
            out_recs.append(records[best_k])
            if scores is not None:
                out_scores.append(float(scores[best_k]))
    return out_recs, (np.asarray(out_scores, dtype=np.float64) if scores is not None else None)


def run_portfolio_simulation(
    records: list[dict[str, Any]],
    scores: np.ndarray | None = None,
    threshold: float = 0.0,
    risk_cfg: PortfolioRiskConfig | None = None,
    enforce_limits: bool = True,
) -> dict[str, Any]:
    """Chronological approximation. Hold a symbol slot until its modeled exit."""
    cfg = risk_cfg or PortfolioRiskConfig(risk_per_trade_pct=DEFAULT_RISK_PER_TRADE_PCT)
    if not records:
        return {"metrics": compute_oos_metrics(np.array([]), np.array([]), np.array([]), np.array([]), threshold=threshold), "taken": [], "breakdowns": {}}

    # Filter first so a rejected 1h signal doesn't swallow a passing 4h signal (or vice versa)
    if scores is not None:
        floor = max(MIN_ENTRY_R, threshold) if finite_real(threshold) else np.inf
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (len(records),):
            raise ValueError("Expected one Net-R prediction per record")
        elig_idx = np.flatnonzero(np.isfinite(scores) & (scores >= floor))
        elig_recs = [records[idx] for idx in elig_idx]
        elig_scores: np.ndarray | None = scores[elig_idx]
    else:
        elig_recs = list(records)
        elig_scores = None
    if not elig_recs:
        return {
            "metrics": compute_oos_metrics(np.array([]), np.array([]), np.array([]), np.array([]), threshold=threshold, risk_per_trade_pct=cfg.risk_per_trade_pct * 100.0),
            "taken": [],
            "breakdowns": {},
        }

    recs_m, scores_m = merge_confluence_records(elig_recs, elig_scores)
    swings = {(r["entry_ts"], r["symbol"], r["dir"]):
              (r, float(elig_scores[i]) if elig_scores is not None else float(r["score"]))
              for i, r in enumerate(elig_recs) if r.get("tf") == "4h"}
    # A rejected combined plan can release its independently eligible swing
    # for ranking at the same timestamp, using the swing's own score and exit.
    order = [(r["entry_ts"], -(float(scores_m[i]) if scores_m is not None else float(r["score"])), i)
             for i, r in enumerate(recs_m)]
    heapq.heapify(order)
    # Active positions min-heap of (exit_ts, symbol, direction, r_val, risk_frac)
    active_heap: list[tuple[int, str, str, float, float]] = []
    daily_r: dict[int, float] = defaultdict(float)
    equity = 1.0
    peak_eq = 1.0
    max_dd_pct = 0.0
    taken: list[dict[str, Any]] = []
    day_ns = 86_400 * 1_000_000_000

    batch_ts, batch_size = None, 0
    while order:
        _, _, idx = heapq.heappop(order)
        rec = recs_m[idx]
        et = int(rec["entry_ts"])
        xt = int(rec["exit_ts"])

        if et != batch_ts:
            batch_ts, batch_size = et, 0
        if enforce_limits and batch_size >= MAX_ALERTS_PER_SCAN:
            continue

        # Settle all positions closed on or before this entry timestamp
        while active_heap and active_heap[0][0] <= et:
            ex_t, _ex_s, _ex_d, ex_r, ex_rf = heapq.heappop(active_heap)
            equity = max(0.01, equity * (1.0 + ex_r * ex_rf))
            peak_eq = max(peak_eq, equity)
            max_dd_pct = max(max_dd_pct, ((peak_eq - equity) / peak_eq) * 100.0)
            daily_r[ex_t // day_ns] += ex_r

        # Enforce strict same-symbol duplicate exposure lock across 1h & 4h
        sym = str(rec["symbol"])
        tf_k = str(rec.get("tf", "1h")).lower()
        if any(item[1] == sym for item in active_heap):
            continue

        cur_dd_pct = ((peak_eq - equity) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        if enforce_limits:
            open_dirs = [item[2] for item in active_heap]
            open_risks = [item[4] for item in active_heap]
            day_realized = daily_r.get(et // day_ns, 0.0)
            ok, _reason, eff_risk = check_portfolio_risk_gate(
                rec["dir"],
                open_dirs,
                day_realized,
                cur_dd_pct,
                cfg=cfg,
                timeframe=tf_k,
                open_pre_tp1_risks=open_risks,
            )
            if not ok:
                fallback = swings.get((et, sym, rec["dir"])) if tf_k == "1h+4h" else None
                if fallback:
                    swing, rank_score = fallback
                    heapq.heappush(order, (et, -rank_score, len(recs_m)))
                    recs_m.append(swing)
                continue
        else:
            eff_risk = cfg.risk_per_trade_4h_pct if tf_k == "4h" else cfg.risk_per_trade_pct

        heapq.heappush(active_heap, (xt, sym, rec["dir"], float(rec["r"]), eff_risk))
        batch_size += 1
        taken.append({**rec, "eff_risk_pct": eff_risk * 100.0})

    while active_heap:
        ex_t, _ex_s, _ex_d, ex_r, ex_rf = heapq.heappop(active_heap)
        equity = max(0.01, equity * (1.0 + ex_r * ex_rf))
        peak_eq = max(peak_eq, equity)
        max_dd_pct = max(max_dd_pct, ((peak_eq - equity) / peak_eq) * 100.0)
        daily_r[ex_t // day_ns] += ex_r

    if not taken:
        return {
            "metrics": compute_oos_metrics(np.array([]), np.array([]), np.array([]), np.array([]), threshold=threshold, risk_per_trade_pct=cfg.risk_per_trade_pct * 100.0),
            "taken": [],
            "breakdowns": {},
        }

    ys = np.array([t["y"] for t in taken], dtype=np.float64)
    rs = np.array([t["r"] for t in taken], dtype=np.float64)
    ets = np.array([t["entry_ts"] for t in taken], dtype=np.int64)
    # Selection is already complete: do not run a probability filter on Net-R again.
    ps = np.full(len(taken), 0.5, dtype=np.float64)
    metrics = compute_oos_metrics(ys, ps, rs, ets, threshold=0.5, risk_per_trade_pct=cfg.risk_per_trade_pct * 100.0)
    metrics["threshold"] = float(threshold)
    metrics["log_loss"] = None  # regression, not probability classification
    metrics["portfolio_dd_unrounded_pct"] = float(max_dd_pct)
    metrics["portfolio_max_dd_pct"] = round(max_dd_pct, 2)
    metrics["portfolio_return_pct"] = round((equity - 1.0) * 100.0, 2)
    metrics["ci95"] = compute_mean_r_ci95(rs)
    # Keep opportunity expectancy distinct from realized filled-trade statistics.
    filled_rows = [t for t in taken if t.get("filled", t.get("status") != "UNFILLED")]
    filled_rs = np.asarray([t["r"] for t in filled_rows], dtype=np.float64)
    metrics["alerts"] = len(taken)
    metrics["filled_trades"] = len(filled_rows)
    metrics["filled_wins"] = int(np.count_nonzero(filled_rs > 0))
    metrics["fill_rate_pct"] = round(100.0 * len(filled_rows) / len(taken), 2)
    metrics["filled_win_rate_pct"] = round(100.0 * float(np.mean(filled_rs > 0)), 2) if len(filled_rs) else None
    metrics["avg_r_per_filled"] = round(float(np.mean(filled_rs)), 4) if len(filled_rs) else None

    def _group(field: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[float]] = defaultdict(list)
        for t in taken:
            buckets[str(t.get(field, "1h"))].append(float(t["r"]))
        out_g: dict[str, dict[str, Any]] = {}
        for k, vals in sorted(buckets.items()):
            arr = np.asarray(vals, dtype=np.float64)
            wins_s = float(arr[arr > 0].sum())
            loss_s = float(abs(arr[arr < 0].sum()))
            pf = min(9.99, wins_s / loss_s) if loss_s > 1e-9 else (9.99 if wins_s > 0 else 0.0)
            ci = compute_mean_r_ci95(arr)
            ci["profit_factor"] = round(pf, 3)
            out_g[k] = ci
        return out_g

    return {
        "metrics": metrics,
        "taken": taken,
        "breakdowns": {
            "by_timeframe": _group("tf"),
            "by_setup": _group("setup"),
            "by_direction": _group("dir"),
            "by_coin": _group("symbol"),
            "by_month": _group("month"),
        },
    }


def _matched_replay(records, scores, threshold, stressed):
    """Re-run exposure limits after adding 0.05R per fill to both portfolios."""
    if not finite_real(threshold) or not np.isfinite(scores).all():
        raise ValueError("Invalid frozen model scores or threshold")
    run = run_portfolio_simulation(records, scores, threshold=threshold)
    stress = run_portfolio_simulation(stressed, scores, threshold=threshold)["metrics"]
    m = run["metrics"]
    m.update(comparison_window=[int(records[0]["entry_ts"]), int(records[-1]["entry_ts"]), len(records)],
             stress_return_pct=stress.get("portfolio_return_pct"),
             stress_dd_pct=stress.get("portfolio_dd_unrounded_pct"),
             stress_profit_factor=stress.get("profit_factor"),
             stress_avg_r=stress.get("avg_r_per_filled"),
             stress_win_pct=stress.get("filled_win_rate_pct"),
             stress_alerts=stress.get("alerts"),
             stress_fills=stress.get("filled_trades", 0))
    # Daily returns include flat days, use exit time and the effective size per fill.
    # Both portfolios have the same calendar even after a drawdown stop.
    day = 86_400 * 1_000_000_000
    start = int(records[0]["entry_ts"]) // day
    daily = np.ones(max(int(r["exit_ts"]) for r in records) // day - start + 1)
    for row in run["taken"]:
        daily[int(row["exit_ts"]) // day - start] *= 1 + row["r"] * row["eff_risk_pct"] / 100
    daily -= 1
    std = daily.std(ddof=1) if len(daily) > 1 else 0.
    m["sharpe"] = round(float(daily.mean() / std * np.sqrt(365)), 4) if std > 1e-12 else 0.
    return run


def _fit_lgbm_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    max_depth = int(params["max_depth"])
    n_estimators = int(params["n_estimators"])
    lr = float(params["learning_rate"])
    min_leaf = int(params["min_samples_leaf"])
    lam = float(params["l2_reg"])
    if HAS_LGBM:
        dtrain = lgb.Dataset(X_tr, label=y_tr, weight=sw_tr, free_raw_data=False)
        lgb_params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "max_depth": max_depth,
            "num_leaves": max(4, min(31, (2 ** max_depth) - 1)),
            "learning_rate": lr,
            "min_child_samples": min_leaf,
            "lambda_l2": lam,
            "lambda_l1": 1.0,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "seed": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        booster = lgb.train(lgb_params, dtrain, num_boost_round=n_estimators)
        imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        return export_lightgbm_booster(booster), imp
    gb = PureNumpyGBDT().fit(
        X_tr, y_tr, n_estimators=min(n_estimators, 80), max_depth=max_depth, lr=lr,
        min_samples_leaf=min_leaf, l2_lambda=lam, gamma=0.15, subsample=0.75,
        colsample=0.65, sample_weight=sw_tr, seed=42,
    )
    return gb, np.zeros(X_tr.shape[1], dtype=np.float64)


def _fit_xgb_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    max_depth = int(params["max_depth"])
    n_estimators = int(params["n_estimators"])
    lr = float(params["learning_rate"])
    min_leaf = int(params["min_samples_leaf"])
    lam = float(params["l2_reg"])
    if HAS_XGB:
        dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=sw_tr, feature_names=list(FEATURE_NAMES))
        xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "max_depth": max_depth,
            "eta": lr,
            "min_child_weight": max(5.0, min_leaf * 0.2),
            "lambda": lam,
            "alpha": 1.0,
            "gamma": 0.2,
            "subsample": 0.75,
            "colsample_bytree": 0.65,
            "seed": 1337,
            "verbosity": 0,
            "nthread": -1,
        }
        booster = xgb.train(xgb_params, dtrain, num_boost_round=n_estimators)
        scores = booster.get_score(importance_type="gain")
        imp = np.array([float(scores.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float64)
        return export_xgboost_booster(booster, FEATURE_NAMES), imp
    gb = PureNumpyGBDT().fit(
        X_tr, y_tr, n_estimators=min(n_estimators, 80), max_depth=max_depth, lr=lr,
        min_samples_leaf=min_leaf, l2_lambda=lam, gamma=0.20, subsample=0.75,
        colsample=0.65, sample_weight=sw_tr, seed=1337,
    )
    return gb, np.zeros(X_tr.shape[1], dtype=np.float64)


def _fit_lgbm_reg_model(
    X_tr: np.ndarray,
    r_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    max_depth = int(params["max_depth"])
    n_estimators = int(params["n_estimators"])
    lr = float(params["learning_rate"])
    min_leaf = int(params["min_samples_leaf"])
    lam = float(params["l2_reg"])
    if HAS_LGBM:
        dtrain = lgb.Dataset(X_tr, label=r_tr, weight=sw_tr, free_raw_data=False)
        lgb_params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "max_depth": max_depth,
            "num_leaves": max(4, min(31, (2 ** max_depth) - 1)),
            "learning_rate": lr,
            "min_child_samples": min_leaf,
            "lambda_l2": lam,
            "lambda_l1": 1.0,
            "subsample": 0.75,
            "subsample_freq": 1,
            "colsample_bytree": 0.65,
            "seed": 42,
            "verbose": -1,
            "n_jobs": -1,
        }
        booster = lgb.train(lgb_params, dtrain, num_boost_round=n_estimators)
        imp = np.asarray(booster.feature_importance(importance_type="gain"), dtype=np.float64)
        return export_lightgbm_booster(booster), imp
    lin = PureNumpyLinear().fit(X_tr, r_tr, sample_weight=sw_tr, l2_reg=max(lam, 100.0))
    return PureNumpyGBDT(trees=[0.0], base_logit=lin.bias, lr=1.0, split_op="<=", family="linear_fallback"), np.abs(lin.weights)


def _fit_xgb_reg_model(
    X_tr: np.ndarray,
    r_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    max_depth = int(params["max_depth"])
    n_estimators = int(params["n_estimators"])
    lr = float(params["learning_rate"])
    min_leaf = int(params["min_samples_leaf"])
    lam = float(params["l2_reg"])
    if HAS_XGB:
        dtrain = xgb.DMatrix(X_tr, label=r_tr, weight=sw_tr, feature_names=list(FEATURE_NAMES))
        xgb_params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": "hist",
            "max_depth": max_depth,
            "eta": lr,
            "min_child_weight": max(5.0, min_leaf * 0.2),
            "lambda": lam,
            "alpha": 1.0,
            "gamma": 0.2,
            "subsample": 0.75,
            "colsample_bytree": 0.65,
            "seed": 1337,
            "verbosity": 0,
            "nthread": -1,
        }
        booster = xgb.train(xgb_params, dtrain, num_boost_round=n_estimators)
        scores = booster.get_score(importance_type="gain")
        imp = np.array([float(scores.get(name, 0.0)) for name in FEATURE_NAMES], dtype=np.float64)
        return export_xgboost_booster(booster, FEATURE_NAMES, is_regression=True), imp
    lin = PureNumpyLinear().fit(X_tr, r_tr, sample_weight=sw_tr, l2_reg=max(lam, 100.0))
    return PureNumpyGBDT(trees=[0.0], base_logit=lin.bias, lr=1.0, split_op="<", family="linear_fallback"), np.abs(lin.weights)


def _compute_top_features(
    lr_weights: np.ndarray,
    lgbm_imp: np.ndarray,
    xgb_imp: np.ndarray,
    w_lr: float,
    w_lgbm: float,
    w_xgb: float,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    def _norm(arr: np.ndarray) -> np.ndarray:
        a = np.abs(np.asarray(arr, dtype=np.float64))
        s = float(a.sum())
        return a / s if s > 1e-12 else np.zeros_like(a)

    combined = w_lr * _norm(lr_weights) + w_lgbm * _norm(lgbm_imp) + w_xgb * _norm(xgb_imp)
    if combined.sum() <= 1e-12:
        combined = _norm(lr_weights)
    order = np.argsort(combined)[::-1][:top_k]
    return [
        {
            "name": FEATURE_NAMES[int(idx)],
            "importance": round(float(combined[int(idx)] * 100.0), 2),
            "lr_coef": round(float(lr_weights[int(idx)]), 4),
        }
        for idx in order
    ]


def _load_champion_eval_model(
    models_dir: Path,
    reg: dict[str, Any],
) -> tuple[MLMetaRanker | None, int | None]:
    """Load ONLY the active post-fix (schema >= 5) Champion's DEV-only `eval_weights.json`."""
    active = reg.get("active_version")
    if not active:
        return None, None
    entry = next((v for v in reg.get("versions", []) if v.get("version") == active), None)
    if not entry or entry.get("legacy", False) or int(entry.get("schema_version", 0)) < 5:
        return None, None
    eval_path = models_dir / str(active) / "eval_weights.json"
    if not eval_path.exists():
        return None, None
    m = MLMetaRanker.load(eval_path)
    t_end = entry.get("train_end_ts")
    return (m if m.loaded else None), (int(t_end) if t_end is not None else None)


def _load_champion_tuning(champion_model: MLMetaRanker | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if champion_model is not None and champion_model.loaded and champion_model.metadata:
        m = champion_model.metadata
        for k in ("l2_reg", "max_depth", "n_estimators", "min_samples_leaf", "learning_rate", "eval_threshold"):
            if k in m and isinstance(m[k], (int, float)):
                out[k] = m[k]
        out["lr_weight"] = champion_model.lr_weight
        out["gbdt_weight"] = champion_model.gbdt_weight
        out["xgb_weight"] = champion_model.xgb_weight
    return out


def format_retrain_digest(manifest: dict[str, Any]) -> str:
    promoted = bool(manifest.get("promoted", False))
    underperf = bool(manifest.get("ml_underperforming_rules", False))
    if manifest.get("dry_run"):
        verdict = "🧪 <b>DRY-RUN RESEARCH — LIVE CHAMPION UNCHANGED</b>"
    elif promoted:
        verdict = "✅ <b>NEW CHAMPION PROMOTED</b>"
    else:
        verdict = "🛡️ <b>CHAMPION RETAINED (Anti-Rot Gate)</b>"
    active_ver = html.escape(str(manifest.get("version") or manifest.get("active_version") or "bootstrap"))
    active_model = html.escape(str(manifest.get("active_model_label") or manifest.get("active_model") or "LGB+XGB"))
    ds = manifest.get("dataset") or {}
    d_min = str(ds.get("date_min") or "N/A")[:10]
    d_max = str(ds.get("date_max") or "N/A")[:10]
    n_sym = int(ds.get("symbols_synced", 0))
    n_candles = int(ds.get("total_candles", 0))
    n_new = int(ds.get("new_candles", 0))
    n_fr = int(ds.get("total_funding_rows", 0))
    n_gaps = int(ds.get("total_gaps", 0))

    cp = manifest.get("champion_oos_metrics") or {}
    ch = manifest.get("challenger_oos_metrics") or {}
    rb_m = manifest.get("rules_baseline_oos_metrics") or {}
    psi = manifest.get("psi") or {}
    macro = manifest.get("macro_regime") or {}
    top_feats = (manifest.get("top_features") or [])[:3]
    families = "+".join(manifest.get("model_families") or ["Lin", "LGB", "XGB", "MLP", "TCN"])

    def _row(label: str, cv: str, hv: str) -> str:
        return f"{label:<9s} {cv:>8s}  {hv:>8s}"

    table = "\n".join(
        [
            "Metric       Champ    Chall",
            "───────────────────────────",
            _row("Sharpe", f"{float(cp.get('sharpe', 0.0)):.2f}" if cp else "N/A", f"{float(ch.get('sharpe', 0.0)):.2f}"),
            _row("PF", f"{float(cp.get('profit_factor', 0.0)):.2f}" if cp else "N/A", f"{float(ch.get('profit_factor', 0.0)):.2f}"),
            _row("Fill wins", *[f"{m['filled_win_rate_pct']:.1f}%" if finite_real(m.get('filled_win_rate_pct')) else "N/A" for m in (cp, ch)]),
            _row("R/fill", *[f"{m['avg_r_per_filled']:+.3f}" if finite_real(m.get('avg_r_per_filled')) else "N/A" for m in (cp, ch)]),
            _row("Return", *[f"{m['portfolio_return_pct']:+.2f}%" if finite_real(m.get('portfolio_return_pct')) else "N/A" for m in (cp, ch)]),
            _row("Stress", *[f"{m['stress_return_pct']:+.2f}%" if finite_real(m.get('stress_return_pct')) else "N/A" for m in (cp, ch)]),
            _row("Stress DD", *[f"{m['stress_dd_pct']:.2f}%" if finite_real(m.get('stress_dd_pct')) else "N/A" for m in (cp, ch)]),
            _row("Max DD", f"{float(cp.get('portfolio_max_dd_pct', cp.get('max_dd_pct', 0.0))):.1f}%" if cp else "N/A", f"{float(ch.get('portfolio_max_dd_pct', ch.get('max_dd_pct', 0.0))):.1f}%"),
            _row("Fills", *[str(m.get("filled_trades", "N/A")) for m in (cp, ch)]),
        ]
    )

    ho_board = manifest.get("model_holdout_scoreboard") or {}
    ho_block = ""
    if ho_board:
        b_lines = ["Model R/fill  PF   DD% Fills", "────────────────────────────"]
        for k in ("linear", "lgbm", "xgb", "mlp", "tcn", "ensemble", "rules_only"):
            if k not in ho_board:
                continue
            m = ho_board[k]
            lbl = "Rules" if k == "rules_only" else MODEL_DISPLAY_NAMES.get(k, k[:5])
            dd_v = float(m.get("portfolio_max_dd_pct", m.get("max_dd_pct", 0.0)))
            b_lines.append(
                f"{lbl:<5s} {float(m.get('avg_r_per_filled') or 0):+.3f} {float(m.get('profit_factor', 0.0)):4.2f} "
                f"{dd_v:5.1f} {int(m.get('filled_trades', 0)):4d}" if m.get("filled_trades")
                else f"{lbl:<5s}      —    —     —    0"
            )
        ho_block = "<b>Holdout Model Scoreboard</b>\n<pre>" + html.escape("\n".join(b_lines)) + "</pre>\n"

    sh_board = manifest.get("live_shadow_scoreboard") or {}
    sh_block = ""
    if sh_board:
        s_lines = ["Live/Shd  Tk/Sc  WR%  AvgR   TotR  r"]
        s_lines.append("────────────────────────────────────")
        for k in ("live", "linear", "lgbm", "xgb", "mlp", "tcn", "ensemble", "rules_all", "rule_vetoed"):
            if k not in sh_board:
                continue
            m = sh_board[k]
            lbl = {"live": "LIVE", "rules_all": "RULES", "rule_vetoed": "VETOED"}.get(k, MODEL_DISPLAY_NAMES.get(k, k[:6]))
            corr = m.get("corr_r")
            c_txt = f"{float(corr):+.2f}" if isinstance(corr, (int, float)) else " -- "
            s_lines.append(
                f"{lbl:<8s} {int(m.get('taken_n', 0)):2d}/{int(m.get('scored_n', 0)):<2d} "
                f"{float(m.get('win_rate_pct', 0.0)):4.0f} {float(m.get('avg_r', 0.0)):+.2f} "
                f"{float(m.get('total_r', 0.0)):+5.1f} {c_txt}"
            )
        sh_block = "<b>Live Shadow Scoreboard</b>\n<pre>" + html.escape("\n".join(s_lines)) + "</pre>\n"

    tf_ho = (manifest.get("challenger_breakdowns") or {}).get("by_timeframe") or {}
    tf_live = manifest.get("live_timeframe_breakdown") or {}
    tf_block = ""
    if tf_ho:
        t_lines = ["TF(HO)   N   WR%  AvgR   PF", "───────────────────────────"]
        for tk in ("1h", "4h", "1h+4h"):
            if tk not in tf_ho:
                continue
            tm = tf_ho[tk]
            lbl = tk.upper()
            t_lines.append(
                f"{lbl:<6s} {int(tm.get('n', tm.get('trades', 0))):4d} "
                f"{float(tm.get('win_rate_pct', 0.0)):4.1f}% {float(tm.get('avg_r', 0.0)):+.3f} "
                f"{float(tm.get('profit_factor', 0.0)):4.2f}"
            )
        if len(t_lines) > 2:
            tf_block += "<b>Timeframe Breakdown (Holdout)</b>\n<pre>" + html.escape("\n".join(t_lines)) + "</pre>\n"
    if tf_live:
        lt_lines = ["TF(Lv)   N   WR%  AvgR  TotR", "────────────────────────────"]
        for tk in ("1h", "4h", "1h+4h", "combined"):
            if tk not in tf_live:
                continue
            tm = tf_live[tk]
            lbl = "ALL" if tk == "combined" else tk.upper()
            lt_lines.append(
                f"{lbl:<6s} {int(tm.get('trades', 0)):4d} "
                f"{float(tm.get('win_rate_pct', 0.0)):4.0f}% {float(tm.get('avg_r', 0.0)):+.2f} "
                f"{float(tm.get('total_r', 0.0)):+5.1f}"
            )
        if len(lt_lines) > 2:
            tf_block += "<b>Timeframe Breakdown (Live)</b>\n<pre>" + html.escape("\n".join(lt_lines)) + "</pre>\n"

    rules_line = (
        f"Rules base: PF <code>{float(rb_m.get('profit_factor', 0.0)):.2f}</code> · "
        f"AvgR <code>{float(rb_m.get('avg_r', 0.0)):+.3f}</code> · "
        f"N=<code>{int(rb_m.get('trades', 0))}</code>\n"
        if rb_m
        else ""
    )
    underperf_line = (
        "⚠️ <b>ML UNDERPERFORMING RULES BASELINE</b> · Review the shadow scoreboard.\n"
        if underperf
        else ""
    )
    shadow_gate_line = (
        f"Shadow gate: <code>{html.escape(str(manifest.get('shadow_gate_status')))}</code>\n"
        if manifest.get("shadow_gate_status")
        else ""
    )
    shadow_ref_line = "🪞 Shadow-only models refreshed (live Champion untouched)\n" if manifest.get("shadow_models_refreshed") else ""
    feat_line = ", ".join(
        f"<code>{html.escape(str(f['name']))}</code> ({float(f['importance']):.1f}%)"
        for f in top_feats
    ) or "N/A"
    regime_str = html.escape(
        f"{macro.get('regime', 'UNKNOWN')} · EMA {macro.get('ema_alignment', 'N/A')} · "
        f"ADX {macro.get('adx', 'N/A')} · Vol {macro.get('vol_ratio', 'N/A')}x"
    )
    reasons = manifest.get("gate_reasons") or []
    reason_block = ""
    if not promoted and reasons:
        esc = "\n".join(f"• {html.escape(str(r))}" for r in reasons[:4])
        reason_block = f"\n<b>Gate Rejections</b>\n{esc}\n"
    clamps = manifest.get("clamp_notes") or []
    clamp_line = f"🔒 Drift-clamped: <code>{len(clamps)}</code> param(s)\n" if clamps else ""
    rb = manifest.get("rollback_event")
    rb_block = ""
    if rb:
        rb_block = (
            f"\n⚠️ <b>Auto-Rollback:</b> <code>{html.escape(str(rb['from_version']))}</code> → "
            f"<code>{html.escape(str(rb['to_version']))}</code> (Live DD {float(rb['live_max_dd_r']):.1f}R)\n"
        )

    return (
        f"{verdict}\n"
        f"{underperf_line}"
        f"<code>{active_ver}</code> · Active <b>{active_model}</b> · {html.escape(families)} · "
        f"Half-life <code>{float(manifest.get('half_life_days', DEFAULT_HALF_LIFE_DAYS)):.0f}d</code>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🗄️ <b>Spot Lake:</b> <code>{n_sym}</code> pairs · <code>{n_candles:,}</code> bars (+{n_new:,})\n"
        f"   Funding <code>{n_fr:,}</code> · Gaps <code>{n_gaps}</code> · <code>{d_min}→{d_max}</code>\n\n"
        f"<pre>{html.escape(table)}</pre>\n"
        f"<i>51% win target · 12% drawdown cap · stress adds 0.05R per fill</i>\n"
        f"{rules_line}{ho_block}{tf_block}{sh_block}"
        f"📉 PSI pred <code>{(format(psi['pred_psi'], '.3f') if psi.get('pred_psi') is not None else 'N/A')}</code> · "
        f"feat <code>{(format(psi['mean_feature_psi'], '.3f') if psi.get('mean_feature_psi') is not None else 'N/A')}</code> · "
        f"WF+ <code>{float(manifest.get('wf_positive_frac', 0.0)) * 100:.0f}%</code>\n"
        f"{shadow_gate_line}{shadow_ref_line}{clamp_line}{reason_block}{rb_block}"
        f"🧭 <b>Macro:</b> {regime_str}\n"
        f"🏆 <b>Top Features:</b> {feat_line}"
    )


def _send_digest_if_configured(html_msg: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        logger.info("Telegram credentials unset; skipping digest send.")
        return False
    from signal_bot import send_telegram_alert

    return send_telegram_alert(token, chat_id, html_msg)


def load_spot_lake_and_build_records(
    lake_dir: Path = DEFAULT_LAKE_DIR,
    symbols: list[str] | None = None,
    years: int = LOOKBACK_YEARS,
    sync_lake: bool = False,
    use_rest_tail: bool = True,
    **builder_kwargs: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    sym_list = [s.upper() for s in (symbols or TRAIN_SYMBOLS)]
    lake = BinanceVisionDataLake(
        lake_dir=lake_dir,
        symbols=sym_list,
        timeframes=("1h", "4h"),
        lookback_years=years,
        use_rest_tail=use_rest_tail,
        market="spot",
    )
    lake_manifest = lake.sync() if sync_lake else lake.load_manifest()

    data: dict[tuple[str, str], pd.DataFrame] = {}
    dfs_1d: dict[str, pd.DataFrame] = {}
    funding_map: dict[str, pd.DataFrame] = {}
    for s in sym_list:
        for tf in (*TIMEFRAMES, "4h"):
            if (s, tf) in data:
                continue
            df = lake.load_klines(s, tf)
            if df is not None and not df.empty:
                data[(s, tf)] = df
        if (s, "4h") in data:
            dfs_1d[s] = resample_closed_1d_from_4h(data[(s, "4h")], assume_closed=True)
        fdf = lake.load_funding(s)
        if fdf is not None and not fdf.empty:
            funding_map[s] = fdf

    if not data:
        raise RuntimeError(f"No Spot Parquet klines found in {lake_dir}/spot_klines. Run data_lake.py --market spot first.")

    breadth_df = _build_breadth_series(data, sym_list)
    btc_4h = data.get(("BTCUSDT", "4h"))
    btc_1d = dfs_1d.get("BTCUSDT")
    btc_ret_map = {tf: _build_btc_returns(data.get(("BTCUSDT", tf))) for tf in TIMEFRAMES}
    macro_regime = MarketRegimeDetector().snapshot(btc_4h) if btc_4h is not None and len(btc_4h) >= 50 else {"regime": "UNKNOWN"}

    all_records: list[dict[str, Any]] = []
    for s in sym_list:
        fdf = funding_map.get(s)
        for tf in TIMEFRAMES:
            df = data.get((s, tf))
            if df is None:
                continue
            htf = dfs_1d.get(s) if tf == "4h" else data.get((s, "4h"))
            btc_ref = btc_1d if tf == "4h" else btc_4h
            all_records.extend(
                build_dataset_for_pair(
                    s, tf, df, htf, btc_ref, btc_ret_map.get(tf), breadth_df, funding_df=fdf, **builder_kwargs
                )
            )
    all_records.sort(key=lambda rec: (rec["entry_ts"], 0 if rec.get("tf") == "1h" else 1, rec["symbol"]))

    loaded_syms = sorted({s for s, _ in data})
    loaded_candles = sum(len(df_k) for df_k in data.values())
    loaded_fr = sum(len(fd) for fd in funding_map.values())
    ds_summary = {
        "market": "spot",
        "symbols_synced": len(loaded_syms),
        "total_candles": int(lake_manifest.get("total_candles") or loaded_candles),
        "new_candles": int(lake_manifest.get("new_candles", 0)),
        "total_funding_rows": int(lake_manifest.get("total_funding_rows") or loaded_fr),
        "total_gaps": int(lake_manifest.get("total_gaps", 0)),
        "date_min": lake_manifest.get("date_min") or min(df_k["timestamp"].iloc[0].isoformat() for df_k in data.values()),
        "date_max": lake_manifest.get("date_max") or max(df_k["timestamp"].iloc[-1].isoformat() for df_k in data.values()),
    }
    return all_records, ds_summary, macro_regime


def _refresh_shadow_only_slots(
    root_weights_path: Path,
    trained_models: dict[str, Any],
    trained_thresholds: dict[str, float],
) -> bool:
    """Refresh non-calling shadow model slots inside active `ml_weights.json`.

    Never modifies the Champion's live models, weights, threshold, version, or `ml_enabled`.
    """
    if not root_weights_path.exists():
        return False
    cur = MLMetaRanker.load(root_weights_path)
    if not cur.loaded:
        return False
    calling: set[str] = set()
    if cur.active_model_name in BASE_MODEL_ORDER:
        calling.add(cur.active_model_name)
    for k, w in cur.ensemble_weights.items():
        if float(w) > 0.0:
            calling.add(k)
    if not cur.is_regression:
        if cur.lr_weight > 0.0:
            calling.add("linear")
        if cur.gbdt_weight > 0.0:
            calling.add("lgbm")
        if cur.xgb_weight > 0.0:
            calling.add("xgb")

    changed = False
    slot_attr = {"linear": "linear_model", "lgbm": "gbdt", "xgb": "xgb", "mlp": "mlp", "tcn": "tcn"}
    for mname in BASE_MODEL_ORDER:
        if mname in calling or mname not in trained_models:
            continue
        setattr(cur, slot_attr[mname], trained_models[mname])
        if mname in trained_thresholds:
            cur.model_thresholds[mname] = round(float(trained_thresholds[mname]), 5)
        changed = True
    if not changed:
        return False
    meta = dict(cur.metadata)
    meta["shadow_updated_at"] = datetime.now(timezone.utc).isoformat()
    meta["model_thresholds"] = {k: round(float(v), 5) for k, v in cur.model_thresholds.items()}
    cur.save(root_weights_path, metadata=meta)
    return True


def _policy_holdout(model, records, features, lake, policy=LIVE_POLICY):
    """Apply the frozen entry gates before sizing. A zero mask always fails MIN_ENTRY_R."""
    from guard2_review import enrich, guard_decisions
    from guard2 import TYPES
    from production_policy import estimate_mae
    from signal_bot import entry_grade
    version, _, fingerprint = POLICIES[policy]
    if model.metadata.get("ml_enabled") is not True or model.metadata.get("model_version") != version:
        raise ValueError("Unverified policy benchmark")
    scores = np.asarray(model.xgb.predict_raw_batch(features), dtype=float).copy()
    if scores.shape != (len(records),) or not np.isfinite(scores).all():
        raise ValueError("Invalid frozen entry scores")
    if policy == MAE_POLICY:
        if model.challenger is None:
            raise ValueError("Missing paired Guard snapshot")
        enrich(records, lake)
    legacy = scores.copy() if policy == MAE_POLICY else None
    missing = 0
    for i, row in enumerate(records):
        if not entry_grade(row["score"]) or scores[i] < MIN_ENTRY_R:
            scores[i] = 0.
            if legacy is not None:
                legacy[i] = 0.
            continue
        if policy == MAE_POLICY:
            old, keep, estimates = guard_decisions(row, model.challenger, model.excursion)
            missing += int(row["setup"] in TYPES and estimates is None)
            if not old:
                legacy[i] = 0.
        elif policy == LEGACY_POLICY:
            estimate = estimate_mae(model.excursion, row["feat"]) if row["setup"] in TYPES else None
            keep = mae_pass(row["setup"], estimate)
        else:
            keep = True
        if not keep:
            scores[i] = 0.
    return ("mae" if policy in GUARDS else "xgb", fingerprint, MIN_ENTRY_R), scores, legacy, missing


def train_and_validate(
    *,
    years: int = LOOKBACK_YEARS,
    lake_dir: Path = DEFAULT_LAKE_DIR,
    save_path: Path = WEIGHTS_PATH,
    models_dir: Path = MODELS_DIR,
    symbols: list[str] | None = None,
    sync_lake: bool = True,
    use_rest_tail: bool = True,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    max_param_shift: float = MAX_PARAM_REL_SHIFT,
    gate_config: GateConfig | None = None,
    dry_run: bool = False,
    send_telegram: bool = False,
    state_path: Path = BASE_DIR / "signal_state.json",
    force_fresh_bootstrap: bool = False,
) -> dict[str, Any]:
    sym_list = [s.upper() for s in (symbols or TRAIN_SYMBOLS)]

    # A frozen scanner policy cannot be replaced by a registry write, even
    # if a manual research dispatch omitted --dry-run.
    pinned = LIVE_POLICY in POLICIES
    if pinned:
        dry_run = True
    rollback_event = None
    if not dry_run:
        rollback_event = check_live_drawdown_rollback(
            state_path=state_path,
            models_dir=models_dir,
            root_weights_path=save_path,
            root_best_config_path=None,
        )

    # Load live & shadow outcome scoreboard before evaluating Challenger
    live_shadow_board: dict[str, dict[str, Any]] = {}
    st_raw: dict[str, Any] = {}
    live_tf_board: dict[str, dict[str, Any]] = {}
    if state_path.exists():
        try:
            st_raw = target_cohort(json.loads(state_path.read_text(encoding="utf-8")), LIVE_TP1_R)
            if pinned:
                version, _, identity = POLICIES[LIVE_POLICY]
                slot = "mae" if LIVE_POLICY in GUARDS else "xgb"
                for key in ("__ledger__", "__shadow_ledger__"):
                    st_raw[key] = [row for row in st_raw[key] if row.get("model_version") == version
                                   and isinstance(row.get("model_fingerprints"), dict)
                                   and row["model_fingerprints"].get(slot) == identity]
            live_shadow_board = compute_live_shadow_scoreboard(st_raw)
            live_tf_board = compute_live_timeframe_breakdown(st_raw)
        except Exception as exc:
            logger.warning("Could not load signal_state shadow scoreboard: %s", exc)

    all_records, ds_summary, macro_regime = load_spot_lake_and_build_records(
        lake_dir=lake_dir,
        symbols=sym_list,
        years=years,
        sync_lake=sync_lake,
        use_rest_tail=use_rest_tail,
        apply_live_filters=True,
        include_retests=LIVE_POLICY in GUARDS, tp1_r=LIVE_TP1_R,
    )
    if len(all_records) < 120:
        raise RuntimeError(f"Insufficient training samples ({len(all_records)}) from Spot lake.")

    X = np.array([rec["feat"] for rec in all_records], dtype=np.float64)
    S = np.array([rec["seq"] for rec in all_records], dtype=np.float64)
    r = np.array([rec["r"] for rec in all_records], dtype=np.float64)
    entry_ts = np.array([rec["entry_ts"] for rec in all_records], dtype=np.int64)
    exit_ts = np.array([rec["exit_ts"] for rec in all_records], dtype=np.int64)
    syms_all = np.array([rec["symbol"] for rec in all_records])

    # Strict chronological split: DEV (75%) | 192h (8d) embargo when 4h active | UNTOUCHED FINAL HOLDOUT (25%)
    embargo_h = 192 if "4h" in TIMEFRAMES else 48
    embargo_ns = embargo_h * 3_600 * 1_000_000_000
    split_oos = int(len(X) * 0.75)
    holdout_start_ts = int(entry_ts[split_oos])
    dev_mask = (np.arange(len(X)) < split_oos) & (exit_ts < holdout_start_ts - embargo_ns)
    dev_indices = np.where(dev_mask)[0]
    train_end_ts = int(exit_ts[dev_indices].max())

    X_dev, S_dev, r_dev = X[dev_indices], S[dev_indices], r[dev_indices]
    et_dev, xt_dev = entry_ts[dev_indices], exit_ts[dev_indices]
    sym_dev = syms_all[dev_indices]

    # Check active post-fix Champion's DEV-only eval model for uncontaminated comparison
    reg_before = load_registry(models_dir / "registry.json")
    champ_eval_model, champ_train_end_ts = (None, None) if force_fresh_bootstrap else _load_champion_eval_model(models_dir, reg_before)
    eval_cutoff_ts = max(holdout_start_ts, (champ_train_end_ts + embargo_ns) if champ_train_end_ts else holdout_start_ts)
    policy_model = select_model(MLMetaRanker.load(save_path)) if pinned else None
    if pinned:
        if policy_model.metadata.get("ml_enabled") is not True or champ_eval_model is None:
            raise ValueError("Unverified frozen incumbent")
        evaluation = champ_eval_model.model_fingerprints()
        if evaluation.get("xgb") != XGB_FP or evaluation.get("ensemble") != CONTROL_FP or not champ_train_end_ts:
            raise ValueError("Registered snapshot differs from pinned scorer")
        if LIVE_POLICY == MAE_POLICY:
            eval_cutoff_ts = max(eval_cutoff_ts, policy_model.excursion["cal_end"] + embargo_ns + 1)
    te_mask = entry_ts >= eval_cutoff_ts
    te_indices = np.where(te_mask)[0]
    if len(te_indices) < 50:
        raise RuntimeError("Insufficient paired holdout after Champion embargo. Retain incumbent.")

    X_te = X[te_indices]
    S_te = S[te_indices]
    te_records = [all_records[int(k)] for k in te_indices]

    cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=4, embargo_ns=embargo_ns)
    if not cv_folds:
        cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=2, embargo_ns=embargo_ns)
    if len(cv_folds) < 2:
        raise RuntimeError("Insufficient purged walk-forward folds. Retain incumbent.")

    champ_tuning = _load_champion_tuning(champ_eval_model)
    # Uniqueness and time decay depend on the training window, not the hyperparameters.
    # Cache only within this run and never include validation rows in the weights.
    fold_weights = [
        compute_sample_weights(et_dev[tr], xt_dev[tr], sym_dev[tr], half_life_days=half_life_days)
        for tr, _ in cv_folds
    ]

    # 1. Tune regularized Ridge & tree depth strictly inside DEV purged walk-forward CV (Net-R MSE)
    best_l2, best_lin_rmse = 500.0, float("inf")
    for reg_val in (250.0, 500.0, 1000.0):
        rmses = []
        for f_id, (tr_idx, va_idx) in enumerate(cv_folds):
            sw = fold_weights[f_id].copy()
            m = PureNumpyLinear().fit(X_dev[tr_idx], r_dev[tr_idx], sample_weight=sw, l2_reg=reg_val)
            rmses.append(float(np.sqrt(np.mean((r_dev[va_idx] - m.predict_raw_batch(X_dev[va_idx])) ** 2))))
        mr = float(np.mean(rmses))
        if mr < best_lin_rmse:
            best_lin_rmse, best_l2 = mr, reg_val

    tree_grid = [
        {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.035, "min_samples_leaf": 120, "l2_reg": 60.0},
        {"max_depth": 3, "n_estimators": 90, "learning_rate": 0.03, "min_samples_leaf": 150, "l2_reg": 90.0},
    ]
    best_tree_cfg, best_gb_rmse = tree_grid[0], float("inf")
    for cfg in tree_grid:
        rmses = []
        for f_id, (tr_idx, va_idx) in enumerate(cv_folds):
            sw = fold_weights[f_id].copy()
            gb, _ = _fit_lgbm_reg_model(X_dev[tr_idx], r_dev[tr_idx], sw, cfg)
            rmses.append(float(np.sqrt(np.mean((r_dev[va_idx] - gb.predict_raw_batch(X_dev[va_idx])) ** 2))))
        mr = float(np.mean(rmses))
        if mr < best_gb_rmse:
            best_gb_rmse, best_tree_cfg = mr, dict(cfg)

    raw_cand_params: dict[str, Any] = {
        "l2_reg": best_l2,
        "max_depth": best_tree_cfg["max_depth"],
        "n_estimators": best_tree_cfg["n_estimators"],
        "learning_rate": best_tree_cfg["learning_rate"],
        "min_samples_leaf": best_tree_cfg["min_samples_leaf"],
    }
    clamped_params, clamp_notes = clamp_parameters(raw_cand_params, champ_tuning, max_rel_shift=max_param_shift)
    tree_params_clamped = {
        "max_depth": clamped_params["max_depth"],
        "n_estimators": clamped_params["n_estimators"],
        "learning_rate": clamped_params["learning_rate"],
        "min_samples_leaf": clamped_params["min_samples_leaf"],
        "l2_reg": max(40.0, float(best_tree_cfg["l2_reg"])),
    }

    # 2. Out-of-fold purged CV predictions for ALL 5 model families (strictly Net-R)
    oof: dict[str, list[np.ndarray]] = {k: [] for k in BASE_MODEL_ORDER}
    oof_r_list, oof_fid_list = [], []
    for f_id, (tr_idx, va_idx) in enumerate(cv_folds):
        sw = fold_weights[f_id]
        es = max(10, int(len(tr_idx) * 0.85))
        oof["linear"].append(PureNumpyLinear().fit(X_dev[tr_idx], r_dev[tr_idx], sample_weight=sw, l2_reg=float(clamped_params["l2_reg"])).predict_raw_batch(X_dev[va_idx]))
        m_lgb, _ = _fit_lgbm_reg_model(X_dev[tr_idx], r_dev[tr_idx], sw, tree_params_clamped)
        m_xgb, _ = _fit_xgb_reg_model(X_dev[tr_idx], r_dev[tr_idx], sw, tree_params_clamped)
        oof["lgbm"].append(m_lgb.predict_raw_batch(X_dev[va_idx]))
        oof["xgb"].append(m_xgb.predict_raw_batch(X_dev[va_idx]))
        oof["mlp"].append(
            PureNumpyMLP().fit(
                X_dev[tr_idx[:es]], r_dev[tr_idx[:es]],
                X_val=X_dev[tr_idx[es:]], y_val=r_dev[tr_idx[es:]],
                sample_weight=sw[:es], epochs=45, weight_decay=0.12, seed=42 + f_id,
            ).predict_raw_batch(X_dev[va_idx])
        )
        oof["tcn"].append(
            PureNumpyTCN().fit(
                S_dev[tr_idx[:es]], r_dev[tr_idx[:es]],
                S_val=S_dev[tr_idx[es:]], y_val=r_dev[tr_idx[es:]],
                sample_weight=sw[:es], epochs=35, weight_decay=0.12, seed=101 + f_id,
            ).predict_raw_batch(S_dev[va_idx])
        )
        oof_r_list.append(r_dev[va_idx])
        oof_fid_list.append(np.full(len(va_idx), f_id, dtype=np.int32))

    cv_preds: dict[str, np.ndarray] = {k: np.concatenate(oof[k]) for k in BASE_MODEL_ORDER}
    r_cv = np.concatenate(oof_r_list)
    fid_cv = np.concatenate(oof_fid_list)

    # Select best single model or ensemble STRICTLY on DEV purged CV (zero holdout peeking!)
    best_cand_name = "ens_lgb_xgb"
    best_cand_score = (-999.0, -999.0)
    cand_cv_summary: dict[str, dict[str, float]] = {}
    for cname, bw in DEFAULT_CANDIDATE_BLENDS.items():
        p_c = sum(w * cv_preds[k] for k, w in bw.items())
        q50 = max(MIN_ENTRY_R, float(np.quantile(p_c, 0.50)))
        sel = np.isfinite(p_c) & (p_c >= q50)
        cv_avg = float(np.mean(r_cv[sel])) if sel.sum() >= 10 else -999.0
        cv_rmse = float(np.sqrt(np.mean((r_cv - p_c) ** 2)))
        cand_cv_summary[cname] = {"q50": q50, "cv_avg_r": round(cv_avg, 4), "cv_rmse": round(cv_rmse, 4)}
        rank_tuple = (cv_avg, -cv_rmse)
        if rank_tuple > best_cand_score:
            best_cand_score = rank_tuple
            best_cand_name = cname

    chosen_weights = dict(DEFAULT_CANDIDATE_BLENDS[best_cand_name])
    active_model_name = best_cand_name if best_cand_name in BASE_MODEL_ORDER else "ensemble"
    p_cv_win = sum(w * cv_preds[k] for k, w in chosen_weights.items())
    eval_th = max(MIN_ENTRY_R, round(float(np.quantile(p_cv_win, 0.50)), 5))
    model_thresholds = {k: max(MIN_ENTRY_R, round(float(np.quantile(cv_preds[k], 0.50)), 5)) for k in BASE_MODEL_ORDER}
    model_thresholds["ensemble"] = eval_th
    clamped_params["eval_threshold"] = eval_th
    clamped_params["active_model"] = active_model_name

    # Walk-forward fold stability across DEV folds
    fold_pos_flags = []
    for f_id in range(len(cv_folds)):
        fm = fid_cv == f_id
        sel = fm & np.isfinite(p_cv_win) & (p_cv_win >= eval_th)
        if fm.sum() > 0:
            fold_pos_flags.append(bool(sel.sum() >= 5 and float(np.mean(r_cv[sel])) > 0.0))
    wf_pos_frac = float(np.mean(fold_pos_flags)) if fold_pos_flags else 0.0
    cv_win_rmse = float(np.sqrt(np.mean((r_cv - p_cv_win) ** 2)))

    # 3. Fit ALL 5 DEV-only base models (NEVER touches holdout!)
    sw_dev = compute_sample_weights(et_dev, xt_dev, sym_dev, half_life_days=half_life_days)
    es_dev = max(10, int(len(X_dev) * 0.85))
    oos_lin = PureNumpyLinear().fit(X_dev, r_dev, sample_weight=sw_dev, l2_reg=float(clamped_params["l2_reg"]))
    oos_lgb, imp_lgb = _fit_lgbm_reg_model(X_dev, r_dev, sw_dev, tree_params_clamped)
    oos_xgb, imp_xgb = _fit_xgb_reg_model(X_dev, r_dev, sw_dev, tree_params_clamped)
    oos_mlp = PureNumpyMLP().fit(
        X_dev[:es_dev], r_dev[:es_dev],
        X_val=X_dev[es_dev:], y_val=r_dev[es_dev:],
        sample_weight=sw_dev[:es_dev], epochs=55, weight_decay=0.12, seed=42,
    )
    oos_tcn = PureNumpyTCN().fit(
        S_dev[:es_dev], r_dev[:es_dev],
        S_val=S_dev[es_dev:], y_val=r_dev[es_dev:],
        sample_weight=sw_dev[:es_dev], epochs=45, weight_decay=0.12, seed=101,
    )
    trained_map: dict[str, Any] = {
        "linear": oos_lin, "lgbm": oos_lgb, "xgb": oos_xgb, "mlp": oos_mlp, "tcn": oos_tcn,
    }
    oos_challenger = MLMetaRanker(
        gbdt=oos_lgb,
        gbdt_weight=float(chosen_weights.get("lgbm", 0.0)),
        xgb=oos_xgb,
        xgb_weight=float(chosen_weights.get("xgb", 0.0)),
        linear_model=oos_lin,
        mlp=oos_mlp,
        tcn=oos_tcn,
        ensemble_weights=chosen_weights,
        active_model_name=active_model_name,
        model_thresholds=model_thresholds,
        metadata={"task": "regression", "ml_enabled": True},
    )

    # Evaluate the same quantized model that would actually be saved for inference.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "candidate.json"
        oos_challenger.save(tmp)
        oos_challenger = MLMetaRanker.load(tmp)
    if not oos_challenger.is_regression or not oos_challenger.loaded:
        raise RuntimeError("Could not verify exported candidate")

    # 4. Evaluate ALL 5 models + active ensemble + rules baseline on strictly unseen holdout
    rules_port = run_portfolio_simulation(te_records, scores=None, threshold=0.0, enforce_limits=True)
    rules_oos = rules_port["metrics"]
    te_preds_all = oos_challenger.predict_all_models_batch(X_te, S=S_te)
    model_holdout_board: dict[str, dict[str, Any]] = {}
    for mname in BASE_MODEL_ORDER:
        if mname in te_preds_all and mname != active_model_name:
            model_holdout_board[mname] = run_portfolio_simulation(
                te_records, scores=te_preds_all[mname], threshold=model_thresholds[mname], enforce_limits=True
            )["metrics"]
    p_te_ch = te_preds_all[active_model_name]
    stressed = [dict(t, r=t["r"] - .05, y=int(t["r"] > .05)) if t["filled"] else t for t in te_records]
    chall_port = _matched_replay(te_records, p_te_ch, eval_th, stressed)
    challenger_oos = chall_port["metrics"]
    model_holdout_board[active_model_name] = challenger_oos
    model_holdout_board["rules_only"] = rules_oos

    p_dev_ch = oos_challenger.predict_expected_r_batch(X_dev, S=S_dev)
    # Compare distributions generated by the same frozen candidate weights.
    ref_profile = build_reference_profile(X_dev, p_dev_ch)
    dev_tfs = np.asarray([all_records[int(k)]["tf"] for k in dev_indices])
    calling_fp = oos_challenger.model_fingerprints().get(active_model_name, "")
    reference_profiles_by_tf: dict[str, dict[str, Any]] = {}
    for tf in TIMEFRAMES:
        mask_tf = dev_tfs == tf
        if calling_fp and int(mask_tf.sum()) >= 50:
            reference_profiles_by_tf[tf] = {
                "fingerprint": calling_fp,
                "profile": build_reference_profile(X_dev[mask_tf], p_dev_ch[mask_tf]),
            }
    psi_stats = compute_psi_against_profile(ref_profile, X_te, p_te_ch)

    champion_oos: dict[str, Any] | None = None
    incumbent = None
    guard1_metrics, guard_missing, guard_forward = None, None, None
    if pinned:
        lake = BinanceVisionDataLake(lake_dir=lake_dir, market="spot", use_rest_tail=False)
        incumbent, scores, legacy, guard_missing = _policy_holdout(policy_model, te_records, X_te, lake)
        champion_oos = _matched_replay(te_records, scores, MIN_ENTRY_R, stressed)["metrics"]
        if legacy is not None:
            from guard2_shadow import comparison
            guard1_metrics = _matched_replay(te_records, legacy, MIN_ENTRY_R, stressed)["metrics"]
            pair, quality = comparison(st_raw, datetime.now(timezone.utc).timestamp())
            guard_forward = dict(**pair, **quality)
        logger.info("Policy replay | %s | %s | TP1 %.2fR | missing history %d",
                    LIVE_POLICY, incumbent[1][:12], LIVE_TP1_R, guard_missing)
    elif champ_eval_model is not None and champ_train_end_ts and champ_eval_model.is_regression:
        # The registered snapshot must identify today's calling weights and threshold.
        live = MLMetaRanker.load(save_path)
        slot = champ_eval_model.active_model_name
        fp = champ_eval_model.model_fingerprints().get(slot)
        champ_th = champ_eval_model.metadata.get("eval_threshold")
        live_th = live.metadata.get("eval_threshold")
        if (fp and live.active_model_name == slot and live.model_fingerprints().get(slot) == fp
                and finite_real(champ_th) and finite_real(live_th)
                and max(MIN_ENTRY_R, champ_th) == max(MIN_ENTRY_R, live_th)):
            incumbent = (slot, fp, max(MIN_ENTRY_R, champ_th))
            p_te_cp = champ_eval_model.predict_expected_r_batch(X_te, S=S_te)
            champion_oos = _matched_replay(te_records, p_te_cp, incumbent[2], stressed)["metrics"]

    # Standing Preference #1: NEVER disable ML automatically; warn loudly if underperforming rules!
    ml_beats_rules = (
        challenger_oos["trades"] >= 30
        and challenger_oos["avg_r"] > rules_oos["avg_r"]
        and challenger_oos["profit_factor"] >= max(1.0, rules_oos["profit_factor"])
    )

    gcfg = gate_config or GateConfig(
        min_gain_pct=5.0,
        max_dd_degrade_pct=1.0,
        hard_max_dd_pct=12.0,
        min_oos_trades=max(30, min(120, int(len(X_te) * 0.02))),
    )
    exact_shadow_board = paired_shadow_scoreboard(st_raw, incumbent, (active_model_name, calling_fp, eval_th))
    gcfg.require_profit_targets = True
    gcfg.require_exact_shadow = True
    decision: GateDecision = evaluate_promotion_gate(
        champion_metrics=champion_oos,
        challenger_metrics=challenger_oos,
        psi_stats=psi_stats,
        wf_positive_frac=wf_pos_frac,
        config=gcfg,
        shadow_scoreboard=exact_shadow_board,
        candidate_model="candidate",
    )

    top_features = _compute_top_features(
        oos_lin.weights, imp_lgb, imp_xgb,
        float(chosen_weights.get("linear", 0.0)),
        float(chosen_weights.get("lgbm", 0.0)),
        float(chosen_weights.get("xgb", 0.0)),
        top_k=10,
    )
    model_families = [MODEL_DISPLAY_NAMES[k] for k in BASE_MODEL_ORDER]
    active_model_label = oos_challenger.active_components_label()
    retained_label = (
        champ_eval_model.active_components_label()
        if ((dry_run or not decision.promoted) and champ_eval_model is not None)
        else active_model_label
    )
    if pinned:
        retained_label = POLICIES[LIVE_POLICY][1]
    now_dt = datetime.now(timezone.utc)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": "regression",
        "market": "spot",
        "dry_run": bool(dry_run),
        "trained_at": now_dt.isoformat(),
        "train_end_ts": train_end_ts,
        "holdout_start_ts": holdout_start_ts,
        "eval_cutoff_ts": eval_cutoff_ts,
        "promoted": bool(decision.promoted and not dry_run),
        "passed_promotion_checks": bool(decision.promoted),
        "incumbent_fingerprint": incumbent[1] if incumbent else None,
        "ml_enabled": True,  # Standing Preference #1: ML stays ON
        "ml_underperforming_rules": bool(not ml_beats_rules),
        "active_model": incumbent[0] if pinned else active_model_name,
        "active_model_label": retained_label,
        "challenger_model_label": active_model_label,
        "selected_candidate": best_cand_name,
        "ensemble_weights": chosen_weights,
        "model_thresholds": model_thresholds,
        "cv_candidates": cand_cv_summary,
        "shadow_gate_status": decision.shadow_status,
        "shadow_models_refreshed": False,
        "verdict_summary": ("Research checks passed. No promotion." if dry_run and decision.promoted else decision.summary),
        "gate_reasons": decision.reasons,
        "gate_deltas": decision.deltas,
        "active_version": POLICIES[LIVE_POLICY][0] if pinned else reg_before.get("active_version"),
        "incumbent_policy": LIVE_POLICY,
        "tp1_r": LIVE_TP1_R,
        "guard_missing_history": guard_missing,
        "guard1_oos_metrics": guard1_metrics,
        "guard_forward": guard_forward,
        "half_life_days": half_life_days,
        "lookback_years": years,
        "model_families": model_families,
        "total_samples": int(len(X)),
        "dev_samples": int(len(X_dev)),
        "oos_samples": int(len(X_te)),
        "cv_folds": len(cv_folds),
        "cv_ens_rmse": round(cv_win_rmse, 4),
        "wf_positive_frac": round(wf_pos_frac, 3),
        "rules_baseline_oos_metrics": rules_oos,
        "rules_baseline_breakdowns": rules_port["breakdowns"],
        "champion_oos_metrics": champion_oos,
        "challenger_oos_metrics": challenger_oos,
        "challenger_breakdowns": chall_port["breakdowns"],
        "model_holdout_scoreboard": model_holdout_board,
        "timeframes": list(TIMEFRAMES),
        "live_timeframe_breakdown": live_tf_board,
        "live_shadow_scoreboard": live_shadow_board,
        "exact_candidate_shadow_scoreboard": exact_shadow_board,
        "candidate_fingerprint": calling_fp,
        "psi": psi_stats,
        "candidate_reference_profiles_by_tf": reference_profiles_by_tf,
        "clamp_notes": clamp_notes,
        "params": clamped_params,
        "top_features": top_features,
        "macro_regime": macro_regime,
        "dataset": ds_summary,
        "rollback_event": rollback_event,
    }

    logger.info(
        "Spot Multi-Model (%s winner=%s) | DEV=%d HO=%d | "
        "Rules: N=%d AvgR=%+.3fR PF=%.2f DD=%.1f%% | "
        "Chall: N=%d AvgR=%+.3fR PF=%.2f DD=%.1f%% Sh=%.2f | ML_beats_rules=%s | shadow=%s | %s",
        ",".join(model_families), best_cand_name, len(X_dev), len(X_te),
        rules_oos["trades"], rules_oos["avg_r"], rules_oos["profit_factor"], rules_oos.get("portfolio_max_dd_pct", 0.0),
        challenger_oos["trades"], challenger_oos["avg_r"], challenger_oos["profit_factor"], challenger_oos.get("portfolio_max_dd_pct", 0.0), challenger_oos["sharpe"],
        ml_beats_rules, decision.shadow_status, decision.summary,
    )

    if not dry_run:
        eval_meta = {
            "version": SCHEMA_VERSION,
            "task": "regression",
            "market": "spot",
            "trained_at": now_dt.isoformat(),
            "train_end_ts": train_end_ts,
            "holdout_start_ts": holdout_start_ts,
            "ml_enabled": True,
            "active_model": active_model_name,
            "active_model_label": active_model_label,
            "selected_candidate": best_cand_name,
            "ensemble_weights": chosen_weights,
            "model_thresholds": model_thresholds,
            "l2_reg": clamped_params["l2_reg"],
            "max_depth": clamped_params["max_depth"],
            "n_estimators": clamped_params["n_estimators"],
            "learning_rate": clamped_params["learning_rate"],
            "min_samples_leaf": clamped_params["min_samples_leaf"],
            "eval_threshold": eval_th,
            "lr_weight": float(chosen_weights.get("linear", 0.0)),
            "gbdt_weight": float(chosen_weights.get("lgbm", 0.0)),
            "xgb_weight": float(chosen_weights.get("xgb", 0.0)),
            "oos_sharpe": challenger_oos["sharpe"],
            "oos_pf": challenger_oos["profit_factor"],
            "oos_max_dd_pct": challenger_oos.get("portfolio_max_dd_pct", challenger_oos["max_dd_pct"]),
            "oos_trades": challenger_oos["trades"],
            "reference_profile": build_reference_profile(X_dev, p_dev_ch),
            "reference_profiles_by_tf": reference_profiles_by_tf,
        }
        if manifest["promoted"]:
            with tempfile.TemporaryDirectory() as td:
                tmp_eval_w = Path(td) / "eval_weights.json"
                oos_challenger.save(tmp_eval_w, metadata=eval_meta)
                ml_cfg_payload = {
                    "schema_version": SCHEMA_VERSION,
                    "task": "regression",
                    "market": "spot",
                    "active_model": active_model_name,
                    "ensemble_weights": chosen_weights,
                    "model_thresholds": model_thresholds,
                    "params": clamped_params,
                    "metrics": challenger_oos,
                    "rules_baseline": rules_oos,
                    "model_holdout_scoreboard": model_holdout_board,
                }
                version = promote_champion(
                    tmp_eval_w,
                    ml_cfg_payload,
                    manifest,
                    eval_weights_src=tmp_eval_w,
                    models_dir=models_dir,
                    root_weights_path=save_path,
                    root_best_config_path=None,  # Never overwrite private best_config.json!
                    now_utc=now_dt,
                )
                manifest["version"] = version
                manifest["active_version"] = version
        else:
            record_rejection(manifest, models_dir=models_dir, now_utc=now_dt)
            # Refresh ONLY non-calling shadow slots so all 5 families run live in shadow
            # while the retained Champion's live decisions remain 100% untouched.
            refreshed = _refresh_shadow_only_slots(save_path, trained_map, model_thresholds)
            manifest["shadow_models_refreshed"] = refreshed

    digest_html = format_retrain_digest(manifest)
    manifest["digest_html"] = digest_html
    if send_telegram:
        _send_digest_if_configured(digest_html)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extended-history Binance Spot walk-forward ML training pipeline")
    p.add_argument("--years", type=int, default=LOOKBACK_YEARS)
    p.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--skip-sync", action="store_true")
    p.add_argument("--no-rest-tail", action="store_true")
    p.add_argument("--half-life-days", type=float, default=DEFAULT_HALF_LIFE_DAYS)
    p.add_argument("--max-param-shift", type=float, default=MAX_PARAM_REL_SHIFT)
    p.add_argument("--min-oos-trades", type=int, default=None)
    p.add_argument("--force-fresh", action="store_true", help="Ignore pre-fix Champion and run fresh bootstrap")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--send-telegram", action="store_true")
    p.add_argument("--save-report", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    gcfg = GateConfig(min_oos_trades=args.min_oos_trades, hard_max_dd_pct=12.0) if args.min_oos_trades is not None else None
    manifest = train_and_validate(
        years=args.years,
        lake_dir=args.lake_dir,
        symbols=args.symbols,
        sync_lake=not args.skip_sync,
        use_rest_tail=not args.no_rest_tail,
        half_life_days=args.half_life_days,
        max_param_shift=args.max_param_shift,
        gate_config=gcfg,
        dry_run=args.dry_run,
        send_telegram=args.send_telegram,
        force_fresh_bootstrap=args.force_fresh,
    )
    if args.save_report:
        args.save_report.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(manifest["digest_html"])


if __name__ == "__main__":
    main()
