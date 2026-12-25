"""5-year Binance Spot walk-forward trainer with shared `signal_core` & uncontaminated holdout.

Guarantees:
  - Uses Binance Spot (`market="spot"`, `spot_klines/`) identically to the live scanner,
    plus Binance Vision `funding/` for historical perpetual funding cost & feature context.
  - Routes 100% of indicator, entry, filter, stop/target, exit, and cost logic through
    `signal_core.py` (no duplicate simulator, no same-bar TP1->TP2 bug).
  - Never compares models on data either trained on: stores DEV-only `eval_weights.json`
    and compares Champion vs Challenger strictly past `max(train_end_ts) + 48h embargo`.
  - Runs realistic portfolio simulation with all live limits (`0.5%` risk/trade, max total
    open risk `2.5%`, max correlated same-direction `1.5%`, `-3R` daily stop, DD throttle)
    and reports 95% confidence intervals by setup, coin, direction, and month.
  - Never overwrites private `best_config.json`.
  - Disables ML cleanly (`ml_enabled=False`) if no model beats rules-only on unseen holdout.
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

import numpy as np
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
    FEATURE_NAMES,
    WEIGHTS_PATH,
    MLMetaRanker,
    PureNumpyGBDT,
    build_reference_profile,
    compute_psi_against_profile,
    export_lightgbm_booster,
    export_xgboost_booster,
    extract_feature_vector,
)
from model_registry import (
    DEFAULT_HALF_LIFE_DAYS,
    MODELS_DIR,
    GateConfig,
    GateDecision,
    check_live_drawdown_rollback,
    clamp_parameters,
    compute_oos_metrics,
    compute_time_decay_weights,
    evaluate_promotion_gate,
    load_registry,
    promote_champion,
    purged_walk_forward_folds,
    record_rejection,
)
from regime import MarketRegimeDetector
from signal_core import (
    DEFAULT_LIMIT_ENTRY_ATR_OFFSET,
    DEFAULT_MAX_HOLD_BARS,
    DEFAULT_RISK_PER_TRADE_PCT,
    DEFAULT_STOP_ATR_MULT,
    DEFAULT_TP1_R,
    DEFAULT_TP1_WEIGHT,
    DEFAULT_TP2_R,
    DEFAULT_TP3_R,
    PortfolioRiskConfig,
    check_portfolio_risk_gate,
    compute_indicator_frame,
    compute_mean_r_ci95,
    evaluate_bar_signal,
    simulate_trade_path,
    timestamps_to_ns as _timestamps_to_ns,
)

logger = logging.getLogger("binance_futures_bot.train_ml")
SCHEMA_VERSION: int = 5
TIMEFRAMES: list[str] = ["1h"]
LOOKBACK_YEARS: int = 5
MAX_PARAM_REL_SHIFT: float = 0.20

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


def _align_bias(df: pd.DataFrame, ref_df: pd.DataFrame | None) -> np.ndarray:
    if ref_df is None or len(ref_df) < 60:
        return np.zeros(len(df), dtype=np.int8)
    h = ref_df[["timestamp", "close"]].sort_values("timestamp").copy()
    he20, he50 = ema(h["close"], 20), ema(h["close"], 50)
    h["bias"] = np.where(he20 > he50, 1, np.where(he20 < he50, -1, 0))
    # Strictly causal: shift(1) ensures only completed prior 4H bars inform current bar
    h["bias"] = h["bias"].shift(1).fillna(0)
    h["_ts"] = _timestamps_to_ns(h["timestamp"])
    left = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(len(df))}).sort_values("_ts")
    m = pd.merge_asof(left, h[["_ts", "bias"]], on="_ts", direction="backward")
    return m.sort_values("_pos")["bias"].fillna(0).to_numpy(dtype=np.int8)


def _build_breadth_series(data: dict[tuple[str, str], pd.DataFrame], symbols: list[str]) -> pd.DataFrame | None:
    frames = []
    for s in symbols:
        h = data.get((s, "4h"))
        if h is None or len(h) < 60:
            continue
        hs = h[["timestamp", "close"]].sort_values("timestamp").copy()
        he20, he50 = ema(hs["close"], 20), ema(hs["close"], 50)
        hs[s] = (he20 > he50).astype(float).shift(1)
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align causal funding rate level + 30d z-score and return raw funding prefix sums."""
    n = len(df)
    if funding_df is None or funding_df.empty:
        return (
            np.zeros(n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.array([], dtype=np.int64),
            np.array([0.0], dtype=np.float64),
        )
    f = funding_df[["calc_time", "last_funding_rate"]].dropna().sort_values("calc_time").copy()
    f["f_mean"] = f["last_funding_rate"].rolling(90, min_periods=15).mean()
    f["f_std"] = f["last_funding_rate"].rolling(90, min_periods=15).std(ddof=0).replace(0.0, np.nan)
    f["funding_z"] = ((f["last_funding_rate"] - f["f_mean"]) / f["f_std"]).fillna(0.0).clip(-4.0, 4.0)
    f["_ts"] = _timestamps_to_ns(f["calc_time"])

    left = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(n)}).sort_values("_ts")
    m = pd.merge_asof(left, f[["_ts", "last_funding_rate", "funding_z"]], on="_ts", direction="backward").sort_values("_pos")

    fund_ts = f["_ts"].to_numpy(dtype=np.int64)
    fund_rates = f["last_funding_rate"].to_numpy(dtype=np.float64)
    fund_csum = np.concatenate(([0.0], np.cumsum(fund_rates)))
    return (
        m["last_funding_rate"].fillna(0.0).to_numpy(dtype=np.float64),
        m["funding_z"].fillna(0.0).to_numpy(dtype=np.float64),
        fund_ts,
        fund_csum,
    )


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
    htf_bias = _align_bias(df, htf_df)
    btc_bias = _align_bias(df, btc_4h) if symbol != "BTCUSDT" else htf_bias
    mkt_breadth = _align_series(df, breadth_df, "breadth", 0.5)
    r6_a = ind["r6"]
    r24_a = ind["r24"]
    btc_r6 = _align_series(df, btc_tf_ret, "btc_r6", 0.0) if symbol != "BTCUSDT" else r6_a
    btc_r24 = _align_series(df, btc_tf_ret, "btc_r24", 0.0) if symbol != "BTCUSDT" else r24_a
    fund_rate_a, fund_z_a, fund_ts, fund_csum = _prepare_funding_features(df, funding_df)

    ts_ns = _timestamps_to_ns(df["timestamp"])
    hours = df["timestamp"].dt.hour.to_numpy()
    tf_ns = int(TIMEFRAME_TO_MS.get(timeframe, 3_600_000)) * 1_000_000
    entry_cost = taker_fee + slippage
    stop_cost = taker_fee + slippage
    tp_cost = maker_fee

    records: list[dict[str, Any]] = []
    n = len(df)
    i = 205
    while i < n - 3:
        raw_open_next = float(ind["open"][i + 1])
        if raw_open_next <= 0:
            i += 1
            continue
        raw_ev = evaluate_bar_signal(
            ind=ind,
            i=i,
            symbol=symbol,
            timeframe=timeframe,
            htf_bias=int(htf_bias[i]),
            btc_bias=int(btc_bias[i]),
            mkt_breadth=float(mkt_breadth[i]),
            btc_r6=float(btc_r6[i]),
            btc_r24=float(btc_r24[i]),
            entry_price=raw_open_next,
            stop_atr_mult=stop_atr_mult,
            tp1_r=tp1_r,
            tp2_r=tp2_r,
            tp3_r=tp3_r,
            use_structural_stop=use_structural_stop,
            apply_live_filters=apply_live_filters,
        )
        if raw_ev is None:
            i += 1
            continue

        d = int(raw_ev["d_sign"])
        limit_entry = limit_offset_atr > 0.0
        entry_px = raw_open_next - d * limit_offset_atr * raw_ev["atr"] if limit_entry else raw_open_next
        if entry_px <= 0:
            i += 1
            continue

        filled, net_r, exit_idx, status, hit_tp1 = simulate_trade_path(
            ind["open"],
            ind["high"],
            ind["low"],
            ind["close"],
            start_idx=i + 1,
            max_hold_bars=max_hold,
            entry=entry_px,
            stop_dist=raw_ev["stop_dist"],
            d_sign=d,
            tp1_r=tp1_r,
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
        if not filled:
            i += 1
            continue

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
        entry_t_ns = int(ts_ns[i + 1])
        exit_t_ns = int(ts_ns[exit_idx] + tf_ns)
        records.append(
            {
                "feat": feat,
                "y": 1 if net_r > 0 else 0,
                "r": float(net_r),
                "entry_ts": entry_t_ns,
                "exit_ts": exit_t_ns,
                "symbol": symbol,
                "dir": raw_ev["direction"],
                "setup": raw_ev["setup_type"],
                "score": int(raw_ev["score"]),
                "regime": raw_ev["regime_label"],
                "status": status,
                "hit_tp1": bool(hit_tp1),
                "month": str(df["timestamp"].iloc[i + 1])[:7],
            }
        )
        i = exit_idx + 1

    return records


def run_portfolio_simulation(
    records: list[dict[str, Any]],
    scores: np.ndarray | None = None,
    threshold: float = 0.0,
    risk_cfg: PortfolioRiskConfig | None = None,
    enforce_limits: bool = True,
) -> dict[str, Any]:
    """Chronological portfolio backtest enforcing ALL live risk/concurrency/daily-stop/DD limits."""
    cfg = risk_cfg or PortfolioRiskConfig(risk_per_trade_pct=DEFAULT_RISK_PER_TRADE_PCT)
    if not records:
        return {"metrics": compute_oos_metrics(np.array([]), np.array([]), np.array([]), np.array([]), threshold=threshold), "taken": [], "breakdowns": {}}

    order = sorted(range(len(records)), key=lambda idx: (records[idx]["entry_ts"], -(float(scores[idx]) if scores is not None else float(records[idx]["score"]))))
    # Active positions min-heap of (exit_ts, direction, r_val, risk_frac)
    active_heap: list[tuple[int, str, float, float]] = []
    daily_r: dict[int, float] = defaultdict(float)
    equity = 1.0
    peak_eq = 1.0
    max_dd_pct = 0.0
    taken: list[dict[str, Any]] = []
    day_ns = 86_400 * 1_000_000_000

    for idx in order:
        rec = records[idx]
        if scores is not None and float(scores[idx]) < threshold:
            continue
        et = int(rec["entry_ts"])
        xt = int(rec["exit_ts"])

        # Settle all positions closed on or before this entry timestamp
        while active_heap and active_heap[0][0] <= et:
            ex_t, _ex_d, ex_r, ex_rf = heapq.heappop(active_heap)
            equity = max(0.01, equity * (1.0 + ex_r * ex_rf))
            peak_eq = max(peak_eq, equity)
            max_dd_pct = max(max_dd_pct, ((peak_eq - equity) / peak_eq) * 100.0)
            daily_r[ex_t // day_ns] += ex_r

        # Prevent duplicate simultaneous open trade on same symbol
        cur_dd_pct = ((peak_eq - equity) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
        if enforce_limits:
            open_dirs = [item[1] for item in active_heap]
            day_realized = daily_r.get(et // day_ns, 0.0)
            ok, _reason, eff_risk = check_portfolio_risk_gate(
                rec["dir"], open_dirs, day_realized, cur_dd_pct, cfg=cfg
            )
            if not ok:
                continue
        else:
            eff_risk = cfg.risk_per_trade_pct

        heapq.heappush(active_heap, (xt, rec["dir"], float(rec["r"]), eff_risk))
        taken.append({**rec, "eff_risk_pct": eff_risk * 100.0})

    while active_heap:
        ex_t, _ex_d, ex_r, ex_rf = heapq.heappop(active_heap)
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
    ps = np.full(len(taken), max(threshold, 0.5), dtype=np.float64)
    metrics = compute_oos_metrics(ys, ps, rs, ets, threshold=threshold, risk_per_trade_pct=cfg.risk_per_trade_pct * 100.0)
    metrics["portfolio_max_dd_pct"] = round(max_dd_pct, 2)
    metrics["portfolio_return_pct"] = round((equity - 1.0) * 100.0, 2)
    metrics["ci95"] = compute_mean_r_ci95(rs)

    def _group(field: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[float]] = defaultdict(list)
        for t in taken:
            buckets[str(t[field])].append(float(t["r"]))
        return {k: compute_mean_r_ci95(v) for k, v in sorted(buckets.items())}

    return {
        "metrics": metrics,
        "taken": taken,
        "breakdowns": {
            "by_setup": _group("setup"),
            "by_direction": _group("dir"),
            "by_coin": _group("symbol"),
            "by_month": _group("month"),
        },
    }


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
    """Load ONLY the active post-fix Champion's DEV-only `eval_weights.json` (never full-refit!)."""
    active = reg.get("active_version")
    if not active:
        return None, None
    entry = next((v for v in reg.get("versions", []) if v.get("version") == active), None)
    if not entry or entry.get("legacy", False) or int(entry.get("schema_version", 0)) < SCHEMA_VERSION:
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
    ml_enabled = bool(manifest.get("ml_enabled", True))
    if not ml_enabled:
        verdict = "🛡️ <b>RULES-ONLY ACTIVE (ML Did Not Beat Baseline)</b>"
    elif promoted:
        verdict = "✅ <b>NEW CHAMPION PROMOTED</b>"
    else:
        verdict = "🛡️ <b>CHAMPION RETAINED (Anti-Rot Gate)</b>"
    active_ver = html.escape(str(manifest.get("version") or manifest.get("active_version") or "bootstrap"))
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
    families = "+".join(manifest.get("model_families") or ["LR", "GBDT"])

    def _row(label: str, cv: str, hv: str) -> str:
        return f"{label:<9s} {cv:>8s}  {hv:>8s}"

    table = "\n".join(
        [
            "Metric       Champ    Chall",
            "───────────────────────────",
            _row("Sharpe", f"{float(cp.get('sharpe', 0.0)):.2f}" if cp else "N/A", f"{float(ch.get('sharpe', 0.0)):.2f}"),
            _row("PF", f"{float(cp.get('profit_factor', 0.0)):.2f}" if cp else "N/A", f"{float(ch.get('profit_factor', 0.0)):.2f}"),
            _row("WinRate", f"{float(cp.get('win_rate_pct', 0.0)):.1f}%" if cp else "N/A", f"{float(ch.get('win_rate_pct', 0.0)):.1f}%"),
            _row("Avg R", f"{float(cp.get('avg_r', 0.0)):+.3f}" if cp else "N/A", f"{float(ch.get('avg_r', 0.0)):+.3f}"),
            _row("Max DD", f"{float(cp.get('portfolio_max_dd_pct', cp.get('max_dd_pct', 0.0))):.1f}%" if cp else "N/A", f"{float(ch.get('portfolio_max_dd_pct', ch.get('max_dd_pct', 0.0))):.1f}%"),
            _row("Trades", f"{int(cp.get('trades', 0))}" if cp else "N/A", f"{int(ch.get('trades', 0))}"),
        ]
    )
    rules_line = (
        f"Rules base: PF <code>{float(rb_m.get('profit_factor', 0.0)):.2f}</code> · "
        f"AvgR <code>{float(rb_m.get('avg_r', 0.0)):+.3f}</code> · "
        f"N=<code>{int(rb_m.get('trades', 0))}</code>\n"
        if rb_m
        else ""
    )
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
        f"<code>{active_ver}</code> · Spot 5Y · {html.escape(families)} · "
        f"Half-life <code>{float(manifest.get('half_life_days', DEFAULT_HALF_LIFE_DAYS)):.0f}d</code>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🗄️ <b>5Y Spot Lake:</b> <code>{n_sym}</code> pairs · <code>{n_candles:,}</code> bars (+{n_new:,})\n"
        f"   Funding <code>{n_fr:,}</code> · Gaps <code>{n_gaps}</code> · <code>{d_min}→{d_max}</code>\n\n"
        f"<pre>{html.escape(table)}</pre>\n"
        f"{rules_line}"
        f"📉 PSI pred <code>{float(psi.get('pred_psi', 0.0)):.3f}</code> · "
        f"feat <code>{float(psi.get('mean_feature_psi', 0.0)):.3f}</code> · "
        f"WF+ <code>{float(manifest.get('wf_positive_frac', 0.0)) * 100:.0f}%</code>\n"
        f"{clamp_line}{reason_block}{rb_block}"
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
    funding_map: dict[str, pd.DataFrame] = {}
    for s in sym_list:
        for tf in (*TIMEFRAMES, "4h"):
            df = lake.load_klines(s, tf)
            if df is not None and not df.empty:
                data[(s, tf)] = df
        fdf = lake.load_funding(s)
        if fdf is not None and not fdf.empty:
            funding_map[s] = fdf

    if not data:
        raise RuntimeError(f"No Spot Parquet klines found in {lake_dir}/spot_klines. Run data_lake.py --market spot first.")

    breadth_df = _build_breadth_series(data, sym_list)
    btc_4h = data.get(("BTCUSDT", "4h"))
    btc_ret_map = {tf: _build_btc_returns(data.get(("BTCUSDT", tf))) for tf in TIMEFRAMES}
    macro_regime = MarketRegimeDetector().snapshot(btc_4h) if btc_4h is not None and len(btc_4h) >= 50 else {"regime": "UNKNOWN"}

    all_records: list[dict[str, Any]] = []
    for s in sym_list:
        htf = data.get((s, "4h"))
        fdf = funding_map.get(s)
        for tf in TIMEFRAMES:
            df = data.get((s, tf))
            if df is None:
                continue
            all_records.extend(
                build_dataset_for_pair(
                    s, tf, df, htf, btc_4h, btc_ret_map.get(tf), breadth_df, funding_df=fdf, **builder_kwargs
                )
            )
    all_records.sort(key=lambda rec: rec["entry_ts"])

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

    # 0. Check live drawdown auto-rollback circuit breaker (never touches best_config.json)
    rollback_event = None
    if not dry_run:
        rollback_event = check_live_drawdown_rollback(
            state_path=state_path,
            models_dir=models_dir,
            root_weights_path=save_path,
            root_best_config_path=None,
        )

    all_records, ds_summary, macro_regime = load_spot_lake_and_build_records(
        lake_dir=lake_dir,
        symbols=sym_list,
        years=years,
        sync_lake=sync_lake,
        use_rest_tail=use_rest_tail,
        apply_live_filters=True,
    )
    if len(all_records) < 120:
        raise RuntimeError(f"Insufficient training samples ({len(all_records)}) from Spot lake.")

    X = np.array([rec["feat"] for rec in all_records], dtype=np.float64)
    y = np.array([rec["y"] for rec in all_records], dtype=np.float64)
    r = np.array([rec["r"] for rec in all_records], dtype=np.float64)
    entry_ts = np.array([rec["entry_ts"] for rec in all_records], dtype=np.int64)
    exit_ts = np.array([rec["exit_ts"] for rec in all_records], dtype=np.int64)

    # Strict chronological split: DEV (75%) | 48h embargo | UNTOUCHED FINAL HOLDOUT (25%)
    embargo_ns = 48 * 3_600 * 1_000_000_000
    split_oos = int(len(X) * 0.75)
    holdout_start_ts = int(entry_ts[split_oos])
    dev_mask = (np.arange(len(X)) < split_oos) & (exit_ts < holdout_start_ts - embargo_ns)
    dev_indices = np.where(dev_mask)[0]
    train_end_ts = int(exit_ts[dev_indices].max())

    X_dev, y_dev, r_dev = X[dev_indices], y[dev_indices], r[dev_indices]
    et_dev, xt_dev = entry_ts[dev_indices], exit_ts[dev_indices]

    # Check active post-fix Champion's DEV-only eval model for uncontaminated comparison
    reg_before = load_registry(models_dir / "registry.json")
    champ_eval_model, champ_train_end_ts = (None, None) if force_fresh_bootstrap else _load_champion_eval_model(models_dir, reg_before)
    eval_cutoff_ts = max(holdout_start_ts, (champ_train_end_ts + embargo_ns) if champ_train_end_ts else holdout_start_ts)
    te_mask = entry_ts >= eval_cutoff_ts
    te_indices = np.where(te_mask)[0]
    if len(te_indices) < 50:
        # Fallback to untouched 25% holdout if Champion trained too close to end
        te_indices = np.arange(split_oos, len(X))
        champ_eval_model = None

    X_te = X[te_indices]
    te_records = [all_records[int(k)] for k in te_indices]

    cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=4, embargo_ns=embargo_ns)
    if not cv_folds:
        cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=2, embargo_ns=0)

    champ_tuning = _load_champion_tuning(champ_eval_model)

    # 1. Tune regularized ensemble strictly inside DEV purged walk-forward CV
    best_l2, best_lr_ll = 250.0, 999.0
    for reg_val in (100.0, 250.0, 500.0, 1000.0):
        lls = []
        for tr_idx, va_idx in cv_folds:
            sw = compute_time_decay_weights(et_dev[tr_idx], half_life_days=half_life_days)
            m = MLMetaRanker().fit(X_dev[tr_idx], y_dev[tr_idx], l2_reg=reg_val, sample_weight=sw)
            lls.append(_logloss(y_dev[va_idx], m.predict_proba_batch(X_dev[va_idx])))
        mll = float(np.mean(lls))
        if mll < best_lr_ll:
            best_lr_ll, best_l2 = mll, reg_val

    tree_grid = [
        {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.035, "min_samples_leaf": 120, "l2_reg": 60.0},
        {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.03, "min_samples_leaf": 150, "l2_reg": 90.0},
    ]
    best_tree_cfg, best_gb_ll = tree_grid[0], 999.0
    for cfg in tree_grid:
        lls = []
        for tr_idx, va_idx in cv_folds:
            sw = compute_time_decay_weights(et_dev[tr_idx], half_life_days=half_life_days)
            gb, _ = _fit_lgbm_model(X_dev[tr_idx], y_dev[tr_idx], sw, cfg)
            lls.append(_logloss(y_dev[va_idx], gb.predict_proba_batch(X_dev[va_idx])))
        mll = float(np.mean(lls))
        if mll < best_gb_ll:
            best_gb_ll, best_tree_cfg = mll, dict(cfg)

    raw_cand_params: dict[str, Any] = {
        "l2_reg": best_l2,
        "max_depth": best_tree_cfg["max_depth"],
        "n_estimators": best_tree_cfg["n_estimators"],
        "learning_rate": best_tree_cfg["learning_rate"],
        "min_samples_leaf": best_tree_cfg["min_samples_leaf"],
        "eval_threshold": 0.50,
    }
    clamped_params, clamp_notes = clamp_parameters(raw_cand_params, champ_tuning, max_rel_shift=max_param_shift)

    tree_params_clamped = {
        "max_depth": clamped_params["max_depth"],
        "n_estimators": clamped_params["n_estimators"],
        "learning_rate": clamped_params["learning_rate"],
        "min_samples_leaf": clamped_params["min_samples_leaf"],
        "l2_reg": max(40.0, float(best_tree_cfg["l2_reg"])),
    }

    oof_lr, oof_lgb, oof_xgb, oof_y, oof_r, oof_et, oof_fid = [], [], [], [], [], [], []
    for f_id, (tr_idx, va_idx) in enumerate(cv_folds):
        sw = compute_time_decay_weights(et_dev[tr_idx], half_life_days=half_life_days)
        m_lr = MLMetaRanker().fit(X_dev[tr_idx], y_dev[tr_idx], l2_reg=float(clamped_params["l2_reg"]), sample_weight=sw)
        m_lgb, _ = _fit_lgbm_model(X_dev[tr_idx], y_dev[tr_idx], sw, tree_params_clamped)
        m_xgb, _ = _fit_xgb_model(X_dev[tr_idx], y_dev[tr_idx], sw, tree_params_clamped)
        oof_lr.append(m_lr.predict_proba_batch(X_dev[va_idx]))
        oof_lgb.append(m_lgb.predict_proba_batch(X_dev[va_idx]))
        oof_xgb.append(m_xgb.predict_proba_batch(X_dev[va_idx]))
        oof_y.append(y_dev[va_idx])
        oof_r.append(r_dev[va_idx])
        oof_et.append(et_dev[va_idx])
        oof_fid.append(np.full(len(va_idx), f_id, dtype=np.int32))

    p_cv_lr = np.concatenate(oof_lr)
    p_cv_lgb = np.concatenate(oof_lgb)
    p_cv_xgb = np.concatenate(oof_xgb)
    y_cv = np.concatenate(oof_y)
    r_cv = np.concatenate(oof_r)
    et_cv = np.concatenate(oof_et)
    fid_cv = np.concatenate(oof_fid)

    best_weights, best_ens_ll = (0.34, 0.33, 0.33), 999.0
    for w_lr_c, w_g_c, w_x_c in [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.50, 0.25, 0.25),
        (0.40, 0.30, 0.30),
        (0.30, 0.35, 0.35),
        (0.20, 0.40, 0.40),
        (0.25, 0.50, 0.25),
        (0.10, 0.45, 0.45),
    ]:
        ll = _logloss(y_cv, w_lr_c * p_cv_lr + w_g_c * p_cv_lgb + w_x_c * p_cv_xgb)
        if ll < best_ens_ll:
            best_ens_ll, best_weights = ll, (w_lr_c, w_g_c, w_x_c)

    p_cv_ens = best_weights[0] * p_cv_lr + best_weights[1] * p_cv_lgb + best_weights[2] * p_cv_xgb
    min_cv_trades = max(40, int(len(p_cv_ens) * 0.02))
    best_th, best_th_score = 0.45, -999.0
    for th_cand in (0.40, 0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.50, 0.52):
        cm = compute_oos_metrics(y_cv, p_cv_ens, r_cv, et_cv, threshold=th_cand, risk_per_trade_pct=0.5)
        if cm["trades"] >= min_cv_trades:
            score_c = float(cm["avg_r"]) + 0.15 * float(cm["sharpe"])
            if score_c > best_th_score:
                best_th_score, best_th = score_c, th_cand

    clamped_params["lr_weight"] = best_weights[0]
    clamped_params["gbdt_weight"] = best_weights[1]
    clamped_params["xgb_weight"] = best_weights[2]
    clamped_params["eval_threshold"] = best_th
    clamped_params, w_notes = clamp_parameters(clamped_params, champ_tuning, max_rel_shift=max_param_shift)
    clamp_notes.extend(w_notes)

    w_lr = float(clamped_params["lr_weight"])
    w_lgb = float(clamped_params["gbdt_weight"])
    w_xgb = float(clamped_params["xgb_weight"])
    eval_th = float(clamped_params["eval_threshold"])

    p_cv_clamped = w_lr * p_cv_lr + w_lgb * p_cv_lgb + w_xgb * p_cv_xgb
    fold_pos_flags = []
    for f_id in range(len(cv_folds)):
        fm = fid_cv == f_id
        sel = fm & (p_cv_clamped >= eval_th)
        if sel.sum() >= 5:
            fold_pos_flags.append(float(np.mean(r_cv[sel])) > 0.0)
        elif fm.sum() > 0:
            q85 = float(np.quantile(p_cv_clamped[fm], 0.85))
            fold_pos_flags.append(float(np.mean(r_cv[fm & (p_cv_clamped >= q85)])) > 0.0)
    wf_pos_frac = float(np.mean(fold_pos_flags)) if fold_pos_flags else 0.0

    # 2. Fit DEV-only Challenger (NEVER touches holdout!) & evaluate on strictly unseen holdout
    sw_dev = compute_time_decay_weights(et_dev, half_life_days=half_life_days)
    oos_lr = MLMetaRanker().fit(X_dev, y_dev, l2_reg=float(clamped_params["l2_reg"]), sample_weight=sw_dev)
    oos_lgb, imp_lgb = _fit_lgbm_model(X_dev, y_dev, sw_dev, tree_params_clamped)
    oos_xgb, imp_xgb = _fit_xgb_model(X_dev, y_dev, sw_dev, tree_params_clamped)
    oos_challenger = MLMetaRanker(
        weights=oos_lr.weights, bias=oos_lr.bias, mean=oos_lr.mean, std=oos_lr.std,
        gbdt=oos_lgb, gbdt_weight=w_lgb, xgb=oos_xgb, xgb_weight=w_xgb,
    )
    p_te_ch = oos_challenger.predict_proba_batch(X_te)
    rules_port = run_portfolio_simulation(te_records, scores=None, threshold=0.0, enforce_limits=True)
    chall_port = run_portfolio_simulation(te_records, scores=p_te_ch, threshold=eval_th, enforce_limits=True)
    rules_oos = rules_port["metrics"]
    challenger_oos = chall_port["metrics"]

    ref_profile = (
        champ_eval_model.metadata.get("reference_profile")
        if champ_eval_model is not None and champ_eval_model.metadata.get("reference_profile")
        else build_reference_profile(X_dev, oos_challenger.predict_proba_batch(X_dev))
    )
    psi_stats = compute_psi_against_profile(ref_profile, X_te, p_te_ch)

    champion_oos: dict[str, Any] | None = None
    if champ_eval_model is not None:
        p_te_cp = (
            champ_eval_model.predict_expected_r_batch(X_te)
            if champ_eval_model.is_regression
            else champ_eval_model.predict_proba_batch(X_te)
        )
        champ_th = float(champ_eval_model.metadata.get("eval_threshold", eval_th))
        champ_port = run_portfolio_simulation(te_records, scores=p_te_cp, threshold=champ_th, enforce_limits=True)
        champion_oos = champ_port["metrics"]

    # Check if ML actually beats rules-only baseline after costs on unseen holdout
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
    decision: GateDecision = evaluate_promotion_gate(
        champion_metrics=champion_oos,
        challenger_metrics=challenger_oos,
        psi_stats=psi_stats,
        wf_positive_frac=wf_pos_frac,
        config=gcfg,
    )

    top_features = _compute_top_features(oos_lr.weights, imp_lgb, imp_xgb, w_lr, w_lgb, w_xgb, top_k=10)
    model_families = [
        "LogReg",
        "LightGBM" if HAS_LGBM else "NumPyGBDT",
        "XGBoost" if HAS_XGB else "NumPyGBDT-2",
    ]
    now_dt = datetime.now(timezone.utc)
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "market": "spot",
        "trained_at": now_dt.isoformat(),
        "train_end_ts": train_end_ts,
        "holdout_start_ts": holdout_start_ts,
        "eval_cutoff_ts": eval_cutoff_ts,
        "promoted": bool(decision.promoted and ml_beats_rules),
        "ml_enabled": bool(ml_beats_rules),
        "verdict_summary": decision.summary if ml_beats_rules else "RULES-ONLY (ML did not beat rules after costs on holdout)",
        "gate_reasons": decision.reasons if ml_beats_rules else [*decision.reasons, "ML did not beat rules-only on unseen holdout"],
        "gate_deltas": decision.deltas,
        "active_version": reg_before.get("active_version"),
        "half_life_days": half_life_days,
        "lookback_years": years,
        "model_families": model_families,
        "total_samples": int(len(X)),
        "dev_samples": int(len(X_dev)),
        "oos_samples": int(len(X_te)),
        "cv_folds": len(cv_folds),
        "cv_ens_log_loss": round(best_ens_ll, 4),
        "wf_positive_frac": round(wf_pos_frac, 3),
        "rules_baseline_oos_metrics": rules_oos,
        "rules_baseline_breakdowns": rules_port["breakdowns"],
        "champion_oos_metrics": champion_oos,
        "challenger_oos_metrics": challenger_oos,
        "challenger_breakdowns": chall_port["breakdowns"],
        "psi": psi_stats,
        "clamp_notes": clamp_notes,
        "params": clamped_params,
        "top_features": top_features,
        "macro_regime": macro_regime,
        "dataset": ds_summary,
        "rollback_event": rollback_event,
    }

    logger.info(
        "5Y Spot Holdout (uncontaminated, 0.5%% risk + portfolio limits) | N_all=%d DEV=%d HO=%d | "
        "Rules: N=%d WR=%.1f%% AvgR=%+.3fR PF=%.2f DD=%.1f%% | "
        "Chall: N=%d WR=%.1f%% AvgR=%+.3fR PF=%.2f DD=%.1f%% Sh=%.2f | ML_beats_rules=%s | %s",
        len(X), len(X_dev), len(X_te),
        rules_oos["trades"], rules_oos["win_rate_pct"], rules_oos["avg_r"], rules_oos["profit_factor"], rules_oos.get("portfolio_max_dd_pct", 0.0),
        challenger_oos["trades"], challenger_oos["win_rate_pct"], challenger_oos["avg_r"], challenger_oos["profit_factor"], challenger_oos.get("portfolio_max_dd_pct", 0.0), challenger_oos["sharpe"],
        ml_beats_rules, manifest["verdict_summary"],
    )

    if not dry_run:
        eval_meta = {
            "version": SCHEMA_VERSION,
            "market": "spot",
            "trained_at": now_dt.isoformat(),
            "train_end_ts": train_end_ts,
            "holdout_start_ts": holdout_start_ts,
            "ml_enabled": bool(ml_beats_rules),
            "l2_reg": clamped_params["l2_reg"],
            "max_depth": clamped_params["max_depth"],
            "n_estimators": clamped_params["n_estimators"],
            "learning_rate": clamped_params["learning_rate"],
            "min_samples_leaf": clamped_params["min_samples_leaf"],
            "eval_threshold": eval_th,
            "lr_weight": w_lr,
            "gbdt_weight": w_lgb,
            "xgb_weight": w_xgb,
            "oos_sharpe": challenger_oos["sharpe"],
            "oos_pf": challenger_oos["profit_factor"],
            "oos_max_dd_pct": challenger_oos.get("portfolio_max_dd_pct", challenger_oos["max_dd_pct"]),
            "oos_trades": challenger_oos["trades"],
            "reference_profile": build_reference_profile(X_dev, oos_challenger.predict_proba_batch(X_dev)),
        }
        if manifest["promoted"]:
            with tempfile.TemporaryDirectory() as td:
                tmp_eval_w = Path(td) / "eval_weights.json"
                oos_challenger.save(tmp_eval_w, metadata=eval_meta)
                # IMPORTANT: deploy DEV-only evaluated model (NEVER contaminate by refitting on holdout!)
                # Wait for next weekly retrain to naturally roll new data into DEV.
                ml_cfg_payload = {
                    "schema_version": SCHEMA_VERSION,
                    "market": "spot",
                    "params": clamped_params,
                    "metrics": challenger_oos,
                    "rules_baseline": rules_oos,
                    "ml_meta": {
                        "ml_enabled": True,
                        "families": model_families,
                        "half_life_days": half_life_days,
                        "lookback_years": years,
                        "lr_weight": w_lr,
                        "gbdt_weight": w_lgb,
                        "xgb_weight": w_xgb,
                        "eval_threshold": eval_th,
                    },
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
            if force_fresh_bootstrap and not ml_beats_rules:
                # Explicitly persist rules-only weights file so live scanner never runs pre-fix model
                eval_meta["ml_enabled"] = False
                oos_challenger.save(save_path, metadata=eval_meta)
                manifest["version"] = "rules_only"

    digest_html = format_retrain_digest(manifest)
    manifest["digest_html"] = digest_html
    if send_telegram and not dry_run:
        _send_digest_if_configured(digest_html)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-year Binance Spot walk-forward ML training pipeline")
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
