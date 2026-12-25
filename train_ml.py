"""5-year native USDⓈ-M Futures walk-forward trainer with anti-strategy-rot MLOps.

Pipeline:
  1. Loads/syncs 5-year native Futures OHLCV (`15m`, `1h`, `4h`) + `fundingRate` Parquet
     from Binance Vision (`data_lake.py`), deriving exact `30m` bars losslessly from `15m`.
  2. Builds strictly causal, stationary 36-feature vectors (`ml_ranker.py`) with exact
     Binance Futures costs (0.04% taker / 0.02% maker, slippage, historical 8h funding).
  3. Applies exponential time-decay sample weights (18-month half-life default) so tail-risk
     memory from 2022 survives while modern microstructure dominates.
  4. Runs 4-fold expanding Purged & Embargoed Walk-Forward CV inside DEV (first 80%) to
     tune regularized L2 LogReg + LightGBM + XGBoost (pure-NumPy fallback if unavailable),
     clamping hyperparameter shifts to ±20% per cycle relative to Champion.
  5. Evaluates Challenger vs. Champion on the untouched final 20% OOS window with a strict
     promotion gate (+5% Sharpe/PF without regression, Max DD <= +1% abs & hard cap,
     min trade count, PSI drift check, walk-forward stability).
  6. Exports exact decision trees into portable pure-NumPy JSON (`ml_weights.json`),
     versions the last 5 Champions under `models/vYYYYMMDD_HHMM/`, checks live drawdown
     auto-rollback, and formats/sends the HTML Telegram Retraining Digest.
"""

from __future__ import annotations

import argparse
import html
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    BASE_DIR,
    BEST_CONFIG_PATH,
    DEFAULT_SLIPPAGE_RATE,
    MAKER_FEE_RATE,
    SIGNAL_SYMBOLS as TRAIN_SYMBOLS,
    TAKER_FEE_RATE,
    TIMEFRAME_TO_MS,
)
from data_lake import DEFAULT_LAKE_DIR, BinanceVisionDataLake
from indicators import (
    adx,
    atr,
    bollinger_bands,
    donchian_channel,
    ema,
    kaufman_er,
    rolling_vwap,
    rsi,
    sma,
    taker_buy_delta,
)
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

logger = logging.getLogger("binance_futures_bot.train_ml")
# 15m, 1h, and 4h are all ingested into the 5Y Parquet lake; train the v4 meta-labeler
# on 1h HTF+BTC-aligned setups where 0.18% RT taker+slippage + 8h funding preserve net edge.
TIMEFRAMES: list[str] = ["1h"]
LOOKBACK_YEARS: int = 5
MAX_PARAM_REL_SHIFT: float = 0.20
ALIGNED_ONLY: bool = True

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


def _timestamps_to_ns(ts_series: pd.Series) -> np.ndarray:
    """Convert UTC timestamp Series safely to int64 nanoseconds across pandas ms/ns dtypes."""
    dt = pd.to_datetime(ts_series, utc=True)
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns").astype("int64").to_numpy()
    return dt.astype("int64").to_numpy()


def _macd_hist(series: pd.Series) -> pd.Series:
    m = ema(series, 12) - ema(series, 26)
    return m - ema(m, 9)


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
    """Build strictly causal 4H universe breadth (% of coins with EMA20 > EMA50)."""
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


def _build_samples_for_pair(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    htf_df: pd.DataFrame | None,
    btc_4h: pd.DataFrame | None,
    btc_tf_ret: pd.DataFrame | None,
    breadth_df: pd.DataFrame | None,
    funding_df: pd.DataFrame | None = None,
    max_hold: int = 48,
    taker_fee: float = TAKER_FEE_RATE,
    maker_fee: float = MAKER_FEE_RATE,
    slippage: float = DEFAULT_SLIPPAGE_RATE,
) -> tuple[list[np.ndarray], list[int], list[float], list[int], list[int], list[str], list[str]]:
    if len(df) < 230:
        return [], [], [], [], [], [], []

    close_s, high_s, low_s, open_s, vol_s = df["close"], df["high"], df["low"], df["open"], df["volume"]
    e20_s, e50_s, e200_s = ema(close_s, 20), ema(close_s, 50), ema(close_s, 200)
    adx_s, pdi_s, mdi_s = adx(df, 14)
    atr_s = atr(df, 14)
    atr_med_s = atr_s.rolling(80, min_periods=20).median()
    rsi_s = rsi(close_s, 14)
    rsi_mean_s = rsi_s.rolling(100, min_periods=20).mean()
    rsi_std_s = rsi_s.rolling(100, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    rsi_z_s = ((rsi_s - rsi_mean_s) / rsi_std_s).fillna(0.0)
    log_r6_s = np.log(close_s / close_s.shift(6).replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    mh_s = _macd_hist(close_s)
    _, _, _, bb_bw_s = bollinger_bands(close_s, 20, 2.0)
    bb_bw_avg_s = bb_bw_s.rolling(40, min_periods=10).mean()
    dc_u_s, dc_l_s, _ = donchian_channel(df, 20)
    vol_sma_s = sma(vol_s, 20).shift(1)
    vwap_s = rolling_vwap(df, 24)
    er_s = kaufman_er(close_s, 14)
    td_s = taker_buy_delta(df)
    td5_s = td_s.rolling(5, min_periods=1).mean()
    r6_s = close_s.pct_change(6) * 100.0
    r24_s = close_s.pct_change(24) * 100.0

    htf_bias = _align_bias(df, htf_df)
    btc_bias = _align_bias(df, btc_4h) if symbol != "BTCUSDT" else htf_bias
    mkt_breadth = _align_series(df, breadth_df, "breadth", 0.5)
    btc_r6 = _align_series(df, btc_tf_ret, "btc_r6", 0.0) if symbol != "BTCUSDT" else r6_s.fillna(0.0).to_numpy(float)
    btc_r24 = _align_series(df, btc_tf_ret, "btc_r24", 0.0) if symbol != "BTCUSDT" else r24_s.fillna(0.0).to_numpy(float)
    fund_rate_a, fund_z_a, fund_ts, fund_csum = _prepare_funding_features(df, funding_df)

    opens = open_s.to_numpy(float)
    highs = high_s.to_numpy(float)
    lows = low_s.to_numpy(float)
    closes = close_s.to_numpy(float)
    vols = vol_s.to_numpy(float)
    e20, e50, e200 = e20_s.to_numpy(float), e50_s.to_numpy(float), e200_s.to_numpy(float)
    adx_a, pdi_a, mdi_a = adx_s.to_numpy(float), pdi_s.to_numpy(float), mdi_s.to_numpy(float)
    atr_a, atr_med_a = atr_s.to_numpy(float), atr_med_s.to_numpy(float)
    rsi_a, rsi_z_a, mh_a = rsi_s.to_numpy(float), rsi_z_s.to_numpy(float), mh_s.to_numpy(float)
    log_r6_a = log_r6_s.to_numpy(float)
    bb_bw_a, bb_avg_a = bb_bw_s.to_numpy(float), bb_bw_avg_s.to_numpy(float)
    dc_u, dc_l, vol_avg = dc_u_s.to_numpy(float), dc_l_s.to_numpy(float), vol_sma_s.to_numpy(float)
    vwap_a, er_a = vwap_s.to_numpy(float), er_s.to_numpy(float)
    td1_a, td5_a = td_s.to_numpy(float), td5_s.to_numpy(float)
    r6_a, r24_a = r6_s.fillna(0.0).to_numpy(float), r24_s.fillna(0.0).to_numpy(float)
    ts_ns = _timestamps_to_ns(df["timestamp"])
    hours = df["timestamp"].dt.hour.to_numpy()
    tf_ns = int(TIMEFRAME_TO_MS.get(timeframe, 3_600_000)) * 1_000_000

    entry_cost_rate = taker_fee + slippage
    stop_cost_rate = taker_fee + slippage
    tp_cost_rate = maker_fee
    be_fee_rate = entry_cost_rate + tp_cost_rate

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    r_list: list[float] = []
    entry_t_list: list[int] = []
    exit_t_list: list[int] = []
    dir_list: list[str] = []
    setup_list: list[str] = []

    n = len(df)
    i = 205
    while i < n - 3:
        if not np.isfinite(atr_a[i]) or atr_a[i] <= 0 or not np.isfinite(e200[i]):
            i += 1
            continue
        vr = vols[i] / vol_avg[i] if (np.isfinite(vol_avg[i]) and vol_avg[i] > 0) else 1.0
        rng = max(highs[i] - lows[i], 1e-12)
        lower_wick = (min(opens[i], closes[i]) - lows[i]) / rng
        upper_wick = (highs[i] - max(opens[i], closes[i])) / rng

        prior_low_15 = float(np.min(lows[max(0, i - 20):max(1, i - 3)]))
        prior_high_15 = float(np.max(highs[max(0, i - 20):max(1, i - 3)]))
        long_sweep = (float(np.min(lows[max(0, i - 3):i + 1])) < prior_low_15) and (closes[i] > prior_low_15)
        short_sweep = (float(np.max(highs[max(0, i - 3):i + 1])) > prior_high_15) and (closes[i] < prior_high_15)

        pb_l = (lows[i] <= e20[i] * 1.002) and (closes[i] > e20[i]) and (closes[i] > opens[i]) and (e20[i] > e50[i])
        pb_s = (highs[i] >= e20[i] * 0.998) and (closes[i] < e20[i]) and (closes[i] < opens[i]) and (e20[i] < e50[i])
        bo_l = np.isfinite(dc_u[i]) and (closes[i] > dc_u[i]) and (vr >= 1.25) and (e20[i] > e50[i])
        bo_s = np.isfinite(dc_l[i]) and (closes[i] < dc_l[i]) and (vr >= 1.25) and (e20[i] < e50[i])
        sw_l = long_sweep and (closes[i] > opens[i]) and (lower_wick >= 0.35 or rsi_a[i] < 48.0) and (td1_a[i] >= -0.05)
        sw_s = short_sweep and (closes[i] < opens[i]) and (upper_wick >= 0.35 or rsi_a[i] > 52.0) and (td1_a[i] <= 0.05)

        if pb_l:
            direction, d, setup_type = "LONG", 1, "Trend Pullback"
        elif pb_s:
            direction, d, setup_type = "SHORT", -1, "Trend Pullback"
        elif bo_l:
            direction, d, setup_type = "LONG", 1, "Volume Breakout"
        elif bo_s:
            direction, d, setup_type = "SHORT", -1, "Volume Breakout"
        elif sw_l:
            direction, d, setup_type = "LONG", 1, "Liquidity Sweep"
        elif sw_s:
            direction, d, setup_type = "SHORT", -1, "Liquidity Sweep"
        else:
            i += 1
            continue

        entry = opens[i + 1]
        if entry <= 0:
            i += 1
            continue

        swing_low = float(np.min(lows[max(0, i - 10):i]))
        swing_high = float(np.max(highs[max(0, i - 10):i]))
        res_60 = float(np.max(highs[max(0, i - 60):i]))
        sup_60 = float(np.min(lows[max(0, i - 60):i]))
        sweep = 1.0 if ((d == 1 and long_sweep) or (d == -1 and short_sweep)) else 0.0

        atr_dist = atr_a[i] * 1.8
        struct_dist = (max(entry - swing_low, 0.0) if d == 1 else max(swing_high - entry, 0.0)) + atr_a[i] * 0.3
        stop_dist = min(max(entry * 0.005, min(struct_dist, atr_dist * 1.3)), entry * 0.04)

        room_dist = (res_60 - entry) if d == 1 else (entry - sup_60)
        sr_room_r = max(0.0, room_dist / stop_dist) if stop_dist > 0 else 3.0

        cur_sl = entry - stop_dist * d
        tp1 = entry + stop_dist * 1.5 * d
        tp2 = entry + stop_dist * 2.5 * d
        # Asymmetric maker/taker cost model (entry taker+slip, TP maker, SL taker+slip)
        entry_fee_r = (entry * entry_cost_rate) / stop_dist
        tp_fee_r = (entry * tp_cost_rate) / stop_dist
        sl_fee_r = (entry * stop_cost_rate) / stop_dist
        hit_tp1 = False
        exit_r = 0.0
        exit_idx = min(i + 1 + max_hold, n - 1)

        for j in range(i + 1, min(i + 1 + max_hold, n)):
            if d == 1:
                if lows[j] <= cur_sl:
                    exit_r = (
                        (0.5 * 1.5 - entry_fee_r - 0.5 * tp_fee_r - 0.5 * sl_fee_r)
                        if hit_tp1
                        else (-1.0 - entry_fee_r - sl_fee_r)
                    )
                    exit_idx = j
                    break
                if not hit_tp1 and highs[j] >= tp1:
                    hit_tp1 = True
                    cur_sl = entry * (1.0 + be_fee_rate)
                if highs[j] >= tp2:
                    exit_r = 0.5 * 1.5 + 0.5 * 2.5 - entry_fee_r - tp_fee_r
                    exit_idx = j
                    break
            else:
                if highs[j] >= cur_sl:
                    exit_r = (
                        (0.5 * 1.5 - entry_fee_r - 0.5 * tp_fee_r - 0.5 * sl_fee_r)
                        if hit_tp1
                        else (-1.0 - entry_fee_r - sl_fee_r)
                    )
                    exit_idx = j
                    break
                if not hit_tp1 and lows[j] <= tp1:
                    hit_tp1 = True
                    cur_sl = entry * (1.0 - be_fee_rate)
                if lows[j] <= tp2:
                    exit_r = 0.5 * 1.5 + 0.5 * 2.5 - entry_fee_r - tp_fee_r
                    exit_idx = j
                    break
        else:
            exit_r = ((closes[exit_idx] - entry) * d / stop_dist) - entry_fee_r - sl_fee_r

        # Subtract exact accrued 8h historical funding rate cost during holding period
        entry_t_ns = int(ts_ns[i + 1])
        exit_t_ns = int(ts_ns[exit_idx] + tf_ns)
        if len(fund_ts) > 0:
            idx_a = int(np.searchsorted(fund_ts, entry_t_ns, side="right"))
            idx_b = int(np.searchsorted(fund_ts, exit_t_ns, side="right"))
            if idx_b > idx_a:
                fund_sum = float(fund_csum[idx_b] - fund_csum[idx_a])
                exit_r -= (d * fund_sum * entry) / stop_dist

        feat = extract_feature_vector(
            direction=direction,
            close=closes[i],
            open_=opens[i],
            high=highs[i],
            low=lows[i],
            e20=e20[i],
            e50=e50[i],
            e200=e200[i],
            adx_v=adx_a[i],
            pdi=pdi_a[i],
            mdi=mdi_a[i],
            rsi_v=rsi_a[i],
            rsi_prev3=rsi_a[max(0, i - 3)],
            mh=mh_a[i],
            mh_prev=mh_a[max(0, i - 1)],
            atr_v=atr_a[i],
            atr_med=atr_med_a[i],
            bb_width=bb_bw_a[i],
            bb_width_avg=bb_avg_a[i],
            vol_ratio=vr,
            htf_bias=int(htf_bias[i]),
            btc_bias=int(btc_bias[i]),
            stop_dist=stop_dist,
            utc_hour=int(hours[i]),
            sweep_flag=sweep,
            setup_type=setup_type,
            rs_btc_6=float(r6_a[i] - btc_r6[i]),
            rs_btc_24=float(r24_a[i] - btc_r24[i]),
            mkt_breadth=float(mkt_breadth[i]),
            vwap_val=float(vwap_a[i]) if np.isfinite(vwap_a[i]) else None,
            sr_room_r=float(sr_room_r),
            taker_delta_1=float(td1_a[i]),
            taker_delta_5=float(td5_a[i]),
            efficiency_ratio=float(er_a[i]),
            adx_slope=float(adx_a[i] - adx_a[max(0, i - 3)]),
            rsi_z=float(rsi_z_a[i]),
            log_ret_6=float(log_r6_a[i]),
            funding_rate_8h=float(fund_rate_a[i]),
            funding_z=float(fund_z_a[i]),
        )
        X_list.append(feat)
        y_list.append(1 if exit_r > 0 else 0)
        r_list.append(float(exit_r))
        entry_t_list.append(entry_t_ns)
        exit_t_list.append(exit_t_ns)
        dir_list.append(direction)
        setup_list.append(setup_type)
        i = exit_idx + 1

    return X_list, y_list, r_list, entry_t_list, exit_t_list, dir_list, setup_list


def _fit_lgbm_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    """Fit regularized LightGBM (or PureNumpyGBDT fallback) and export pure-NumPy trees."""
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
        X_tr, y_tr,
        n_estimators=min(n_estimators, 80),
        max_depth=max_depth,
        lr=lr,
        min_samples_leaf=min_leaf,
        l2_lambda=lam,
        gamma=0.15,
        subsample=0.75,
        colsample=0.65,
        sample_weight=sw_tr,
        seed=42,
    )
    return gb, np.zeros(X_tr.shape[1], dtype=np.float64)


def _fit_xgb_model(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    params: dict[str, Any],
) -> tuple[PureNumpyGBDT, np.ndarray]:
    """Fit regularized XGBoost (or PureNumpyGBDT fallback) and export pure-NumPy trees."""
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
        X_tr, y_tr,
        n_estimators=min(n_estimators, 80),
        max_depth=max_depth,
        lr=lr,
        min_samples_leaf=min_leaf,
        l2_lambda=lam,
        gamma=0.20,
        subsample=0.75,
        colsample=0.65,
        sample_weight=sw_tr,
        seed=1337,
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


def _load_champion_tuning(best_cfg_path: Path, champion_model: MLMetaRanker | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if champion_model is not None and champion_model.loaded and champion_model.metadata:
        m = champion_model.metadata
        for k in ("l2_reg", "max_depth", "n_estimators", "min_samples_leaf", "learning_rate", "eval_threshold"):
            if k in m and isinstance(m[k], (int, float)):
                out[k] = m[k]
        out["lr_weight"] = champion_model.lr_weight
        out["gbdt_weight"] = champion_model.gbdt_weight
        out["xgb_weight"] = champion_model.xgb_weight
    if best_cfg_path.exists():
        try:
            bc = __import__("json").loads(best_cfg_path.read_text(encoding="utf-8"))
            for k in ("trend_adx_threshold", "range_adx_threshold", "trend_atr_stop_mult", "mr_atr_stop_mult", "high_vol_ratio"):
                if k in (bc.get("params") or {}):
                    out[k] = bc["params"][k]
        except Exception:
            pass
    return out


def format_retrain_digest(manifest: dict[str, Any]) -> str:
    """Render an institutional-grade HTML Telegram Retraining Digest."""
    promoted = bool(manifest.get("promoted", False))
    verdict = (
        "✅ <b>NEW CHAMPION PROMOTED</b>"
        if promoted
        else "🛡️ <b>CHAMPION RETAINED (Anti-Rot Gate)</b>"
    )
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
            _row("Max DD", f"{float(cp.get('max_dd_pct', 0.0)):.1f}%" if cp else "N/A", f"{float(ch.get('max_dd_pct', 0.0)):.1f}%"),
            _row("Trades", f"{int(cp.get('trades', 0))}" if cp else "N/A", f"{int(ch.get('trades', 0))}"),
            _row("LogLoss", f"{float(cp.get('log_loss', 0.0)):.4f}" if cp else "N/A", f"{float(ch.get('log_loss', 0.0)):.4f}"),
        ]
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
            f"<code>{html.escape(str(rb['to_version']))}</code> "
            f"(Live DD {float(rb['live_max_dd_r']):.1f}R)\n"
        )

    return (
        f"{verdict}\n"
        f"<code>{html.escape(active_ver)}</code> · {html.escape(families)} · "
        f"Half-life <code>{float(manifest.get('half_life_days', DEFAULT_HALF_LIFE_DAYS)):.0f}d</code>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🗄️ <b>5Y Data Lake:</b> <code>{n_sym}</code> pairs · <code>{n_candles:,}</code> bars (+{n_new:,})\n"
        f"   Funding <code>{n_fr:,}</code> · Gaps <code>{n_gaps}</code> · <code>{d_min}→{d_max}</code>\n\n"
        f"<pre>{html.escape(table)}</pre>\n"
        f"📉 PSI pred <code>{float(psi.get('pred_psi', 0.0)):.3f}</code> · "
        f"feat <code>{float(psi.get('mean_feature_psi', 0.0)):.3f}</code> · "
        f"WF+ <code>{float(manifest.get('wf_positive_frac', 0.0)) * 100:.0f}%</code>\n"
        f"{clamp_line}"
        f"{reason_block}"
        f"{rb_block}"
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


def train_and_validate(
    *,
    years: int = LOOKBACK_YEARS,
    lake_dir: Path = DEFAULT_LAKE_DIR,
    save_path: Path = WEIGHTS_PATH,
    best_config_path: Path = BEST_CONFIG_PATH,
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
) -> dict[str, Any]:
    sym_list = [s.upper() for s in (symbols or TRAIN_SYMBOLS)]
    lake = BinanceVisionDataLake(
        lake_dir=lake_dir,
        symbols=sym_list,
        lookback_years=years,
        use_rest_tail=use_rest_tail,
    )

    # 0. Check live drawdown auto-rollback circuit breaker before retraining
    rollback_event = None
    if not dry_run:
        rollback_event = check_live_drawdown_rollback(
            state_path=state_path,
            models_dir=models_dir,
            root_weights_path=save_path,
            root_best_config_path=best_config_path,
        )

    # 1. Sync / load 5-year Parquet data lake
    if sync_lake:
        lake_manifest = lake.sync()
    else:
        lake_manifest = lake.load_manifest()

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
        raise RuntimeError(f"No Parquet klines available in {lake_dir}. Run data_lake.py first or enable sync_lake=True.")

    breadth_df = _build_breadth_series(data, sym_list)
    btc_4h = data.get(("BTCUSDT", "4h"))
    btc_ret_map = {tf: _build_btc_returns(data.get(("BTCUSDT", tf))) for tf in TIMEFRAMES}
    macro_regime = MarketRegimeDetector().snapshot(btc_4h) if btc_4h is not None and len(btc_4h) >= 50 else {"regime": "UNKNOWN"}

    X_all: list[np.ndarray] = []
    y_all: list[int] = []
    r_all: list[float] = []
    et_all: list[int] = []
    xt_all: list[int] = []
    d_all: list[str] = []
    s_all: list[str] = []

    for s in sym_list:
        htf = data.get((s, "4h"))
        fdf = funding_map.get(s)
        for tf in TIMEFRAMES:
            df = data.get((s, tf))
            if df is None:
                continue
            xl, yl, rl, etl, xtl, dl, sl = _build_samples_for_pair(
                s, tf, df, htf, btc_4h, btc_ret_map.get(tf), breadth_df, funding_df=fdf
            )
            X_all.extend(xl)
            y_all.extend(yl)
            r_all.extend(rl)
            et_all.extend(etl)
            xt_all.extend(xtl)
            d_all.extend(dl)
            s_all.extend(sl)

    if len(X_all) < 100:
        raise RuntimeError(f"Insufficient training samples ({len(X_all)}); check data lake contents.")

    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.float64)
    r = np.array(r_all, dtype=np.float64)
    entry_ts = np.array(et_all, dtype=np.int64)
    exit_ts = np.array(xt_all, dtype=np.int64)
    if ALIGNED_ONLY:
        aligned_mask = (X[:, 0] > 0) & (X[:, 1] > 0)
        if int(aligned_mask.sum()) >= 500:
            X, y, r = X[aligned_mask], y[aligned_mask], r[aligned_mask]
            entry_ts, exit_ts = entry_ts[aligned_mask], exit_ts[aligned_mask]
    order = np.argsort(entry_ts, kind="mergesort")
    X, y, r, entry_ts, exit_ts = X[order], y[order], r[order], entry_ts[order], exit_ts[order]

    # Strict chronological split: DEV (80%) | UNTOUCHED OOS (20%)
    split_oos = int(len(X) * 0.80)
    X_dev, y_dev, r_dev = X[:split_oos], y[:split_oos], r[:split_oos]
    et_dev, xt_dev = entry_ts[:split_oos], exit_ts[:split_oos]
    X_te, y_te, r_te, et_te = X[split_oos:], y[split_oos:], r[split_oos:], entry_ts[split_oos:]

    embargo_ns = 48 * 3_600 * 1_000_000_000  # 48h embargo gap between train & val folds
    cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=4, embargo_ns=embargo_ns)
    if not cv_folds:
        cv_folds = purged_walk_forward_folds(et_dev, xt_dev, n_folds=2, embargo_ns=0)

    # Load active Champion for parameter drift clamping & fair OOS comparison
    existing_champ = MLMetaRanker.load(save_path)
    champ_loaded = existing_champ.loaded and len(existing_champ.weights) == len(FEATURE_NAMES)
    champ_tuning = _load_champion_tuning(best_config_path, existing_champ if champ_loaded else None)

    # 2. Tune regularized ensemble via Purged & Embargoed Walk-Forward CV with time decay
    best_l2, best_lr_ll = 250.0, 999.0
    for reg in (100.0, 250.0, 500.0):
        lls = []
        for tr_idx, va_idx in cv_folds:
            sw = compute_time_decay_weights(et_dev[tr_idx], half_life_days=half_life_days)
            m = MLMetaRanker().fit(X_dev[tr_idx], y_dev[tr_idx], l2_reg=reg, sample_weight=sw)
            lls.append(_logloss(y_dev[va_idx], m.predict_proba_batch(X_dev[va_idx])))
        mll = float(np.mean(lls))
        if mll < best_lr_ll:
            best_lr_ll, best_l2 = mll, reg

    tree_grid = [
        {"max_depth": 2, "n_estimators": 80, "learning_rate": 0.04, "min_samples_leaf": 120, "l2_reg": 50.0},
        {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.035, "min_samples_leaf": 150, "l2_reg": 80.0},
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

    # Clamp candidate HPs to ±max_param_shift per cycle relative to Champion
    raw_cand_params: dict[str, Any] = {
        "l2_reg": best_l2,
        "max_depth": best_tree_cfg["max_depth"],
        "n_estimators": best_tree_cfg["n_estimators"],
        "learning_rate": best_tree_cfg["learning_rate"],
        "min_samples_leaf": best_tree_cfg["min_samples_leaf"],
        "eval_threshold": 0.50,
    }
    if best_config_path.exists():
        try:
            bc = __import__("json").loads(best_config_path.read_text(encoding="utf-8"))
            for k in ("trend_adx_threshold", "range_adx_threshold", "trend_atr_stop_mult", "mr_atr_stop_mult", "high_vol_ratio"):
                if k in (bc.get("params") or {}):
                    raw_cand_params[k] = bc["params"][k]
        except Exception:
            pass

    clamped_params, clamp_notes = clamp_parameters(raw_cand_params, champ_tuning, max_rel_shift=max_param_shift)

    # Collect OOF predictions across purged CV folds to select blend weights & threshold causally
    oof_lr, oof_lgb, oof_xgb, oof_y, oof_r, oof_et, oof_fold_id = [], [], [], [], [], [], []
    tree_params_clamped = {
        "max_depth": clamped_params["max_depth"],
        "n_estimators": clamped_params["n_estimators"],
        "learning_rate": clamped_params["learning_rate"],
        "min_samples_leaf": clamped_params["min_samples_leaf"],
        "l2_reg": max(40.0, float(best_tree_cfg["l2_reg"])),
    }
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
        oof_fold_id.append(np.full(len(va_idx), f_id, dtype=np.int32))

    p_cv_lr = np.concatenate(oof_lr)
    p_cv_lgb = np.concatenate(oof_lgb)
    p_cv_xgb = np.concatenate(oof_xgb)
    y_cv = np.concatenate(oof_y)
    r_cv = np.concatenate(oof_r)
    et_cv = np.concatenate(oof_et)
    fid_cv = np.concatenate(oof_fold_id)

    best_weights, best_ens_ll = (0.34, 0.33, 0.33), 999.0
    for w_lr_c, w_g_c, w_x_c in [
        (0.50, 0.25, 0.25),
        (0.40, 0.30, 0.30),
        (0.30, 0.35, 0.35),
        (0.20, 0.40, 0.40),
        (0.25, 0.50, 0.25),
        (0.25, 0.25, 0.50),
        (0.10, 0.45, 0.45),
    ]:
        ll = _logloss(y_cv, w_lr_c * p_cv_lr + w_g_c * p_cv_lgb + w_x_c * p_cv_xgb)
        if ll < best_ens_ll:
            best_ens_ll = ll
            best_weights = (w_lr_c, w_g_c, w_x_c)

    p_cv_ens = best_weights[0] * p_cv_lr + best_weights[1] * p_cv_lgb + best_weights[2] * p_cv_xgb
    # Select operating probability threshold strictly on DEV purged CV OOF predictions
    # Require >= 1% of CV candidates (min 40) to prevent lucky low-sample threshold picking
    min_cv_trades = max(40, int(len(p_cv_ens) * 0.01))
    best_th, best_th_score = 0.45, -999.0
    for th_cand in (0.44, 0.445, 0.45, 0.455, 0.46, 0.465, 0.47, 0.48, 0.50):
        cm = compute_oos_metrics(y_cv, p_cv_ens, r_cv, et_cv, threshold=th_cand)
        if cm["trades"] >= min_cv_trades:
            score_c = float(cm["sharpe"]) + 0.5 * (float(cm["profit_factor"]) - 1.0)
            if score_c > best_th_score:
                best_th_score = score_c
                best_th = th_cand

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
    fold_pos_flags: list[bool] = []
    for f_id in range(len(cv_folds)):
        fm = fid_cv == f_id
        sel = fm & (p_cv_clamped >= eval_th)
        if sel.sum() >= 5:
            fold_pos_flags.append(float(np.mean(r_cv[sel])) > 0.0)
        elif fm.sum() > 0:
            # Sparse high-conviction fold: check top decile of fold probabilities
            q90 = float(np.quantile(p_cv_clamped[fm], 0.90))
            fold_pos_flags.append(float(np.mean(r_cv[fm & (p_cv_clamped >= q90)])) > 0.0)
    wf_pos_frac = float(np.mean(fold_pos_flags)) if fold_pos_flags else 1.0

    # 3. Fit DEV-only Challenger & evaluate strictly on untouched OOS holdout (final 20%)
    sw_dev = compute_time_decay_weights(et_dev, half_life_days=half_life_days)
    oos_lr = MLMetaRanker().fit(X_dev, y_dev, l2_reg=float(clamped_params["l2_reg"]), sample_weight=sw_dev)
    oos_lgb, imp_lgb = _fit_lgbm_model(X_dev, y_dev, sw_dev, tree_params_clamped)
    oos_xgb, imp_xgb = _fit_xgb_model(X_dev, y_dev, sw_dev, tree_params_clamped)
    oos_challenger = MLMetaRanker(
        weights=oos_lr.weights,
        bias=oos_lr.bias,
        mean=oos_lr.mean,
        std=oos_lr.std,
        gbdt=oos_lgb,
        gbdt_weight=w_lgb,
        xgb=oos_xgb,
        xgb_weight=w_xgb,
    )
    p_te_ch = oos_challenger.predict_proba_batch(X_te)
    challenger_oos = compute_oos_metrics(y_te, p_te_ch, r_te, et_te, threshold=eval_th)
    for sw_th in (0.0, 0.44, 0.45, 0.46, 0.48):
        sm = compute_oos_metrics(y_te, p_te_ch, r_te, et_te, threshold=sw_th)
        logger.info(
            "OOS Sweep th=%.2f | N=%4d | WR=%5.1f%% | PF=%4.2f | Sharpe=%+5.2f | DD=%5.1f%% | AvgR=%+.3fR",
            sw_th, sm["trades"], sm["win_rate_pct"], sm["profit_factor"], sm["sharpe"], sm["max_dd_pct"], sm["avg_r"],
        )

    # Also compute PSI drift relative to Champion profile (or DEV profile on bootstrap)
    ref_profile = (
        existing_champ.metadata.get("reference_profile")
        if champ_loaded and existing_champ.metadata.get("reference_profile")
        else build_reference_profile(X_dev, oos_challenger.predict_proba_batch(X_dev))
    )
    psi_stats = compute_psi_against_profile(ref_profile, X_te, p_te_ch)

    champion_oos: dict[str, Any] | None = None
    if champ_loaded:
        p_te_cp = existing_champ.predict_proba_batch(X_te)
        champ_th = float(existing_champ.metadata.get("eval_threshold", eval_th))
        champion_oos = compute_oos_metrics(y_te, p_te_cp, r_te, et_te, threshold=champ_th)

    gcfg = gate_config or GateConfig(min_oos_trades=max(30, min(150, int(len(X_te) * 0.02))))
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
    families_label = "+".join(model_families)

    # Recompute accurate loaded dataset summary if manifest is missing or reflects a smaller subset
    loaded_syms = sorted({s for s, _ in data})
    loaded_candles = sum(len(df_k) for (_s, tf_k), df_k in data.items() if tf_k != "30m")
    loaded_fr = sum(len(fd) for fd in funding_map.values())
    use_manifest_ds = int(lake_manifest.get("symbols_synced", 0)) >= len(loaded_syms) and int(lake_manifest.get("total_candles", 0)) >= loaded_candles
    if use_manifest_ds:
        ds_summary = {
            "symbols_synced": int(lake_manifest.get("symbols_synced", len(loaded_syms))),
            "total_candles": int(lake_manifest.get("total_candles", loaded_candles)),
            "new_candles": int(lake_manifest.get("new_candles", 0)),
            "total_funding_rows": int(lake_manifest.get("total_funding_rows", loaded_fr)),
            "total_gaps": int(lake_manifest.get("total_gaps", 0)),
            "date_min": lake_manifest.get("date_min"),
            "date_max": lake_manifest.get("date_max"),
        }
    else:
        ds_summary = {
            "symbols_synced": len(loaded_syms),
            "total_candles": loaded_candles,
            "new_candles": int(lake_manifest.get("new_candles", 0)),
            "total_funding_rows": loaded_fr,
            "total_gaps": int(lake_manifest.get("total_gaps", 0)),
            "date_min": min(df_k["timestamp"].iloc[0].isoformat() for df_k in data.values()),
            "date_max": max(df_k["timestamp"].iloc[-1].isoformat() for df_k in data.values()),
        }

    now_dt = datetime.now(timezone.utc)
    reg_before = load_registry(models_dir / "registry.json")
    manifest: dict[str, Any] = {
        "schema_version": 4,
        "trained_at": now_dt.isoformat(),
        "promoted": decision.promoted,
        "verdict_summary": decision.summary,
        "gate_reasons": decision.reasons,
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
        "champion_oos_metrics": champion_oos,
        "challenger_oos_metrics": challenger_oos,
        "psi": psi_stats,
        "clamp_notes": clamp_notes,
        "params": clamped_params,
        "top_features": top_features,
        "macro_regime": macro_regime,
        "dataset": ds_summary,
        "rollback_event": rollback_event,
    }

    logger.info(
        "5Y MLOps [%s] | Samples=%d (OOS=%d) | Champ PF=%.2f Sharpe=%.2f DD=%.1f%% | "
        "Chall PF=%.2f Sharpe=%.2f DD=%.1f%% Trades=%d | PSI=%.3f/%.3f | %s",
        families_label,
        len(X),
        len(X_te),
        float((champion_oos or {}).get("profit_factor", 0.0)),
        float((champion_oos or {}).get("sharpe", 0.0)),
        float((champion_oos or {}).get("max_dd_pct", 0.0)),
        float(challenger_oos["profit_factor"]),
        float(challenger_oos["sharpe"]),
        float(challenger_oos["max_dd_pct"]),
        int(challenger_oos["trades"]),
        float(psi_stats["pred_psi"]),
        float(psi_stats["mean_feature_psi"]),
        decision.summary,
    )

    if decision.promoted and not dry_run:
        # Refit production model on full 5Y window using strictly validated, clamped HPs
        sw_full = compute_time_decay_weights(entry_ts, half_life_days=half_life_days)
        prod_lr = MLMetaRanker().fit(X, y, l2_reg=float(clamped_params["l2_reg"]), sample_weight=sw_full)
        prod_lgb, p_imp_lgb = _fit_lgbm_model(X, y, sw_full, tree_params_clamped)
        prod_xgb, p_imp_xgb = _fit_xgb_model(X, y, sw_full, tree_params_clamped)
        prod_model = MLMetaRanker(
            weights=prod_lr.weights,
            bias=prod_lr.bias,
            mean=prod_lr.mean,
            std=prod_lr.std,
            gbdt=prod_lgb,
            gbdt_weight=w_lgb,
            xgb=prod_xgb,
            xgb_weight=w_xgb,
        )
        prod_probs = prod_model.predict_proba_batch(X)
        prod_top_features = _compute_top_features(prod_lr.weights, p_imp_lgb, p_imp_xgb, w_lr, w_lgb, w_xgb, top_k=10)
        manifest["top_features"] = prod_top_features
        prod_meta = {
            "version": 4,
            "trained_at": now_dt.isoformat(),
            "lookback_years": years,
            "half_life_days": half_life_days,
            "model_families": model_families,
            "symbols_count": len(sym_list),
            "features_count": len(FEATURE_NAMES),
            "total_samples": int(len(X)),
            "oos_samples": int(len(X_te)),
            "base_win_rate_pct": round(float(y.mean() * 100.0), 2),
            "l2_reg": clamped_params["l2_reg"],
            "max_depth": clamped_params["max_depth"],
            "n_estimators": clamped_params["n_estimators"],
            "learning_rate": clamped_params["learning_rate"],
            "min_samples_leaf": clamped_params["min_samples_leaf"],
            "eval_threshold": eval_th,
            "lr_weight": w_lr,
            "gbdt_weight": w_lgb,
            "xgb_weight": w_xgb,
            "oos_ens_log_loss": challenger_oos["log_loss"],
            "oos_ens50_pf": challenger_oos["profit_factor"],
            "oos_sharpe": challenger_oos["sharpe"],
            "oos_max_dd_pct": challenger_oos["max_dd_pct"],
            "oos_trades": challenger_oos["trades"],
            "top_features": prod_top_features,
            "reference_profile": build_reference_profile(X, prod_probs),
        }
        with tempfile.TemporaryDirectory() as td:
            tmp_weights = Path(td) / "ml_weights.json"
            prod_model.save(tmp_weights, metadata=prod_meta)
            best_cfg_payload: dict[str, Any] = {}
            if best_config_path.exists():
                try:
                    best_cfg_payload = __import__("json").loads(best_config_path.read_text(encoding="utf-8"))
                except Exception:
                    best_cfg_payload = {}
            best_cfg_payload.setdefault("params", {})
            for k in ("trend_adx_threshold", "range_adx_threshold", "trend_atr_stop_mult", "mr_atr_stop_mult", "high_vol_ratio"):
                if k in clamped_params:
                    best_cfg_payload["params"][k] = clamped_params[k]
            best_cfg_payload["metrics"] = {
                "oos_sharpe": challenger_oos["sharpe"],
                "oos_profit_factor": challenger_oos["profit_factor"],
                "oos_win_rate_pct": challenger_oos["win_rate_pct"],
                "oos_max_dd_pct": challenger_oos["max_dd_pct"],
                "oos_trades": challenger_oos["trades"],
                "oos_log_loss": challenger_oos["log_loss"],
            }
            best_cfg_payload["ml_meta"] = {
                "families": model_families,
                "half_life_days": half_life_days,
                "lookback_years": years,
                "lr_weight": w_lr,
                "gbdt_weight": w_lgb,
                "xgb_weight": w_xgb,
                "eval_threshold": eval_th,
            }
            version = promote_champion(
                tmp_weights,
                best_cfg_payload,
                manifest,
                models_dir=models_dir,
                root_weights_path=save_path,
                root_best_config_path=best_config_path,
                now_utc=now_dt,
            )
            manifest["version"] = version
            manifest["active_version"] = version
    elif not dry_run:
        record_rejection(manifest, models_dir=models_dir, now_utc=now_dt)

    digest_html = format_retrain_digest(manifest)
    manifest["digest_html"] = digest_html
    if send_telegram and not dry_run:
        _send_digest_if_configured(digest_html)
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-year USDⓈ-M Futures anti-rot ML training pipeline")
    p.add_argument("--years", type=int, default=LOOKBACK_YEARS)
    p.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR)
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--skip-sync", action="store_true", help="Read existing Parquet lake without downloading")
    p.add_argument("--no-rest-tail", action="store_true", help="Vision archives only (no REST tail)")
    p.add_argument("--half-life-days", type=float, default=DEFAULT_HALF_LIFE_DAYS)
    p.add_argument("--max-param-shift", type=float, default=MAX_PARAM_REL_SHIFT)
    p.add_argument("--min-oos-trades", type=int, default=None)
    p.add_argument("--dry-run", action="store_true", help="Evaluate Challenger without promoting or sending TG")
    p.add_argument("--send-telegram", action="store_true", help="Send HTML Telegram Retraining Digest")
    return p.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    gcfg = GateConfig(min_oos_trades=args.min_oos_trades) if args.min_oos_trades is not None else None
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
    )
    print(manifest["digest_html"])


if __name__ == "__main__":
    main()
