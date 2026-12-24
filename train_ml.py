"""90-day strictly chronological walk-forward trainer for the v3 ML Ensemble.

Trains & compares:
  1. Standardized L2-regularized Logistic Regression
  2. Shallow regularized pure-NumPy XGBoost-style GBDT
  3. Calibrated LogReg + GBDT Ensemble

Uses inner chronological train/val split inside the first 67% (~60 days) to pick
hyperparameters and blend weight — NEVER peeking at the final 33% (~30 days) OOS
test set. Evaluates LONG vs SHORT and all 4 setup families separately.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import PUBLIC_FAPI_URL
from data_fetcher import fetch_futures_klines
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
    _eval_tree_batch,
    _sigmoid,
    extract_feature_vector,
)

logger = logging.getLogger("binance_futures_bot.train_ml")

TRAIN_SYMBOLS: list[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
    "NEARUSDT", "DOGEUSDT", "TRXUSDT", "ADAUSDT", "SUIUSDT",
    "UNIUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "AAVEUSDT",
    "ARBUSDT", "INJUSDT", "ALGOUSDT", "FETUSDT", "HBARUSDT",
    "XLMUSDT", "BCHUSDT", "ICPUSDT", "OPUSDT", "FILUSDT",
    "RENDERUSDT", "DOTUSDT", "TIAUSDT", "APTUSDT", "ATOMUSDT",
]
TIMEFRAMES: list[str] = ["30m", "1h"]
LOOKBACK_DAYS: int = 90
FEE_RT: float = 0.0008  # 0.08% round-trip taker fee


def _timestamps_to_ns(ts_series: pd.Series) -> np.ndarray:
    """Convert UTC timestamp Series safely to int64 nanoseconds across pandas ms/ns dtypes."""
    dt = pd.to_datetime(ts_series, utc=True)
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns").astype("int64").to_numpy()
    return dt.astype("int64").to_numpy()


def _macd_hist(series: pd.Series) -> pd.Series:
    m = ema(series, 12) - ema(series, 26)
    return m - ema(m, 9)


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -float(np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _align_bias(df: pd.DataFrame, ref_df: pd.DataFrame | None) -> np.ndarray:
    if ref_df is None or len(ref_df) < 60:
        return np.zeros(len(df), dtype=np.int8)
    h = ref_df[["timestamp", "close"]].sort_values("timestamp").copy()
    he20, he50 = ema(h["close"], 20), ema(h["close"], 50)
    h["bias"] = np.where(he20 > he50, 1, np.where(he20 < he50, -1, 0))
    h["bias"] = h["bias"].shift(1).fillna(0)
    h["_ts"] = _timestamps_to_ns(h["timestamp"])
    left = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(len(df))}).sort_values("_ts")
    m = pd.merge_asof(left, h[["_ts", "bias"]], on="_ts", direction="backward")
    return m.sort_values("_pos")["bias"].fillna(0).to_numpy(dtype=np.int8)


def _build_breadth_series(data: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame | None:
    """Build strictly causal 4H universe breadth (% of coins with EMA20 > EMA50)."""
    frames = []
    for s in TRAIN_SYMBOLS:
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
    r["_ts"] = _timestamps_to_ns(r["timestamp"])
    left = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(len(df))}).sort_values("_ts")
    m = pd.merge_asof(left, r[["_ts", col]], on="_ts", direction="backward")
    return m.sort_values("_pos")[col].fillna(default).to_numpy(dtype=np.float64)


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
    max_hold: int = 48,
) -> tuple[list[np.ndarray], list[int], list[float], list[int], list[str], list[str]]:
    if len(df) < 230:
        return [], [], [], [], [], []

    close_s, high_s, low_s, open_s, vol_s = df["close"], df["high"], df["low"], df["open"], df["volume"]
    e20_s, e50_s, e200_s = ema(close_s, 20), ema(close_s, 50), ema(close_s, 200)
    adx_s, pdi_s, mdi_s = adx(df, 14)
    atr_s = atr(df, 14)
    atr_med_s = atr_s.rolling(80, min_periods=20).median()
    rsi_s = rsi(close_s, 14)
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

    opens = open_s.to_numpy(float)
    highs = high_s.to_numpy(float)
    lows = low_s.to_numpy(float)
    closes = close_s.to_numpy(float)
    vols = vol_s.to_numpy(float)
    e20, e50, e200 = e20_s.to_numpy(float), e50_s.to_numpy(float), e200_s.to_numpy(float)
    adx_a, pdi_a, mdi_a = adx_s.to_numpy(float), pdi_s.to_numpy(float), mdi_s.to_numpy(float)
    atr_a, atr_med_a = atr_s.to_numpy(float), atr_med_s.to_numpy(float)
    rsi_a, mh_a = rsi_s.to_numpy(float), mh_s.to_numpy(float)
    bb_bw_a, bb_avg_a = bb_bw_s.to_numpy(float), bb_bw_avg_s.to_numpy(float)
    dc_u, dc_l, vol_avg = dc_u_s.to_numpy(float), dc_l_s.to_numpy(float), vol_sma_s.to_numpy(float)
    vwap_a, er_a = vwap_s.to_numpy(float), er_s.to_numpy(float)
    td1_a, td5_a = td_s.to_numpy(float), td5_s.to_numpy(float)
    r6_a, r24_a = r6_s.fillna(0.0).to_numpy(float), r24_s.fillna(0.0).to_numpy(float)
    ts_ns = _timestamps_to_ns(df["timestamp"])
    hours = df["timestamp"].dt.hour.to_numpy()

    X_list, y_list, r_list, t_list, dir_list, setup_list = [], [], [], [], [], []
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

        bw_prev = bb_bw_a[i - 1] if (i >= 1 and np.isfinite(bb_bw_a[i - 1])) else bb_bw_a[i]
        squeeze_on = np.isfinite(bb_avg_a[i]) and bb_avg_a[i] > 0 and (bw_prev < 0.78 * bb_avg_a[i]) and (bb_bw_a[i] > bw_prev)

        # 4 symmetric setup families
        pb_l = (lows[i] <= e20[i] * 1.002) and (closes[i] > e20[i]) and (closes[i] > opens[i]) and (e20[i] > e50[i])
        pb_s = (highs[i] >= e20[i] * 0.998) and (closes[i] < e20[i]) and (closes[i] < opens[i]) and (e20[i] < e50[i])
        bo_l = np.isfinite(dc_u[i]) and (closes[i] > dc_u[i]) and (vr >= 1.25) and (e20[i] > e50[i])
        bo_s = np.isfinite(dc_l[i]) and (closes[i] < dc_l[i]) and (vr >= 1.25) and (e20[i] < e50[i])
        sq_l = squeeze_on and (closes[i] > opens[i]) and (closes[i] > e20[i]) and (vr >= 1.25)
        sq_s = squeeze_on and (closes[i] < opens[i]) and (closes[i] < e20[i]) and (vr >= 1.25)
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
        fee_r = (entry * FEE_RT) / stop_dist
        hit_tp1 = False
        exit_r = 0.0
        exit_idx = min(i + 1 + max_hold, n - 1)

        for j in range(i + 1, min(i + 1 + max_hold, n)):
            if d == 1:
                if lows[j] <= cur_sl:
                    exit_r = (0.5 * 1.5 - fee_r) if hit_tp1 else (-1.0 - fee_r)
                    exit_idx = j
                    break
                if not hit_tp1 and highs[j] >= tp1:
                    hit_tp1 = True
                    cur_sl = entry * (1.0 + FEE_RT)
                if highs[j] >= tp2:
                    exit_r = 0.5 * 1.5 + 0.5 * 2.5 - fee_r
                    exit_idx = j
                    break
            else:
                if highs[j] >= cur_sl:
                    exit_r = (0.5 * 1.5 - fee_r) if hit_tp1 else (-1.0 - fee_r)
                    exit_idx = j
                    break
                if not hit_tp1 and lows[j] <= tp1:
                    hit_tp1 = True
                    cur_sl = entry * (1.0 - FEE_RT)
                if lows[j] <= tp2:
                    exit_r = 0.5 * 1.5 + 0.5 * 2.5 - fee_r
                    exit_idx = j
                    break
        else:
            exit_r = ((closes[exit_idx] - entry) * d / stop_dist) - fee_r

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
        )
        X_list.append(feat)
        y_list.append(1 if exit_r > 0 else 0)
        r_list.append(float(exit_r))
        t_list.append(int(ts_ns[i]))
        dir_list.append(direction)
        setup_list.append(setup_type)
        i = exit_idx + 1

    return X_list, y_list, r_list, t_list, dir_list, setup_list


def _print_stats(label: str, sub_r: np.ndarray) -> None:
    if len(sub_r) == 0:
        return
    wins = sub_r[sub_r > 0]
    losses = np.abs(sub_r[sub_r < 0])
    wr = len(wins) / len(sub_r) * 100.0
    pf = wins.sum() / losses.sum() if losses.sum() > 0 else 99.9
    print(f"{label:26s} | N={len(sub_r):4d} | WR={wr:5.1f}% | PF={pf:4.2f} | AvgR={sub_r.mean():+.3f}R | TotalR={sub_r.sum():+7.1f}R")


def train_and_validate(days: int = LOOKBACK_DAYS, save_path: Path = WEIGHTS_PATH) -> dict:
    needed = [(s, tf) for s in TRAIN_SYMBOLS for tf in (*TIMEFRAMES, "4h")]
    data: dict[tuple[str, str], pd.DataFrame] = {}

    def _fetch(pair: tuple[str, str]):
        s, tf = pair
        try:
            d = days if tf != "4h" else max(days, 105)
            return pair, fetch_futures_klines(s, tf, days=d, base_url=PUBLIC_FAPI_URL, use_cache=True)
        except Exception as exc:
            logger.warning("Fetch error %s %s: %s", s, tf, exc)
            return pair, None

    logger.info("Fetching %d-day history (with taker_buy_base orderflow) for %d pairs...", days, len(TRAIN_SYMBOLS))
    with ThreadPoolExecutor(max_workers=12) as pool:
        for pair, df in pool.map(_fetch, needed):
            if df is not None and not df.empty:
                data[pair] = df

    breadth_df = _build_breadth_series(data)
    btc_4h = data.get(("BTCUSDT", "4h"))
    btc_ret_map = {tf: _build_btc_returns(data.get(("BTCUSDT", tf))) for tf in TIMEFRAMES}

    X_all, y_all, r_all, t_all, d_all, s_all = [], [], [], [], [], []
    for s in TRAIN_SYMBOLS:
        htf = data.get((s, "4h"))
        for tf in TIMEFRAMES:
            df = data.get((s, tf))
            if df is None:
                continue
            xl, yl, rl, tl, dl, sl = _build_samples_for_pair(
                s, tf, df, htf, btc_4h, btc_ret_map.get(tf), breadth_df
            )
            X_all.extend(xl)
            y_all.extend(yl)
            r_all.extend(rl)
            t_all.extend(tl)
            d_all.extend(dl)
            s_all.extend(sl)

    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.float64)
    r = np.array(r_all, dtype=np.float64)
    ts = np.array(t_all, dtype=np.int64)
    dirs = np.array(d_all)
    setups = np.array(s_all)
    order = np.argsort(ts)
    X, y, r, ts, dirs, setups = X[order], y[order], r[order], ts[order], dirs[order], setups[order]

    # Strict 2-way outer chronological split:
    #   [0 .. 67%] DEV (3-fold expanding CV for HP & blend selection) | [67% .. 100%] UNTOUCHED OOS test
    split_oos = int(len(X) * 0.67)
    X_dev, y_dev = X[:split_oos], y[:split_oos]
    X_te, y_te, r_te, d_te, s_te = X[split_oos:], y[split_oos:], r[split_oos:], dirs[split_oos:], setups[split_oos:]

    # Build 3 expanding chronological CV folds inside DEV
    cv_folds = [
        (int(len(X_dev) * 0.40), int(len(X_dev) * 0.60)),
        (int(len(X_dev) * 0.60), int(len(X_dev) * 0.80)),
        (int(len(X_dev) * 0.80), len(X_dev)),
    ]

    # 1. Choose LogReg L2 regularization by mean 3-fold CV log-loss (stronger reg prevents collinear blowup)
    best_reg, best_lr_cv_ll = 100.0, 999.0
    for reg in (40.0, 100.0, 250.0, 500.0):
        lls = []
        for s0, s1 in cv_folds:
            m = MLMetaRanker().fit(X_dev[:s0], y_dev[:s0], l2_reg=reg)
            lls.append(_logloss(y_dev[s0:s1], m.predict_proba_batch(X_dev[s0:s1])))
        mll = float(np.mean(lls))
        if mll < best_lr_cv_ll:
            best_lr_cv_ll, best_reg = mll, reg

    # 2. Choose GBDT config + optimal tree count by mean 3-fold CV log-loss
    best_gbdt_cfg = (3, 45.0, 90)
    best_n_trees = 35
    best_gb_cv_ll = 999.0
    for depth, lam, min_leaf in [(2, 35.0, 80), (3, 45.0, 90), (3, 80.0, 120)]:
        # Track log-loss curve across trees on all 3 expanding folds
        fold_curves = []
        for s0, s1 in cv_folds:
            gb = PureNumpyGBDT().fit(
                X_dev[:s0], y_dev[:s0], None, None,
                n_estimators=70, max_depth=depth, lr=0.05,
                min_samples_leaf=min_leaf, l2_lambda=lam, gamma=0.15,
                subsample=0.75, colsample=0.65, seed=42,
            )
            xv, yv = X_dev[s0:s1], y_dev[s0:s1]
            z = np.full(len(xv), gb.base_logit, dtype=np.float64)
            curve = []
            for tree in gb.trees:
                z += gb.lr * _eval_tree_batch(tree, xv)
                curve.append(_logloss(yv, np.clip(_sigmoid(z), 0.05, 0.95)))
            fold_curves.append(curve)
        mean_curve = np.mean(np.array(fold_curves), axis=0)
        idx_min = int(np.argmin(mean_curve))
        if float(mean_curve[idx_min]) < best_gb_cv_ll:
            best_gb_cv_ll = float(mean_curve[idx_min])
            best_gbdt_cfg = (depth, lam, min_leaf)
            best_n_trees = max(15, idx_min + 1)

    # 3. Choose Ensemble blend weight by mean 3-fold CV log-loss
    oof_lr_preds, oof_gb_preds, oof_y = [], [], []
    for s0, s1 in cv_folds:
        m_lr = MLMetaRanker().fit(X_dev[:s0], y_dev[:s0], l2_reg=best_reg)
        m_gb = PureNumpyGBDT().fit(
            X_dev[:s0], y_dev[:s0], None, None,
            n_estimators=best_n_trees, max_depth=best_gbdt_cfg[0], lr=0.05,
            min_samples_leaf=best_gbdt_cfg[2], l2_lambda=best_gbdt_cfg[1],
            gamma=0.15, subsample=0.75, colsample=0.65, seed=42,
        )
        oof_lr_preds.append(m_lr.predict_proba_batch(X_dev[s0:s1]))
        oof_gb_preds.append(m_gb.predict_proba_batch(X_dev[s0:s1]))
        oof_y.append(y_dev[s0:s1])
    p_lr_cv = np.concatenate(oof_lr_preds)
    p_gb_cv = np.concatenate(oof_gb_preds)
    y_cv = np.concatenate(oof_y)
    best_w, best_ens_cv_ll = 1.0, 999.0
    for w in (0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 1.0):
        ll = _logloss(y_cv, (1.0 - w) * p_lr_cv + w * p_gb_cv)
        if ll < best_ens_cv_ll:
            best_ens_cv_ll, best_w = ll, w

    # 4. Fit OOS-evaluation models on full dev (first 67%) with 3-fold-CV-chosen hyperparameters
    oos_lr = MLMetaRanker().fit(X_dev, y_dev, l2_reg=best_reg)
    oos_gb = PureNumpyGBDT().fit(
        X_dev, y_dev, None, None,
        n_estimators=best_n_trees,
        max_depth=best_gbdt_cfg[0],
        lr=0.05,
        min_samples_leaf=best_gbdt_cfg[2],
        l2_lambda=best_gbdt_cfg[1],
        gamma=0.15,
        subsample=0.75,
        colsample=0.65,
        seed=42,
    )
    oos_ens = MLMetaRanker(
        weights=oos_lr.weights, bias=oos_lr.bias, mean=oos_lr.mean, std=oos_lr.std,
        gbdt=oos_gb, gbdt_weight=best_w,
    )

    p_te_lr = oos_lr.predict_proba_batch(X_te)
    p_te_gb = oos_gb.predict_proba_batch(X_te)
    p_te_ens = oos_ens.predict_proba_batch(X_te)
    ll_te_lr = _logloss(y_te, p_te_lr)
    ll_te_gb = _logloss(y_te, p_te_gb)
    ll_te_ens = _logloss(y_te, p_te_ens)

    print(f"\n=== 90-DAY STRICT OOS VALIDATION (Dev={len(X_dev)}, Untouched OOS={len(X_te)}, Features={len(FEATURE_NAMES)}) ===")
    print(f"3-Fold CV LogLoss -> LR={best_lr_cv_ll:.4f} (L2={best_reg}) | GBDT={best_gb_cv_ll:.4f} (d={best_gbdt_cfg[0]}, lam={best_gbdt_cfg[1]}, leaf={best_gbdt_cfg[2]}, t={best_n_trees}) | ENS={best_ens_cv_ll:.4f} (w_gb={best_w:.2f})")
    print(f"Untouched OOS LogLoss -> LogReg: {ll_te_lr:.4f} | GBDT: {ll_te_gb:.4f} | Ensemble: {ll_te_ens:.4f}\n")

    for label, mask in [
        ("ALL OOS (baseline)", np.ones(len(X_te), dtype=bool)),
        ("ENS P(Win) >= 0.45", p_te_ens >= 0.45),
        ("ENS P(Win) >= 0.48", p_te_ens >= 0.48),
        ("ENS P(Win) >= 0.50", p_te_ens >= 0.50),
        ("ENS P(Win) >= 0.53", p_te_ens >= 0.53),
        ("ENS P(Win) >= 0.55", p_te_ens >= 0.55),
    ]:
        _print_stats(label, r_te[mask])

    print("\n--- OOS Breakdown by Direction ---")
    for d_name in ("LONG", "SHORT"):
        _print_stats(f"{d_name} (all)", r_te[d_te == d_name])
        _print_stats(f"{d_name} (ENS >= 0.48)", r_te[(d_te == d_name) & (p_te_ens >= 0.48)])
        _print_stats(f"{d_name} (ENS >= 0.50)", r_te[(d_te == d_name) & (p_te_ens >= 0.50)])

    print("\n--- OOS Breakdown by Setup Family ---")
    for st in ("Trend Pullback", "Volume Breakout", "Liquidity Sweep"):
        _print_stats(f"{st} (all)", r_te[s_te == st])
        _print_stats(f"{st} (>=0.48)", r_te[(s_te == st) & (p_te_ens >= 0.48)])
        _print_stats(f"{st} (>=0.50)", r_te[(s_te == st) & (p_te_ens >= 0.50)])

    pairs = sorted(zip(FEATURE_NAMES, oos_lr.weights), key=lambda kv: abs(kv[1]), reverse=True)
    print("\nTop learned LogReg features (v3):")
    for name, w in pairs[:12]:
        print(f"  {name:18s}: {w:+.4f}")

    # 5. Refit production ensemble on ALL 90 days using inner-chosen hyperparameters
    final_lr = MLMetaRanker().fit(X, y, l2_reg=best_reg)
    final_gb = PureNumpyGBDT().fit(
        X, y, None, None,
        n_estimators=best_n_trees,
        max_depth=best_gbdt_cfg[0],
        lr=0.05,
        min_samples_leaf=best_gbdt_cfg[2],
        l2_lambda=best_gbdt_cfg[1],
        gamma=0.15,
        subsample=0.75,
        colsample=0.65,
        seed=42,
    )
    final_model = MLMetaRanker(
        weights=final_lr.weights, bias=final_lr.bias, mean=final_lr.mean, std=final_lr.std,
        gbdt=final_gb, gbdt_weight=best_w,
    )

    oos_base_pf = float(r_te[r_te > 0].sum() / max(abs(r_te[r_te < 0].sum()), 1e-9))
    m50 = p_te_ens >= 0.50
    m53 = p_te_ens >= 0.53
    meta = {
        "version": 3,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "lookback_days": days,
        "symbols_count": len(TRAIN_SYMBOLS),
        "features_count": len(FEATURE_NAMES),
        "total_samples": int(len(X)),
        "base_win_rate_pct": round(float(y.mean() * 100.0), 2),
        "l2_reg": best_reg,
        "gbdt_trees": best_n_trees,
        "gbdt_depth": best_gbdt_cfg[0],
        "gbdt_weight": best_w,
        "oos_samples": int(len(X_te)),
        "oos_lr_log_loss": round(ll_te_lr, 4),
        "oos_gbdt_log_loss": round(ll_te_gb, 4),
        "oos_ens_log_loss": round(ll_te_ens, 4),
        "oos_baseline_pf": round(oos_base_pf, 2),
        "oos_ens50_pf": round(float(r_te[m50 & (r_te > 0)].sum() / max(abs(r_te[m50 & (r_te < 0)].sum()), 1e-9)), 2) if m50.sum() > 0 else 0.0,
        "oos_ens53_pf": round(float(r_te[m53 & (r_te > 0)].sum() / max(abs(r_te[m53 & (r_te < 0)].sum()), 1e-9)), 2) if m53.sum() > 0 else 0.0,
    }
    final_model.save(save_path, metadata=meta)
    return meta


if __name__ == "__main__":
    setup_logger()
    train_and_validate()
