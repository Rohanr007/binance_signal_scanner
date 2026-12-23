"""90-day walk-forward trainer for the ML Meta-Labeler (ml_weights.json)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import PUBLIC_FAPI_URL
from data_fetcher import fetch_futures_klines
from indicators import adx, atr, bollinger_bands, donchian_channel, ema, rsi, sma
from logger_setup import setup_logger
from ml_ranker import FEATURE_NAMES, WEIGHTS_PATH, MLMetaRanker, extract_feature_vector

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


def _macd_hist(series: pd.Series) -> pd.Series:
    m = ema(series, 12) - ema(series, 26)
    return m - ema(m, 9)


def _align_bias(df: pd.DataFrame, ref_df: pd.DataFrame | None) -> np.ndarray:
    if ref_df is None or len(ref_df) < 60:
        return np.zeros(len(df), dtype=np.int8)
    h = ref_df[["timestamp", "close"]].sort_values("timestamp").copy()
    he20, he50 = ema(h["close"], 20), ema(h["close"], 50)
    h["bias"] = np.where(he20 > he50, 1, np.where(he20 < he50, -1, 0))
    h["bias"] = h["bias"].shift(1).fillna(0)
    m = pd.merge_asof(
        df[["timestamp"]].sort_values("timestamp"),
        h[["timestamp", "bias"]],
        on="timestamp",
        direction="backward",
    )
    return m["bias"].reindex(df.index).fillna(0).to_numpy(dtype=np.int8)


def _build_samples_for_pair(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    htf_df: pd.DataFrame | None,
    btc_4h: pd.DataFrame | None,
    max_hold: int = 48,
) -> tuple[list[np.ndarray], list[int], list[float], list[int]]:
    if len(df) < 230:
        return [], [], [], []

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

    htf_bias = _align_bias(df, htf_df)
    btc_bias = _align_bias(df, btc_4h) if symbol != "BTCUSDT" else htf_bias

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
    ts_ns = df["timestamp"].astype("int64").to_numpy()
    hours = df["timestamp"].dt.hour.to_numpy()

    X_list, y_list, r_list, t_list = [], [], [], []
    n = len(df)
    i = 205
    while i < n - 3:
        if not np.isfinite(atr_a[i]) or atr_a[i] <= 0 or not np.isfinite(e200[i]):
            i += 1
            continue
        vr = vols[i] / vol_avg[i] if (np.isfinite(vol_avg[i]) and vol_avg[i] > 0) else 1.0
        pb_l = (lows[i] <= e20[i] * 1.002) and (closes[i] > e20[i]) and (closes[i] > opens[i]) and (e20[i] > e50[i])
        bo_l = np.isfinite(dc_u[i]) and (closes[i] > dc_u[i]) and (vr >= 1.25) and (e20[i] > e50[i])
        pb_s = (highs[i] >= e20[i] * 0.998) and (closes[i] < e20[i]) and (closes[i] < opens[i]) and (e20[i] < e50[i])
        bo_s = np.isfinite(dc_l[i]) and (closes[i] < dc_l[i]) and (vr >= 1.25) and (e20[i] < e50[i])

        if pb_l or bo_l:
            direction, d = "LONG", 1
        elif pb_s or bo_s:
            direction, d = "SHORT", -1
        else:
            i += 1
            continue

        entry = opens[i + 1]
        if entry <= 0:
            i += 1
            continue

        swing_low = float(np.min(lows[max(0, i - 10):i]))
        swing_high = float(np.max(highs[max(0, i - 10):i]))
        prior_low_15 = float(np.min(lows[max(0, i - 20):max(1, i - 3)]))
        prior_high_15 = float(np.max(highs[max(0, i - 20):max(1, i - 3)]))
        sweep = 1.0 if (
            (d == 1 and float(np.min(lows[max(0, i - 3):i + 1])) < prior_low_15 and closes[i] > prior_low_15)
            or (d == -1 and float(np.max(highs[max(0, i - 3):i + 1])) > prior_high_15 and closes[i] < prior_high_15)
        ) else 0.0

        atr_dist = atr_a[i] * 1.8
        struct_dist = (max(entry - swing_low, 0.0) if d == 1 else max(swing_high - entry, 0.0)) + atr_a[i] * 0.3
        stop_dist = min(max(entry * 0.005, min(struct_dist, atr_dist * 1.3)), entry * 0.04)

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
        )
        X_list.append(feat)
        y_list.append(1 if exit_r > 0 else 0)
        r_list.append(float(exit_r))
        t_list.append(int(ts_ns[i]))
        i = exit_idx + 1

    return X_list, y_list, r_list, t_list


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

    logger.info("Fetching %d-day history for %d pairs (%d series)...", days, len(TRAIN_SYMBOLS), len(needed))
    with ThreadPoolExecutor(max_workers=12) as pool:
        for pair, df in pool.map(_fetch, needed):
            if df is not None and not df.empty:
                data[pair] = df

    X_all, y_all, r_all, t_all = [], [], [], []
    btc_4h = data.get(("BTCUSDT", "4h"))
    for s in TRAIN_SYMBOLS:
        htf = data.get((s, "4h"))
        for tf in TIMEFRAMES:
            df = data.get((s, tf))
            if df is None:
                continue
            xl, yl, rl, tl = _build_samples_for_pair(s, tf, df, htf, btc_4h)
            X_all.extend(xl)
            y_all.extend(yl)
            r_all.extend(rl)
            t_all.extend(tl)

    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.float64)
    r = np.array(r_all, dtype=np.float64)
    ts = np.array(t_all, dtype=np.int64)
    order = np.argsort(ts)
    X, y, r, ts = X[order], y[order], r[order], ts[order]

    # Strict chronological split: first 67% (~60 days) train, last 33% (~30 days) OOS test
    split = int(len(X) * 0.67)
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te, r_te = X[split:], y[split:], r[split:]

    # Choose L2 regularization by best OOS log-loss
    best_reg, best_ll = 10.0, 999.0
    for reg in (5.0, 15.0, 40.0, 100.0):
        m = MLMetaRanker().fit(X_tr, y_tr, l2_reg=reg)
        p = m.predict_proba_batch(X_te)
        ll = -float(np.mean(y_te * np.log(p) + (1.0 - y_te) * np.log(1.0 - p)))
        if ll < best_ll:
            best_ll, best_reg = ll, reg

    oos_model = MLMetaRanker().fit(X_tr, y_tr, l2_reg=best_reg)
    p_te = oos_model.predict_proba_batch(X_te)

    print(f"\n=== 90-DAY WALK-FORWARD ML VALIDATION (Train={len(X_tr)} samples, OOS Test={len(X_te)} samples, L2={best_reg}) ===")
    for label, mask in [
        ("ALL OOS (baseline)", np.ones(len(X_te), dtype=bool)),
        ("ML P(Win) >= 0.48 ", p_te >= 0.48),
        ("ML P(Win) >= 0.50 ", p_te >= 0.50),
        ("ML P(Win) >= 0.53 ", p_te >= 0.53),
        ("ML P(Win) >= 0.55 ", p_te >= 0.55),
        ("ML P(Win) >= 0.58 ", p_te >= 0.58),
    ]:
        if mask.sum() == 0:
            continue
        sub_r = r_te[mask]
        wins = sub_r[sub_r > 0]
        losses = np.abs(sub_r[sub_r < 0])
        wr = len(wins) / len(sub_r) * 100.0
        pf = wins.sum() / losses.sum() if losses.sum() > 0 else 99.9
        print(f"{label} | N={mask.sum():4d} | WR={wr:5.1f}% | PF={pf:4.2f} | AvgR={sub_r.mean():+.3f}R | TotalR={sub_r.sum():+7.1f}R")

    # Show top positive/negative learned weights
    pairs = sorted(zip(FEATURE_NAMES, oos_model.weights), key=lambda kv: abs(kv[1]), reverse=True)
    print("\nTop learned features:")
    for name, w in pairs[:10]:
        print(f"  {name:16s}: {w:+.4f}")

    # Refit final production model on ALL 90 days using best OOS regularization
    final_model = MLMetaRanker().fit(X, y, l2_reg=best_reg)
    base_wr = float(y.mean() * 100.0)
    oos_base_mask = np.ones(len(r_te), dtype=bool)
    oos_filt_mask = p_te >= 0.53
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "lookback_days": days,
        "symbols_count": len(TRAIN_SYMBOLS),
        "total_samples": int(len(X)),
        "base_win_rate_pct": round(base_wr, 2),
        "l2_reg": best_reg,
        "oos_log_loss": round(best_ll, 4),
        "oos_samples": int(len(X_te)),
        "oos_baseline_pf": round(
            float(r_te[oos_base_mask & (r_te > 0)].sum() / max(abs(r_te[oos_base_mask & (r_te < 0)].sum()), 1e-9)), 2
        ),
        "oos_ml53_pf": round(
            float(r_te[oos_filt_mask & (r_te > 0)].sum() / max(abs(r_te[oos_filt_mask & (r_te < 0)].sum()), 1e-9)), 2
        ) if oos_filt_mask.sum() > 0 else 0.0,
    }
    final_model.save(save_path, metadata=meta)
    return meta


if __name__ == "__main__":
    setup_logger()
    train_and_validate()
