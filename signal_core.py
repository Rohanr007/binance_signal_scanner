"""Shared canonical entry, filter, exit, cost, 1m live tracking, and statistical proof logic.

Used identically by:
  - `signal_bot.py` (live scanner & 1m ledger tracker)
  - `train_ml.py` (5-year walk-forward & holdout trainer)
  - `profit_experiments.py` (one-by-one out-of-sample profit research)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import DEFAULT_SLIPPAGE_RATE, MAKER_FEE_RATE, TAKER_FEE_RATE, TIMEFRAME_TO_MS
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

# Canonical trade costs (realistic perpetual execution assumptions)
ENTRY_TAKER_COST: float = TAKER_FEE_RATE + DEFAULT_SLIPPAGE_RATE   # 0.09% (4 bps fee + 5 bps slip)
STOP_TAKER_COST: float = TAKER_FEE_RATE + DEFAULT_SLIPPAGE_RATE    # 0.09% (4 bps fee + 5 bps slip)
TP_MAKER_COST: float = MAKER_FEE_RATE                              # 0.02% resting limit TP
ENTRY_MAKER_COST: float = MAKER_FEE_RATE                           # 0.02% resting limit entry (0 slip if filled)
EXPIRY_TAKER_COST: float = TAKER_FEE_RATE + DEFAULT_SLIPPAGE_RATE  # 0.09% market close on expiry

DEFAULT_STOP_ATR_MULT: float = 1.8
DEFAULT_TP1_R: float = 1.5
DEFAULT_TP2_R: float = 2.5
DEFAULT_TP3_R: float = 3.5
DEFAULT_TP1_WEIGHT: float = 0.5
DEFAULT_LIMIT_ENTRY_ATR_OFFSET: float = 0.50  # Resting pullback limit entry (Phase 5 verified)
DEFAULT_LIMIT_FILL_WINDOW_S: int = 3600       # 1h fill window; cancel if unfilled
MIN_STOP_PCT: float = 0.005
MAX_STOP_PCT: float = 0.04
DEFAULT_MAX_HOLD_BARS: int = 48
MAX_ALERTS_PER_SCAN: int = 5

# Canonical entry / filter constants shared by training, portfolio backtest, and live scanner
MIN_PULLBACK_SCORE: int = 70
MIN_BREAKOUT_SCORE: int = 80
MIN_VOLUME_RATIO: float = 0.85
MIN_SR_ROOM_R_PULLBACK: float = 0.90
MAX_ATR_PCT_1H: float = 1.9 * 1.4  # 2.66% cap on 1h
MAX_ATR_PCT_4H: float = 3.5 * 1.4  # 4.90% cap on 4h
MAX_ATR_PCT_BY_TF: dict[str, float] = {
    "15m": 0.9 * 1.4,
    "30m": 1.4 * 1.4,
    "1h": MAX_ATR_PCT_1H,
    "4h": MAX_ATR_PCT_4H,
}
DEFAULT_RISK_PER_TRADE_PCT: float = 0.005  # 0.5% risk per trade


def resolve_closed_frame(
    df: pd.DataFrame,
    timeframe: str,
    now_ts: float | None = None,
) -> pd.DataFrame:
    """Strictly exclude the forming candle unless its UTC close time already passed.

    Accepts newly closed bars within a window of `max(4h, tf + 2h)` so 4h bars closing
    at `00, 04, 08, 12, 16, 20 UTC` are recognized immediately instead of being skipped.
    """
    if df is None or df.empty:
        return df
    tf_ms = TIMEFRAME_TO_MS.get(timeframe, 3_600_000)
    last_ts = df["timestamp"].iloc[-1] if "timestamp" in df.columns else None
    is_last_closed = False
    if last_ts is not None and pd.notna(last_ts):
        try:
            open_ms = int(pd.Timestamp(last_ts).timestamp() * 1000)
            now_ms = int((time.time() if now_ts is None else now_ts) * 1000)
            max_age_ms = max(4 * 3_600_000, tf_ms + 2 * 3_600_000)
            if 0 <= (now_ms - open_ms) < max_age_ms and now_ms >= open_ms + tf_ms + 2000:
                is_last_closed = True
        except (ValueError, TypeError, OverflowError):
            is_last_closed = False
    return df if is_last_closed else df.iloc[:-1]


def resample_closed_1d_from_4h(
    df_4h: pd.DataFrame | None,
    *,
    now_ts: float | None = None,
    assume_closed: bool = False,
) -> pd.DataFrame:
    """Build strictly closed UTC daily candles from complete 6-bar closed 4h UTC days."""
    empty_cols = ["timestamp", "open", "high", "low", "close", "volume"]
    if df_4h is None or len(df_4h) < 6:
        return pd.DataFrame(columns=empty_cols)
    src = df_4h if assume_closed else resolve_closed_frame(df_4h, "4h", now_ts=now_ts)
    if src is None or len(src) < 6:
        return pd.DataFrame(columns=empty_cols)
    d = src.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    agg: dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    for col in ("quote_volume", "trades", "taker_buy_base"):
        if col in d.columns:
            agg[col] = "sum"
    counts = d["close"].resample("1D", label="left", closed="left").count()
    out = d.resample("1D", label="left", closed="left").agg(agg)
    out = out[counts == 6].dropna(subset=["open", "high", "low", "close"])
    return out.reset_index()


def signal_fill_window_seconds(timeframe: str) -> int:
    """Return resting limit fill window in seconds (`4h` standalone uses 4h; `1h`/`1h+4h` use 1h)."""
    tf = str(timeframe).lower()
    if tf == "4h":
        return 4 * 3600
    return DEFAULT_LIMIT_FILL_WINDOW_S


def signal_expiry_seconds(timeframe: str, max_hold_bars: int = DEFAULT_MAX_HOLD_BARS) -> int:
    """Return holding-window expiry in seconds (`4h` standalone = 48 * 4h = 192h; `1h`/`1h+4h` = 48h)."""
    tf = str(timeframe).lower()
    if tf == "4h":
        return max_hold_bars * 4 * 3600
    return max_hold_bars * 3600


def timestamps_to_ns(ts_series: pd.Series) -> np.ndarray:
    """Normalize UTC timestamps safely to int64 nanoseconds across pandas ms/ns dtypes."""
    dt = pd.to_datetime(ts_series, utc=True)
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns").astype("int64").to_numpy()
    return dt.astype("int64").to_numpy()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))


def compute_indicator_frame(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute vectorized causal indicator arrays shared between training and live scanner."""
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
    macd_line = ema(close_s, 12) - ema(close_s, 26)
    mh_s = macd_line - ema(macd_line, 9)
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
    return {
        "open": open_s.to_numpy(dtype=float),
        "high": high_s.to_numpy(dtype=float),
        "low": low_s.to_numpy(dtype=float),
        "close": close_s.to_numpy(dtype=float),
        "volume": vol_s.to_numpy(dtype=float),
        "e20": e20_s.to_numpy(dtype=float),
        "e50": e50_s.to_numpy(dtype=float),
        "e200": e200_s.to_numpy(dtype=float),
        "adx": adx_s.to_numpy(dtype=float),
        "pdi": pdi_s.to_numpy(dtype=float),
        "mdi": mdi_s.to_numpy(dtype=float),
        "atr": atr_s.to_numpy(dtype=float),
        "atr_med": atr_med_s.to_numpy(dtype=float),
        "rsi": rsi_s.to_numpy(dtype=float),
        "rsi_z": rsi_z_s.to_numpy(dtype=float),
        "log_r6": log_r6_s.to_numpy(dtype=float),
        "mh": mh_s.to_numpy(dtype=float),
        "bb_bw": bb_bw_s.to_numpy(dtype=float),
        "bb_avg": bb_bw_avg_s.to_numpy(dtype=float),
        "dc_u": dc_u_s.to_numpy(dtype=float),
        "dc_l": dc_l_s.to_numpy(dtype=float),
        "vol_avg": vol_sma_s.to_numpy(dtype=float),
        "vwap": vwap_s.to_numpy(dtype=float),
        "er": er_s.to_numpy(dtype=float),
        "td1": td_s.to_numpy(dtype=float),
        "td5": td5_s.to_numpy(dtype=float),
        "r6": r6_s.fillna(0.0).to_numpy(dtype=float),
        "r24": r24_s.fillna(0.0).to_numpy(dtype=float),
    }


def detect_raw_triggers(
    ind: dict[str, np.ndarray],
    i: int,
) -> dict[str, bool]:
    """Evaluate the 3 symmetric setup families strictly using closed bar `i`."""
    opens, highs, lows, closes, vols = ind["open"], ind["high"], ind["low"], ind["close"], ind["volume"]
    e20, e50, rsi_a, dc_u, dc_l = ind["e20"], ind["e50"], ind["rsi"], ind["dc_u"], ind["dc_l"]
    vol_avg, td1 = ind["vol_avg"], ind["td1"]

    vr = vols[i] / vol_avg[i] if (np.isfinite(vol_avg[i]) and vol_avg[i] > 0) else 1.0
    rng = max(highs[i] - lows[i], 1e-12)
    lower_wick = (min(opens[i], closes[i]) - lows[i]) / rng
    upper_wick = (highs[i] - max(opens[i], closes[i])) / rng

    prior_low_15 = float(np.min(lows[max(0, i - 20):max(1, i - 3)]))
    prior_high_15 = float(np.max(highs[max(0, i - 20):max(1, i - 3)]))
    long_sweep = (float(np.min(lows[max(0, i - 3):i + 1])) < prior_low_15) and (closes[i] > prior_low_15)
    short_sweep = (float(np.max(highs[max(0, i - 3):i + 1])) > prior_high_15) and (closes[i] < prior_high_15)

    pb_long = (lows[i] <= e20[i] * 1.002) and (closes[i] > e20[i]) and (closes[i] > opens[i]) and (e20[i] > e50[i])
    pb_short = (highs[i] >= e20[i] * 0.998) and (closes[i] < e20[i]) and (closes[i] < opens[i]) and (e20[i] < e50[i])
    bo_long = np.isfinite(dc_u[i]) and (closes[i] > dc_u[i]) and (vr >= 1.25) and (e20[i] > e50[i])
    bo_short = np.isfinite(dc_l[i]) and (closes[i] < dc_l[i]) and (vr >= 1.25) and (e20[i] < e50[i])
    sw_long = long_sweep and (closes[i] > opens[i]) and (lower_wick >= 0.35 or rsi_a[i] < 48.0) and (td1[i] >= -0.05)
    sw_short = short_sweep and (closes[i] < opens[i]) and (upper_wick >= 0.35 or rsi_a[i] > 52.0) and (td1[i] <= 0.05)

    return {
        "pb_long": bool(pb_long),
        "pb_short": bool(pb_short),
        "bo_long": bool(bo_long),
        "bo_short": bool(bo_short),
        "sw_long": bool(sw_long),
        "sw_short": bool(sw_short),
        "long_sweep": bool(long_sweep),
        "short_sweep": bool(short_sweep),
    }


def compute_stop_and_targets(
    entry: float,
    direction: str,
    atr_v: float,
    swing_low: float,
    swing_high: float,
    res_60: float,
    sup_60: float,
    *,
    stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
    tp1_r: float = DEFAULT_TP1_R,
    tp2_r: float = DEFAULT_TP2_R,
    tp3_r: float = DEFAULT_TP3_R,
    use_structural_stop: bool = True,
) -> tuple[float, float, float, float, float, float]:
    """Return (stop_dist, sl, tp1, tp2, tp3, sr_room_r) identically for train & live."""
    d = 1.0 if direction == "LONG" else -1.0
    atr_dist = atr_v * stop_atr_mult
    if use_structural_stop:
        struct_dist = (max(entry - swing_low, 0.0) if d == 1.0 else max(swing_high - entry, 0.0)) + atr_v * 0.3
        raw_dist = min(struct_dist, atr_dist * 1.3)
    else:
        raw_dist = atr_dist
    stop_dist = min(max(entry * MIN_STOP_PCT, raw_dist), entry * MAX_STOP_PCT)
    sl = entry - stop_dist * d
    tp1 = entry + stop_dist * tp1_r * d
    tp2 = entry + stop_dist * tp2_r * d
    tp3 = entry + stop_dist * tp3_r * d
    room_dist = (res_60 - entry) if d == 1.0 else (entry - sup_60)
    sr_room_r = max(0.0, room_dist / stop_dist) if stop_dist > 0 else 3.0
    return stop_dist, sl, tp1, tp2, tp3, sr_room_r


def compute_market_exit_r(
    entry: float,
    exit_price: float,
    stop_dist: float,
    d_sign: int,
    *,
    entry_cost_rate: float = ENTRY_TAKER_COST,
    exit_cost_rate: float = EXPIRY_TAKER_COST,
    funding_sum: float = 0.0,
    hit_tp1: bool = False,
    tp1_r: float = DEFAULT_TP1_R,
    tp1_weight: float = 0.5,
    tp_maker_cost_rate: float = TP_MAKER_COST,
) -> float:
    """Value an expired or invalidated trade honestly at market price net of fees, slippage & funding."""
    if entry <= 0 or stop_dist <= 0 or exit_price <= 0:
        return 0.0
    entry_fee_r = (entry * entry_cost_rate) / stop_dist
    exit_fee_r = (entry * exit_cost_rate) / stop_dist
    fund_r = (d_sign * funding_sum * entry) / stop_dist
    rem_raw_r = ((exit_price - entry) * d_sign) / stop_dist
    if hit_tp1:
        tp_fee_r = (entry * tp_maker_cost_rate) / stop_dist
        tp_leg = tp1_weight * (tp1_r - tp_fee_r)
        rem_leg = (1.0 - tp1_weight) * (rem_raw_r - exit_fee_r)
        return tp_leg + rem_leg - entry_fee_r - fund_r
    return rem_raw_r - entry_fee_r - exit_fee_r - fund_r


def _stop_execution(stop, opening, direction):
    """A stop cannot guarantee a better price than an adverse opening gap."""
    if not math.isfinite(opening) or opening <= 0:
        raise ValueError("Invalid opening price for stop")
    return min(stop, opening) if direction == 1 else max(stop, opening)


def simulate_trade_path(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    start_idx: int,
    max_hold_bars: int,
    entry: float,
    stop_dist: float,
    d_sign: int,
    *,
    tp1_r: float = DEFAULT_TP1_R,
    tp2_r: float = DEFAULT_TP2_R,
    tp1_weight: float = 0.5,
    entry_cost_rate: float = ENTRY_TAKER_COST,
    stop_cost_rate: float = STOP_TAKER_COST,
    tp_cost_rate: float = TP_MAKER_COST,
    exit_mode: str = "fixed_tp",
    trail_atr_arr: np.ndarray | None = None,
    trail_atr_mult: float = 2.0,
    fund_ts: np.ndarray | None = None,
    fund_csum: np.ndarray | None = None,
    bar_ts_ns: np.ndarray | None = None,
    tf_ns: int = 3_600_000_000_000,
    limit_entry: bool = False,
) -> tuple[bool, float, int, str, bool]:
    """Strictly causal trade simulator shared across backtesting, training & experiments.

    Key anti-optimism invariants:
      - If `limit_entry=True`, verifies bar `start_idx` actually trades through `entry`;
        otherwise returns `(filled=False, 0.0, start_idx, "UNFILLED", False)`.
      - Always checks SL / breakeven BEFORE TP on every bar.
      - When TP1 triggers on bar `j`, breakeven stop and TP2 are evaluated ONLY on bar `j + 1`
        and later (never same-bar TP1 -> BE or TP1 -> TP2).
      - Expired trades are valued at actual market close `closes[exit_idx]` net of taker+slippage.
      - Subtracts exact accrued 8h funding rates if `fund_ts`/`fund_csum`/`bar_ts_ns` are supplied.

    Returns: `(filled, net_r, exit_idx, status, hit_tp1)`
    """
    n = len(closes)
    if start_idx < 0 or start_idx >= n or max_hold_bars < 1 or entry <= 0 or stop_dist <= 0:
        return False, 0.0, min(start_idx, n - 1), "INVALID", False

    # Honest limit fill check: require price to trade through limit order level
    if limit_entry:
        can_fill = (lows[start_idx] <= entry) if d_sign == 1 else (highs[start_idx] >= entry)
        if not can_fill:
            return False, 0.0, start_idx, "UNFILLED", False
        eff_entry_cost = ENTRY_MAKER_COST
    else:
        eff_entry_cost = entry_cost_rate

    sl = entry - stop_dist * d_sign
    tp1 = entry + stop_dist * tp1_r * d_sign
    tp2 = entry + stop_dist * tp2_r * d_sign
    be_price = entry * (1.0 + d_sign * (eff_entry_cost + tp_cost_rate))

    entry_fee_r = (entry * eff_entry_cost) / stop_dist
    sl_fee_r = (entry * stop_cost_rate) / stop_dist
    tp_fee_r = (entry * tp_cost_rate) / stop_dist

    cur_sl = sl
    hit_tp1 = False
    first_target_idx = None
    # The entry candle is bar one of the holding period.
    end_idx = min(start_idx + max_hold_bars - 1, n - 1)
    exit_idx = end_idx
    status = "EXPIRED"
    gross_plus_fees_r: float | None = None

    for j in range(start_idx, end_idx + 1):
        hi, lo = float(highs[j]), float(lows[j])
        if exit_mode == "trailing_atr" and hit_tp1 and trail_atr_arr is not None and j > start_idx:
            t_atr = float(trail_atr_arr[j - 1])
            if np.isfinite(t_atr) and t_atr > 0:
                cand = float(closes[j - 1]) - d_sign * t_atr * trail_atr_mult
                cur_sl = max(cur_sl, cand) if d_sign == 1 else min(cur_sl, cand)

        # 1) Check stop/breakeven FIRST (worst-case intra-bar order)
        stop_hit = (lo <= cur_sl) if d_sign == 1 else (hi >= cur_sl)
        if stop_hit:
            rem_exit_px = _stop_execution(cur_sl, float(opens[j]), d_sign)
            if hit_tp1:
                rem_raw_r = ((rem_exit_px - entry) * d_sign) / stop_dist
                gross_plus_fees_r = (
                    tp1_weight * (tp1_r - tp_fee_r)
                    + (1.0 - tp1_weight) * (rem_raw_r - sl_fee_r)
                    - entry_fee_r
                )
                status = "WIN1"
            else:
                gross_plus_fees_r = d_sign * (rem_exit_px - entry) / stop_dist - entry_fee_r - sl_fee_r
                status = "LOSS"
            exit_idx = j
            break

        # 2) If TP1 was ALREADY hit on an earlier bar, now evaluate TP2
        if hit_tp1 and exit_mode == "fixed_tp":
            tp2_hit = (hi >= tp2) if d_sign == 1 else (lo <= tp2)
            if tp2_hit:
                gross_plus_fees_r = (
                    tp1_weight * (tp1_r - tp_fee_r)
                    + (1.0 - tp1_weight) * (tp2_r - tp_fee_r)
                    - entry_fee_r
                )
                status = "WIN2"
                exit_idx = j
                break
        elif not hit_tp1 and not (limit_entry and j == start_idx):
            # 3) Evaluate TP1 only; BE/TP2 start on NEXT bar (j + 1).
            # When limit_entry=True, also skip TP1 on fill bar (j == start_idx) to avoid intra-bar optimism.
            tp1_hit = (hi >= tp1) if d_sign == 1 else (lo <= tp1)
            if tp1_hit:
                hit_tp1 = True
                first_target_idx = j
                cur_sl = be_price

    # 4) Value expiry honestly at market close net of taker fee + slippage
    fund_sum = 0.0
    if fund_ts is not None and fund_csum is not None and bar_ts_ns is not None and len(fund_ts) > 0:
        et_ns = int(bar_ts_ns[start_idx])
        xt_ns = int(bar_ts_ns[exit_idx] + tf_ns)
        ia = int(np.searchsorted(fund_ts, et_ns, side="right"))
        ib = int(np.searchsorted(fund_ts, xt_ns, side="right"))
        if ib > ia:
            fund_sum = float(fund_csum[ib] - fund_csum[ia])
            if first_target_idx is not None:
                # The TP1 bar is charged in full, then only the remaining size accrues.
                partial_ts = int(bar_ts_ns[first_target_idx] + tf_ns)
                split = int(np.searchsorted(fund_ts, partial_ts, side="right"))
                fund_sum -= tp1_weight * float(fund_csum[ib] - fund_csum[split])

    if gross_plus_fees_r is None:
        net_r = compute_market_exit_r(
            entry=entry,
            exit_price=float(closes[exit_idx]),
            stop_dist=stop_dist,
            d_sign=d_sign,
            entry_cost_rate=eff_entry_cost,
            exit_cost_rate=EXPIRY_TAKER_COST,
            funding_sum=fund_sum,
            hit_tp1=hit_tp1,
            tp1_r=tp1_r,
            tp1_weight=tp1_weight,
            tp_maker_cost_rate=tp_cost_rate,
        )
        status = "WIN1" if hit_tp1 else "EXPIRED"
    else:
        net_r = gross_plus_fees_r - (d_sign * fund_sum * entry) / stop_dist

    return True, float(net_r), exit_idx, status, hit_tp1


def replay_deadline(rec: dict[str, Any], seconds: float) -> float:
    """Only complete minutes at or before the deadline can price a tracked setup."""
    end = float(rec.get("sent_at", 0.0)) + seconds
    return math.floor(end / 60) * 60 if rec.get("full_minutes_only") else end


def estimated_ledger_funding(rec: dict[str, Any], until: float, tp1_weight: float = .5) -> float:
    """Estimate signed rates on (modeled fill, exit] with the original 8h quote.

    A settlement at TP1 counts the full position. Only the remaining fraction
    accrues thereafter. These estimates are not exchange settlements.
    """
    rate = float(rec.get("funding_rate_8h") or 0.0)
    start = float(rec.get("filled_at") or rec.get("sent_at") or until)
    settlements = max(0, int(until // 28800) - int(start // 28800))
    partial = rec.get("hit_tp1_at") if rec.get("hit_tp1") else None
    if partial and start <= partial <= until:
        settlements -= tp1_weight * (int(until // 28800) - int(partial // 28800))
    return settlements * rate


def replay_open_signal_bars(
    rec: dict[str, Any],
    bars_df: pd.DataFrame,
    now_ts: float,
    *,
    expiry_seconds: float = 48 * 3600,
    tp1_r: float = DEFAULT_TP1_R,
    tp2_r: float = DEFAULT_TP2_R,
    tp1_weight: float = 0.5,
) -> dict[str, Any]:
    """Replay an OPEN live ledger signal chronologically on 1m (or TF) bars after `sent_at`.

    Fixes:
      - Respect complete-minute deadlines for tracked rows and legacy overlapping bars otherwise.
      - Evaluates breakeven and TP2 strictly on bars AFTER TP1 triggered.
      - Includes realistic taker+slippage on entry/SL/expiry and maker on TP fills.
      - Values expired trades at actual market close price (never 0.0).
    """
    if rec.get("status", "OPEN") != "OPEN":
        return rec

    sent_ts = float(rec.get("sent_at", 0.0))
    expiry_at = replay_deadline(rec, expiry_seconds)
    d = 1 if str(rec.get("dir", "LONG")).upper() == "LONG" else -1
    entry = float(rec.get("entry", 0.0))
    sl = float(rec.get("sl", 0.0))
    tp1 = float(rec.get("tp1", 0.0))
    tp2 = float(rec.get("tp2", 0.0))
    stop_dist = abs(entry - sl)
    if entry <= 0 or stop_dist <= 0:
        return rec

    hit_tp1 = bool(rec.get("hit_tp1", False))
    hit_tp1_at = float(rec.get("hit_tp1_at", 0.0) or 0.0)
    is_limit = bool(rec.get("limit_entry", False))
    filled = bool(rec.get("filled", not is_limit))
    filled_at = float(rec.get("filled_at", sent_ts) or sent_ts)
    fill_window_s = float(rec.get("fill_window_s", DEFAULT_LIMIT_FILL_WINDOW_S) or DEFAULT_LIMIT_FILL_WINDOW_S)
    eff_entry_cost = ENTRY_MAKER_COST if is_limit else ENTRY_TAKER_COST
    entry_fee_r = (entry * eff_entry_cost) / stop_dist
    sl_fee_r = (entry * STOP_TAKER_COST) / stop_dist
    tp_fee_r = (entry * TP_MAKER_COST) / stop_dist
    be_price = entry * (1.0 + d * (eff_entry_cost + TP_MAKER_COST))

    fill_by = replay_deadline(rec, fill_window_s)

    def _accrued_funding(exit_ts_s: float) -> float:
        return estimated_ledger_funding(rec, exit_ts_s, tp1_weight)

    last_close = entry
    if bars_df is not None and not bars_df.empty:
        ts_col = pd.to_datetime(bars_df["timestamp"], utc=True)
        # Current ledgers use only complete minutes. Legacy rows can overlap sent_at.
        if len(ts_col) >= 2:
            diffs = ts_col.diff().dropna().dt.total_seconds()
            pos_diffs = diffs[diffs > 0]
            bar_s = max(60.0, float(pos_diffs.median())) if not pos_diffs.empty else 60.0
        else:
            bar_s = 60.0
        sent_ns = int(sent_ts * 1_000_000_000)
        bar_ns = int(bar_s * 1_000_000_000)
        ts_ns = timestamps_to_ns(ts_col)
        start_ok = ts_ns >= sent_ns if rec.get("full_minutes_only") else ts_ns + bar_ns > sent_ns
        end_ns = int(expiry_at * 1_000_000_000)
        sub = bars_df.iloc[np.where(start_ok & (ts_ns + bar_ns <= end_ns))[0]]
        if not sub.empty:
            sub_ts = pd.to_datetime(sub["timestamp"], utc=True)
            opens = sub["open"].to_numpy(dtype=float) if "open" in sub else None
            highs = sub["high"].to_numpy(dtype=float)
            lows = sub["low"].to_numpy(dtype=float)
            closes = sub["close"].to_numpy(dtype=float)
            last_close = float(closes[-1])

            for idx_b in range(len(highs)):
                bar_open_ts = float(sub_ts.iloc[idx_b].timestamp())
                hi, lo = float(highs[idx_b]), float(lows[idx_b])
                just_filled = False

                if not filled:
                    if bar_open_ts >= fill_by:
                        rec["status"] = "UNFILLED"
                        rec["r"] = 0.0
                        rec["resolved_at"] = fill_by
                        return rec
                    can_fill = (lo <= entry) if d == 1 else (hi >= entry)
                    if not can_fill:
                        continue
                    filled = True
                    just_filled = True
                    filled_at = bar_open_ts + bar_s
                    rec["filled"] = True
                    rec["filled_at"] = filled_at
                elif is_limit and bar_open_ts < (filled_at - 1e-6):
                    continue

                # If TP1 already triggered in an earlier run, skip bars strictly before hit_tp1_at
                # so breakeven/TP2 are never evaluated retroactively prior to TP1.
                if hit_tp1 and hit_tp1_at > 0 and bar_open_ts < (hit_tp1_at - 1e-6):
                    continue
                cur_sl = be_price if hit_tp1 else sl

                # 1) Stop / BE checked FIRST (strictly causal)
                stop_hit = (lo <= cur_sl) if d == 1 else (hi >= cur_sl)
                if stop_hit:
                    exit_ts_s = bar_open_ts + bar_s
                    fund_r = (d * _accrued_funding(exit_ts_s) * entry) / stop_dist
                    # Legacy high/low-only fixtures lack an open. Production
                    # completed_minutes requires a complete, finite OHLC tuple.
                    px = _stop_execution(cur_sl, float(opens[idx_b]), d) if opens is not None else cur_sl
                    if hit_tp1:
                        rem_raw_r = ((px - entry) * d) / stop_dist
                        r_val = (
                            tp1_weight * (tp1_r - tp_fee_r)
                            + (1.0 - tp1_weight) * (rem_raw_r - sl_fee_r)
                            - entry_fee_r
                            - fund_r
                        )
                        rec["status"] = "WIN1"
                    else:
                        r_val = d * (px - entry) / stop_dist - entry_fee_r - sl_fee_r - fund_r
                        rec["status"] = "LOSS"
                    rec["r"] = round(float(r_val), 3)
                    rec["exit_price"] = round(float(px), 6)
                    rec["resolved_at"] = exit_ts_s
                    return rec

                # 2) Check TP2 ONLY if TP1 hit on a PREVIOUS bar
                if hit_tp1:
                    tp2_hit = (hi >= tp2) if d == 1 else (lo <= tp2)
                    if tp2_hit:
                        exit_ts_s = bar_open_ts + bar_s
                        fund_r = (d * _accrued_funding(exit_ts_s) * entry) / stop_dist
                        r_val = (
                            tp1_weight * (tp1_r - tp_fee_r)
                            + (1.0 - tp1_weight) * (tp2_r - tp_fee_r)
                            - entry_fee_r
                            - fund_r
                        )
                        rec["status"] = "WIN2"
                        rec["r"] = round(float(r_val), 3)
                        rec["exit_price"] = round(float(tp2), 6)
                        rec["resolved_at"] = exit_ts_s
                        return rec
                elif not just_filled:
                    # 3) Check TP1 (never on limit-fill bar); BE and TP2 activate starting on NEXT bar
                    tp1_hit = (hi >= tp1) if d == 1 else (lo <= tp1)
                    if tp1_hit:
                        hit_tp1 = True
                        hit_tp1_at = bar_open_ts + bar_s
                        rec["hit_tp1"] = True
                        rec["hit_tp1_at"] = hit_tp1_at
            if bar_s <= 60.0 and len(sub_ts) > 0:
                rec["last_checked_ts"] = float(sub_ts.iloc[-1].timestamp())

    if not filled:
        if now_ts >= fill_by:
            rec["status"] = "UNFILLED"
            rec["r"] = 0.0
            rec["resolved_at"] = fill_by
        return rec

    if now_ts >= expiry_at:
        r_val = compute_market_exit_r(
            entry=entry,
            exit_price=last_close,
            stop_dist=stop_dist,
            d_sign=d,
            entry_cost_rate=eff_entry_cost,
            exit_cost_rate=EXPIRY_TAKER_COST,
            funding_sum=_accrued_funding(expiry_at),
            hit_tp1=hit_tp1,
            tp1_r=tp1_r,
            tp1_weight=tp1_weight,
            tp_maker_cost_rate=TP_MAKER_COST,
        )
        rec["status"] = "WIN1" if hit_tp1 else "EXPIRED"
        rec["r"] = round(float(r_val), 3)
        rec["exit_price"] = round(float(last_close), 6)
        rec["resolved_at"] = expiry_at
    return rec


def evaluate_live_proof(
    closed_r: list[float] | np.ndarray,
    min_trades: int = 200,
    z_one_sided_95: float = 1.645,
) -> dict[str, Any]:
    """Return statistical proof badge: UNPROVEN until >=200 live signals show net avg R > 0 at 95% CI."""
    arr = np.asarray(closed_r, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"is_proven": False, "label": "UNPROVEN", "n": 0, "mean_r": 0.0, "ci95_low_r": 0.0}
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if n > 1 else float("inf")
    se_r = (std_r / math.sqrt(n)) if (n > 1 and np.isfinite(std_r)) else float("inf")
    ci95_low = (mean_r - z_one_sided_95 * se_r) if np.isfinite(se_r) else -999.0
    is_proven = (n >= min_trades) and (ci95_low > 0.0)
    return {
        "is_proven": bool(is_proven),
        "label": "PROVEN" if is_proven else "UNPROVEN",
        "n": n,
        "mean_r": round(mean_r, 4),
        "ci95_low_r": round(ci95_low, 4) if np.isfinite(ci95_low) else None,
    }


def extract_closed_r_from_ledger(ledger: list[dict[str, Any]] | None) -> list[float]:
    if not isinstance(ledger, list):
        return []
    out: list[float] = []
    for rec in ledger:
        if isinstance(rec, dict) and rec.get("status", "OPEN") in ("WIN1", "WIN2", "LOSS", "EXPIRED", "INVALIDATED"):
            out.append(float(rec.get("r", 0.0)))
    return out


def compute_mean_r_ci95(returns_r: list[float] | np.ndarray) -> dict[str, Any]:
    """Compute sample count, win rate %, mean R, and two-sided 95% CI for mean R."""
    arr = np.asarray(returns_r, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "win_rate_pct": 0.0, "avg_r": 0.0, "total_r": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    half = (1.96 * std_r / math.sqrt(n)) if n > 1 else 0.0
    wr = float(np.mean(arr > 0.0) * 100.0)
    return {
        "n": n,
        "win_rate_pct": round(wr, 2),
        "avg_r": round(mean_r, 4),
        "total_r": round(float(np.sum(arr)), 2),
        "ci95_low": round(mean_r - half, 4),
        "ci95_high": round(mean_r + half, 4),
    }


def evaluate_bar_signal(
    ind: dict[str, np.ndarray],
    i: int,
    symbol: str,
    timeframe: str,
    htf_bias: int,
    btc_bias: int,
    mkt_breadth: float,
    btc_r6: float,
    btc_r24: float,
    *,
    entry_price: float | None = None,
    min_pullback_score: int = MIN_PULLBACK_SCORE,
    min_breakout_score: int = MIN_BREAKOUT_SCORE,
    min_volume_ratio: float = MIN_VOLUME_RATIO,
    min_sr_room_r: float = MIN_SR_ROOM_R_PULLBACK,
    max_atr_pct: float = MAX_ATR_PCT_1H,
    stop_atr_mult: float = DEFAULT_STOP_ATR_MULT,
    tp1_r: float = DEFAULT_TP1_R,
    tp2_r: float = DEFAULT_TP2_R,
    tp3_r: float = DEFAULT_TP3_R,
    use_structural_stop: bool = True,
    apply_live_filters: bool = True,
    decisions=None,
    retest=None,
) -> dict[str, Any] | None:
    """Single canonical entry/confluence/filter/stop/target evaluation for bar `i`.

    Used identically by `train_ml.py`, `profit_experiments.py`, and `signal_bot.py`
    so live and training share exact decision boundaries with zero drift.
    """
    def declined(reason):
        if decisions is not None:
            decisions[reason] += 1
        return None

    if i < 200 or i >= len(ind["close"]):
        return declined("history")
    c = float(ind["close"][i])
    o = float(ind["open"][i])
    h = float(ind["high"][i])
    lo = float(ind["low"][i])
    v = float(ind["volume"][i])
    e20_v = float(ind["e20"][i])
    e50_v = float(ind["e50"][i])
    e200_v = float(ind["e200"][i])
    adx_v = float(ind["adx"][i])
    pdi_v = float(ind["pdi"][i])
    mdi_v = float(ind["mdi"][i])
    atr_v = float(ind["atr"][i])
    atr_med_v = float(ind["atr_med"][i]) if np.isfinite(ind["atr_med"][i]) else atr_v
    rsi_v = float(ind["rsi"][i])
    rsi_z_v = float(ind["rsi_z"][i]) if np.isfinite(ind["rsi_z"][i]) else 0.0
    mh_v = float(ind["mh"][i])
    mh_prev = float(ind["mh"][i - 1])
    if any(not np.isfinite(x) for x in (c, o, h, lo, e20_v, e50_v, e200_v, adx_v, pdi_v, mdi_v, atr_v, rsi_v, mh_v, mh_prev)) or atr_v <= 0 or c <= 0:
        return declined("indicators")

    v_avg = float(ind["vol_avg"][i]) if np.isfinite(ind["vol_avg"][i]) else 0.0
    vol_ratio = (v / v_avg) if v_avg > 0 else 1.0
    vwap_v = float(ind["vwap"][i]) if np.isfinite(ind["vwap"][i]) else c
    er_v = float(ind["er"][i]) if np.isfinite(ind["er"][i]) else 0.35
    td1_v = float(ind["td1"][i]) if np.isfinite(ind["td1"][i]) else 0.0
    td5_v = float(ind["td5"][i]) if np.isfinite(ind["td5"][i]) else 0.0
    bb_bw_v = float(ind["bb_bw"][i]) if np.isfinite(ind["bb_bw"][i]) else 0.0
    bb_avg_v = float(ind["bb_avg"][i]) if np.isfinite(ind["bb_avg"][i]) else bb_bw_v
    adx_prev3 = float(ind["adx"][max(0, i - 3)]) if np.isfinite(ind["adx"][max(0, i - 3)]) else adx_v
    rsi_prev3 = float(ind["rsi"][max(0, i - 3)]) if np.isfinite(ind["rsi"][max(0, i - 3)]) else rsi_v
    log_r6_v = float(ind["log_r6"][i]) if np.isfinite(ind["log_r6"][i]) else 0.0
    r6_v = float(ind["r6"][i])
    r24_v = float(ind["r24"][i])
    rs_btc_6 = (r6_v - btc_r6) if symbol != "BTCUSDT" else 0.0
    rs_btc_24 = (r24_v - btc_r24) if symbol != "BTCUSDT" else 0.0

    candle_range = max(h - lo, 1e-12)
    body_ratio = abs(c - o) / candle_range

    triggers = detect_raw_triggers(ind, i)
    if retest is None and not any(triggers[k] for k in ("pb_long", "pb_short", "bo_long", "bo_short", "sw_long", "sw_short")):
        return declined("no_trigger")

    # Symmetric confluence score LONG
    l_score = 0
    if htf_bias > 0:
        l_score += 20
    if e20_v > e50_v and c > e20_v:
        l_score += 15
    elif e20_v > e50_v and c > e50_v:
        l_score += 10
    if c > e200_v:
        l_score += 10
    if adx_v >= 22 and pdi_v > mdi_v:
        l_score += 15
    elif adx_v >= 18 and pdi_v > mdi_v:
        l_score += 8
    if 48 <= rsi_v <= 68:
        l_score += 10
    elif 35 <= rsi_v < 48:
        l_score += 5
    if vol_ratio >= 1.4:
        l_score += 15
    elif vol_ratio >= 1.15:
        l_score += 8
    if mh_v > 0 and mh_v > mh_prev:
        l_score += 10
    elif mh_v > mh_prev:
        l_score += 5
    if c > o and body_ratio >= 0.45:
        l_score += 5
    if c > vwap_v:
        l_score += 4
    if td1_v >= 0.12:
        l_score += 4
    elif td1_v <= -0.18:
        l_score -= 5
    if symbol != "BTCUSDT" and mkt_breadth >= 0.65:
        l_score += 4
    elif symbol != "BTCUSDT" and mkt_breadth <= 0.30:
        l_score -= 6
    if symbol != "BTCUSDT" and btc_bias < 0:
        l_score -= 25

    # Exact symmetric confluence score SHORT
    s_score = 0
    if htf_bias < 0:
        s_score += 20
    if e20_v < e50_v and c < e20_v:
        s_score += 15
    elif e20_v < e50_v and c < e50_v:
        s_score += 10
    if c < e200_v:
        s_score += 10
    if adx_v >= 22 and mdi_v > pdi_v:
        s_score += 15
    elif adx_v >= 18 and mdi_v > pdi_v:
        s_score += 8
    if 32 <= rsi_v <= 52:
        s_score += 10
    elif 52 < rsi_v <= 65:
        s_score += 5
    if vol_ratio >= 1.4:
        s_score += 15
    elif vol_ratio >= 1.15:
        s_score += 8
    if mh_v < 0 and mh_v < mh_prev:
        s_score += 10
    elif mh_v < mh_prev:
        s_score += 5
    if c < o and body_ratio >= 0.45:
        s_score += 5
    if c < vwap_v:
        s_score += 4
    if td1_v <= -0.12:
        s_score += 4
    elif td1_v >= 0.18:
        s_score -= 5
    if symbol != "BTCUSDT" and mkt_breadth <= 0.35:
        s_score += 4
    elif symbol != "BTCUSDT" and mkt_breadth >= 0.70:
        s_score -= 6
    if symbol != "BTCUSDT" and btc_bias > 0:
        s_score -= 25

    if triggers["sw_long"] and htf_bias >= 0:
        l_score += 10
    if triggers["sw_short"] and htf_bias <= 0:
        s_score += 10

    if triggers["pb_long"] and l_score >= min_pullback_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Trend Pullback", l_score
    elif triggers["pb_short"] and s_score >= min_pullback_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Trend Pullback", s_score
    elif triggers["bo_long"] and l_score >= min_breakout_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Volume Breakout", l_score
    elif triggers["bo_short"] and s_score >= min_breakout_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Volume Breakout", s_score
    elif triggers["sw_long"] and l_score >= min_pullback_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Liquidity Sweep", l_score
    elif triggers["sw_short"] and s_score >= min_pullback_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Liquidity Sweep", s_score
    elif retest and retest["dir"] == "LONG" and l_score >= min_breakout_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Breakout Retest", l_score
    elif retest and retest["dir"] == "SHORT" and s_score >= min_breakout_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Breakout Retest", s_score
    else:
        return declined("score_or_direction")

    entry = float(entry_price if (entry_price is not None and entry_price > 0) else c)
    swing_low = float(np.min(ind["low"][max(0, i - 10):i]))
    swing_high = float(np.max(ind["high"][max(0, i - 10):i]))
    res_60 = float(np.max(ind["high"][max(0, i - 60):i]))
    sup_60 = float(np.min(ind["low"][max(0, i - 60):i]))

    stop_dist, sl, tp1, tp2, tp3, sr_room_r = compute_stop_and_targets(
        entry=entry,
        direction=direction,
        atr_v=atr_v,
        swing_low=swing_low,
        swing_high=swing_high,
        res_60=res_60,
        sup_60=sup_60,
        stop_atr_mult=stop_atr_mult,
        tp1_r=tp1_r,
        tp2_r=tp2_r,
        tp3_r=tp3_r,
        use_structural_stop=use_structural_stop,
    )
    notes: list[str] = []
    if setup_type == "Breakout Retest":
        # The defended level defines the limit. Keep the original invalidation price.
        d = 1 if direction == "LONG" else -1
        entry, sl = float(retest["entry"]), float(retest["sl"])
        stop_dist = d * (entry - sl)
        if not (0 < entry and d * (c - entry) > 0 and
                MIN_STOP_PCT * entry <= stop_dist <= MAX_STOP_PCT * entry):
            return declined("invalid_retest")
        tp1, tp2, tp3 = (entry + d * stop_dist * r for r in (tp1_r, tp2_r, tp3_r))
        room = res_60 - entry if d == 1 else entry - sup_60
        sr_room_r = max(0., room / stop_dist)
        notes.append(f"Defended level {retest['level']:.7g}")
    if setup_type == "Trend Pullback" and sr_room_r < 1.1:
        score -= 8
        notes.append(f"Tight S/R room ({sr_room_r:.1f}R to 60-bar level)")
    score = int(min(100, max(0, score)))
    if score < min_pullback_score:
        return declined("tight_room_score")

    atr_pct = (atr_v / entry) * 100.0
    if apply_live_filters:
        if direction == "LONG" and htf_bias < 0 and btc_bias < 0:
            return declined("against_bias")
        if direction == "SHORT" and htf_bias > 0 and btc_bias > 0:
            return declined("against_bias")
        if setup_type != "Volume Breakout" and sr_room_r < min_sr_room_r:
            return declined("room")
        if vol_ratio < min_volume_ratio:
            return declined("volume")
        if atr_pct > max_atr_pct:
            return declined("volatility")

    d_sign = 1 if direction == "LONG" else -1
    sweep_detected = bool(triggers["long_sweep"] if d_sign == 1 else triggers["short_sweep"])
    if atr_med_v > 0 and (atr_v / atr_med_v) >= 2.0:
        regime_label = "High Vol"
    elif adx_v >= 24.0:
        regime_label = "Trending"
    elif adx_v <= 18.0 or er_v < 0.20:
        regime_label = "Chop"
    else:
        regime_label = "Mixed"

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "direction": direction,
        "d_sign": d_sign,
        "setup_type": setup_type,
        "score": score,
        "entry": entry,
        "close": c,
        "open": o,
        "high": h,
        "low": lo,
        "e20": e20_v,
        "e50": e50_v,
        "e200": e200_v,
        "adx": adx_v,
        "adx_slope": adx_v - adx_prev3,
        "pdi": pdi_v,
        "mdi": mdi_v,
        "atr": atr_v,
        "atr_med": atr_med_v,
        "atr_pct": atr_pct,
        "rsi": rsi_v,
        "rsi_prev3": rsi_prev3,
        "rsi_z": rsi_z_v,
        "mh": mh_v,
        "mh_prev": mh_prev,
        "bb_bw": bb_bw_v,
        "bb_avg": bb_avg_v,
        "vol_ratio": vol_ratio,
        "vwap": vwap_v,
        "vwap_z": (d_sign * (c - vwap_v) / atr_v) if atr_v > 0 else 0.0,
        "er": er_v,
        "td1": td1_v,
        "td5": td5_v,
        "log_r6": log_r6_v,
        "rs_btc_6": rs_btc_6,
        "rs_btc_24": rs_btc_24,
        "mkt_breadth": mkt_breadth,
        "stop_dist": stop_dist,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp3": tp3,
        "sr_room_r": sr_room_r,
        "sweep_detected": sweep_detected,
        "regime_label": regime_label,
        "notes": notes,
    }


MAX_PROJECTED_DD_PCT = 12.0
STOP_RESERVE = 1.25


@dataclass(frozen=True)
class PortfolioRiskConfig:
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT
    risk_per_trade_4h_pct: float = 0.0025       # 0.25% risk on standalone 4H SWING
    max_total_open_risk_pct: float = 0.025      # Max 2.5% total open risk
    max_correlated_open_risk_pct: float = 0.015 # Max 1.5% same-direction open risk
    daily_loss_stop_r: float = -3.0             # Pause new entries at -3.0R on UTC day
    dd_throttle_pct: float = 6.0                # Halve risk when equity DD >= 6%
    dd_throttle_factor: float = 0.5


def effective_risk_pct(
    current_dd_pct: float,
    cfg: PortfolioRiskConfig | None = None,
    *,
    timeframe: str = "1h",
) -> float:
    c = cfg or PortfolioRiskConfig()
    base = c.risk_per_trade_4h_pct if str(timeframe).lower() == "4h" else c.risk_per_trade_pct
    if current_dd_pct >= c.dd_throttle_pct:
        # Cut exposure again before getting close to the portfolio budget.
        return base * c.dd_throttle_factor * (0.5 if current_dd_pct >= 8.0 else 1.0)
    return base


def check_portfolio_risk_gate(
    direction: str,
    open_pre_tp1_dirs: list[str],
    daily_realized_r: float,
    current_dd_pct: float = 0.0,
    cfg: PortfolioRiskConfig | None = None,
    *,
    timeframe: str = "1h",
    open_pre_tp1_risks: list[float] | None = None,
) -> tuple[bool, str, float]:
    """Enforce daily loss stop, total open risk, correlated risk, and DD risk throttling."""
    c = cfg or PortfolioRiskConfig()
    if not (math.isfinite(daily_realized_r) and 0 <= current_dd_pct <= 100):
        return False, "invalid portfolio statistics", 0.0
    if daily_realized_r <= c.daily_loss_stop_r:
        return False, f"daily loss stop ({daily_realized_r:+.2f}R <= {c.daily_loss_stop_r:.1f}R)", 0.0
    trade_risk = effective_risk_pct(current_dd_pct, c, timeframe=timeframe)
    if not math.isfinite(trade_risk) or trade_risk <= 0:
        return False, "invalid entry risk", 0.0
    if open_pre_tp1_risks is not None:
        if len(open_pre_tp1_risks) != len(open_pre_tp1_dirs) or any(
            not math.isfinite(r) or r <= 0 for r in open_pre_tp1_risks
        ):
            return False, "invalid open risk", 0.0
        total_open_risk = sum(float(r) for r in open_pre_tp1_risks)
        corr_risk = sum(
            float(r)
            for d, r in zip(open_pre_tp1_dirs, open_pre_tp1_risks, strict=False)
            if str(d).upper() == direction.upper()
        )
    else:
        total_open_risk = len(open_pre_tp1_dirs) * c.risk_per_trade_pct
        same_dir = sum(1 for d in open_pre_tp1_dirs if str(d).upper() == direction.upper())
        corr_risk = same_dir * c.risk_per_trade_pct
    # Fractions are of current modeled equity. Reserve 1.25 stops for every
    # unresolved setup including this one. Gaps and execution costs can exceed it.
    projected_dd = current_dd_pct + (100 - current_dd_pct) * STOP_RESERVE * (total_open_risk + trade_risk)
    if not math.isfinite(projected_dd) or projected_dd > MAX_PROJECTED_DD_PCT:
        return False, f"projected drawdown {projected_dd:.3f}% exceeds budget", 0.0
    if total_open_risk + trade_risk > c.max_total_open_risk_pct + 1e-9:
        return False, f"max total open risk ({total_open_risk * 100:.2f}%/{c.max_total_open_risk_pct * 100:.2f}%)", 0.0
    if corr_risk + trade_risk > c.max_correlated_open_risk_pct + 1e-9:
        return False, f"max correlated {direction} risk ({corr_risk * 100:.2f}%/{c.max_correlated_open_risk_pct * 100:.2f}%)", 0.0
    return True, "", trade_risk

