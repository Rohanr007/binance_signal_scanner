"""AI/ML Confluence Signal Engine v4 for Binance USDⓈ-M Futures & Spot.

Features:
- 30 verified pairs across Binance Spot, Binance USDⓈ-M Futures & OKX SWAP (30m/1h + 4h HTF/BTC)
- Asyncio + aiohttp concurrent batch kline fetcher with X-MBX-USED-WEIGHT-1M monitoring
- Closed-candle integrity guard (never evaluates forming candles)
- Pure-NumPy 36-feature ML ensemble (L2 LogReg + LightGBM + XGBoost trees) + live intel
- State-aware setup deduplication (no blanket 48h lockout; instant re-arm on TP/SL/flip/new ATR move)
- Strict Conviction Gate (Champion eval_threshold, regime/HTF alignment, min R:R, vol confirmation)
- Atomic state persistence, auto-rollback check & Telegram HTML cards with inline URL buttons
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from config import (
    BASE_DIR,
    MAINTENANCE_MARGIN_RATE,
    PUBLIC_FAPI_URL,
    SIGNAL_SYMBOLS,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    TIMEFRAME_TO_MS,
)
from data_fetcher import WEIGHT_TRACKER, fetch_klines_batch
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
from market_intel import (
    CoinDerivatives,
    MacroIntel,
    _fmt_compact_usd,
    _html_escape,
    analyze_derivative_warnings,
    analyze_headline_warnings,
    compute_live_intel_adjustment,
    fetch_coin_derivatives,
    fetch_macro_intel,
    format_derivatives_block,
    format_macro_heartbeat,
)
from ml_ranker import MLMetaRanker, extract_feature_vector
from model_registry import check_live_drawdown_rollback

logger = logging.getLogger("binance_futures_bot.signal_bot")

STATE_FILE = BASE_DIR / "signal_state.json"
IST = timezone(timedelta(hours=5, minutes=30))
__all__ = ["SIGNAL_SYMBOLS", "ACTIVE_TIMEFRAMES", "TradeSignal", "scan_market_once"]

# Empirically best timeframes (no 5m noise, no 4h slowness; 4h used as HTF confirmation)
ACTIVE_TIMEFRAMES: list[str] = ["30m", "1h"]
HTF_MAP: dict[str, str] = {
    "15m": "1h",
    "30m": "4h",
    "1h": "4h",
    "4h": "1d",
}
# Compact single-request windows (~288-336 bars) minimize HTTP payload size & RTT
LOOKBACK_DAYS: dict[str, int] = {
    "15m": 4,    # ~384 bars
    "30m": 7,    # ~336 bars
    "1h": 12,    # ~288 bars
    "4h": 18,    # ~108 bars (>2x EMA50 warmup)
}
VALIDITY_MINUTES: dict[str, int] = {
    "15m": 30,
    "30m": 60,
    "1h": 120,
    "4h": 360,
}

# Base isolated leverage preference per asset (auto steps down 10x->5x->3x->2x by ATR risk)
ASSET_BASE_LEVERAGE: dict[str, int] = {
    "BTCUSDT": 10,
    "ETHUSDT": 10,
    "BNBUSDT": 10,
}
HIGH_VOL_ATR_PCT_CAP: dict[str, float] = {
    "15m": 0.9,
    "30m": 1.4,
    "1h": 1.9,
    "4h": 3.5,
}

# Confluence, Risk, Fee, State-Aware Dedup & Conviction Gate Parameters
ROUND_TRIP_FEE_RATE: float = 0.0008     # 0.04% taker x 2 sides = 0.08%
MIN_PULLBACK_SCORE: int = 65            # Grades: C+(65-69), B(70-74), B+(75-79), A(80-89), A+(90-100)
MIN_BREAKOUT_SCORE: int = 80            # Breakouts stay strict (A / A+ only)
GRADE_A_PLUS_SCORE: int = 90
GRADE_A_SCORE: int = 80
GRADE_B_PLUS_SCORE: int = 75
GRADE_B_SCORE: int = 70
GRADE_C_PLUS_SCORE: int = 65
GRADE_RISK_PCT: dict[str, float] = {
    "A+": 1.5,
    "A": 1.5,
    "B+": 1.0,
    "B": 0.75,
    "C+": 0.5,
}
MAX_MARGIN_RISK_PCT: float = 10.0       # Max SL loss on isolated margin (enforced after lev step-down)
TARGET_WALLET_RISK_PCT: float = 1.5     # Default A/A+ account risk per trade
MAX_ALERTS_PER_SCAN: int = 5            # Anti-burst cap per 30m scan (highest conviction first)
DEFAULT_MIN_ML_PROB: float = 0.455      # Fallback when Champion metadata lacks eval_threshold
INTEL_ML_CUSHION: float = 0.02          # Max ML discount allowed ONLY for A/A+ w/ strong live intel
MIN_VOLUME_RATIO: float = 0.85          # Reject dead/illiquid candles below 0.85x 20-bar avg volume
MIN_SR_ROOM_R_PULLBACK: float = 0.90    # Reject Pullbacks/Sweeps slamming into brick-wall S/R < 0.9R
NEW_SETUP_MIN_ATR_MOVE: float = 1.50    # Same-dir independent setup requires >= max(1.5*ATR, 1.5%) move
NEW_SETUP_MIN_PCT_MOVE: float = 1.50    # Floor % displacement for independent same-direction setup
NEW_SETUP_SCORE_JUMP: int = 10          # Or conviction upgrade +10 pts on a new bar
TRAP_INTEL_VETO: float = -6.0           # Veto heavily opposed live intel unless ML clears eval_th + 0.05


@dataclass
class TradeSignal:
    symbol: str
    timeframe: str
    setup_type: str      # "Trend Pullback", "Volume Breakout", or "Liquidity Sweep"
    direction: str       # "LONG" or "SHORT"
    grade: str           # "A+", "A", "B+", "B", "C+"
    score: int           # 0..100 confluence score
    bar_ts: str
    htf_bias: str        # "BULL", "BEAR", "NEUTRAL"
    btc_bias: str        # "BULL", "BEAR", "NEUTRAL"
    adx: float
    rsi: float
    atr_pct: float
    vol_ratio: float
    funding_rate_pct: float | None
    leverage: int
    entry: float
    entry_low: float
    entry_high: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    stop_pct: float
    margin_risk_pct: float
    tp1_price_pct: float
    tp2_price_pct: float
    tp3_price_pct: float
    tp1_net_margin_pct: float
    tp2_net_margin_pct: float
    tp3_net_margin_pct: float
    suggested_wallet_margin_pct: float
    approx_liq_price: float
    validity_mins: int
    notes: list[str]
    btc_1h_bias: str = "NEUTRAL"
    derivatives_block: str = ""
    ml_prob: float = 0.50
    ml_lr_prob: float | None = None
    ml_gbdt_prob: float | None = None
    expected_r: float = 0.0
    sweep_detected: bool = False
    rs_btc_24: float = 0.0
    sr_room_r: float = 3.0
    vwap_z: float = 0.0
    efficiency_ratio: float = 0.35
    mkt_breadth: float = 0.5
    taker_delta_1: float = 0.0
    intel_delta: float = 0.0
    conviction_score: float = 0.0
    ai_thesis: str = ""
    vol_24h_usd: float | None = None
    regime_label: str = ""


def _macd_histogram(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    m = ema(series, fast) - ema(series, slow)
    return m - ema(m, signal)


def _price_decimals(price: float) -> int:
    if price >= 1000:
        return 2
    if price >= 10:
        return 3
    if price >= 1:
        return 4
    return 5


def _fmt_price(price: float, dec: int) -> str:
    if price >= 1000:
        return f"{price:,.{dec}f}"
    return f"{price:.{dec}f}"


def _ist_date_key(now_ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(now_ts, tz=IST) if now_ts is not None else datetime.now(IST)
    return dt.strftime("%Y-%m-%d")


def _active_session_label(now_utc: datetime | None = None) -> str:
    h = (now_utc or datetime.now(timezone.utc)).hour
    if 0 <= h < 7:
        return "Asia Session"
    if 7 <= h < 13:
        return "London Open"
    if 13 <= h < 17:
        return "LDN/NY Overlap"
    if 17 <= h < 22:
        return "NY Session"
    return "Late NY / Asia"


def _format_ist(bar_ts: str, timeframe: str | None = None) -> str:
    """Format clean searchable date (DD Mon) without redundant clock time."""
    del bar_ts, timeframe
    return datetime.now(IST).strftime("%d %b").lstrip("0")


def _bias_label(val: int) -> str:
    if val > 0:
        return "BULL"
    if val < 0:
        return "BEAR"
    return "NEUTRAL"


def compute_ema_bias(df: pd.DataFrame | None) -> int:
    """Return +1 (bull), -1 (bear), or 0 (neutral) from last CLOSED candle EMA20 vs EMA50."""
    if df is None or len(df) < 55:
        return 0
    closed = df.iloc[:-1] if len(df) > 60 else df
    e20 = ema(closed["close"], 20).iloc[-1]
    e50 = ema(closed["close"], 50).iloc[-1]
    if pd.isna(e20) or pd.isna(e50):
        return 0
    if e20 > e50:
        return 1
    if e20 < e50:
        return -1
    return 0


def recommend_leverage(
    symbol: str,
    timeframe: str,
    adx_val: float,
    atr_pct: float,
    score: int,
) -> int:
    """Suggest 5x or 10x isolated margin based on asset liquidity, volatility, and score."""
    base = ASSET_BASE_LEVERAGE.get(symbol.upper(), 5)
    if base <= 5:
        return 5
    atr_cap = HIGH_VOL_ATR_PCT_CAP.get(timeframe, 1.5)
    if score >= 85 and adx_val >= 22.0 and atr_pct < atr_cap:
        return 10
    return 5


def evaluate_symbol_timeframe(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    htf_bias: int,
    btc_bias: int,
    funding_rate_pct: float | None = None,
    min_pullback_score: int = MIN_PULLBACK_SCORE,
    min_breakout_score: int = MIN_BREAKOUT_SCORE,
    ml_model: MLMetaRanker | None = None,
    mkt_breadth: float = 0.5,
    btc_ret_6: float = 0.0,
    btc_ret_24: float = 0.0,
) -> TradeSignal | None:
    """Score the latest CLOSED candle using Multi-Factor Quant + 31-feature ML Ensemble."""
    if len(df) < 210:
        return None

    # Strictly exclude forming candle: drop iloc[-1] unless its close time is already <= now
    tf_ms = TIMEFRAME_TO_MS.get(timeframe, 1_800_000)
    last_ts = df["timestamp"].iloc[-1] if "timestamp" in df.columns else None
    is_last_closed = False
    if last_ts is not None and pd.notna(last_ts):
        try:
            open_ms = int(pd.Timestamp(last_ts).timestamp() * 1000)
            now_ms = int(time.time() * 1000)
            # Only treat iloc[-1] as closed for live recent candles (<4h old) when rollover lagged;
            # historical/synthetic backtest frames always drop iloc[-1] as the simulated live bar.
            if 0 <= (now_ms - open_ms) < 4 * 3_600_000 and now_ms >= open_ms + tf_ms + 2000:
                is_last_closed = True
        except (ValueError, TypeError, OverflowError):
            is_last_closed = False
    closed = df if is_last_closed else df.iloc[:-1]
    live_price = float(df["close"].iloc[-1])

    close = closed["close"]
    high = closed["high"]
    low = closed["low"]
    open_ = closed["open"]
    vol = closed["volume"]

    e20 = ema(close, 20)
    e50 = ema(close, 50)
    e200 = ema(close, 200)
    adx_s, pdi_s, mdi_s = adx(closed, 14)
    atr_s = atr(closed, 14)
    atr_med_s = atr_s.rolling(80, min_periods=20).median()
    rsi_s = rsi(close, 14)
    mh_s = _macd_histogram(close)
    _, _, _, bb_bw_s = bollinger_bands(close, 20, 2.0)
    bb_bw_avg_s = bb_bw_s.rolling(40, min_periods=10).mean()
    dc_u, dc_l, _ = donchian_channel(closed, 20)
    vol_sma = sma(vol, 20).shift(1)
    vwap_s = rolling_vwap(closed, 24)
    er_s = kaufman_er(close, 14)
    td_s = taker_buy_delta(closed)
    td5_s = td_s.rolling(5, min_periods=1).mean()

    i = len(closed) - 1
    c = float(close.iloc[i])
    o = float(open_.iloc[i])
    h = float(high.iloc[i])
    lo = float(low.iloc[i])
    v = float(vol.iloc[i])
    v_avg = float(vol_sma.iloc[i]) if pd.notna(vol_sma.iloc[i]) else 0.0
    vol_ratio = (v / v_avg) if v_avg > 0 else 1.0

    e20_v, e50_v, e200_v = float(e20.iloc[i]), float(e50.iloc[i]), float(e200.iloc[i])
    adx_v, pdi_v, mdi_v = float(adx_s.iloc[i]), float(pdi_s.iloc[i]), float(mdi_s.iloc[i])
    adx_prev3 = float(adx_s.iloc[max(0, i - 3)]) if pd.notna(adx_s.iloc[max(0, i - 3)]) else adx_v
    atr_v, rsi_v = float(atr_s.iloc[i]), float(rsi_s.iloc[i])
    atr_med_v = float(atr_med_s.iloc[i]) if pd.notna(atr_med_s.iloc[i]) else atr_v
    rsi_prev3 = float(rsi_s.iloc[max(0, i - 3)])
    bb_bw_v = float(bb_bw_s.iloc[i]) if pd.notna(bb_bw_s.iloc[i]) else 0.0
    bb_bw_avg_v = float(bb_bw_avg_s.iloc[i]) if pd.notna(bb_bw_avg_s.iloc[i]) else bb_bw_v
    mh_v, mh_prev = float(mh_s.iloc[i]), float(mh_s.iloc[i - 1])
    dc_uv, dc_lv = float(dc_u.iloc[i]), float(dc_l.iloc[i])
    vwap_v = float(vwap_s.iloc[i]) if pd.notna(vwap_s.iloc[i]) else c
    er_v = float(er_s.iloc[i]) if pd.notna(er_s.iloc[i]) else 0.35
    td1_v = float(td_s.iloc[i]) if pd.notna(td_s.iloc[i]) else 0.0
    td5_v = float(td5_s.iloc[i]) if pd.notna(td5_s.iloc[i]) else 0.0

    if any(pd.isna(x) for x in (e20_v, e50_v, e200_v, adx_v, atr_v, rsi_v, mh_v, mh_prev)) or atr_v <= 0:
        return None

    c_r6 = float((c - close.iloc[max(0, i - 6)]) / max(float(close.iloc[max(0, i - 6)]), 1e-12) * 100.0)
    c_r24 = float((c - close.iloc[max(0, i - 24)]) / max(float(close.iloc[max(0, i - 24)]), 1e-12) * 100.0)
    rs_btc_6 = (c_r6 - btc_ret_6) if symbol != "BTCUSDT" else 0.0
    rs_btc_24 = (c_r24 - btc_ret_24) if symbol != "BTCUSDT" else 0.0

    candle_range = max(h - lo, 1e-12)
    body_ratio = abs(c - o) / candle_range
    lower_wick = (min(o, c) - lo) / candle_range
    upper_wick = (h - max(o, c)) / candle_range

    # Structural swing high/low & 60-bar key S/R levels
    swing_low = float(low.iloc[max(0, i - 10):i].min())
    swing_high = float(high.iloc[max(0, i - 10):i].max())
    res_60 = float(high.iloc[max(0, i - 60):i].max())
    sup_60 = float(low.iloc[max(0, i - 60):i].min())
    prior_low_15 = float(low.iloc[max(0, i - 20):max(1, i - 3)].min())
    prior_high_15 = float(high.iloc[max(0, i - 20):max(1, i - 3)].max())
    recent_low_4 = float(low.iloc[max(0, i - 3):i + 1].min())
    recent_high_4 = float(high.iloc[max(0, i - 3):i + 1].max())
    long_sweep = (recent_low_4 < prior_low_15) and (c > prior_low_15)
    short_sweep = (recent_high_4 > prior_high_15) and (c < prior_high_15)

    # Confluence score LONG (symmetric quant + flow + breadth + VWAP)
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

    # Confluence score SHORT (exact symmetric mirror!)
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

    # 3 OOS-proven symmetric setup families (Trend Pullback, Volume Breakout, Liquidity Sweep)
    pb_long = (lo <= e20_v * 1.002) and (c > e20_v) and (c > o) and (e20_v > e50_v)
    bo_long = pd.notna(dc_uv) and (c > dc_uv) and (vol_ratio >= 1.25) and (e20_v > e50_v)
    sw_long = long_sweep and (c > o) and (lower_wick >= 0.35 or rsi_v < 48.0) and (td1_v >= -0.05)

    pb_short = (h >= e20_v * 0.998) and (c < e20_v) and (c < o) and (e20_v < e50_v)
    bo_short = pd.notna(dc_lv) and (c < dc_lv) and (vol_ratio >= 1.25) and (e20_v < e50_v)
    sw_short = short_sweep and (c < o) and (upper_wick >= 0.35 or rsi_v > 52.0) and (td1_v <= 0.05)

    # Give liquidity-sweep reclaim setups a fair structural bonus so SFPs can qualify cleanly
    if sw_long and htf_bias >= 0:
        l_score += 10
    if sw_short and htf_bias <= 0:
        s_score += 10

    direction = ""
    setup_type = ""
    score = 0

    if pb_long and l_score >= min_pullback_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Trend Pullback", l_score
    elif pb_short and s_score >= min_pullback_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Trend Pullback", s_score
    elif bo_long and l_score >= min_breakout_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Volume Breakout", l_score
    elif bo_short and s_score >= min_breakout_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Volume Breakout", s_score
    elif sw_long and l_score >= min_pullback_score and l_score >= s_score:
        direction, setup_type, score = "LONG", "Liquidity Sweep", l_score
    elif sw_short and s_score >= min_pullback_score and s_score > l_score:
        direction, setup_type, score = "SHORT", "Liquidity Sweep", s_score
    else:
        return None

    # Use live price if close to signal candle close; ATR-normalized chase guard (0.4%–1.5%)
    entry = live_price
    chase_pct = abs(live_price - c) / c * 100.0
    atr_pct = (atr_v / entry) * 100.0
    max_chase_pct = max(0.4, min(1.5, atr_pct * 0.75))
    if chase_pct > max_chase_pct:
        logger.info(
            "Skipped %s %s %s: price already chased %.2f%% > %.2f%% ATR cap",
            symbol, timeframe, direction, chase_pct, max_chase_pct,
        )
        return None

    atr_dist = atr_v * 1.8

    if direction == "LONG":
        struct_dist = max(entry - swing_low, 0.0) + atr_v * 0.3
        stop_dist = min(max(entry * 0.005, min(struct_dist, atr_dist * 1.3)), entry * 0.04)
        room_dist = res_60 - entry
    else:
        struct_dist = max(swing_high - entry, 0.0) + atr_v * 0.3
        stop_dist = min(max(entry * 0.005, min(struct_dist, atr_dist * 1.3)), entry * 0.04)
        room_dist = entry - sup_60

    sr_room_r = max(0.0, room_dist / stop_dist) if stop_dist > 0 else 3.0
    # Note tight opposing S/R ceiling/floor on Pullbacks (Breakouts naturally clear prior highs/lows)
    notes: list[str] = []
    if setup_type == "Trend Pullback" and sr_room_r < 1.1:
        score -= 8
        notes.append(f"Tight S/R room ({sr_room_r:.1f}R to 60-bar level)")

    score = int(min(100, max(0, score)))
    stop_pct = (stop_dist / entry) * 100.0
    leverage = recommend_leverage(symbol, timeframe, adx_v, atr_pct, score)
    margin_risk_pct = stop_pct * leverage

    # Adaptive isolated leverage step-down (10x -> 5x -> 3x -> 2x) preserves A+ high-ATR setups safely
    for lower_lev in (5, 3, 2):
        if margin_risk_pct > MAX_MARGIN_RISK_PCT and leverage > lower_lev:
            leverage = lower_lev
            margin_risk_pct = stop_pct * leverage

    if margin_risk_pct > MAX_MARGIN_RISK_PCT:
        logger.info("Skipped %s %s %s: margin risk %.1f%% > %.1f%% (even at %dx)", symbol, timeframe, direction, margin_risk_pct, MAX_MARGIN_RISK_PCT, leverage)
        return None

    fee_margin_pct = ROUND_TRIP_FEE_RATE * 100.0 * leverage
    liq_move = max(0.01, (1.0 / leverage) - MAINTENANCE_MARGIN_RATE)

    if direction == "LONG":
        sl = entry - stop_dist
        tp1 = entry + stop_dist * 1.5
        tp2 = entry + stop_dist * 2.5
        tp3 = entry + stop_dist * 3.5
        entry_low = entry - atr_v * 0.25
        entry_high = entry + atr_v * 0.10
        approx_liq = entry * (1.0 - liq_move)
    else:
        sl = entry + stop_dist
        tp1 = entry - stop_dist * 1.5
        tp2 = entry - stop_dist * 2.5
        tp3 = entry - stop_dist * 3.5
        entry_low = entry - atr_v * 0.10
        entry_high = entry + atr_v * 0.25
        approx_liq = entry * (1.0 + liq_move)

    tp1_p = stop_pct * 1.5
    tp2_p = stop_pct * 2.5
    tp3_p = stop_pct * 3.5
    tp1_net_m = max(0.0, tp1_p * leverage - fee_margin_pct)
    tp2_net_m = max(0.0, tp2_p * leverage - fee_margin_pct)
    tp3_net_m = max(0.0, tp3_p * leverage - fee_margin_pct)

    bar_ts = str(closed["timestamp"].iloc[i])
    if score >= GRADE_A_PLUS_SCORE:
        grade = "A+"
    elif score >= GRADE_A_SCORE:
        grade = "A"
    elif score >= GRADE_B_PLUS_SCORE:
        grade = "B+"
    elif score >= GRADE_B_SCORE:
        grade = "B"
    elif score >= GRADE_C_PLUS_SCORE:
        grade = "C+"
    else:
        return None

    target_risk = GRADE_RISK_PCT.get(grade, TARGET_WALLET_RISK_PCT)
    total_risk_with_fee = margin_risk_pct + fee_margin_pct
    suggested_wallet_margin_pct = min(35.0, max(3.0, (target_risk / total_risk_with_fee) * 100.0))

    if funding_rate_pct is not None:
        if direction == "LONG" and funding_rate_pct > 0.05:
            notes.append(f"High positive funding ({funding_rate_pct:+.3f}%) — longs crowded")
        elif direction == "SHORT" and funding_rate_pct < -0.05:
            notes.append(f"Negative funding ({funding_rate_pct:+.3f}%) — shorts crowded")

    d_sign = 1.0 if direction == "LONG" else -1.0
    vwap_z = (d_sign * (c - vwap_v) / atr_v) if atr_v > 0 else 0.0
    sweep_detected = bool(long_sweep if direction == "LONG" else short_sweep)
    ml_prob = 0.50
    ml_lr_prob: float | None = None
    ml_gbdt_prob: float | None = None
    expected_r = 0.0
    if ml_model is not None and ml_model.loaded:
        try:
            utc_hour = int(closed["timestamp"].iloc[i].hour)
        except Exception:
            utc_hour = datetime.now(timezone.utc).hour
        rsi_win = rsi_s.iloc[max(0, i - 99):i + 1].dropna()
        if len(rsi_win) >= 20:
            rsi_std_v = float(rsi_win.std(ddof=0))
            rsi_z_v = ((rsi_v - float(rsi_win.mean())) / rsi_std_v) if rsi_std_v > 1e-9 else 0.0
        else:
            rsi_z_v = 0.0
        c_prev6 = float(close.iloc[max(0, i - 6)])
        log_ret_6_v = math.log(c / c_prev6) if (c > 0 and c_prev6 > 0) else 0.0
        funding_rate_8h_v = (float(funding_rate_pct) / 100.0) if funding_rate_pct is not None else 0.0
        feat_vec = extract_feature_vector(
            direction=direction,
            close=c,
            open_=o,
            high=h,
            low=lo,
            e20=e20_v,
            e50=e50_v,
            e200=e200_v,
            adx_v=adx_v,
            pdi=pdi_v,
            mdi=mdi_v,
            rsi_v=rsi_v,
            rsi_prev3=rsi_prev3,
            mh=mh_v,
            mh_prev=mh_prev,
            atr_v=atr_v,
            atr_med=atr_med_v,
            bb_width=bb_bw_v,
            bb_width_avg=bb_bw_avg_v,
            vol_ratio=vol_ratio,
            htf_bias=htf_bias,
            btc_bias=btc_bias if symbol != "BTCUSDT" else htf_bias,
            stop_dist=stop_dist,
            utc_hour=utc_hour,
            sweep_flag=1.0 if sweep_detected else 0.0,
            setup_type=setup_type,
            rs_btc_6=rs_btc_6,
            rs_btc_24=rs_btc_24,
            mkt_breadth=mkt_breadth,
            vwap_val=vwap_v,
            sr_room_r=sr_room_r,
            taker_delta_1=td1_v,
            taker_delta_5=td5_v,
            efficiency_ratio=er_v,
            adx_slope=adx_v - adx_prev3,
            rsi_z=rsi_z_v,
            log_ret_6=log_ret_6_v,
            funding_rate_8h=funding_rate_8h_v,
            funding_z=0.0,
        )
        p_ens, p_lr, p_gb = ml_model.predict_components(feat_vec)
        ml_prob = round(p_ens, 3)
        ml_lr_prob = round(p_lr, 3)
        ml_gbdt_prob = round(p_gb, 3) if p_gb is not None else None
        fee_r = (entry * ROUND_TRIP_FEE_RATE) / stop_dist if stop_dist > 0 else 0.08
        expected_r = round(ml_model.expected_value_r(ml_prob, fee_r=fee_r), 3)

    # Zero-cost 24h quote volume & concise market regime label
    bars_24h = max(1, int(86_400_000 / tf_ms))
    vol_24h_usd: float | None = None
    if "quote_volume" in closed.columns and len(closed) >= bars_24h:
        qv = pd.to_numeric(closed["quote_volume"].iloc[-bars_24h:], errors="coerce").sum()
        if pd.notna(qv) and qv > 0:
            vol_24h_usd = float(qv)
    if atr_med_v > 0 and (atr_v / atr_med_v) >= 2.0:
        regime_label = "High Vol"
    elif adx_v >= 24.0:
        regime_label = "Trending"
    elif adx_v <= 18.0 or er_v < 0.20:
        regime_label = "Chop"
    else:
        regime_label = "Mixed"

    return TradeSignal(
        symbol=symbol,
        timeframe=timeframe,
        setup_type=setup_type,
        direction=direction,
        grade=grade,
        score=score,
        bar_ts=bar_ts,
        htf_bias=_bias_label(htf_bias),
        btc_bias=_bias_label(btc_bias),
        adx=round(adx_v, 1),
        rsi=round(rsi_v, 1),
        atr_pct=round(atr_pct, 2),
        vol_ratio=round(vol_ratio, 2),
        funding_rate_pct=funding_rate_pct,
        leverage=leverage,
        entry=entry,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        stop_pct=round(stop_pct, 2),
        margin_risk_pct=round(margin_risk_pct, 1),
        tp1_price_pct=round(tp1_p, 2),
        tp2_price_pct=round(tp2_p, 2),
        tp3_price_pct=round(tp3_p, 2),
        tp1_net_margin_pct=round(tp1_net_m, 1),
        tp2_net_margin_pct=round(tp2_net_m, 1),
        tp3_net_margin_pct=round(tp3_net_m, 1),
        suggested_wallet_margin_pct=round(suggested_wallet_margin_pct, 0),
        approx_liq_price=approx_liq,
        validity_mins=VALIDITY_MINUTES.get(timeframe, 60),
        notes=notes,
        ml_prob=ml_prob,
        ml_lr_prob=ml_lr_prob,
        ml_gbdt_prob=ml_gbdt_prob,
        expected_r=expected_r,
        sweep_detected=sweep_detected,
        rs_btc_24=round(rs_btc_24, 2),
        sr_room_r=round(sr_room_r, 1),
        vwap_z=round(vwap_z, 2),
        efficiency_ratio=round(er_v, 2),
        mkt_breadth=round(mkt_breadth, 2),
        taker_delta_1=round(td1_v, 2),
        vol_24h_usd=vol_24h_usd,
        regime_label=regime_label,
    )


def _build_dynamic_plan(s: TradeSignal) -> str:
    """Return a concise, context-aware execution tip tailored to this specific setup."""
    joined_notes = " ".join(s.notes).lower()
    if "risk headline" in joined_notes:
        return "Event risk in news — sit out or cut size in half"
    if "invalidates prior" in joined_notes:
        return "Close prior order first, then enter this setup"
    if "bearish headline" in joined_notes or "bullish headline" in joined_notes:
        return "News conflicts w/ setup — wait for confirmation"
    if "crowded" in joined_notes:
        return "Crowded side — scale lightly, book 60% @ TP1 &amp; tighten SL"
    if "short covering" in joined_notes or "long flush" in joined_notes:
        return "Squeeze flow — lock 60% @ TP1, avoid holding past TP2"
    if s.sweep_detected:
        return "Liquidity sweep — limit near mid-zone, SL → entry @ TP1"
    if (s.direction == "LONG" and s.htf_bias == "BEAR") or (s.direction == "SHORT" and s.htf_bias == "BULL"):
        return "Counter-4H setup — book 60% @ TP1 &amp; move SL to entry"
    if s.grade == "C+" or s.ml_prob < 0.43:
        return "Lower conviction — scalp 70% @ TP1, exit if momentum stalls"
    if s.vol_ratio < 0.8:
        return "Light volume — wait for limit fill, take 60% @ TP1"
    if s.grade in ("A", "A+") and s.ml_prob >= 0.51 and s.adx >= 24:
        return "Strong A+ trend — book 40% @ TP1, trail runner to TP3"
    if s.ml_prob >= 0.49:
        return "High-prob setup — book 50% @ TP1, let rest target TP2/TP3"
    return "Limit inside zone — book 50% @ TP1, trail rest to TP2"


def _format_validity(mins: int) -> str:
    if mins >= 60 and mins % 60 == 0:
        return f"{mins // 60}h"
    return f"{mins}m"


def _ml_edge_badge(prob: float) -> str:
    # Calibrated to 3-fold CV + untouched OOS ensemble curve (PF 1.81 @ >=50%, 1.35 @ >=48%)
    if prob >= 0.52:
        return "🔥 High Edge"
    if prob >= 0.49:
        return "✅ Edge"
    if prob >= 0.45:
        return "⚖️ Mixed"
    return "⚠️ Low Edge"


def build_signal_reply_markup(symbol: str) -> dict[str, Any]:
    """Build 1-tap Telegram inline URL buttons for Binance Futures & TradingView perp chart."""
    sym = symbol.upper().replace("/", "").replace(":USDT", "")
    return {
        "inline_keyboard": [
            [
                {"text": "📈 Binance Futures", "url": f"https://www.binance.com/en/futures/{sym}"},
                {"text": "📊 TradingView", "url": f"https://www.tradingview.com/chart/?symbol=BINANCE:{sym}.P"},
            ]
        ]
    }


def format_signal_card(s: TradeSignal) -> str:
    """Render a crisp, zero-wrap, tap-to-copy iPhone Telegram trade card."""
    dec = _price_decimals(s.entry)
    emoji = "🟢" if s.direction == "LONG" else "🔴"
    if s.direction == "LONG":
        spot_badge = "Spot (small)" if s.grade == "C+" else "Spot ✅"
    else:
        spot_badge = "Futures Only"
    date_str = _format_ist(s.bar_ts, s.timeframe)
    session_str = _active_session_label()
    footer_line = f"📅 {date_str} · {session_str}"
    warn_block = ("\n⚠️ " + " · ".join(_html_escape(n) for n in s.notes)) if s.notes else ""
    if s.derivatives_block:
        intel_section = s.derivatives_block
    else:
        fund_str = f"{s.funding_rate_pct:+.3f}%" if s.funding_rate_pct is not None else "N/A"
        intel_section = f"💸 Fund <code>{fund_str}</code>"

    grade_risk = GRADE_RISK_PCT.get(s.grade, TARGET_WALLET_RISK_PCT)
    if s.grade == "C+":
        grade_note = " · Micro"
    elif s.grade in ("B", "B+"):
        grade_note = " · Reduced"
    else:
        grade_note = ""

    regime_part = f" · {_html_escape(s.regime_label)}" if s.regime_label else ""
    sweep_tag = " · 💧 Sweep" if s.sweep_detected else ""
    ml_badge = _ml_edge_badge(s.ml_prob)
    ml_line = (
        f"🤖 <b>ML</b> <code>{s.ml_prob * 100:.1f}%</code> "
        f"(<code>{s.expected_r:+.2f}R</code>) · {ml_badge}{sweep_tag}\n"
    )
    thesis_line = f"🧠 {_html_escape(s.ai_thesis)}\n" if s.ai_thesis else ""
    skip_pct = max(0.4, min(1.5, round(s.atr_pct * 0.75, 1)))
    valid_str = _format_validity(s.validity_mins)
    plan_line = _build_dynamic_plan(s)
    v24_part = f" · 24h <code>{_fmt_compact_usd(s.vol_24h_usd)}</code>" if s.vol_24h_usd else ""

    return (
        f"{emoji} <b>{s.direction} · {s.symbol} · {s.timeframe}</b>  [<b>{s.grade}</b> · {s.score}]\n"
        f"{s.setup_type}{regime_part} · <b>{s.leverage}x</b> Iso · {spot_badge}{grade_note}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 <b>ENTRY</b>  <code>{_fmt_price(s.entry_low, dec)}</code> – <code>{_fmt_price(s.entry_high, dec)}</code>\n"
        f"    Now: <code>{_fmt_price(s.entry, dec)}</code>\n"
        f"🛑 <b>STOP</b>   <code>{_fmt_price(s.stop_loss, dec)}</code>  (-{s.stop_pct:.2f}% | <b>-{s.margin_risk_pct:.1f}% m</b>)\n\n"
        f"🎯 <b>TARGETS</b>\n"
        f"  TP1  <code>{_fmt_price(s.tp1, dec)}</code>  (1.5R | +{s.tp1_price_pct:.2f}% | +{s.tp1_net_margin_pct:.1f}% m)\n"
        f"  TP2  <code>{_fmt_price(s.tp2, dec)}</code>  (2.5R | +{s.tp2_price_pct:.2f}% | <b>+{s.tp2_net_margin_pct:.1f}% m</b>)\n"
        f"  TP3  <code>{_fmt_price(s.tp3, dec)}</code>  (3.5R | +{s.tp3_price_pct:.2f}% | +{s.tp3_net_margin_pct:.1f}% m)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{ml_line}"
        f"{thesis_line}"
        f"💼 Size ~{s.suggested_wallet_margin_pct:.0f}% ({grade_risk:.2f}% risk) · Liq <code>{_fmt_price(s.approx_liq_price, dec)}</code>\n"
        f"📊 4H <b>{s.htf_bias}</b> · BTC <b>{s.btc_bias}/{s.btc_1h_bias}</b> · Br <code>{s.mkt_breadth * 100:.0f}%</code>\n"
        f"📈 ADX <code>{s.adx}</code> · RSI <code>{s.rsi}</code> · Vol <code>{s.vol_ratio:.2f}x</code> · ATR <code>{s.atr_pct:.2f}%</code>{v24_part}\n"
        f"{intel_section}"
        f"{warn_block}\n\n"
        f"💡 {plan_line}\n"
        f"⏳ Valid {valid_str} · Skip if &gt;{skip_pct:.1f}% away\n"
        f"{footer_line}"
    )


def load_state(path: Path = STATE_FILE) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state: dict[str, Any], path: Path = STATE_FILE) -> None:
    if len(state) > 300:
        meta_keys = {k: v for k, v in state.items() if k.startswith("__")}
        other_items = [(k, v) for k, v in state.items() if not k.startswith("__")]
        # Keep most recently sent ticker cooldown records and ALWAYS preserve __ledger__
        other_items.sort(
            key=lambda kv: float(kv[1].get("sent_at", 0.0)) if isinstance(kv[1], dict) else 0.0
        )
        kept = dict(other_items[-max(1, 300 - len(meta_keys)):])
        kept.update(meta_keys)
        state = kept
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


_TG_SESSION: requests.Session | None = None


def _get_tg_session() -> requests.Session:
    global _TG_SESSION
    if _TG_SESSION is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        s.headers.update({"Connection": "keep-alive"})
        _TG_SESSION = s
    return _TG_SESSION


def send_telegram_alert(
    token: str,
    chat_id: str,
    text: str,
    reply_markup: dict[str, Any] | None = None,
    max_retries: int = 2,
) -> bool:
    if not token or not chat_id:
        logger.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; printing signal only.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text[:4000],
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup

    for attempt in range(1, max_retries + 1):
        try:
            resp = _get_tg_session().post(url, json=payload, timeout=12)
            if resp.status_code == 200:
                return True
            if resp.status_code == 429 and attempt < max_retries:
                try:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 2.0))
                except (ValueError, TypeError):
                    retry_after = 2.0
                time.sleep(min(10.0, max(0.5, retry_after)))
                continue
            if resp.status_code >= 500 and attempt < max_retries:
                time.sleep(1.0 * random.uniform(0.5, 1.0))
                continue
            logger.error("Telegram API HTTP %d: %s", resp.status_code, resp.text[:250])
            return False
        except requests.RequestException as exc:
            if attempt < max_retries:
                time.sleep(0.8 * random.uniform(0.5, 1.0))
                continue
            logger.error("Telegram send error: %s", exc)
            return False
    return False


def _get_live_position_map(state: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], int, int]:
    """Return (active_by_symbol, active_risk_count, total_open_count).

    active_by_symbol maps UPPER ticker -> latest OPEN ledger record with hit_tp1 == False.
    """
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return {}, 0, 0
    active_map: dict[str, dict[str, Any]] = {}
    active_risk = 0
    total_open = 0
    for rec in ledger:
        if not isinstance(rec, dict):
            continue
        if rec.get("status", "OPEN") == "OPEN":
            total_open += 1
            if not rec.get("hit_tp1", False):
                sym = str(rec.get("sym", "")).upper()
                if sym:
                    active_map[sym] = rec
                active_risk += 1
    return active_map, active_risk, total_open


def _get_live_positions(state: dict[str, Any]) -> tuple[set[str], int, int]:
    """Return (locked_symbols_awaiting_tp1_or_sl, active_risk_count, total_open_count)."""
    active_map, active_risk, total_open = _get_live_position_map(state)
    return set(active_map.keys()), active_risk, total_open


def _active_override_reason(
    prev_rec: dict[str, Any],
    sig: TradeSignal,
    state: dict[str, Any],
    *,
    min_ml_prob: float = DEFAULT_MIN_ML_PROB,
) -> str | None:
    """State-aware override for an active pre-TP1 setup.

    Unlocks immediately when:
      1. Direction/structure flips (LONG <-> SHORT), OR
      2. A genuinely new bar forms after significant ATR-normalized price displacement
         (>= max(1.5 * ATR, 1.5%)) with high conviction (A/A+, +10 score jump, or new
         setup family clearing the Champion ML threshold).
    """
    del state
    prev_dir = str(prev_rec.get("dir", "")).upper()
    if prev_dir and prev_dir != sig.direction:
        return f"Flips {prev_dir}→{sig.direction}"

    prev_bar = str(prev_rec.get("bar_ts", ""))
    if prev_bar and prev_bar == sig.bar_ts:
        return None

    prev_entry = float(prev_rec.get("entry", 0.0) or 0.0)
    prev_score = int(prev_rec.get("score", 0) or 0)
    prev_setup = str(prev_rec.get("setup", "") or "")
    prev_atr = float(prev_rec.get("atr", 0.0) or 0.0)
    if prev_entry > 0 and sig.entry > 0:
        move_abs = abs(sig.entry - prev_entry)
        move_pct = (move_abs / prev_entry) * 100.0
        cur_atr = sig.entry * (sig.atr_pct / 100.0)
        ref_atr = max(prev_atr, cur_atr)
        min_move = max(ref_atr * NEW_SETUP_MIN_ATR_MOVE, prev_entry * (NEW_SETUP_MIN_PCT_MOVE / 100.0))
        if move_abs >= min_move:
            high_conv = (
                sig.score >= GRADE_A_SCORE
                or sig.score >= prev_score + NEW_SETUP_SCORE_JUMP
                or (prev_setup and sig.setup_type != prev_setup and sig.ml_prob >= min_ml_prob)
            )
            if high_conv:
                return f"New independent setup ({move_pct:.1f}% move, {sig.setup_type} {sig.grade})"
    return None


def _invalidate_open_positions(
    state: dict[str, Any],
    symbol: str,
    reason: str,
    exit_price: float,
    now_ts: float,
) -> int:
    """Mark active pre-TP1 positions for symbol as INVALIDATED with honest mark-to-market R."""
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return 0
    sym_u = symbol.upper()
    count = 0
    for rec in ledger:
        if not isinstance(rec, dict):
            continue
        if (
            rec.get("status", "OPEN") == "OPEN"
            and not rec.get("hit_tp1", False)
            and str(rec.get("sym", "")).upper() == sym_u
        ):
            entry = float(rec.get("entry", 0.0))
            sl = float(rec.get("sl", 0.0))
            risk = abs(entry - sl)
            r_val = 0.0
            if exit_price > 0 and risk > 0:
                d = 1.0 if str(rec.get("dir", "LONG")).upper() == "LONG" else -1.0
                raw_r = d * (exit_price - entry) / risk
                fee_r = (ROUND_TRIP_FEE_RATE * entry) / risk
                r_val = round(max(-1.08, raw_r - fee_r), 2)
            rec["status"] = "INVALIDATED"
            rec["invalidated_reason"] = reason
            rec["r"] = r_val
            rec["resolved_at"] = now_ts
            count += 1
    return count


def _is_on_cooldown(
    state: dict[str, Any],
    key: str,
    bar_ts: str,
    direction: str,
    timeframe: str,
    now_ts: float,
    *,
    entry_price: float | None = None,
    score: int | None = None,
    setup_type: str | None = None,
    atr_pct: float | None = None,
) -> bool:
    """State-aware duplicate suppression (NO blanket 48h ticker lockout).

    Blocks ONLY:
      - Exact same (bar_ts, direction) candle that was already dispatched.
    Once a previous setup hit TP1/TP2/SL/EXPIRED/INVALIDATED, flipped direction,
    or formed a genuinely new candle with meaningful displacement/upgrade, fresh
    high-conviction alerts fire immediately.
    """
    del timeframe, now_ts, entry_price, score, setup_type, atr_pct
    entry = state.get(key)
    if not entry:
        return False
    if isinstance(entry, str):
        return entry == f"{bar_ts}:{direction}"
    if not isinstance(entry, dict):
        return False
    prev_dir = str(entry.get("dir", "")).upper()
    if prev_dir and prev_dir != direction:
        return False
    return entry.get("bar_ts") == bar_ts and prev_dir == direction


def _prune_ledger(ledger: list[dict[str, Any]], max_resolved: int = 50) -> list[dict[str, Any]]:
    """Always keep ALL OPEN positions plus the most recent resolved history (preserving order)."""
    closed_indices = [i for i, r in enumerate(ledger) if isinstance(r, dict) and r.get("status", "OPEN") != "OPEN"]
    keep_closed = set(closed_indices[-max_resolved:])
    return [
        r for i, r in enumerate(ledger)
        if isinstance(r, dict) and (r.get("status", "OPEN") == "OPEN" or i in keep_closed)
    ]


def _update_live_ledger(
    state: dict[str, Any],
    data_cache: dict[tuple[str, str], pd.DataFrame],
    now_ts: float,
) -> str:
    """Resolve OPEN signals using vectorized NumPy arrays from data_cache (0ms network cost)."""
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return ""
    wins = losses = invalidated = 0
    total_r = 0.0
    for rec in ledger:
        if not isinstance(rec, dict):
            continue
        status = rec.get("status", "OPEN")
        if status == "OPEN":
            sym = rec.get("sym", "")
            tf = rec.get("tf", "30m")
            df = data_cache.get((sym, tf))
            if df is None:
                df = data_cache.get((sym, "30m"))
            sent_ts = float(rec.get("sent_at", 0))
            if df is not None and not df.empty:
                sent_dt = pd.Timestamp(sent_ts, unit="s", tz="UTC")
                sub = df.loc[df["timestamp"] >= sent_dt]
                d = 1 if rec.get("dir") == "LONG" else -1
                entry = float(rec.get("entry", 0.0))
                sl = float(rec.get("sl", 0.0))
                tp1 = float(rec.get("tp1", 0.0))
                tp2 = float(rec.get("tp2", 0.0))
                hit_tp1 = bool(rec.get("hit_tp1", False))

                if not sub.empty:
                    highs = sub["high"].to_numpy(dtype=float)
                    lows = sub["low"].to_numpy(dtype=float)
                    for idx_b in range(len(highs)):
                        hi, lo = highs[idx_b], lows[idx_b]
                        if d == 1:
                            if lo <= (entry if hit_tp1 else sl):
                                rec["status"] = "WIN1" if hit_tp1 else "LOSS"
                                rec["r"] = 0.67 if hit_tp1 else -1.08
                                rec["resolved_at"] = now_ts
                                break
                            if not hit_tp1 and hi >= tp1:
                                hit_tp1 = True
                                rec["hit_tp1"] = True
                                rec["hit_tp1_at"] = now_ts
                            if hi >= tp2:
                                rec["status"] = "WIN2"
                                rec["r"] = 1.92
                                rec["resolved_at"] = now_ts
                                break
                        else:
                            if hi >= (entry if hit_tp1 else sl):
                                rec["status"] = "WIN1" if hit_tp1 else "LOSS"
                                rec["r"] = 0.67 if hit_tp1 else -1.08
                                rec["resolved_at"] = now_ts
                                break
                            if not hit_tp1 and lo <= tp1:
                                hit_tp1 = True
                                rec["hit_tp1"] = True
                                rec["hit_tp1_at"] = now_ts
                            if lo <= tp2:
                                rec["status"] = "WIN2"
                                rec["r"] = 1.92
                                rec["resolved_at"] = now_ts
                                break
                else:
                    # Inspect live forming candle close (no pre-entry wick lookahead)
                    live_px = float(df["close"].iloc[-1])
                    if d == 1:
                        if live_px <= (entry if hit_tp1 else sl):
                            rec["status"] = "WIN1" if hit_tp1 else "LOSS"
                            rec["r"] = 0.67 if hit_tp1 else -1.08
                            rec["resolved_at"] = now_ts
                        elif not hit_tp1 and live_px >= tp1:
                            rec["hit_tp1"] = True
                            rec["hit_tp1_at"] = now_ts
                        elif hit_tp1 and live_px >= tp2:
                            rec["status"] = "WIN2"
                            rec["r"] = 1.92
                            rec["resolved_at"] = now_ts
                    else:
                        if live_px >= (entry if hit_tp1 else sl):
                            rec["status"] = "WIN1" if hit_tp1 else "LOSS"
                            rec["r"] = 0.67 if hit_tp1 else -1.08
                            rec["resolved_at"] = now_ts
                        elif not hit_tp1 and live_px <= tp1:
                            rec["hit_tp1"] = True
                            rec["hit_tp1_at"] = now_ts
                        elif hit_tp1 and live_px <= tp2:
                            rec["status"] = "WIN2"
                            rec["r"] = 1.92
                            rec["resolved_at"] = now_ts

            if rec.get("status", "OPEN") == "OPEN" and (now_ts - sent_ts) > 48 * 3600:
                if rec.get("hit_tp1"):
                    rec["status"] = "WIN1"
                    rec["r"] = 0.67
                else:
                    rec["status"] = "EXPIRED"
                    rec["r"] = 0.0
                rec["resolved_at"] = now_ts

        st = rec.get("status", "OPEN")
        if st in ("WIN1", "WIN2"):
            wins += 1
            total_r += float(rec.get("r", 0.0))
        elif st == "LOSS":
            losses += 1
            total_r += float(rec.get("r", -1.08))
        elif st == "INVALIDATED":
            invalidated += 1
            total_r += float(rec.get("r", 0.0))

    state["__ledger__"] = _prune_ledger(ledger)
    if wins + losses + invalidated == 0:
        return ""
    inv_txt = f"/{invalidated}X" if invalidated > 0 else ""
    return f"{wins}W/{losses}L{inv_txt} ({total_r:+.1f}R)"


def _record_ledger_entry(state: dict[str, Any], sig: TradeSignal, now_ts: float) -> None:
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        ledger = []
    ledger.append({
        "sym": sig.symbol,
        "tf": sig.timeframe,
        "dir": sig.direction,
        "setup": sig.setup_type,
        "grade": sig.grade,
        "score": sig.score,
        "ml_prob": round(sig.ml_prob, 4),
        "bar_ts": sig.bar_ts,
        "atr": round(sig.entry * (sig.atr_pct / 100.0), 8),
        "entry": round(sig.entry, 6),
        "sl": round(sig.stop_loss, 6),
        "tp1": round(sig.tp1, 6),
        "tp2": round(sig.tp2, 6),
        "sent_at": now_ts,
        "status": "OPEN",
        "hit_tp1": False,
        "r": 0.0,
    })
    state["__ledger__"] = _prune_ledger(ledger)


def _build_ai_thesis(sig: TradeSignal, pros: list[str], cons: list[str]) -> str:
    """Build a razor-sharp 1-line AI thesis citing the top real-time reasons for this call."""
    parts: list[str] = []
    if sig.symbol != "BTCUSDT" and abs(sig.rs_btc_24) >= 0.8:
        d = 1.0 if sig.direction == "LONG" else -1.0
        if sig.rs_btc_24 * d > 0:
            parts.append(f"RS {sig.rs_btc_24:+.1f}% vs BTC")
        else:
            parts.append(f"Lag {sig.rs_btc_24:+.1f}% vs BTC")
    if sig.vwap_z >= 0.25:
        parts.append(f"VWAP +{sig.vwap_z:.1f}σ")
    if sig.sr_room_r >= 2.2:
        parts.append(f"Room {sig.sr_room_r:.1f}R")
    for p in pros:
        if len(parts) >= 4:
            break
        parts.append(p)
    if not parts and sig.efficiency_ratio >= 0.35:
        parts.append(f"Clean trend (ER {sig.efficiency_ratio:.2f})")
    if cons and len(parts) < 4:
        parts.append(f"vs {cons[0]}")
    return " · ".join(parts[:4])


def _compute_btc_returns(btc_df: pd.DataFrame | None) -> tuple[float, float]:
    if btc_df is None or len(btc_df) < 28:
        return 0.0, 0.0
    closes = btc_df["close"].iloc[:-1]  # closed bars only
    c = float(closes.iloc[-1])
    p6 = float(closes.iloc[-7])
    p24 = float(closes.iloc[-25])
    r6 = ((c - p6) / p6 * 100.0) if p6 > 0 else 0.0
    r24 = ((c - p24) / p24 * 100.0) if p24 > 0 else 0.0
    return r6, r24


def _passes_stage2_quality_gate(
    sig: TradeSignal,
    *,
    min_ml_prob: float = DEFAULT_MIN_ML_PROB,
) -> tuple[bool, str]:
    """Strict Conviction Gate replacing blanket time lockouts.

    Enforces:
      1. Event-risk & trap protection.
      2. Regime / HTF alignment (no counter-HTF AND counter-BTC setups).
      3. Minimum R:R room (no Pullback/Sweep slamming into S/R < 0.9R).
      4. Volume / volatility confirmation (vol_ratio >= 0.85, non-chaotic ATR).
      5. Dynamic ML probability floor sourced from active Champion eval_threshold
         (max 0.02 cushion ONLY for A/A+ setups strongly confirmed by live intel).
    """
    notes_lower = " ".join(sig.notes).lower()

    # 1. Severe event-risk headline protection unless A/A+ clearing eval_threshold + 0.02
    if "risk headline" in notes_lower and not (
        sig.grade in ("A", "A+") and sig.ml_prob >= min_ml_prob + 0.02
    ):
        return False, f"severe risk headline with ML {sig.ml_prob * 100.0:.1f}%"

    # 2. Heavily opposed trap veto (whales + orderbook + OI + taker flow strongly against trade)
    if sig.intel_delta <= TRAP_INTEL_VETO and sig.ml_prob < min_ml_prob + 0.05:
        return False, f"heavily opposed live intel ({sig.intel_delta:+.1f}) with ML {sig.ml_prob * 100.0:.1f}%"

    # 3. Regime / HTF alignment check
    if sig.direction == "LONG" and sig.htf_bias == "BEAR" and sig.btc_bias == "BEAR":
        return False, "counter-trend vs both 4H HTF and BTC BEAR"
    if sig.direction == "SHORT" and sig.htf_bias == "BULL" and sig.btc_bias == "BULL":
        return False, "counter-trend vs both 4H HTF and BTC BULL"

    # 4. Minimum structural R:R room for non-breakout setups
    if sig.setup_type != "Volume Breakout" and sig.sr_room_r < MIN_SR_ROOM_R_PULLBACK:
        return False, f"insufficient S/R room ({sig.sr_room_r:.2f}R < {MIN_SR_ROOM_R_PULLBACK:.1f}R)"

    # 5. Volume & blow-off volatility confirmation
    if sig.vol_ratio < MIN_VOLUME_RATIO:
        return False, f"thin volume ({sig.vol_ratio:.2f}x < {MIN_VOLUME_RATIO:.2f}x)"
    atr_cap = HIGH_VOL_ATR_PCT_CAP.get(sig.timeframe, 2.0) * 1.4
    if sig.atr_pct > atr_cap:
        return False, f"extreme ATR volatility ({sig.atr_pct:.2f}% > {atr_cap:.2f}%)"

    # 6. Dynamic Champion ML probability gate
    eff_floor = min_ml_prob
    if sig.grade in ("A", "A+") and sig.intel_delta >= 3.0:
        eff_floor = max(0.40, min_ml_prob - INTEL_ML_CUSHION)
    if sig.ml_prob < eff_floor:
        return False, f"ML {sig.ml_prob * 100.0:.1f}% < conviction floor {eff_floor * 100.0:.1f}%"

    # 7. Conflicting headline guard on borderline ML setups
    if ("bearish headline" in notes_lower or "bullish headline" in notes_lower) and sig.ml_prob < min_ml_prob + 0.02:
        return False, f"conflicting headline with borderline ML {sig.ml_prob * 100.0:.1f}%"

    return True, ""


def scan_market_once(
    symbols: list[str] = SIGNAL_SYMBOLS,
    timeframes: list[str] = ACTIVE_TIMEFRAMES,
    state_path: Path = STATE_FILE,
    send_telegram: bool = True,
    send_heartbeat: bool = False,
    token: str = TELEGRAM_BOT_TOKEN,
    chat_id: str = TELEGRAM_CHAT_ID,
) -> list[TradeSignal]:
    """Run two-stage scan: Stage 1 quant+ML ensemble -> Stage 2 live whale/book/macro re-rank."""
    t0 = time.monotonic()
    state = load_state(state_path)
    now_ts = time.time()

    needed_pairs: set[tuple[str, str]] = set()
    for sym in symbols:
        for tf in timeframes:
            needed_pairs.add((sym, tf))
            htf = HTF_MAP.get(tf)
            if htf:
                needed_pairs.add((sym, htf))
    needed_pairs.add(("BTCUSDT", "4h"))

    # Launch macro/TradFi/stablecoin/ETH-BTC fetch CONCURRENTLY with asyncio+aiohttp batch kline fetch
    # so macro intel finishes in 0ms extra wall-clock time on the critical path.
    macro: MacroIntel | None = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        macro_future = pool.submit(fetch_macro_intel)
        data_cache = fetch_klines_batch(
            pairs=sorted(needed_pairs),
            lookback_days=LOOKBACK_DAYS,
            base_url=PUBLIC_FAPI_URL,
            max_concurrency=25,
        )

        fetch_ms = (time.monotonic() - t0) * 1000.0
        live_record = _update_live_ledger(state, data_cache, now_ts)
        active_map, _active_risk, _total_open = _get_live_position_map(state)
        rb_event = check_live_drawdown_rollback(state_path=state_path)
        if rb_event and send_telegram and token and chat_id:
            rb_msg = (
                f"⚠️ <b>ML AUTO-ROLLBACK TRIGGERED</b>\n"
                f"Reverted <code>{_html_escape(str(rb_event['from_version']))}</code> → "
                f"<code>{_html_escape(str(rb_event['to_version']))}</code>\n"
                f"Reason: Live drawdown <code>{float(rb_event['live_max_dd_r']):.2f}R</code> "
                f"over <code>{int(rb_event['live_trades'])}</code> trades."
            )
            send_telegram_alert(token, chat_id, rb_msg)
        ml_model = MLMetaRanker.load()
        champ_eval_th = float(
            (ml_model.metadata or {}).get("eval_threshold", DEFAULT_MIN_ML_PROB)
        ) if ml_model.loaded else DEFAULT_MIN_ML_PROB

        btc_4h_df = data_cache.get(("BTCUSDT", "4h"))
        btc_1h_df = data_cache.get(("BTCUSDT", "1h"))
        btc_bias = compute_ema_bias(btc_4h_df)
        btc_1h_bias = compute_ema_bias(btc_1h_df)
        btc_price: float | None = None
        btc_24h_pct: float | None = None
        if btc_1h_df is not None and len(btc_1h_df) >= 25:
            btc_price = float(btc_1h_df["close"].iloc[-1])
            prev_24h = float(btc_1h_df["close"].iloc[-25])
            if prev_24h > 0:
                btc_24h_pct = ((btc_price - prev_24h) / prev_24h) * 100.0

        # Zero-cost cross-sectional market breadth (% of universe bullish on 4H) & cached HTF bias
        htf_bias_map: dict[tuple[str, str], int] = {}
        bull_4h = 0
        total_4h = 0
        for sym in symbols:
            h_df = data_cache.get((sym, "4h"))
            if h_df is not None and len(h_df) >= 55:
                b = compute_ema_bias(h_df)
                htf_bias_map[(sym, "4h")] = b
                total_4h += 1
                if b > 0:
                    bull_4h += 1
        mkt_breadth = (bull_4h / total_4h) if total_4h > 0 else 0.5
        btc_ret_map = {tf: _compute_btc_returns(data_cache.get(("BTCUSDT", tf))) for tf in timeframes}

        # --- STAGE 1: Multi-Factor Quant + 36-feature ML Ensemble across all 60 charts ---
        stage1_candidates: list[TradeSignal] = []
        override_reasons: dict[tuple[str, str], tuple[str, dict[str, Any]]] = {}
        today_key = _ist_date_key(now_ts)

        for sym in symbols:
            prev_open = active_map.get(sym.upper())
            for tf in timeframes:
                df = data_cache.get((sym, tf))
                if df is None:
                    continue
                htf_name = HTF_MAP.get(tf)
                if htf_name:
                    if (sym, htf_name) not in htf_bias_map:
                        htf_bias_map[(sym, htf_name)] = compute_ema_bias(data_cache.get((sym, htf_name)))
                    htf_bias = htf_bias_map[(sym, htf_name)]
                else:
                    htf_bias = 0
                br6, br24 = btc_ret_map.get(tf, (0.0, 0.0))
                sig = evaluate_symbol_timeframe(
                    symbol=sym,
                    timeframe=tf,
                    df=df,
                    htf_bias=htf_bias,
                    btc_bias=btc_bias,
                    ml_model=ml_model,
                    mkt_breadth=mkt_breadth,
                    btc_ret_6=br6,
                    btc_ret_24=br24,
                )
                if sig is None:
                    continue

                if prev_open is not None:
                    reason = _active_override_reason(prev_open, sig, state, min_ml_prob=champ_eval_th)
                    if reason is None:
                        logger.info("Active setup unchanged (awaiting TP1/SL or new ATR move): %s %s %s", sym, tf, sig.direction)
                        continue
                    override_reasons[(sig.symbol, sig.timeframe)] = (reason, prev_open)
                    logger.info("Override candidate (will replace prior %s): %s %s — %s", prev_open.get("dir"), sym, tf, reason)
                elif _is_on_cooldown(
                    state,
                    sym,
                    sig.bar_ts,
                    sig.direction,
                    tf,
                    now_ts,
                    entry_price=sig.entry,
                    score=sig.score,
                    setup_type=sig.setup_type,
                    atr_pct=sig.atr_pct,
                ) or _is_on_cooldown(
                    state,
                    f"{sym}:{tf}",
                    sig.bar_ts,
                    sig.direction,
                    tf,
                    now_ts,
                    entry_price=sig.entry,
                    score=sig.score,
                    setup_type=sig.setup_type,
                    atr_pct=sig.atr_pct,
                ):
                    logger.info("Duplicate bar skipped: %s %s %s (%s)", sym, tf, sig.direction, sig.bar_ts)
                    continue
                sig.btc_1h_bias = _bias_label(btc_1h_bias)
                stage1_candidates.append(sig)

        # Deduplicate by symbol (keep strongest TF per coin) and take top 14 into Stage 2 live intel scan
        stage1_candidates.sort(
            key=lambda s: ((s.ml_prob * 100.0 * 0.60) + (s.score * 0.40), s.ml_prob, s.score),
            reverse=True,
        )
        shortlist: list[TradeSignal] = []
        seen_s1: set[str] = set()
        for c in stage1_candidates:
            if c.symbol in seen_s1:
                continue
            shortlist.append(c)
            seen_s1.add(c.symbol)
            if len(shortlist) >= 14:
                break

        if shortlist or send_heartbeat:
            try:
                macro = macro_future.result()
                macro.mkt_breadth_4h_pct = mkt_breadth * 100.0
            except Exception as exc:
                logger.warning("Macro intel fetch warning: %s", exc)
                macro = MacroIntel(mkt_breadth_4h_pct=mkt_breadth * 100.0)

    # --- STAGE 2: Real-Time Whale, Orderbook, Basis, Macro & X/News Re-Ranking ---
    coin_intel_map: dict[str, CoinDerivatives] = {}
    if shortlist:
        with ThreadPoolExecutor(max_workers=min(len(shortlist), 8)) as pool:
            f_map = {
                pool.submit(fetch_coin_derivatives, sig.symbol, macro): sig.symbol
                for sig in shortlist
            }
            for fut in as_completed(f_map):
                sym_key = f_map[fut]
                try:
                    coin_intel_map[sym_key] = fut.result()
                except Exception as exc:
                    logger.warning("Intel fetch warning for %s: %s", sym_key, exc)

    ranked_stage2: list[tuple[TradeSignal, CoinDerivatives]] = []
    for sig in shortlist:
        cd = coin_intel_map.get(sig.symbol) or CoinDerivatives(symbol=sig.symbol)
        intel_delta, pros, cons = compute_live_intel_adjustment(sig.direction, cd, macro)
        sig.intel_delta = round(intel_delta, 1)
        intel_norm = max(0.0, min(100.0, 50.0 + intel_delta * 2.5))
        sig.conviction_score = round(
            (sig.ml_prob * 100.0 * 0.50) + (sig.score * 0.35) + (intel_norm * 0.15),
            2,
        )
        sig.funding_rate_pct = cd.funding_pct
        sig.notes.extend(analyze_derivative_warnings(sig.direction, cd))
        sig.notes.extend(analyze_headline_warnings(sig.direction, cd.matched_headlines))
        sig.ai_thesis = _build_ai_thesis(sig, pros, cons)
        sig.derivatives_block = format_derivatives_block(cd, macro)

        passed, veto_reason = _passes_stage2_quality_gate(sig, min_ml_prob=champ_eval_th)
        if not passed:
            logger.info("Filtered %s %s %s: %s", sig.symbol, sig.timeframe, sig.direction, veto_reason)
            continue
        ranked_stage2.append((sig, cd))

    ranked_stage2.sort(key=lambda pair: (pair[0].conviction_score, pair[0].ml_prob, pair[0].score), reverse=True)
    selected: list[TradeSignal] = [sig for sig, _ in ranked_stage2[:MAX_ALERTS_PER_SCAN]]

    sent_count = 0
    for sig in selected:
        ov = override_reasons.get((sig.symbol, sig.timeframe))
        if ov is not None:
            ov_reason, prev_rec = ov
            prev_dir = str(prev_rec.get("dir", "")).upper()
            prev_entry = float(prev_rec.get("entry", 0.0))
            prev_dec = _price_decimals(prev_entry) if prev_entry > 0 else _price_decimals(sig.entry)
            sig.notes.insert(
                0,
                f"Replaces prior {prev_dir} @ {_fmt_price(prev_entry, prev_dec)} ({ov_reason})",
            )

        card = format_signal_card(sig)
        markup = build_signal_reply_markup(sig.symbol)
        logger.info(
            "ALERT [%s %d | ML %.1f%% | Intel %+.1f | Conv %.1f%s]: %s %s %s (%s) lev=%dx",
            sig.grade, sig.score, sig.ml_prob * 100.0, sig.intel_delta, sig.conviction_score,
            " | REPLACES" if ov is not None else "",
            sig.direction, sig.symbol, sig.timeframe, sig.setup_type, sig.leverage,
        )
        print("\n" + card + "\n")

        record = {
            "bar_ts": sig.bar_ts,
            "dir": sig.direction,
            "sent_at": now_ts,
            "date": today_key,
            "entry": sig.entry,
            "atr": round(sig.entry * (sig.atr_pct / 100.0), 8),
            "score": sig.score,
            "ml_prob": round(sig.ml_prob, 4),
            "setup": sig.setup_type,
            "tf": sig.timeframe,
        }
        sent_ok = send_telegram_alert(token, chat_id, card, reply_markup=markup) if send_telegram else True
        if sent_ok:
            if ov is not None:
                _invalidate_open_positions(state, sig.symbol, ov[0], sig.entry, now_ts)
            state[sig.symbol] = record
            _record_ledger_entry(state, sig, now_ts)
            sent_count += 1

    save_state(state, state_path)
    elapsed = time.monotonic() - t0
    avg_rtt = fetch_ms / max(len(data_cache), 1)
    ml_tag = (
        f"ENS(lr={ml_model.lr_weight:.2f},lgb={ml_model.gbdt_weight:.2f},xgb={ml_model.xgb_weight:.2f},th={champ_eval_th:.3f})"
        if ml_model.loaded
        else "OFF"
    )
    logger.info(
        "Scan done in %.2fs (fetch %.0fms, ~%.0fms/chart eff., w=%d/2400) | %d fetched | %d->%d cand | %d sent | Breadth=%.0f%% | BTC 4h=%s 1h=%s | ML=%s",
        elapsed, fetch_ms, avg_rtt, WEIGHT_TRACKER.peak_1m, len(data_cache), len(stage1_candidates), len(ranked_stage2),
        sent_count, mkt_breadth * 100.0,
        _bias_label(btc_bias), _bias_label(btc_1h_bias),
        ml_tag,
    )

    if send_heartbeat and not selected:
        date_footer = f"{_format_ist('', None)} · {_active_session_label()}"
        msg = format_macro_heartbeat(
            macro=macro or MacroIntel(),
            btc_price=btc_price,
            btc_24h_pct=btc_24h_pct,
            btc_4h_bias=_bias_label(btc_bias),
            btc_1h_bias=_bias_label(btc_1h_bias),
            scanned_pairs=len(symbols),
            elapsed_s=elapsed,
            min_score=MIN_PULLBACK_SCORE,
            ist_now=date_footer,
            live_record=live_record,
        )
        print("\n" + msg + "\n")
        if send_telegram:
            send_telegram_alert(token, chat_id, msg)

    return selected


def build_verification_test_card() -> tuple[str, dict[str, Any]]:
    """Build a clearly labeled [SYSTEM VERIFICATION TEST] HTML card without touching state."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")
    ml_model = MLMetaRanker.load()
    ver = str((ml_model.metadata or {}).get("model_version") or "v20261225_0401")
    eval_th = float((ml_model.metadata or {}).get("eval_threshold", DEFAULT_MIN_ML_PROB))
    sample = TradeSignal(
        symbol="BTCUSDT",
        timeframe="1h",
        setup_type="Trend Pullback",
        direction="LONG",
        grade="A+",
        score=92,
        bar_ts=now_iso,
        htf_bias="BULL",
        btc_bias="BULL",
        btc_1h_bias="BULL",
        adx=27.4,
        rsi=56.2,
        atr_pct=0.82,
        vol_ratio=1.65,
        funding_rate_pct=0.010,
        leverage=10,
        entry=95000.0,
        entry_low=94805.0,
        entry_high=95078.0,
        stop_loss=94100.0,
        tp1=96350.0,
        tp2=97250.0,
        tp3=98150.0,
        stop_pct=0.95,
        margin_risk_pct=9.5,
        tp1_price_pct=1.42,
        tp2_price_pct=2.37,
        tp3_price_pct=3.32,
        tp1_net_margin_pct=13.4,
        tp2_net_margin_pct=22.9,
        tp3_net_margin_pct=32.4,
        suggested_wallet_margin_pct=15.0,
        approx_liq_price=85975.0,
        validity_mins=120,
        notes=[
            "NOT A LIVE TRADE — formatting & escaping check: <ok> & verified",
            f"State-aware dedup active (48h lock removed) · ML floor {eval_th * 100:.1f}%",
        ],
        ml_prob=0.512,
        expected_r=0.35,
        sweep_detected=True,
        mkt_breadth=0.73,
        ai_thesis=f"Champion {ver} · LR+LightGBM+XGBoost · Pure-NumPy inference",
        vol_24h_usd=1_850_000_000.0,
        regime_label="Trending",
    )
    header = "🧪 <b>[SYSTEM VERIFICATION TEST — NOT A TRADE]</b>\n"
    card = header + format_signal_card(sample)
    markup = build_signal_reply_markup(sample.symbol)
    return card, markup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Confluence Signal Scanner v4 for Binance USDⓈ-M Futures & Spot (30m / 1h)"
    )
    parser.add_argument("--symbols", nargs="+", default=SIGNAL_SYMBOLS)
    parser.add_argument("--timeframes", nargs="+", default=ACTIVE_TIMEFRAMES)
    parser.add_argument("--heartbeat", action="store_true", help="Send short status ping if 0 setups found")
    parser.add_argument("--no-telegram", action="store_true", help="Print signals without calling Telegram API")
    parser.add_argument("--send-test-alert", action="store_true", help="Send [SYSTEM VERIFICATION TEST] card and exit without touching state")
    parser.add_argument("--state-file", type=Path, default=STATE_FILE)
    return parser.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    token = os.getenv("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN).strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID).strip()
    try:
        if args.send_test_alert:
            card, markup = build_verification_test_card()
            print("\n" + card + "\n")
            if not args.no_telegram:
                ok = send_telegram_alert(token, chat_id, card, reply_markup=markup)
                if not ok:
                    raise RuntimeError("Telegram test alert delivery failed")
                logger.info("Sent [SYSTEM VERIFICATION TEST] Telegram card successfully.")
            return
        scan_market_once(
            symbols=args.symbols,
            timeframes=args.timeframes,
            state_path=args.state_file,
            send_telegram=not args.no_telegram,
            send_heartbeat=args.heartbeat,
            token=token,
            chat_id=chat_id,
        )
    except Exception as exc:
        logger.exception("Fatal signal_bot error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
