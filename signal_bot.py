"""VECTOR Confluence — Dual-Timeframe (1H + 4H), Binance Spot Parity & 1m Tracking.

Key guarantees:
- Live and training use the exact same Binance Spot market data (`data-api.binance.vision`
  single-call `limit=1000` snapshot == 41.7d of 1h / 166.7d of 4h for exact EMA/ADX/RSI parity)
  with USDⓈ-M / OKX perpetual funding rate & 30d z-score passed live as model input.
- `ACTIVE_TIMEFRAMES = ["1h", "4h"]` (`30m` disabled). `4h` bars are strictly aligned to
  closed UTC boundaries (`00, 04, 08, 12, 16, 20 UTC`), with closed `1d` HTF context
  resampled strictly from complete 6-bar closed `4h` UTC days (zero extra REST calls).
- Aligned same-symbol `1h` + `4h` setups merge into a single `1H+4H` card (1 risk slot);
  conflicting directions keep only the higher-conviction setup.
- One shared entry/filter/exit/cost engine (`signal_core.py`) across live, training, & research.
- Live tracking fetches Spot `1m` candles incrementally for OPEN signals (never skips the first
  candle), evaluates BE/TP2 strictly on bars after TP1, applies per-TF fill/hold windows
  (`1h`/`1h+4h`: 1h fill / 48h hold; `4h`: 4h fill / 192h hold), and values expiry at market.
- 0.5% risk per trade, daily loss stop (-3R), total/correlated open risk caps, DD throttling,
  persistent CI auto-rollback, and degraded/stale-data Telegram alerts.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import arena
import ridge_shadow
import paper_review
import universe_live
import chart_read
import vector_quant
import guard2_shadow
import market_context
from decision_review import evidence, priority as context_priority
from collections import Counter
from types import SimpleNamespace
from setup_watch import notify_updates
from live_safety import completed_minutes, delivery_store, send_once, setup_key, timely
from entry_policy import MIN_ENTRY_R, entry_veto, finite_real
import os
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
    PUBLIC_SPOT_API_URL,
    SIGNAL_SYMBOLS,
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
    TIMEFRAME_TO_MS,
)
from data_fetcher import WEIGHT_TRACKER, fetch_1m_klines_batch, fetch_klines_batch
from indicators import ema
from logger_setup import setup_logger
from market_intel import (
    CoinDerivatives,
    MacroIntel,
    _fmt_compact_usd,
    _html_escape,
    analyze_derivative_warnings,
    analyze_headline_warnings,
    fetch_coin_derivatives,
    fetch_funding_history_and_z,
    fetch_macro_intel,
    format_derivatives_block,
    format_macro_heartbeat,
)
from ml_ranker import (
    BASE_MODEL_ORDER,
    MODEL_DISPLAY_NAMES,
    MLMetaRanker,
    compute_model_agreement,
    extract_feature_vector,
    extract_sequence_features,
)
from drift_monitor import record_drift
from production_policy import MAE_FP, MAE_LIMIT, MAE_POLICY, MAE_VERSION, mae_pass, score_policy
from production_policy import ENGINE_RELEASE, MAE_NAME, XGB_NAME, LEGACY_FP
from production_policy import LIVE_POLICY, LIVE_TP1_R, XGB_VERSION, select_model
from production_policy import (GUARDS, LEGACY_NAME, LEGACY_VERSION, POLICIES,
                               drawdown_review, live_model, policy_cohort, verified_entry)
from signal_core import (
    DEFAULT_LIMIT_ENTRY_ATR_OFFSET,
    MAX_ALERTS_PER_SCAN,
    DEFAULT_RISK_PER_TRADE_PCT,
    DEFAULT_STOP_ATR_MULT,
    DEFAULT_TP1_R,
    DEFAULT_TP1_WEIGHT,
    DEFAULT_TP2_R,
    DEFAULT_TP3_R,
    ENTRY_MAKER_COST,
    ENTRY_TAKER_COST,
    EXPIRY_TAKER_COST,  # Re-exported for existing ledger consumers.
    MAX_ATR_PCT_BY_TF,
    MIN_BREAKOUT_SCORE,
    MIN_PULLBACK_SCORE,
    MIN_SR_ROOM_R_PULLBACK,
    MIN_VOLUME_RATIO,
    STOP_TAKER_COST,
    TP_MAKER_COST,
    PortfolioRiskConfig,
    atomic_write_json,
    check_portfolio_risk_gate,
    compute_indicator_frame,
    evaluate_bar_signal,
    evaluate_live_proof,
    extract_closed_r_from_ledger,
    replay_deadline,
    replay_open_signal_bars,
    resample_closed_1d_from_4h,
    resolve_closed_frame,
    signal_expiry_seconds,
    signal_fill_window_seconds,
)

logger = logging.getLogger("binance_futures_bot.signal_bot")

STATE_FILE = BASE_DIR / "signal_state.json"
ENGINE_NAME = ENGINE_RELEASE
LEDGER_SCHEMA_VERSION = 2
IST = timezone(timedelta(hours=5, minutes=30))
__all__ = ["SIGNAL_SYMBOLS", "ACTIVE_TIMEFRAMES", "TradeSignal", "scan_market_once"]

# Dual-timeframe production mode: 1h (with 4h HTF) + 4h (with closed 1d HTF from complete 4h UTC days).
ACTIVE_TIMEFRAMES: list[str] = ["1h", "4h"]
HTF_MAP: dict[str, str] = {
    "15m": "1h",
    "30m": "4h",
    "1h": "4h",
    "4h": "1d",
}
FETCH_LIMIT_BARS: int = 1000  # 1000 x 1h = 41.7d, 1000 x 4h = 166.7d (single Spot API call)
LOOKBACK_DAYS: dict[str, int] = {
    "15m": 11,
    "30m": 21,
    "1h": 42,
    "4h": 170,
}
VALIDITY_MINUTES: dict[str, int] = {
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1h+4h": 60,
}
MAX_ENTRY_DELAY_SECONDS: int = 600  # Reject late 1h/4h entries (>10m after candle close)
STALE_DATA_SECONDS: int = 2 * 3600  # Alert if BTC 1h lags >2h behind UTC now
DATA_ALERT_COOLDOWN_S: int = 2 * 3600

# Base isolated leverage preference per asset (steps down 10x->5x->3x->2x by ATR risk)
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

# Canonical costs, grades, risk & anti-burst controls
ROUND_TRIP_FEE_RATE: float = ENTRY_TAKER_COST + STOP_TAKER_COST  # 0.18% (fees + slippage)
GRADE_BANDS = ((90, "A+"), (80, "A"), (75, "B+"), (MIN_PULLBACK_SCORE, "B"))


def entry_grade(score: int) -> str | None:
    if not finite_real(score) or not 0 <= score <= 100 or int(score) != score:
        return None
    return next((grade for floor, grade in GRADE_BANDS if score >= floor), None)


PORTFOLIO_RISK_CFG = PortfolioRiskConfig(
    risk_per_trade_pct=DEFAULT_RISK_PER_TRADE_PCT,
    max_total_open_risk_pct=0.025,
    max_correlated_open_risk_pct=0.015,
    daily_loss_stop_r=-3.0,
    dd_throttle_pct=6.0,
    dd_throttle_factor=0.5,
)
MAX_MARGIN_RISK_PCT: float = 10.0
TARGET_WALLET_RISK_PCT: float = 0.5
MAX_SHADOW_OPEN: int = 40
MAX_SHADOW_RESOLVED: int = 200
DEFAULT_MIN_ML_PROB: float = 0.50
DATA_SOURCE_LABEL: str = "Binance Spot (perp ref)"


@dataclass
class TradeSignal:
    symbol: str
    timeframe: str
    setup_type: str
    direction: str
    grade: str
    score: int
    bar_ts: str
    htf_bias: str
    btc_bias: str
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
    ml_active: bool = False
    ml_task: str = "classification"
    expected_r: float = 0.0
    model_version: str = ""
    model_label: str = ""
    model_preds: dict[str, float] | None = None
    model_gates: dict[str, bool] | None = None
    model_fingerprints: dict[str, str] | None = None
    model_agreement: str = ""
    rule_vetoed: bool = False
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
    funding_z: float = 0.0
    funding_source: str = "none"
    risk_pct: float = 0.5
    validation_label: str = "VALIDATION PHASE"
    proof_closed_n: int = 0
    tp1_r: float = DEFAULT_TP1_R
    _raw_eval: dict[str, Any] | None = None
    _seq_feats: Any = None
    _utc_hour: int = 0
    _htf_bias_int: int = 0
    _btc_bias_int: int = 0
    _merged_4h_bar_ts: str | None = None
    _context: dict | None = None
    _valuation: dict | None = None
    confirmations: int | None = None
    mae_r: float | None = None
    _ridge_observation: tuple[str, float, bool] | None = None


def _price_decimals(price: float) -> int:
    if price >= 1000:
        return 2
    if price >= 10:
        return 3
    if price >= 1:
        return 4
    return 5


def _fmt_price(price: float, dec: int) -> str:
    return f"{price:,.{dec}f}" if price >= 1000 else f"{price:.{dec}f}"


def _ist_date_key(now_ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(now_ts, tz=IST) if now_ts is not None else datetime.now(IST)
    return dt.strftime("%Y-%m-%d")


def _utc_date_key(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts is not None else datetime.now(timezone.utc)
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
    del bar_ts, timeframe
    return datetime.now(IST).strftime("%d %b · %H:%M").lstrip("0")


def _bias_label(val: int) -> str:
    if val > 0:
        return "BULL"
    if val < 0:
        return "BEAR"
    return "NEUTRAL"


def compute_ema_bias(
    df: pd.DataFrame | None,
    timeframe: str = "4h",
    *,
    now_ts: float | None = None,
) -> int:
    """Return +1 (bull), -1 (bear), or 0 (neutral) strictly from last CLOSED candle EMA20 vs EMA50."""
    if df is None or len(df) < 55:
        return 0
    closed = resolve_closed_frame(df, timeframe, now_ts=now_ts)
    return _closed_bias(closed)


def _closed_bias(closed):
    """Input already closed, in particular the UTC days built from six 4H candles."""
    if closed is None or len(closed) < 50:
        return 0
    e20 = ema(closed["close"], 20).iloc[-1]
    e50 = ema(closed["close"], 50).iloc[-1]
    if not finite_real(e20) or not finite_real(e50):
        return 0
    return 1 if e20 > e50 else (-1 if e20 < e50 else 0)


def _daily_bias(days, now):
    if days is None or len(days) < 55:
        return 0
    expected = int(now // 86400)*86400 - 86400
    if pd.Timestamp(days["timestamp"].iloc[-1]).timestamp() != expected:
        return 0
    return _closed_bias(days)


def _breadth(biases):
    # Equal EMAs give each side half a vote, matching the training representation.
    return sum((b+1)*.5 for b in biases)/len(biases) if biases else .5


def recommend_leverage(
    symbol: str,
    timeframe: str,
    adx_val: float,
    atr_pct: float,
    score: int,
) -> int:
    base = ASSET_BASE_LEVERAGE.get(symbol.upper(), 5)
    if base <= 5:
        return 5
    atr_cap = HIGH_VOL_ATR_PCT_CAP.get(timeframe, 1.5)
    if score >= 85 and adx_val >= 22.0 and atr_pct < atr_cap:
        return 10
    return 5


def _build_ml_features_from_eval(
    raw: dict[str, Any],
    *,
    utc_hour: int,
    htf_bias_int: int,
    btc_bias_int: int,
    funding_rate_8h: float,
    funding_z: float,
) -> Any:
    return extract_feature_vector(
        direction=raw["direction"],
        close=raw["close"],
        open_=raw["open"],
        high=raw["high"],
        low=raw["low"],
        e20=raw["e20"],
        e50=raw["e50"],
        e200=raw["e200"],
        adx_v=raw["adx"],
        pdi=raw["pdi"],
        mdi=raw["mdi"],
        rsi_v=raw["rsi"],
        rsi_prev3=raw["rsi_prev3"],
        mh=raw["mh"],
        mh_prev=raw["mh_prev"],
        atr_v=raw["atr"],
        atr_med=raw["atr_med"],
        bb_width=raw["bb_bw"],
        bb_width_avg=raw["bb_avg"],
        vol_ratio=raw["vol_ratio"],
        htf_bias=htf_bias_int,
        btc_bias=btc_bias_int if raw["symbol"] != "BTCUSDT" else htf_bias_int,
        stop_dist=raw["stop_dist"],
        utc_hour=utc_hour,
        sweep_flag=1.0 if raw["sweep_detected"] else 0.0,
        setup_type=raw["setup_type"],
        rs_btc_6=raw["rs_btc_6"],
        rs_btc_24=raw["rs_btc_24"],
        mkt_breadth=raw["mkt_breadth"],
        vwap_val=raw["vwap"],
        sr_room_r=raw["sr_room_r"],
        taker_delta_1=raw["td1"],
        taker_delta_5=raw["td5"],
        efficiency_ratio=raw["er"],
        adx_slope=raw["adx_slope"],
        rsi_z=raw["rsi_z"],
        log_ret_6=raw["log_r6"],
        funding_rate_8h=funding_rate_8h,
        funding_z=funding_z,
    )


def _score_all_ml_models(
    raw: dict[str, Any],
    *,
    ml_model: MLMetaRanker | None,
    utc_hour: int,
    htf_bias_int: int,
    btc_bias_int: int,
    funding_rate_8h: float,
    funding_z: float,
    seq_feats: Any = None,
) -> dict[str, Any]:
    """Run every loaded active + shadow model on one candidate setup."""
    if ml_model is None or not ml_model.loaded or ml_model.metadata.get("ml_enabled") is False:
        return {
            "ml_prob": 0.50, "ml_lr_prob": None, "ml_gbdt_prob": None, "expected_r": 0.0,
            "ml_active": False, "ml_task": "classification", "model_version": "",
            "model_label": "OFF", "model_preds": {}, "model_gates": {}, "model_agreement": "",
        }
    feat_vec = _build_ml_features_from_eval(
        raw,
        utc_hour=utc_hour,
        htf_bias_int=htf_bias_int,
        btc_bias_int=btc_bias_int,
        funding_rate_8h=funding_rate_8h,
        funding_z=funding_z,
    )
    preds = ml_model.predict_all_models(feat_vec, seq=seq_feats)
    meta = ml_model.metadata or {}
    ver = str(meta.get("model_version") or "untrained")
    label = {MAE_VERSION: MAE_NAME, XGB_VERSION: XGB_NAME}.get(ver) or ml_model.active_components_label()
    raw_gate = meta.get("eval_threshold", 0.0 if ml_model.is_regression else DEFAULT_MIN_ML_PROB)
    default_th = float(raw_gate) if finite_real(raw_gate) else math.nan
    gates: dict[str, bool] = {}
    for k, v in preds.items():
        th_k = ml_model.model_thresholds.get(k, default_th)
        if ml_model.is_regression:
            gates[k] = not entry_veto(v, v, th_k)
        else:
            gates[k] = bool(finite_real(v) and finite_real(th_k) and v >= th_k)
    agree = compute_model_agreement(preds, is_regression=ml_model.is_regression, thresholds=ml_model.model_thresholds)
    if ml_model.is_regression:
        pred_r = float(preds.get(ml_model.active_model_name, float("nan")))
        return {
            "_features": feat_vec,
            "ml_prob": pred_r, "ml_lr_prob": preds.get("linear"), "ml_gbdt_prob": preds.get("lgbm"),
            "expected_r": pred_r, "ml_active": True, "ml_task": "regression",
            "model_version": ver, "model_label": label, "model_preds": preds,
            "model_gates": gates, "model_agreement": str(agree.get("label", "")),
        }
    p_ens, p_lr, p_gb = ml_model.predict_components(feat_vec)
    fee_r = (raw["entry"] * ROUND_TRIP_FEE_RATE) / raw["stop_dist"] if raw["stop_dist"] > 0 else 0.12
    exp_r = ml_model.expected_value_r(p_ens, tp1_r=LIVE_TP1_R, tp2_r=DEFAULT_TP2_R, fee_r=fee_r)
    return {
        "ml_prob": round(p_ens, 4), "ml_lr_prob": round(p_lr, 4),
        "ml_gbdt_prob": round(p_gb, 4) if p_gb is not None else None,
        "expected_r": float(exp_r), "ml_active": True, "ml_task": "classification",
        "model_version": ver, "model_label": label, "model_preds": preds,
        "model_gates": gates, "model_agreement": str(agree.get("label", "")),
    }


def _resolve_closed_frame(
    df: pd.DataFrame,
    timeframe: str,
    now_ts: float | None = None,
) -> pd.DataFrame:
    """Strictly exclude the forming candle unless its close time already passed."""
    return resolve_closed_frame(df, timeframe, now_ts=now_ts)


def evaluate_symbol_timeframe(
    symbol: str,
    timeframe: str,
    df: pd.DataFrame,
    htf_bias: int,
    btc_bias: int,
    funding_rate_pct: float | None = None,
    funding_z: float = 0.0,
    min_pullback_score: int = MIN_PULLBACK_SCORE,
    min_breakout_score: int = MIN_BREAKOUT_SCORE,
    ml_model: MLMetaRanker | None = None,
    mkt_breadth: float = 0.5,
    btc_ret_6: float = 0.0,
    btc_ret_24: float = 0.0,
    *,
    max_entry_delay_s: int | None = None,
    now_ts: float | None = None,
    apply_live_filters: bool = False,
    decisions=None,
    retest=None,
    precomputed: tuple[pd.DataFrame, dict[str, Any]] | None = None,
) -> TradeSignal | None:
    """Score the latest CLOSED candle using canonical `signal_core.evaluate_bar_signal`."""
    tf_ms = TIMEFRAME_TO_MS.get(timeframe, 3_600_000)
    if precomputed is not None:
        closed, ind = precomputed
        bar_open_ts_obj = closed["timestamp"].iloc[-1]
    else:
        if len(df) < 210:
            return None
        closed = _resolve_closed_frame(df, timeframe, now_ts=now_ts)
        if len(closed) < 205:
            return None
        bar_open_ts_obj = closed["timestamp"].iloc[-1]
        if max_entry_delay_s is not None and pd.notna(bar_open_ts_obj):
            try:
                bar_close_ts = float(pd.Timestamp(bar_open_ts_obj).timestamp()) + (tf_ms / 1000.0)
                ref_now = time.time() if now_ts is None else now_ts
                delay_s = ref_now - bar_close_ts
                if delay_s > max_entry_delay_s:
                    logger.debug("Skipped late %s %s bar (closed %.0fs ago > %ds)", symbol, timeframe, delay_s, max_entry_delay_s)
                    return None
            except (ValueError, TypeError, OverflowError):
                pass
        ind = compute_indicator_frame(closed)
    i = len(closed) - 1
    live_price = float(df["close"].iloc[-1])
    raw = evaluate_bar_signal(
        ind=ind,
        i=i,
        symbol=symbol,
        timeframe=timeframe,
        htf_bias=htf_bias,
        btc_bias=btc_bias,
        mkt_breadth=mkt_breadth,
        btc_r6=btc_ret_6,
        btc_r24=btc_ret_24,
        entry_price=float(ind["close"][i]),
        min_pullback_score=min_pullback_score,
        min_breakout_score=min_breakout_score,
        min_volume_ratio=MIN_VOLUME_RATIO,
        min_sr_room_r=MIN_SR_ROOM_R_PULLBACK,
        max_atr_pct=MAX_ATR_PCT_BY_TF.get(timeframe, 2.66),
        stop_atr_mult=DEFAULT_STOP_ATR_MULT,
        tp1_r=LIVE_TP1_R,
        tp2_r=DEFAULT_TP2_R,
        tp3_r=DEFAULT_TP3_R,
        use_structural_stop=True,
        apply_live_filters=apply_live_filters,
        decisions=decisions,
        retest=retest,
    )
    if raw is None:
        return None

    # ATR-normalized chase guard (0.4%–1.5% from closed signal bar close)
    c = raw["close"]
    chase_pct = abs(live_price - c) / c * 100.0
    max_chase_pct = max(0.4, min(1.5, raw["atr_pct"] * 0.75))
    if not math.isfinite(live_price) or live_price <= 0 or chase_pct > max_chase_pct:
        if decisions is not None:
            decisions["chase"] += 1
        logger.debug("Candidate exceeded the chase cap")
        return None

    grade = entry_grade(raw["score"])
    if grade is None:
        return None
    score = int(raw["score"])

    market_ref = raw["entry"]
    d = raw["d_sign"]
    atr_v = raw["atr"]
    entry = (market_ref if raw["setup_type"] == "Breakout Retest"
             else market_ref - d * atr_v * DEFAULT_LIMIT_ENTRY_ATR_OFFSET)
    if entry <= 0:
        return None
    stop_dist = raw["stop_dist"]
    stop_pct = (stop_dist / entry) * 100.0
    leverage = recommend_leverage(symbol, timeframe, raw["adx"], raw["atr_pct"], score)
    margin_risk_pct = stop_pct * leverage
    for lower_lev in (5, 3, 2):
        if margin_risk_pct > MAX_MARGIN_RISK_PCT and leverage > lower_lev:
            leverage = lower_lev
            margin_risk_pct = stop_pct * leverage
    if margin_risk_pct > MAX_MARGIN_RISK_PCT:
        if decisions is not None:
            decisions["margin"] += 1
        logger.debug("Candidate exceeded the margin cap")
        return None

    tp_fee_margin_pct = (ENTRY_MAKER_COST + TP_MAKER_COST) * 100.0 * leverage
    sl_fee_margin_pct = (ENTRY_MAKER_COST + STOP_TAKER_COST) * 100.0 * leverage
    liq_move = max(0.01, (1.0 / leverage) - MAINTENANCE_MARGIN_RATE)
    sl_px = entry - stop_dist * d
    tp1_px = entry + stop_dist * LIVE_TP1_R * d
    tp2_px = entry + stop_dist * DEFAULT_TP2_R * d
    tp3_px = entry + stop_dist * DEFAULT_TP3_R * d
    if d == 1:
        entry_low = entry - atr_v * 0.05
        entry_high = entry + atr_v * 0.05
        approx_liq = entry * (1.0 - liq_move)
    else:
        entry_low = entry - atr_v * 0.05
        entry_high = entry + atr_v * 0.05
        approx_liq = entry * (1.0 + liq_move)

    tp1_p = stop_pct * LIVE_TP1_R
    tp2_p = stop_pct * DEFAULT_TP2_R
    tp3_p = stop_pct * DEFAULT_TP3_R
    tp1_net_m = max(0.0, tp1_p * leverage - tp_fee_margin_pct)
    tp2_net_m = max(0.0, tp2_p * leverage - tp_fee_margin_pct)
    tp3_net_m = max(0.0, tp3_p * leverage - tp_fee_margin_pct)

    target_risk = (
        PORTFOLIO_RISK_CFG.risk_per_trade_4h_pct * 100.0
        if str(timeframe).lower() == "4h"
        else TARGET_WALLET_RISK_PCT
    )
    total_risk_with_fee = margin_risk_pct + sl_fee_margin_pct
    suggested_wallet_margin_pct = _margin_budget(target_risk, total_risk_with_fee)

    notes = list(raw["notes"])
    if funding_rate_pct is not None:
        if raw["direction"] == "LONG" and funding_rate_pct > 0.05:
            notes.append(f"High positive funding ({funding_rate_pct:+.3f}%) — longs crowded")
        elif raw["direction"] == "SHORT" and funding_rate_pct < -0.05:
            notes.append(f"Negative funding ({funding_rate_pct:+.3f}%) — shorts crowded")

    try:
        utc_hour = int(pd.Timestamp(bar_open_ts_obj).hour)
    except Exception:
        utc_hour = datetime.now(timezone.utc).hour
    seq_feats = extract_sequence_features(ind, i, raw["direction"])
    funding_rate_8h_v = (float(funding_rate_pct) / 100.0) if funding_rate_pct is not None else 0.0
    ml_out = _score_all_ml_models(
        raw,
        ml_model=ml_model,
        utc_hour=utc_hour,
        htf_bias_int=htf_bias,
        btc_bias_int=btc_bias,
        funding_rate_8h=funding_rate_8h_v,
        funding_z=funding_z,
        seq_feats=seq_feats,
    )

    bars_24h = max(1, int(86_400_000 / tf_ms))
    vol_24h_usd: float | None = None
    if "quote_volume" in closed.columns and len(closed) >= bars_24h:
        qv = pd.to_numeric(closed["quote_volume"].iloc[-bars_24h:], errors="coerce").sum()
        if pd.notna(qv) and qv > 0:
            vol_24h_usd = float(qv)

    return TradeSignal(
        symbol=symbol,
        timeframe=timeframe,
        setup_type=raw["setup_type"],
        direction=raw["direction"],
        grade=grade,
        score=score,
        bar_ts=str(bar_open_ts_obj),
        htf_bias=_bias_label(htf_bias),
        btc_bias=_bias_label(btc_bias),
        adx=round(raw["adx"], 1),
        rsi=round(raw["rsi"], 1),
        atr_pct=round(raw["atr_pct"], 2),
        vol_ratio=round(raw["vol_ratio"], 2),
        funding_rate_pct=funding_rate_pct,
        leverage=leverage,
        entry=entry,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=sl_px,
        tp1=tp1_px,
        tp1_r=LIVE_TP1_R,
        tp2=tp2_px,
        tp3=tp3_px,
        stop_pct=round(stop_pct, 2),
        margin_risk_pct=margin_risk_pct,
        tp1_price_pct=round(tp1_p, 2),
        tp2_price_pct=round(tp2_p, 2),
        tp3_price_pct=round(tp3_p, 2),
        tp1_net_margin_pct=round(tp1_net_m, 1),
        tp2_net_margin_pct=round(tp2_net_m, 1),
        tp3_net_margin_pct=round(tp3_net_m, 1),
        suggested_wallet_margin_pct=suggested_wallet_margin_pct,
        approx_liq_price=approx_liq,
        validity_mins=VALIDITY_MINUTES.get(timeframe, 60),
        notes=notes,
        ml_prob=ml_out["ml_prob"],
        ml_lr_prob=ml_out["ml_lr_prob"],
        ml_gbdt_prob=ml_out["ml_gbdt_prob"],
        ml_active=ml_out["ml_active"],
        ml_task=ml_out["ml_task"],
        expected_r=ml_out["expected_r"],
        model_version=ml_out["model_version"],
        model_label=ml_out["model_label"],
        model_preds=ml_out["model_preds"],
        model_gates=ml_out["model_gates"],
        model_agreement=ml_out["model_agreement"],
        sweep_detected=raw["sweep_detected"],
        rs_btc_24=round(raw["rs_btc_24"], 2),
        sr_room_r=round(raw["sr_room_r"], 1),
        vwap_z=round(raw["vwap_z"], 2),
        efficiency_ratio=round(raw["er"], 2),
        mkt_breadth=round(mkt_breadth, 2),
        taker_delta_1=round(raw["td1"], 2),
        vol_24h_usd=vol_24h_usd,
        regime_label=raw["regime_label"],
        funding_z=round(funding_z, 3),
        risk_pct=target_risk,
        _raw_eval=raw,
        _seq_feats=seq_feats,
        _utc_hour=utc_hour,
        _htf_bias_int=htf_bias,
        _btc_bias_int=btc_bias,
    )


def _build_dynamic_plan(s: TradeSignal) -> str:
    joined_notes = " ".join(s.notes).lower()
    tp1_w_pct = round(DEFAULT_TP1_WEIGHT * 100)
    rem_w_pct = 100 - tp1_w_pct
    if "risk headline" in joined_notes:
        return "Event risk headline — verify manually before entry"
    if "invalidates prior" in joined_notes or "replaces prior" in joined_notes:
        return f"Check the earlier setup first · {tp1_w_pct}% @ TP1 (SL→BE next bar), {rem_w_pct}% @ TP2"
    if "crowded" in joined_notes:
        return f"Crowded funding · {tp1_w_pct}% @ TP1 (SL→BE next bar), {rem_w_pct}% @ TP2"
    return ""


def _format_validity(mins: int) -> str:
    if mins >= 60 and mins % 60 == 0:
        return f"{mins // 60}h"
    return f"{mins}m"


# Dynamic conviction thresholds aligned with live Net-R DEV-CV deciles
# (p60≈0.00R, p70≈+0.024R, p80≈+0.053R) and classification probability bands.
ML_HIGH_CONF_R: float = 0.05
ML_MED_EDGE_R: float = MIN_ENTRY_R
ML_HIGH_CONF_PROB: float = 0.58
ML_MED_EDGE_PROB: float = 0.50


def _ml_conviction_label(s: TradeSignal) -> str:
    if s.ml_task == "regression":
        if s.expected_r >= ML_HIGH_CONF_R:
            return "🟢 Higher edge"
        if s.expected_r >= ML_MED_EDGE_R:
            return "🟡 Medium Edge"
        return "🟡 Positive Edge" if s.expected_r > 0 else "🔴 Low Edge"
    if s.ml_prob >= ML_HIGH_CONF_PROB:
        return "🟢 High Confidence"
    if s.ml_prob >= ML_MED_EDGE_PROB:
        return "🟡 Medium Edge"
    return "🔴 Low Edge"


def _ml_status_badge(s: TradeSignal) -> str:
    if not s.ml_active:
        return "Rules-only (ML off)"
    clean_r = 0.0 if abs(s.expected_r) < 0.0005 else s.expected_r
    edge_display = "<0.001R" if 0.0 < s.expected_r < 0.0005 else f"{clean_r:+.3f}R"
    if s.model_version in (MAE_VERSION, LEGACY_VERSION):
        risk = getattr(s, "mae_r", None)
        detail = f" · Est. adverse move {risk:.3f}R" if finite_real(risk) else ""
        name = MAE_NAME if s.model_version == MAE_VERSION else LEGACY_NAME
        return f"{name} · entry score <code>{_html_escape(edge_display)}</code>{detail} · TP1 {s.tp1_r:g}R"
    if s.model_version == XGB_VERSION:
        return f"{XGB_NAME} · entry score <code>{_html_escape(edge_display)}</code> · TP1 {s.tp1_r:g}R"
    conv = _ml_conviction_label(s)
    ver_part = f"<code>{_html_escape(s.model_version)}</code> · " if s.model_version else ""
    lbl = _html_escape(s.model_label) if s.model_label else "LGB+XGB"
    if s.ml_task == "regression":
        return f"{ver_part}E[R] <code>{_html_escape(edge_display)}</code> · {conv} ({lbl} Net-R)"
    return f"{ver_part}<code>{s.ml_prob * 100:.1f}%</code> (<code>{clean_r:+.3f}R</code>) · {conv}"


def _ml_agreement_line(s: TradeSignal) -> str:
    if not s.ml_active or not s.model_preds:
        return ""
    base_keys = [k for k in BASE_MODEL_ORDER if k in s.model_preds]
    if len(base_keys) < 2:
        return ""
    agree_lbl = s.model_agreement or str(
        compute_model_agreement(s.model_preds, is_regression=(s.ml_task == "regression")).get("label", "")
    )
    parts: list[str] = []
    for k in base_keys:
        v = float(s.model_preds[k])
        if not math.isfinite(v):
            continue
        short = MODEL_DISPLAY_NAMES.get(k, k[:3].upper())
        if s.ml_task == "regression":
            cv = 0.0 if abs(v) < 0.005 else v
            parts.append(f"{short} {cv:+.2f}")
        else:
            parts.append(f"{short} {v * 100:.0f}%")
    if not parts:
        return ""
    icon = "✅" if agree_lbl.startswith("Agree") else ("⚖️" if agree_lbl.startswith("Split") else "🤝")
    return f"{icon} <b>{_html_escape(agree_lbl)}</b> · <code>{' | '.join(parts)}</code>\n"


def build_signal_reply_markup(symbol: str) -> dict[str, Any]:
    sym = symbol.upper().replace("/", "").replace(":USDT", "")
    return {
        "inline_keyboard": [
            [
                {"text": "📈 Open Binance", "url": f"https://www.binance.com/en/futures/{sym}"},
                {"text": "📊 TradingView", "url": f"https://www.tradingview.com/chart/?symbol=BINANCE:{sym}.P"},
            ]
        ]
    }


def _risk_label(pct: float) -> str:
    return f"{pct:.2f}" if pct == round(pct, 2) else f"{pct:.4f}".rstrip("0")


def format_signal_card(s: TradeSignal) -> str:
    dec = _price_decimals(s.entry)
    emoji = "🟢" if s.direction == "LONG" else "🔴"
    date_str = _format_ist(s.bar_ts, s.timeframe)
    session_str = _active_session_label()
    def _fmt_note(n: str) -> str:
        low = n.lower()
        if low.startswith("chart ·"):
            return f"📐 {_html_escape(n)}"
        if low.startswith("4h confluence"):
            return f"🔗 {_html_escape(n)}"
        return f"⚠️ {_html_escape(n)}"

    context_block = ("\n" + "\n".join(_fmt_note(n[:160]) for n in s.notes[:5])) if s.notes else ""
    if s.derivatives_block:
        intel_section = s.derivatives_block
    elif s.funding_rate_pct is not None and math.isfinite(s.funding_rate_pct):
        intel_section = f"💸 Fund <code>{s.funding_rate_pct:+.3f}%</code>"
    else:
        intel_section = ""

    regime_part = f" · {_html_escape(s.regime_label)}" if s.regime_label else ""
    sweep_tag = " · 💧 Sweep" if s.sweep_detected else ""
    ml_line = f"<b>ML</b> {_ml_status_badge(s)}{sweep_tag}\n"
    agree_line = _ml_agreement_line(s)
    thesis_line = f"🧠 {_html_escape(s.ai_thesis)}\n" if s.ai_thesis else ""
    skip_pct = max(0.4, min(1.5, round(s.atr_pct * 0.75, 1)))
    valid_str = _format_validity(s.validity_mins)
    plan_line = _build_dynamic_plan(s)
    v24_part = f" · 24h <code>{_fmt_compact_usd(s.vol_24h_usd)}</code>" if s.vol_24h_usd else ""
    plan_block = f"\n💡 {plan_line}" if plan_line else ""

    tf_lo = s.timeframe.lower()
    tf_badge = "4H SWING" if tf_lo == "4h" else ("1H+4H" if tf_lo == "1h+4h" else s.timeframe.upper())
    htf_lbl = "1D" if tf_lo == "4h" else "4H"
    stop_distance = abs(s.entry - s.stop_loss)
    pullback_sign = "-" if s.direction == "LONG" else "+"
    limit_note = ("Defended level · forward test" if s.setup_type == "Breakout Retest"
                  else f"{pullback_sign}{DEFAULT_LIMIT_ENTRY_ATR_OFFSET:.2f} ATR pullback")
    def target_r(target: float) -> str:
        if not math.isfinite(stop_distance) or stop_distance <= 0 or not math.isfinite(target):
            return "—"
        return f"{(target - s.entry) * (1 if s.direction == 'LONG' else -1) / stop_distance:.2f}".rstrip("0").rstrip(".") + "R"
    head = (f"{emoji} <b>{s.direction} · {_html_escape(s.symbol)} · {tf_badge}</b>\n"
            f"{_html_escape(s.setup_type)}{regime_part} · {_html_escape(s.grade)} {s.score} · {s.leverage}x isolated\n\n"
            f"📍 <b>LIMIT</b>  <code>{_fmt_price(s.entry, dec)}</code>  ({limit_note})\n"
            f"Band  <code>{_fmt_price(s.entry_low, dec)} – {_fmt_price(s.entry_high, dec)}</code>\n"
            f"🛑 <b>STOP</b>  <code>{_fmt_price(s.stop_loss, dec)}</code>  (−{s.stop_pct:.2f}%)\n"
            f"Margin ≤{s.suggested_wallet_margin_pct:.2f}% ({_risk_label(s.risk_pct)}% risk)\n"
            f"⏳ Valid {valid_str} · No chase &gt;{skip_pct:.1f}%\n\n"
            f"🎯 <b>TARGETS</b>  ·  Price move\n"
            f"TP1  <code>{_fmt_price(s.tp1, dec)}</code>  ({target_r(s.tp1)} | +{s.tp1_price_pct:.2f}%)\n"
            f"TP2  <code>{_fmt_price(s.tp2, dec)}</code>  ({target_r(s.tp2)} | +{s.tp2_price_pct:.2f}%)\n"
            f"TP3  <code>{_fmt_price(s.tp3, dec)}</code>  ({target_r(s.tp3)} ref | +{s.tp3_price_pct:.2f}%)\n"
            f"50% at TP1 · 50% at TP2{plan_block}{context_block}\n")
    detail = (f"{ml_line}{agree_line}{thesis_line}"
              f"📊 {htf_lbl} <b>{s.htf_bias}</b> · BTC {htf_lbl} <b>{s.btc_bias}</b> · BTC {'4H' if tf_lo == '4h' else '1H'} <b>{s.btc_1h_bias}</b> · Breadth {s.mkt_breadth * 100:.0f}%\n"
              f"ADX {s.adx} · RSI {s.rsi} · Vol {s.vol_ratio:.2f}x · ATR {s.atr_pct:.2f}%{v24_part}\n"
              f"Est. liquidation <code>{_fmt_price(s.approx_liq_price, dec)}</code>")
    if intel_section:
        detail += "\n" + intel_section.strip()
    footer = f"\n<b>{ENGINE_NAME}</b>\n📅 {date_str} · {session_str}"
    # Keep markup balanced. Drop optional context as a unit on oversized inputs.
    card = head + "\n" + detail + footer
    return card if len(card.encode("utf-16-le")) <= 7800 else head + footer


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
        other_items.sort(
            key=lambda kv: float(kv[1].get("sent_at", 0.0)) if isinstance(kv[1], dict) else 0.0
        )
        kept = dict(other_items[-max(1, 300 - len(meta_keys)):])
        kept.update(meta_keys)
        state = kept
    atomic_write_json(path, state)


def _valid_ledger(state, now):
    """Never interpret missing metadata as permission to reset a live portfolio."""
    version = state.get("__ledger_version__")
    if type(version) is not int or version != LEDGER_SCHEMA_VERSION:
        return False
    rows = state.get("__ledger__")
    shadows = state.get("__shadow_ledger__", [])
    if not isinstance(rows, list) or not isinstance(shadows, list):
        return False
    for row in shadows:
        if not isinstance(row, dict) or (row.get("status", "OPEN") == "OPEN" and
                (not finite_real(row.get("sent_at")) or
                 (row.get("last_checked_ts") is not None and not finite_real(row["last_checked_ts"])))):
            return False
    for row in rows:
        if not isinstance(row, dict) or row.get("status") not in (
                "OPEN", "UNFILLED", "LOSS", "WIN1", "WIN2", "EXPIRED", "INVALIDATED"):
            return False
        if row["status"] == "OPEN":
            if not _watchable(row):
                return False
        elif not finite_real(row.get("resolved_at")):
            return False
    return (all(map(finite_real, _daily_and_dd_stats(state, now)))
            and all(map(finite_real, _open_exposure(state)[2])))


def _watchable(row):
    return (isinstance(row, dict) and isinstance(row.get("sym"), str) and bool(row["sym"])
            and row.get("dir") in ("LONG", "SHORT") and row.get("tf") in ("1h", "4h", "1h+4h")
            and all(finite_real(row.get(k)) and row[k] > 0
                    for k in ("sent_at", "entry", "sl", "tp1", "tp2"))
            and row["entry"] != row["sl"]
            and finite_real(row.get("tp1_r", DEFAULT_TP1_R))
            and 0 < row.get("tp1_r", DEFAULT_TP1_R)
            and all(row.get(k) is None or finite_real(row[k]) for k in
                    ("last_checked_ts", "hit_tp1_at", "filled_at", "fill_window_s", "expiry_s", "funding_rate_8h")))


def archive_legacy_ledger_if_needed(state: dict[str, Any], now_ts: float) -> bool:
    """Initialize an empty local preview only. Live migrations require explicit review."""
    if state:
        return False
    state.update(__ledger__=[], __ledger_version__=LEDGER_SCHEMA_VERSION)
    return True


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
            resp = _get_tg_session().post(url, json=payload, timeout=12, allow_redirects=False)
            if resp.status_code == 200:
                return True
            if resp.status_code == 429 and attempt < max_retries:
                try:
                    retry_after = float(resp.json().get("parameters", {}).get("retry_after", 2.0))
                except (ValueError, TypeError):
                    retry_after = 2.0
                time.sleep(min(10.0, max(0.5, retry_after)))
                continue
            logger.error("Telegram HTTP %d, no ambiguous retry", resp.status_code)
            return False
        except requests.RequestException as exc:
            logger.error("Telegram transport failure (%s), no ambiguous retry", type(exc).__name__)
            return False
    return False


def _send_data_degraded_alert(
    state: dict[str, Any],
    token: str,
    chat_id: str,
    reasons: list[str],
    now_ts: float,
    send_telegram: bool,
) -> None:
    if not reasons:
        return
    last_alert = float(state.get("__last_data_alert_at__", 0.0) or 0.0)
    if (now_ts - last_alert) < DATA_ALERT_COOLDOWN_S:
        return
    msg = (
        "⚠️ <b>DATA DEGRADED — SIGNAL SCANNER</b>\n"
        + "\n".join(f"• {_html_escape(r)}" for r in reasons[:5])
        + f"\nSource: <code>{DATA_SOURCE_LABEL}</code>"
    )
    logger.warning("DATA DEGRADED: %s", "; ".join(reasons))
    if send_telegram and token and chat_id and send_telegram_alert(token, chat_id, msg):
        state["__last_data_alert_at__"] = now_ts


def _open_exposure(state):
    """Keep each reservation until the last exit, as in the portfolio replay.

    The set locks symbols across horizons. Parallel lists preserve every
    risk reservation even if old ledger rows share the same symbol.
    """
    symbols, directions, risks = set(), [], []
    for rec in state.get("__ledger__") or []:
        if not isinstance(rec, dict) or rec.get("status", "OPEN") != "OPEN":
            continue
        symbol = str(rec.get("sym") or "").strip().upper()
        direction = str(rec.get("dir") or "").upper()
        symbols.add(symbol)
        directions.append(direction)
        pct = rec.get("risk_pct", PORTFOLIO_RISK_CFG.risk_per_trade_pct * 100)
        valid = symbol and direction in {"LONG", "SHORT"} and finite_real(pct) and 0 < pct <= 100
        # Nonfinite reservations block entry in check_portfolio_risk_gate.
        risks.append(float(pct) / 100 if valid else math.nan)
    return symbols, directions, risks


def _get_live_positions(state: dict[str, Any]) -> tuple[set[str], int, int]:
    locked, directions, risks = _open_exposure(state)
    return locked, len(risks), len(directions)


def _fresh_context(df, tf, now):
    """The latest expected closed bar must exist even if a forming bar arrived."""
    if df is None or len(df) < 56:
        return False
    try:
        step = TIMEFRAME_TO_MS[tf] // 1000
        closed = _resolve_closed_frame(df, tf, now_ts=now)
        last = pd.Timestamp(closed["timestamp"].iloc[-1]).timestamp()
        return last == int(now // step) * step - step
    except (ValueError, TypeError, OverflowError, KeyError, IndexError):
        return False


def _untouched_limit(sig, frame, now):
    """Fail closed on stale data and missed pullbacks before a new delivery."""
    tf = "1h" if sig.timeframe.lower() == "1h+4h" else sig.timeframe.lower()
    if not finite_real(sig.entry) or sig.entry <= 0 or sig.direction not in ("LONG", "SHORT"):
        return False
    try:
        step = TIMEFRAME_TO_MS[tf] // 1000
        current = frame.iloc[-1]
        stamp = pd.Timestamp(current["timestamp"]).timestamp()
        decision = pd.Timestamp(sig.bar_ts).timestamp() + step
        if stamp != decision or stamp != int(now // step) * step:
            return False
        low, high, price = (current[k] for k in ("low", "high", "close"))
        if not all(finite_real(x) for x in (low, high, price)) or not 0 < low <= price <= high:
            return False
        return bool(low > sig.entry if sig.direction == "LONG" else high < sig.entry)
    except (TypeError, ValueError, KeyError, AttributeError, IndexError, OverflowError):
        return False


def _local_preview(card, send_telegram):
    """Never copy delivered plans or automated previews into workflow logs."""
    if (not send_telegram and os.getenv("GITHUB_ACTIONS") != "true"
            and os.getenv("SIGNAL_PRODUCTION") != "1"):
        print("\n" + card + "\n")


def _finalize_margin(sig: TradeSignal, cd: CoinDerivatives) -> None:
    """The technical tier is an upper bound. Never enlarge wallet risk."""
    stop = abs(sig.entry - sig.stop_loss) * 100 / sig.entry
    cost = ROUND_TRIP_FEE_RATE * 100
    first = getattr(sig, "tp1_r", DEFAULT_TP1_R)
    target = (DEFAULT_TP1_WEIGHT * first + (1-DEFAULT_TP1_WEIGHT) * DEFAULT_TP2_R)
    tp_cost = (ENTRY_MAKER_COST + TP_MAKER_COST) * 100
    net_rr = (target * stop - tp_cost) / (stop + cost)
    votes = sum((sig.model_gates or {}).get(k) is True for k in BASE_MODEL_ORDER)
    context = sig._context or {}
    allow_ten = (sig.leverage == 10 and sig.symbol in ASSET_BASE_LEVERAGE
                 and sig.grade == "A+" and sig.ml_active and sig.ml_task == "regression"
                 and finite_real(sig.expected_r) and sig.expected_r >= ML_HIGH_CONF_R
                 and votes >= 4 and net_rr >= 1.25 and abs(sig.funding_z) <= 2
                 and finite_real(cd.spread_bps) and 0 <= cd.spread_bps <= 2
                 and context.get("fed") is False and context.get("news_seen") and not context.get("tags"))
    cap = min(sig.leverage, 10 if allow_ten else 5)
    caution = market_context.execution_caution(sig, cd)
    if caution:
        cap = min(cap, 3)
        sig.notes.insert(0, caution + " · leverage capped at 3×")
    lev = next(v for v in (10, 5, 3, 2, 1) if v <= cap and (stop + cost)*v <= MAX_MARGIN_RISK_PCT)
    sig.leverage = lev
    sig.margin_risk_pct = stop * lev
    sig.suggested_wallet_margin_pct = _margin_budget(sig.risk_pct, (stop + cost)*lev)
    sign = 1 if sig.direction == "LONG" else -1
    sig.approx_liq_price = sig.entry * (1 - sign * (1/lev - MAINTENANCE_MARGIN_RATE))
    for n, multiple in enumerate((first, DEFAULT_TP2_R, DEFAULT_TP3_R), 1):
        setattr(sig, f"tp{n}_net_margin_pct", round(max(0., (stop*multiple - tp_cost)*lev), 1))


def _margin_budget(risk_pct, stop_and_fee_pct):
    """Round down. A minimum margin floor can overstate the allowed risk."""
    return math.floor(min(35.0, risk_pct * 100.0 / stop_and_fee_pct) * 100) / 100


def _monitor_pairs(open_symbols):
    return {(sym, tf) for sym in {"BTCUSDT", *open_symbols} for tf in ("1h", "4h")}


def _exit_time(row: dict[str, Any]) -> float:
    return float(row.get("resolved_at", row.get("sent_at", 0.0)) or 0.0)


def _equity_stats(state, rows, today):
    """Fold resolved rows in exit order, starting at the retained history boundary."""
    checkpoint = state.get("__equity_checkpoint__", {"equity": 1.0, "peak": 1.0})
    eq, peak = checkpoint["equity"], checkpoint["peak"]
    if not (finite_real(eq) and finite_real(peak) and 0 < eq <= peak):
        raise ValueError("Invalid ledger checkpoint")
    daily = 0.0
    for row in rows:
        if row.get("status", "OPEN") in ("OPEN", "UNFILLED"):
            continue
        default = PORTFOLIO_RISK_CFG.risk_per_trade_4h_pct if row.get("tf") == "4h" else PORTFOLIO_RISK_CFG.risk_per_trade_pct
        risk = row.get("risk_pct", default * 100.0)
        outcome = row.get("r")
        if not (finite_real(risk) and 0 < risk <= 100 and finite_real(outcome)):
            raise ValueError("Invalid resolved risk or outcome")
        eq *= 1.0 + outcome * (risk / 100.0)
        if not finite_real(eq) or eq <= 0:
            raise ValueError("Invalid modeled equity")
        peak = max(peak, eq)
        if today and _utc_date_key(_exit_time(row)) == today:
            daily += outcome
    return eq, peak, daily


def _daily_and_dd_stats(state: dict[str, Any], now_ts: float) -> tuple[float, float]:
    try:
        rows = sorted(state.get("__ledger__", []), key=_exit_time)
        eq, peak, daily = _equity_stats(state, rows, _utc_date_key(now_ts))
        return daily, (peak - eq) / peak * 100.0
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError, OSError):
        logger.error("Invalid equity history. Pausing new entries pending review.")
        return math.nan, math.nan


def _is_on_cooldown(
    state: dict[str, Any],
    key: str,
    bar_ts: str,
    direction: str,
    timeframe: str,
    now_ts: float,
    **_kwargs: Any,
) -> bool:
    del timeframe, now_ts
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


def _prune_ledger(ledger, max_resolved=250, *, state=None, now_ts=None):
    """Keep open setups and today's results. Carry older equity and peak across trims."""
    try:
        closed = sorted((r for r in ledger if r.get("status", "OPEN") != "OPEN"), key=_exit_time)
        if len(closed) <= max_resolved:
            return ledger
        trim = closed[:-max_resolved]
        if state is not None:
            day_start = int(time.time() if now_ts is None else now_ts) // 86400 * 86400
            trim = [r for r in trim if _exit_time(r) < day_start]
            if not trim:
                return ledger
            eq, peak, _ = _equity_stats(state, trim, None)
            state["__equity_checkpoint__"] = {"equity": eq, "peak": peak}
        removed = {id(r) for r in trim}
        return [r for r in ledger if id(r) not in removed]
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        logger.error("Cannot checkpoint ledger. Retaining all records.")
        return ledger


def _prune_shadow_ledger(
    shadow_ledger: list[dict[str, Any]],
    max_resolved: int = MAX_SHADOW_RESOLVED,
) -> list[dict[str, Any]]:
    open_rows = [r for r in shadow_ledger if isinstance(r, dict) and r.get("status", "OPEN") == "OPEN"]
    closed_rows = [r for r in shadow_ledger if isinstance(r, dict) and r.get("status", "OPEN") != "OPEN"]
    return open_rows + (closed_rows[-max_resolved:] if max_resolved else [])


def _replay_ledger_list(
    ledger: list[dict[str, Any]],
    data_cache: dict[tuple[str, str], pd.DataFrame],
    now_ts: float,
    bars_1m_by_symbol: dict[str, pd.DataFrame] | None = None,
) -> bool:
    changed = False
    for rec in ledger:
        if not isinstance(rec, dict) or rec.get("status", "OPEN") != "OPEN":
            continue
        prev_st = rec.get("status", "OPEN")
        sym = str(rec.get("sym", "")).upper()
        tf = str(rec.get("tf", "1h")).lower()
        exp_s = float(rec.get("expiry_s") or signal_expiry_seconds(tf))
        if rec.get("full_minutes_only"):
            # Do not require minutes after expiry. A gap within the window still blocks replay.
            cutoff = min(now_ts, replay_deadline(rec, exp_s))
            check = rec
            if cutoff < now_ts and rec.get("last_checked_ts") == cutoff - 60:
                # A prior runner may have checkpointed the last bar without expiring the row.
                check = dict(rec, last_checked_ts=cutoff - 120)
            bars_df = completed_minutes(check, (bars_1m_by_symbol or {}).get(sym), cutoff)
            if bars_df is None:
                logger.warning("Awaiting complete closed minutes for %s", sym)
                continue
        elif bars_1m_by_symbol and sym in bars_1m_by_symbol:
            bars_df = bars_1m_by_symbol[sym]
        else:
            bars_df = data_cache.get((sym, "1h" if tf == "1h+4h" else tf))
            if bars_df is None:
                bars_df = data_cache.get((sym, "1h"))
        replay_open_signal_bars(
            rec,
            bars_df,
            now_ts,
            expiry_seconds=exp_s,
            tp1_r=rec.get("tp1_r", DEFAULT_TP1_R),
            tp2_r=DEFAULT_TP2_R,
            tp1_weight=DEFAULT_TP1_WEIGHT,
        )
        if rec.get("status", "OPEN") != prev_st:
            changed = True
    return changed


def _update_live_ledger(
    state: dict[str, Any],
    data_cache: dict[tuple[str, str], pd.DataFrame],
    now_ts: float,
    *,
    bars_1m_by_symbol: dict[str, pd.DataFrame] | None = None,
) -> str:
    """Resolve OPEN live and shadow signals honestly using 1m candles (fallback to TF bars)."""
    shadow_ledger = state.get("__shadow_ledger__")
    if isinstance(shadow_ledger, list) and shadow_ledger:
        _replay_ledger_list(shadow_ledger, data_cache, now_ts, bars_1m_by_symbol=bars_1m_by_symbol)
        state["__shadow_ledger__"] = _prune_shadow_ledger(shadow_ledger)

    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return ""
    _replay_ledger_list(ledger, data_cache, now_ts, bars_1m_by_symbol=bars_1m_by_symbol)

    wins = losses = invalidated = expired = 0
    total_r = 0.0
    for rec in ledger:
        if not isinstance(rec, dict):
            continue
        st = rec.get("status", "OPEN")
        if st in ("WIN1", "WIN2"):
            wins += 1
            total_r += float(rec.get("r", 0.0))
        elif st == "LOSS":
            losses += 1
            total_r += float(rec.get("r", -1.0))
        elif st == "EXPIRED":
            expired += 1
            total_r += float(rec.get("r", 0.0))
        elif st == "INVALIDATED":
            invalidated += 1
            total_r += float(rec.get("r", 0.0))

    state["__ledger__"] = _prune_ledger(ledger, state=state, now_ts=now_ts)
    if wins + losses + invalidated + expired == 0:
        return ""
    inv_txt = f"/{invalidated}X" if invalidated > 0 else ""
    exp_txt = f"/{expired}E" if expired > 0 else ""
    return f"{wins}W/{losses}L{exp_txt}{inv_txt} ({total_r:+.1f}R)"


def _build_ledger_dict(sig: TradeSignal, now_ts: float, *, shadow_reason: str = "") -> dict[str, Any]:
    rec: dict[str, Any] = {
        "sym": sig.symbol,
        "tf": sig.timeframe,
        "dir": sig.direction,
        "setup": sig.setup_type,
        "grade": sig.grade,
        "score": sig.score,
        "ml_prob": float(sig.ml_prob) if math.isfinite(sig.ml_prob) else None,
        "expected_r": float(sig.expected_r) if sig.ml_active and math.isfinite(sig.expected_r) else None,
        "ml_active": sig.ml_active,
        "engine_release": ENGINE_RELEASE,
        "model_version": sig.model_version,
        "model_fingerprints": dict(sig.model_fingerprints or {}),
        "active_model": sig.model_label,
        "model_preds": {k: float(v) for k, v in (sig.model_preds or {}).items() if math.isfinite(float(v))},
        "model_gates": {k: bool(v) for k, v in (sig.model_gates or {}).items()},
        "rule_vetoed": bool(sig.rule_vetoed),
        "bar_ts": sig.bar_ts,
        "atr": round(sig.entry * (sig.atr_pct / 100.0), 8),
        "entry": round(sig.entry, 6),
        "sl": round(sig.stop_loss, 6),
        "tp1": round(sig.tp1, 6),
        "tp1_r": getattr(sig, "tp1_r", DEFAULT_TP1_R),
        "tp2": round(sig.tp2, 6),
        "funding_rate_8h": round((sig.funding_rate_pct or 0.0) / 100.0, 6),
        "funding_z": round(sig.funding_z, 3),
        "funding_source": getattr(sig, "funding_source", "none"),
        "risk_pct": sig.risk_pct,
        "limit_entry": True,
        "full_minutes_only": True,
        "filled": False,
        "fill_window_s": signal_fill_window_seconds(sig.timeframe),
        "expiry_s": signal_expiry_seconds(sig.timeframe),
        "sent_at": now_ts,
        "status": "OPEN",
        "hit_tp1": False,
        "r": 0.0,
    }
    if getattr(sig, "confirmations", None) is not None:
        rec["confirmations"] = sig.confirmations
    if getattr(sig, "_guard1", None):
        rec[guard2_shadow.KEY] = dict(sig._guard1)
    if getattr(sig, "_quant", None):
        rec["quant_v1"] = dict(sig._quant)
    if getattr(sig, "_valuation", None):
        rec["valuation_v1"] = sig._valuation
    if sig.model_version in (MAE_VERSION, LEGACY_VERSION) and finite_real(sig.mae_r):
        rec["mae_r"] = sig.mae_r
    if getattr(sig, "_context", None):
        rec[arena.CONTEXT] = sig._context
    if sig._ridge_observation is not None:
        fingerprint, score, passed = sig._ridge_observation
        rec["model_fingerprints"][ridge_shadow.NAME] = fingerprint
        rec["model_preds"][ridge_shadow.NAME] = score
        rec["model_gates"][ridge_shadow.NAME] = passed
    if shadow_reason:
        rec["shadow_reason"] = shadow_reason
    return rec


def _record_ledger_entry(state: dict[str, Any], sig: TradeSignal, now_ts: float, *, delivered: bool = False) -> None:
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        ledger = []
    row = _build_ledger_dict(sig, now_ts)
    row.update(market="futures", watch_enabled=delivered)
    ledger.append(row)
    state["__ledger__"] = _prune_ledger(ledger, state=state, now_ts=now_ts)


def _record_shadow_entry(state: dict[str, Any], sig: TradeSignal, now_ts: float, reason: str) -> bool:
    """Record non-alerted candidate (ML-filtered, risk-skipped, conflict, or rule-vetoed) for shadow scoring."""
    shadow = state.get("__shadow_ledger__")
    if not isinstance(shadow, list):
        shadow = []
    key = (sig.symbol.upper(), sig.timeframe.lower(), sig.bar_ts, sig.direction.upper())
    for row in shadow:
        if isinstance(row, dict) and (
            str(row.get("sym", "")).upper(),
            str(row.get("tf", "1h")).lower(),
            str(row.get("bar_ts", "")),
            str(row.get("dir", "")).upper(),
        ) == key:
            return False
    # Preserve admitted observations through resolution. A full book is a
    # visible sampling limitation, never a reason to discard a pending result.
    if sum(isinstance(r, dict) and r.get("status", "OPEN") == "OPEN" for r in shadow) >= MAX_SHADOW_OPEN:
        state["__shadow_capacity_skips__"] = int(state.get("__shadow_capacity_skips__", 0)) + 1
        logger.warning("Shadow admission skipped at capacity")
        return True
    shadow.append(_build_ledger_dict(sig, now_ts, shadow_reason=reason))
    state["__shadow_ledger__"] = _prune_shadow_ledger(shadow)
    return True


def _build_ai_thesis(sig: TradeSignal, pros: list[str], cons: list[str]) -> str:
    parts: list[str] = []
    if sig.symbol != "BTCUSDT" and abs(sig.rs_btc_24) >= 0.8:
        d = 1.0 if sig.direction == "LONG" else -1.0
        parts.append(f"{'RS' if sig.rs_btc_24 * d > 0 else 'Lag'} {sig.rs_btc_24:+.1f}% vs BTC")
    if sig.vwap_z >= 0.25:
        parts.append(f"VWAP distance {sig.vwap_z:.1f} ATR")
    if sig.sr_room_r >= 2.2:
        parts.append(f"Room {sig.sr_room_r:.1f}R")
    for p in pros:
        if len(parts) >= 4:
            break
        parts.append(p)
    if not parts and sig.efficiency_ratio >= 0.35:
        parts.append(f"Clean trend (ER {sig.efficiency_ratio:.2f})")
    if cons and len(parts) < 4:
        parts.append(f"Info: {cons[0]}")
    return " · ".join(parts[:4])


def _compute_btc_returns(
    btc_df: pd.DataFrame | None,
    timeframe: str = "1h",
    *,
    now_ts: float | None = None,
) -> tuple[float, float]:
    if btc_df is None or len(btc_df) < 28:
        return 0.0, 0.0
    closed = _resolve_closed_frame(btc_df, timeframe, now_ts=now_ts)
    if closed is None or len(closed) < 26:
        return 0.0, 0.0
    closes = closed["close"]
    c = float(closes.iloc[-1])
    p6 = float(closes.iloc[-7])
    p24 = float(closes.iloc[-25])
    return (
        ((c - p6) / p6 * 100.0) if p6 > 0 else 0.0,
        ((c - p24) / p24 * 100.0) if p24 > 0 else 0.0,
    )


def _passes_stage2_quality_gate(
    sig: TradeSignal,
    *,
    min_ml_prob: float = DEFAULT_MIN_ML_PROB,
) -> tuple[bool, str]:
    """Canonical Conviction Gate (no unproven whale/orderbook/news vetoes!)."""
    htf_lbl = "1D" if str(sig.timeframe).lower() == "4h" else "4H"
    if sig.direction == "LONG" and sig.htf_bias == "BEAR" and sig.btc_bias == "BEAR":
        return False, f"counter-trend vs both {htf_lbl} HTF and BTC BEAR"
    if sig.direction == "SHORT" and sig.htf_bias == "BULL" and sig.btc_bias == "BULL":
        return False, f"counter-trend vs both {htf_lbl} HTF and BTC BULL"
    if sig.setup_type != "Volume Breakout" and sig.sr_room_r < MIN_SR_ROOM_R_PULLBACK:
        return False, f"insufficient S/R room ({sig.sr_room_r:.2f}R < {MIN_SR_ROOM_R_PULLBACK:.1f}R)"
    if sig.vol_ratio < MIN_VOLUME_RATIO:
        return False, f"thin volume ({sig.vol_ratio:.2f}x < {MIN_VOLUME_RATIO:.2f}x)"
    atr_cap = MAX_ATR_PCT_BY_TF.get(sig.timeframe, 2.66)
    atr = (getattr(sig, "_raw_eval", None) or {}).get("atr_pct", sig.atr_pct)
    if not finite_real(atr) or atr <= 0 or atr > atr_cap:
        return False, f"extreme ATR volatility ({sig.atr_pct:.2f}% > {atr_cap:.2f}%)"
    veto = _entry_veto(sig, min_ml_prob)
    return not veto, veto


def _entry_veto(sig: TradeSignal, threshold: float) -> str:
    grade = entry_grade(getattr(sig, "score", None))
    if grade is None or grade != getattr(sig, "grade", None):
        return "invalid_entry_grade"
    if not sig.ml_active or sig.ml_task != "regression":
        return "ml_unavailable_or_not_net_r"
    if getattr(sig, "model_version", None) in (MAE_VERSION, LEGACY_VERSION):
        if not mae_pass(sig.setup_type, sig.mae_r):
            return "adverse_move" if finite_real(sig.mae_r) else "missing_mae"
        if (sig.model_preds or {}).get("mae") != sig.expected_r:
            return "missing_policy_score"
    return entry_veto(sig.ml_prob, sig.expected_r, threshold)


def _priority(sig):
    # Only rank admitted signals. Keep the model estimate and risk budget intact.
    edge = getattr(sig, "expected_r", sig.ml_prob)
    confirmations = getattr(sig, "confirmations", None) or 0
    return (*context_priority(edge, confirmations), getattr(sig, "_structure", 0), sig.score)


def _resolve_cross_tf_candidates(
    passed_stage2: list[TradeSignal],
) -> tuple[list[TradeSignal], list[tuple[TradeSignal, str]]]:
    """Merge aligned same-symbol `1h`+`4h` into `1H+4H`; keep stronger setup on conflicts."""
    by_sym: dict[str, list[TradeSignal]] = {}
    for sig in passed_stage2:
        by_sym.setdefault(sig.symbol.upper(), []).append(sig)
    resolved: list[TradeSignal] = []
    suppressed: list[tuple[TradeSignal, str]] = []
    for _sym, sigs in by_sym.items():
        if len(sigs) == 1:
            resolved.append(sigs[0])
            continue
        dirs = {s.direction for s in sigs}
        sigs_sorted = sorted(sigs, key=_priority, reverse=True)
        if len(dirs) == 1:
            s1 = next((s for s in sigs if s.timeframe.lower() == "1h"), sigs_sorted[0])
            s4 = next((s for s in sigs if s.timeframe.lower() == "4h"), None)
            if s4 is not None and s4 is not s1:
                s1.timeframe = "1h+4h"
                s1._merged_4h_bar_ts = s4.bar_ts
                s1.validity_mins = VALIDITY_MINUTES.get("1h+4h", 60)
                s1.notes.append(f"4H confluence ({s4.setup_type} {s4.grade} {s4.score})")
            resolved.append(s1)
        else:
            winner = sigs_sorted[0]
            if any(s.direction != winner.direction and _priority(s) == _priority(winner)
                   for s in sigs_sorted[1:]):
                suppressed.extend((s, "tf_deadlock") for s in sigs_sorted)
                continue
            for loser in sigs_sorted[1:]:
                tf_lbl = "4H SWING" if loser.timeframe.lower() == "4h" else loser.timeframe.upper()
                winner.notes.append(f"Suppressed opposing {tf_lbl} {loser.direction} ({loser.grade} {loser.score})")
                suppressed.append((loser, "tf_conflict"))
            resolved.append(winner)
    return resolved, suppressed


def _swing_alternative(merged, swings, directions, risks, daily, dd):
    if merged.timeframe != "1h+4h":
        return None
    swing = swings.get((merged.symbol, merged.direction))
    if (swing is None or swing.timeframe != "4h"
            or swing.bar_ts != merged._merged_4h_bar_ts):
        return None
    ok, _, _ = check_portfolio_risk_gate(
        swing.direction, directions, daily, dd, cfg=PORTFOLIO_RISK_CFG,
        timeframe="4h", open_pre_tp1_risks=risks)
    return swing if ok else None


def _flag_ledger_upload_if_needed() -> None:
    gh_env = os.getenv("GITHUB_ENV", "").strip()
    if gh_env:
        try:
            with open(gh_env, "a", encoding="utf-8") as fh:
                fh.write("STATE_UPLOAD_NEEDED=1\n")
        except OSError:
            pass


def scan_market_once(
    symbols: list[str] = SIGNAL_SYMBOLS,
    timeframes: list[str] = ACTIVE_TIMEFRAMES,
    state_path: Path = STATE_FILE,
    send_telegram: bool = True,
    send_heartbeat: bool = False,
    token: str = TELEGRAM_BOT_TOKEN,
    chat_id: str = TELEGRAM_CHAT_ID,
    *,
    allow_stale_bar: bool = False,
) -> list[TradeSignal]:
    """Run live dual-TF (1H + 4H) Spot-parity scan with 1m ledger tracking & stage telemetry."""
    t0 = time.monotonic()
    wall_start = time.time()
    hour_floor = (int(wall_start) // 3600) * 3600
    close_to_start_ms = max(0.0, (wall_start - hour_floor) * 1000.0)

    claims = delivery_store(os.environ) if send_telegram and os.getenv("SIGNAL_PRODUCTION") == "1" else None
    state = load_state(state_path)
    state_changed = not send_telegram and archive_legacy_ledger_if_needed(state, wall_start)
    trusted = _valid_ledger(state, wall_start)
    if not trusted:
        logger.error("Unverified ledger schema or risk state. Read-only monitoring, entries blocked.")
        # Never persist a filtered, migrated or empty replacement. Delivery claims
        # remain durable even when the original ledger has to be recovered.
        rows = state.get("__ledger__")
        state = {"__ledger__": [r for r in rows if _watchable(r)] if isinstance(rows, list) else []}
        symbols = []
        send_heartbeat = False

    needed_pairs: set[tuple[str, str]] = set()
    for sym in symbols:
        for tf in timeframes:
            needed_pairs.add((sym, tf))
            htf = HTF_MAP.get(tf)
            if htf and htf != "1d":  # 1d is derived locally from closed 4h (0 extra REST calls!)
                needed_pairs.add((sym, htf))
    needed_pairs.add(("BTCUSDT", "4h"))
    needed_pairs.add(("BTCUSDT", "1h"))

    # Incremental 1m fetch window per symbol (last_checked_ts - 120s covers open-bar finalization!)
    since_1m: dict[str, float] = {}
    monitor_symbols = set()
    for led_key in ("__ledger__", "__shadow_ledger__"):
        for rec in state.get(led_key, []):
            if isinstance(rec, dict) and rec.get("status", "OPEN") == "OPEN":
                s_u = str(rec.get("sym", "")).upper()
                # Full-minute shadows have no trend warnings. They only need 1m data.
                if s_u and (led_key == "__ledger__" or not rec.get("full_minutes_only")):
                    monitor_symbols.add(s_u)
                sent_t = float(rec.get("sent_at", wall_start))
                last_chk = float(rec.get("last_checked_ts", 0.0) or 0.0)
                st = max(sent_t, last_chk - 120.0) if last_chk > 0 else sent_t
                if s_u and (s_u not in since_1m or st < since_1m[s_u]):
                    since_1m[s_u] = st

    macro: MacroIntel | None = None
    in_fresh_window = any(
        (wall_start - (int(wall_start) // (TIMEFRAME_TO_MS.get(tf, 3_600_000) // 1000)) * (TIMEFRAME_TO_MS.get(tf, 3_600_000) // 1000))
        <= MAX_ENTRY_DELAY_SECONDS
        for tf in timeframes
    )
    dynamic = symbols is SIGNAL_SYMBOLS and (in_fresh_window or allow_stale_bar)
    need_macro_prefetch = trusted and (send_heartbeat or allow_stale_bar or in_fresh_window)
    if not need_macro_prefetch:
        # Outside the entry window only monitoring, replay and BTC health need candles.
        needed_pairs = _monitor_pairs(monitor_symbols)
    elif not dynamic:
        needed_pairs.update(_monitor_pairs(monitor_symbols))
    paper_candidates = []
    retests = []
    decisions = Counter()
    for book_key in (paper_review.BOOKS if claims is not None else ()):
        try:
            for sym, since in paper_review.pending(state.get(book_key, {})).items():
                if finite_real(since) and since > 0 and (sym in symbols or sym in universe_live.POOL):
                    since_1m[sym] = min(since, since_1m.get(sym, since))
        except Exception:
            logger.warning("Paper minute requests skipped for %s", book_key, exc_info=True)
    discard_macro = False
    pool = ThreadPoolExecutor(max_workers=3)
    try:
        macro_future = pool.submit(fetch_macro_intel) if need_macro_prefetch else None
        f_1m = pool.submit(fetch_1m_klines_batch, since_1m) if since_1m else None
        selection_error = None
        hourly = {}
        if dynamic:
            try:
                previous = state.get(universe_live.KEY, {})
                prior = previous.get("symbols", []) if (
                    isinstance(previous, dict) and finite_real(previous.get("at"))
                    and 0 <= wall_start-previous["at"] <= 6*3600) else []
                report, hourly = universe_live.refresh(wall_start, prior)
                symbols = report["symbols"]
            except Exception as exc:
                symbols = []
                selection_error = "Hourly universe unavailable. New entries paused."
                logger.warning("Selection failed: %s", exc)
            # Positions, including rotated-out symbols, never depend on selection.
            needed_pairs = _monitor_pairs(monitor_symbols | set(symbols))
        data_cache = {pair:hourly[pair] for pair in needed_pairs if pair in hourly}
        del hourly  # Release unselected histories before loading 4H bars.
        data_cache.update(fetch_klines_batch(
            pairs=sorted(needed_pairs.difference(data_cache)),
            lookback_days=LOOKBACK_DAYS,
            base_url=PUBLIC_SPOT_API_URL,
            max_concurrency=25,
            market="spot",
            limit_bars=FETCH_LIMIT_BARS,
        ))
        if dynamic and not selection_error:
            try:
                report = universe_live.finalize(report, data_cache, wall_start)
                symbols = report["symbols"]
                state[universe_live.KEY] = report
                state_changed = True
                logger.info("Hourly universe | pool=%d covered=%d eligible=%d selected=%d symbols=%s",
                            len(universe_live.POOL), report["covered"], report["eligible"],
                            len(symbols), ",".join(symbols))
            except Exception as exc:
                symbols = []
                selection_error = "Incomplete hourly selection. New entries paused."
                logger.warning("Timeframe validation failed: %s", exc)
        fetch_ms = (time.monotonic() - t0) * 1000.0

        t_led = time.monotonic()
        bars_1m = f_1m.result() if f_1m is not None else {}

        def _led_snap(key: str) -> list[tuple[str, bool, bool, float | None]]:
            rows = state.get(key)
            if not isinstance(rows, list):
                return []
            return [
                (str(r.get("status", "OPEN")), bool(r.get("filled", False)),
                 bool(r.get("hit_tp1", False)), r.get("last_checked_ts"))
                for r in rows if isinstance(r, dict)
            ]

        prev_snap = (_led_snap("__ledger__"), _led_snap("__shadow_ledger__"))
        live_record = _update_live_ledger(state, data_cache, wall_start, bars_1m_by_symbol=bars_1m)
        if (_led_snap("__ledger__"), _led_snap("__shadow_ledger__")) != prev_snap:
            state_changed = True
        ledger_1m_ms = (time.monotonic() - t_led) * 1000.0

        # Data completeness & freshness health check
        degraded_reasons: list[str] = [selection_error] if selection_error else []
        coverage = len(data_cache) / max(1, len(needed_pairs))
        if coverage < 0.85:
            degraded_reasons.append(f"Low kline coverage: {len(data_cache)}/{len(needed_pairs)} ({coverage * 100:.0f}%)")
        btc_4h_df = data_cache.get(("BTCUSDT", "4h"))
        btc_1h_df = data_cache.get(("BTCUSDT", "1h"))
        if btc_1h_df is None or btc_1h_df.empty or btc_4h_df is None or btc_4h_df.empty:
            degraded_reasons.append("BTCUSDT 1h/4h data missing")
        else:
            last_btc_ts = float(pd.Timestamp(btc_1h_df["timestamp"].iloc[-1]).timestamp())
            btc_age_s = wall_start - last_btc_ts
            if btc_age_s > STALE_DATA_SECONDS:
                degraded_reasons.append(f"BTCUSDT 1h stale ({btc_age_s / 60:.0f}m behind UTC)")
            last_btc4_ts = float(pd.Timestamp(btc_4h_df["timestamp"].iloc[-1]).timestamp())
            if (wall_start - last_btc4_ts) > 6 * 3600:
                degraded_reasons.append(f"BTCUSDT 4h stale ({(wall_start - last_btc4_ts) / 60:.0f}m behind UTC)")

        if in_fresh_window and not degraded_reasons:
            for tf, frame in (("1h", btc_1h_df), ("4h", btc_4h_df)):
                if not _fresh_context(frame, tf, wall_start):
                    degraded_reasons.append(f"Missing recent closed BTCUSDT {tf} context")

        if not trusted:
            if send_telegram and token and chat_id:
                notify_updates(state["__ledger__"], data_cache, wall_start,
                               lambda msg: send_telegram_alert(token, chat_id, msg), claims=claims)
            return []

        # Evaluate the just-replayed ledger, not the previous on-disk registry snapshot.
        if LIVE_POLICY in POLICIES:
            review = drawdown_review(state["__ledger__"])
            if review != state.get("__policy_review__"):
                state["__policy_review__"] = review
                state_changed = True
            if review["review"]:
                logger.warning("Policy drawdown review required | %s | no automatic replacement", review)

        ml_model, model_fingerprints = live_model()
        if LIVE_POLICY in GUARDS and model_fingerprints.get("mae"):
            _, name, fingerprint = GUARDS[LIVE_POLICY]
            rival = (f"{LEGACY_NAME} {LEGACY_FP[:12]}" if getattr(ml_model, "challenger", None)
                     else "unavailable")
            logger.info("%s | Champion %s %s | Challenger %s | policy %s",
                        ENGINE_RELEASE, name, fingerprint[:12], rival, LIVE_POLICY)
        ridge_snapshot = ridge_shadow.load_snapshot()
        ml_enabled = ml_model.loaded and (ml_model.metadata.get("ml_enabled") is not False)
        raw_gate = (ml_model.metadata or {}).get(
            "eval_threshold", 0.0 if ml_model.is_regression else DEFAULT_MIN_ML_PROB
        ) if ml_enabled else 0.0
        champ_eval_th = float(raw_gate) if finite_real(raw_gate) else math.nan
        if ml_enabled and ml_model.is_regression and math.isfinite(champ_eval_th):
            champ_eval_th = max(MIN_ENTRY_R, champ_eval_th)

        t_comp = time.monotonic()
        # Older v2 rows can lack a sizing field. Keep replay and checkpointing
        # active while withholding entries until these positions resolve.
        missing_size = any(r.get("status") == "OPEN" and "risk_pct" not in r for r in state["__ledger__"])
        if missing_size:
            logger.warning("Missing open risk size. Monitoring only.")
            decisions["missing_open_risk"] += 1
        locked_symbols, reserved_dirs, reserved_risks = _open_exposure(state)
        btc_4h_bias = compute_ema_bias(btc_4h_df, "4h", now_ts=wall_start)
        btc_1h_bias = compute_ema_bias(btc_1h_df, "1h", now_ts=wall_start)
        btc_1d_df = resample_closed_1d_from_4h(btc_4h_df, now_ts=wall_start) if "4h" in timeframes else pd.DataFrame()
        btc_1d_bias = _daily_bias(btc_1d_df, wall_start)
        btc_price: float | None = None
        btc_24h_pct: float | None = None
        if btc_1h_df is not None and len(btc_1h_df) >= 25:
            btc_price = float(btc_1h_df["close"].iloc[-1])
            prev_24h = float(btc_1h_df["close"].iloc[-25])
            if prev_24h > 0:
                btc_24h_pct = ((btc_price - prev_24h) / prev_24h) * 100.0

        htf_bias_map: dict[tuple[str, str], int] = {}
        breadth_votes = []
        for sym in symbols:
            h_df = data_cache.get((sym, "4h"))
            if h_df is not None and len(h_df) >= 55:
                fresh = _fresh_context(h_df, "4h", wall_start)
                b = compute_ema_bias(h_df, "4h", now_ts=wall_start) if fresh else 0
                htf_bias_map[(sym, "4h")] = b
                if fresh:
                    breadth_votes.append(b)
        mkt_breadth = _breadth(breadth_votes)
        btc_ret_map = {
            tf: _compute_btc_returns(data_cache.get(("BTCUSDT", tf)), tf, now_ts=wall_start)
            for tf in timeframes
        }

        # Stage 1: canonical signal_core evaluation across active timeframes (strict freshness guard)
        stage1_candidates: list[TradeSignal] = []
        rule_vetoed_shadow: list[TradeSignal] = []
        today_key = _ist_date_key(wall_start)
        entry_delay_cap = None if allow_stale_bar else MAX_ENTRY_DELAY_SECONDS

        # Stop new entries on a degraded feed. Ledger replay has already run
        # and setup reviews and persistence still execute below.
        entry_symbols = (symbols if ml_enabled and not missing_size and not degraded_reasons
                         and (in_fresh_window or allow_stale_bar) else ())
        for sym in entry_symbols:
            prev_open = sym.upper() in locked_symbols
            for tf in timeframes:
                df = data_cache.get((sym, tf))
                if df is None or len(df) < 210:
                    continue
                closed = _resolve_closed_frame(df, tf, now_ts=wall_start)
                if len(closed) < 205:
                    continue
                if entry_delay_cap is not None:
                    bar_open_ts_obj = closed["timestamp"].iloc[-1]
                    if pd.notna(bar_open_ts_obj):
                        try:
                            bar_close_ts = float(pd.Timestamp(bar_open_ts_obj).timestamp()) + (TIMEFRAME_TO_MS.get(tf, 3_600_000) / 1000.0)
                            if not 0 <= wall_start - bar_close_ts <= entry_delay_cap:
                                continue
                        except (ValueError, TypeError, OverflowError):
                            continue
                    else:
                        continue
                decisions["evaluated"] += 1
                pre = (closed, compute_indicator_frame(closed))
                htf_name = HTF_MAP.get(tf)
                if tf == "4h":
                    d1_df = resample_closed_1d_from_4h(data_cache.get((sym, "4h")), now_ts=wall_start)
                    htf_bias = _daily_bias(d1_df, wall_start)
                    btc_bias_tf = btc_1d_bias
                else:
                    htf_bias = htf_bias_map.get((sym, htf_name), 0) if htf_name else 0
                    if htf_name and (sym, htf_name) not in htf_bias_map:
                        htf_bias = compute_ema_bias(data_cache.get((sym, htf_name)), htf_name, now_ts=wall_start)
                        htf_bias_map[(sym, htf_name)] = htf_bias
                    btc_bias_tf = btc_4h_bias
                br6, br24 = btc_ret_map.get(tf, (0.0, 0.0))
                chart = None
                live_retest = None
                try:
                    i = len(closed)-1
                    stamps = pd.DatetimeIndex(closed["timestamp"].tail(61))
                    if stamps.equals(pd.date_range(end=stamps[-1], periods=61, freq=tf)):
                        chart = chart_read.read(pre[1], i)
                        if chart:
                            idea = chart_read.retest(pre[1], i, chart, htf_bias, btc_bias_tf,
                                                     sym, tf, stamps[-1])
                            if idea and _untouched_limit(SimpleNamespace(
                                    entry=idea["entry"], direction=idea["dir"],
                                    timeframe=tf, bar_ts=idea["bar_ts"]), df, wall_start):
                                if claims is not None:
                                    retests.append(idea)
                                if LIVE_POLICY in GUARDS:
                                    live_retest = idea
                except Exception:
                    logger.warning("Chart review unavailable", exc_info=True)
                sig = evaluate_symbol_timeframe(
                    retest=live_retest,
                    decisions=decisions,
                    symbol=sym,
                    timeframe=tf,
                    df=df,
                    htf_bias=htf_bias,
                    btc_bias=btc_bias_tf,
                    ml_model=None,  # Score once after funding is known.
                    mkt_breadth=mkt_breadth,
                    btc_ret_6=br6,
                    btc_ret_24=br24,
                    max_entry_delay_s=entry_delay_cap,
                    now_ts=wall_start,
                    apply_live_filters=True,
                    precomputed=pre,
                )
                if sig is None:
                    if len(rule_vetoed_shadow) < 4:
                        sh_sig = evaluate_symbol_timeframe(
                            symbol=sym,
                            timeframe=tf,
                            df=df,
                            htf_bias=htf_bias,
                            btc_bias=btc_bias_tf,
                            ml_model=None,  # Score once after funding is known.
                            mkt_breadth=mkt_breadth,
                            btc_ret_6=br6,
                            btc_ret_24=br24,
                            max_entry_delay_s=entry_delay_cap,
                            now_ts=wall_start,
                            apply_live_filters=False,
                            precomputed=pre,
                        )
                        if sh_sig is not None:
                            sh_sig.rule_vetoed = True
                            rule_vetoed_shadow.append(sh_sig)
                    continue
                if chart:
                    side = 1 if sig.direction == "LONG" else -1
                    sig._structure = side * chart.trend
                    sig.notes.insert(0, "Chart · " + chart.note(side, sig.entry, sig.stop_loss))
                if not prev_open:
                    tf_cd_key = f"{sym}:{tf}"
                    if _is_on_cooldown(state, tf_cd_key, sig.bar_ts, sig.direction, tf, wall_start) or (
                        tf == "1h" and _is_on_cooldown(state, sym, sig.bar_ts, sig.direction, tf, wall_start)
                    ):
                        decisions["cooldown"] += 1
                        continue
                sig.btc_1h_bias = _bias_label(btc_4h_bias if tf == "4h" else btc_1h_bias)
                stage1_candidates.append(sig)

        shortlist = stage1_candidates
        shortlist_syms = {c.symbol for c in shortlist}
        compute_ms = (time.monotonic() - t_comp) * 1000.0

        t_int = time.monotonic()
        if shortlist or send_heartbeat:
            try:
                macro = macro_future.result(timeout=6.0) if macro_future is not None else fetch_macro_intel()
                macro.mkt_breadth_4h_pct = mkt_breadth * 100.0
            except Exception as exc:
                logger.warning("Macro intel fetch warning: %s", exc)
                macro = MacroIntel(mkt_breadth_4h_pct=mkt_breadth * 100.0)
        elif macro_future is not None:
            discard_macro = True
    finally:
        pool.shutdown(wait=not discard_macro, cancel_futures=discard_macro)

    # Record rule-vetoed shadow candidates (no extra HTTP calls needed)
    for sh_v in rule_vetoed_shadow:
        # Rule vetoes carry no promotion evidence.
        sh_v.ml_active = False
        sh_v.ml_prob = sh_v.expected_r = math.nan
        sh_v.model_preds = {}
        sh_v.model_gates = {}
        if _record_shadow_entry(state, sh_v, wall_start, "rule_vetoed"):
            state_changed = True

    # Stage 2: Fetch LIVE funding_rate + funding_z ONCE per shortlisted symbol (re-scores ALL models!)
    coin_intel_map: dict[str, CoinDerivatives] = {}
    funding_map: dict[str, tuple[float | None, float | None, str]] = {}
    snapshots = {}
    if shortlist_syms:
        with ThreadPoolExecutor(max_workers=min(len(shortlist_syms) * 2 + 1, 17)) as pool:
            valuation_job = (pool.submit(market_context.fetch_valuations, shortlist_syms)
                             if dynamic else pool.submit(market_context.fetch_valuations))
            f_intel = {pool.submit(fetch_coin_derivatives, sym, macro): sym for sym in shortlist_syms}
            f_fund = {pool.submit(fetch_funding_history_and_z, sym): sym for sym in shortlist_syms}
            for fut in as_completed(f_intel):
                sk = f_intel[fut]
                try:
                    coin_intel_map[sk] = fut.result()
                except Exception as exc:
                    logger.warning("Intel fetch warning for %s: %s", sk, exc)
            for fut in as_completed(f_fund):
                sk = f_fund[fut]
                try:
                    funding_map[sk] = fut.result()
                except Exception as exc:
                    logger.warning("Funding history fetch warning for %s: %s", sk, exc)

            try:
                snapshots = valuation_job.result()
            except Exception:
                logger.warning("Optional valuation snapshot unavailable")
        missing_fund = sum(1 for sym in shortlist_syms if funding_map.get(sym, (None, None, "none"))[0] is None)
        if missing_fund > len(shortlist_syms) * 0.5:
            degraded_reasons.append(f"Funding history missing for {missing_fund}/{len(shortlist_syms)} shortlisted pairs")
    intel_ms = (time.monotonic() - t_int) * 1000.0

    # Evaluate evidence separately. Portfolio risk below retains ALL history and open positions.
    cohort_state = policy_cohort(state)
    proof = evaluate_live_proof(extract_closed_r_from_ledger(cohort_state["__ledger__"]))
    daily_r, current_dd_pct = _daily_and_dd_stats(state, wall_start)

    # Re-score ALL active + shadow models with real live funding_rate & funding_z
    passed_stage2: list[TradeSignal] = []
    slot = ("mae" if LIVE_POLICY in GUARDS else ml_model.active_model_name) if ml_enabled else ""
    try:
        matured = list(arena.matured(cohort_state, wall_start, slot, model_fingerprints.get(slot)))
    except (TypeError, ValueError, KeyError, AttributeError):
        logger.warning("Invalid forward observations, skipping adaptive fit")
        matured = []
    challenger = getattr(ml_model, "challenger", None) if slot == "mae" else None
    observed = 0
    for sig in shortlist:
        cd = coin_intel_map.get(sig.symbol) or CoinDerivatives(symbol=sig.symbol)
        fr_dec, fz_val, f_src = funding_map.get(sig.symbol, (None, None, "none"))
        if not all(finite_real(v) for v in (fr_dec, fz_val)) or sig._raw_eval is None or not ml_enabled:
            decisions["missing_funding_or_model"] += 1
            sig.ml_active = False
            sig.ml_prob = float("nan")
            sig.expected_r = float("nan")
            sig.model_preds = {}
            sig.model_gates = {}
            if _record_shadow_entry(state, sig, wall_start, "missing_funding_features"):
                state_changed = True
            continue
        sig.funding_rate_pct = fr_dec * 100.0
        sig.funding_z = float(fz_val)
        sig.funding_source = f_src
        if sig._raw_eval is not None and ml_enabled:
            try:
                ml_out = _score_all_ml_models(
                    sig._raw_eval,
                    ml_model=ml_model,
                    utc_hour=sig._utc_hour,
                    htf_bias_int=sig._htf_bias_int,
                    btc_bias_int=sig._btc_bias_int,
                    funding_rate_8h=fr_dec,
                    funding_z=sig.funding_z,
                    seq_feats=sig._seq_feats,
                )
            except Exception:
                logger.error("Model inference failed. Blocking this scan's entries.")
                decisions["model_failure"] += 1
                passed_stage2.clear()
                paper_candidates.clear()
                ml_enabled = False
                break
            sig.ml_prob = ml_out["ml_prob"]
            sig.ml_lr_prob = ml_out["ml_lr_prob"]
            sig.ml_gbdt_prob = ml_out["ml_gbdt_prob"]
            sig.expected_r = ml_out["expected_r"]
            sig.ml_active = ml_out["ml_active"]
            sig.ml_task = ml_out["ml_task"]
            sig.model_version = ml_out["model_version"]
            sig.model_label = ml_out["model_label"]
            sig.model_preds = ml_out["model_preds"]
            sig.model_gates = ml_out["model_gates"]
            sig.model_fingerprints = model_fingerprints
            sig.model_agreement = ml_out["model_agreement"]
            fingerprint = model_fingerprints.get(ml_model.active_model_name, "")
            profiles = ml_model.metadata.get("reference_profiles_by_tf") or {}
            if sig.ml_task == "regression" and fingerprint and math.isfinite(sig.expected_r):
                # Reuse the exact feature vector that produced this score.
                feat = ml_out.get("_features")
                if feat is None:
                    feat = _build_ml_features_from_eval(
                        sig._raw_eval, utc_hour=sig._utc_hour, htf_bias_int=sig._htf_bias_int,
                        btc_bias_int=sig._btc_bias_int, funding_rate_8h=fr_dec, funding_z=sig.funding_z)
                score_policy(sig, ml_model, feat, data_cache.get((sig.symbol, "1h")), wall_start)
                if challenger is not None and _untouched_limit(
                        sig, data_cache.get((sig.symbol, sig.timeframe)), wall_start):
                    sig._guard1 = guard2_shadow.observe(
                        challenger, sig, feat, wall_start)
                    observed += int(sig._guard1 is not None)
                sig.confirmations = evidence(feat)
                sig._ridge_observation = ridge_shadow.observe(ridge_snapshot, feat)
                reference = profiles.get(sig.timeframe) if isinstance(profiles, dict) else None
                record_drift(state, sig, fingerprint, feat, reference, logger)
                state_changed = True

        if sig.ml_active and finite_real(sig.expected_r):
            try:
                sig._context = arena.capture(sig, cd, macro, time.time())
                arena.forecast(matured, sig._context)
                if sig._context["fed"]:
                    sig.notes.insert(0, "Scheduled Fed decision window · volatility risk")
                if sig._context["tags"]:
                    sig.notes.insert(0, "Recent headlines · " + ", ".join(sig._context["tags"]))
            except Exception:
                logger.warning("Context study unavailable", exc_info=True)
                sig._context = None
        _finalize_margin(sig, cd)
        sig._quant = vector_quant.execution(sig, cd)
        if claims is not None and sig.ml_active and finite_real(sig.expected_r):
            try:
                paper_candidates.append(_build_ledger_dict(sig, wall_start))
            except Exception:
                logger.warning("Paper observation skipped", exc_info=True)
        sig.conviction_score = round((sig.ml_prob * 100.0) if sig.ml_active else float(sig.score), 2)
        sig.notes.extend(analyze_derivative_warnings(sig.direction, cd))
        sig.notes.extend(analyze_headline_warnings(sig.direction, cd.matched_headlines))
        sig.ai_thesis = market_context.thesis(sig, cd) or _build_ai_thesis(sig, [], [])
        sig._valuation = snapshots.get(sig.symbol)
        sig.derivatives_block = format_derivatives_block(cd, macro)
        if sig.funding_rate_pct is not None:
            venue = {"okx_swap_ref": "OKX", "binance_fapi": "Binance"}.get(sig.funding_source, "Unknown")
            sig.derivatives_block += f"\n{venue} funding · settled <code>{sig.funding_rate_pct:+.4f}%</code> · z {sig.funding_z:+.2f}"
        if sig._valuation:
            sig.derivatives_block += "\n" + market_context.valuation_line(sig._valuation)
        sig.validation_label = proof["label"] if proof["is_proven"] else "VALIDATION PHASE"
        sig.proof_closed_n = int(proof["n"])

        passed, veto_reason = _passes_stage2_quality_gate(sig, min_ml_prob=champ_eval_th)
        if sig.model_version == MAE_VERSION and sig.setup_type in ("Volume Breakout", "Breakout Retest"):
            # Count only the marginal vetoes that would pass the entry scorer.
            if not entry_veto(sig.ml_prob, sig.expected_r, champ_eval_th):
                if veto_reason == "adverse_move" and MAE_LIMIT <= sig.mae_r < .80:
                    decisions["guard_band_" + sig.direction.lower()] += 1
        if not passed:
            decisions[veto_reason.split(":")[0]] += 1
            if _record_shadow_entry(state, sig, wall_start, f"ml_gate:{veto_reason}"):
                state_changed = True
            continue
        if send_telegram and not _untouched_limit(sig, data_cache.get((sig.symbol, sig.timeframe)), wall_start):
            decisions["missed_limit_or_price"] += 1
            logger.info("Entry skipped: missing fresh price or limit already touched")
            continue
        if sig.symbol.upper() in locked_symbols:
            decisions["active_position"] += 1
            if _record_shadow_entry(state, sig, wall_start, "active_position"):
                state_changed = True
            continue
        passed_stage2.append(sig)

    # Merge aligned same-symbol 1h+4h into single 1H+4H card; suppress opposing weaker setup
    # Retain independently qualified 4H plans before the aligned 1H plan is merged.
    swings = {(s.symbol, s.direction): s for s in passed_stage2 if s.timeframe == "4h"}
    ranked_stage2, suppressed_conflicts = _resolve_cross_tf_candidates(passed_stage2)
    for conf_sig, conf_reason in suppressed_conflicts:
        decisions[conf_reason] += 1
        if _record_shadow_entry(state, conf_sig, wall_start, conf_reason):
            state_changed = True
    ranked_stage2.sort(key=_priority, reverse=True)

    # Apply portfolio risk controls (0.50% 1H/1H+4H, 0.25% 4H SWING, open/correlated caps, -3R daily stop, DD throttle)
    selected: list[TradeSignal] = []
    sent_count = 0
    tg_send_ms = 0.0
    close_to_tg_ms = 0.0

    positions = [(r.get("sym"), r.get("dir")) for r in state.get("__ledger__", [])
                 if isinstance(r, dict) and r.get("status", "OPEN") == "OPEN"]
    histories = {}
    pending = ranked_stage2.copy()
    if pending:
        for sym in locked_symbols | {s.symbol for s in pending}:
            try:
                histories[sym] = vector_quant.history(data_cache.get((sym, "1h")), wall_start)
            except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
                logger.warning("Hourly quant history unavailable for %s", sym)
    while pending:
        sig = vector_quant.choose(pending, positions, histories, _priority)
        pending.pop(next(i for i, item in enumerate(pending) if item is sig))
        sig._quant.update(vector_quant.features(histories.get(sig.symbol), sig.direction))
        if len(selected) >= MAX_ALERTS_PER_SCAN:
            if _record_shadow_entry(state, sig, wall_start, "max_alerts_cap"):
                state_changed = True
            continue
        ok_risk, risk_reason, eff_risk = check_portfolio_risk_gate(
            sig.direction, reserved_dirs, daily_r, current_dd_pct,
            cfg=PORTFOLIO_RISK_CFG, timeframe=sig.timeframe,
            open_pre_tp1_risks=reserved_risks,
        )
        if not ok_risk:
            # Requeue only a separately approved, aligned 4H plan. The loop runs
            # all portfolio checks again, including intervening reservations.
            swing = _swing_alternative(sig, swings, reserved_dirs, reserved_risks,
                                       daily_r, current_dd_pct)
            if swing is not None:
                pending.append(swing)
                decisions["independent_4h_review"] += 1
                continue
            decisions["portfolio_risk"] += 1
            logger.info("Candidate filtered by risk controls: %s", risk_reason)
            if _record_shadow_entry(state, sig, wall_start, f"risk_gate:{risk_reason}"):
                state_changed = True
            continue
        sig.risk_pct = round(eff_risk * 100.0, 4)
        fee_margin_pct = ROUND_TRIP_FEE_RATE * 100.0 * sig.leverage
        total_risk_with_fee = sig.margin_risk_pct + fee_margin_pct
        sig.suggested_wallet_margin_pct = _margin_budget(sig.risk_pct, total_risk_with_fee)

        # Recheck after cross-timeframe resolution.
        veto = _entry_veto(sig, champ_eval_th)
        if veto or not verified_entry(sig):
            decisions["final_policy_veto"] += 1
            logger.warning("Final entry check blocked delivery")
            continue
        quant_line = vector_quant.note(sig._quant)
        if quant_line:
            sig.derivatives_block += "\n" + quant_line
        card = format_signal_card(sig)
        markup = build_signal_reply_markup(sig.symbol)
        _local_preview(card, send_telegram)

        t_tg = time.monotonic()
        sent_ok = True
        if send_telegram:
            if not timely(sig, time.time(), MAX_ENTRY_DELAY_SECONDS):
                logger.warning("Skipped stale or misaligned delivery for %s", sig.symbol)
                continue
            key = setup_key(sig.symbol, sig.timeframe, sig.bar_ts)
            sent_ok = send_once(claims, key, lambda: (
                timely(sig, time.time(), MAX_ENTRY_DELAY_SECONDS)
                and send_telegram_alert(token, chat_id, card, reply_markup=markup)
            ))
        if send_telegram:
            tg_send_ms += (time.monotonic() - t_tg) * 1000.0
            if sent_ok and close_to_tg_ms == 0.0:
                close_to_tg_ms = max(0.0, (time.time() - hour_floor) * 1000.0)

        if sent_ok:
            sent_at = time.time() if send_telegram else wall_start
            cd_entry = {
                "bar_ts": sig.bar_ts,
                "dir": sig.direction,
                "sent_at": sent_at,
                "date": today_key,
                "entry": sig.entry,
                "atr": round(sig.entry * (sig.atr_pct / 100.0), 8),
                "score": sig.score,
                "ml_prob": round(sig.ml_prob, 4),
                "setup": sig.setup_type,
                "tf": sig.timeframe,
            }
            if sig.timeframe.lower() == "1h+4h":
                state[f"{sig.symbol}:1h"] = dict(cd_entry, tf="1h")
                state[f"{sig.symbol}:4h"] = dict(cd_entry, tf="4h", bar_ts=sig._merged_4h_bar_ts or sig.bar_ts)
            else:
                state[f"{sig.symbol}:{sig.timeframe.lower()}"] = cd_entry
            _record_ledger_entry(state, sig, sent_at, delivered=send_telegram)
            reserved_dirs.append(sig.direction)
            reserved_risks.append(eff_risk)
            positions.append((sig.symbol, sig.direction))
            selected.append(sig)
            sent_count += 1
            state_changed = True

    updates_sent = False
    if send_telegram and token and chat_id:
        updates_sent = notify_updates(
            state.get("__ledger__") or [], data_cache, wall_start,
            lambda message: send_telegram_alert(token, chat_id, message), claims=claims,
        )
        state_changed |= updates_sent

    logger.info("Entry decisions | %s | shortlisted=%d retests=%d sent=%d",
                dict(decisions), len(shortlist), len(retests), sent_count)
    if claims is not None and in_fresh_window:
        decisions["valuation_coverage"] = len(shortlist_syms.intersection(snapshots))
        decisions["funding_coverage"] = sum(finite_real(v[0]) and finite_real(v[1]) for v in funding_map.values())
        decisions["oi_coverage"] = sum(finite_real(v.oi_4h_pct) for v in coin_intel_map.values())
        decisions["spread_coverage"] = sum(finite_real(v.spread_bps) for v in coin_intel_map.values())
        key = "__entry_decisions_v1__"
        history = state.get(key, [])
        report = dict(at=wall_start, counts=dict(decisions), shortlisted=len(shortlist),
                      retests=len(retests), sent=sent_count, degraded=bool(degraded_reasons))
        state[key] = (history[-47:] if isinstance(history, list) else []) + [report]
        state_changed = True
    if claims is not None and (retests or chart_read.BOOK in state):
        try:
            study = []
            # Fetch any additional funding only after delivery. Never feed ideas to live ML.
            missing = sorted({idea["sym"] for idea in retests} - funding_map.keys())
            if missing:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    jobs = {pool.submit(fetch_funding_history_and_z, sym, timeout=3): sym
                            for sym in missing}
                    for job in as_completed(jobs):
                        try:
                            funding_map[jobs[job]] = job.result()
                        except Exception:
                            logger.warning("Retest funding unavailable")
            for idea in retests:
                rate, z, _ = funding_map.get(idea["sym"], (None, None, None))
                if finite_real(rate) and finite_real(z):
                    study.append(dict(idea, funding_rate_8h=rate, funding_z=z, score=0))
            prior = state.get(chart_read.BOOK, {})
            book = paper_review.advance(prior, study, bars_1m, wall_start, "retest-v1",
                                        PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS,
                                        observed_at=time.time(), first=1.2, slot=chart_read.BOOK)
            if book and book != prior:
                json.dumps(book, allow_nan=False)
                state[chart_read.BOOK] = book
                state_changed = True
            if book:
                logger.info("Paper retests | gap=%s stats=%s", book["gap"], book["stats"])
        except Exception:
            logger.warning("Retest study unavailable. Retained checkpoint.", exc_info=True)

    if claims is not None and (LIVE_POLICY == MAE_POLICY or any(k in state for k in paper_review.CONTEXT_MATCH)):
        try:
            comparisons = paper_review.paired_books(
                state, paper_candidates if LIVE_POLICY == MAE_POLICY else [], bars_1m, wall_start, model_fingerprints,
                "mae", champ_eval_th, PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS,
                time.time(), match=paper_review.CONTEXT_MATCH)
            json.dumps(comparisons, allow_nan=False)
            for key, book in comparisons.items():
                if book != state.get(key):
                    state[key] = book
                    state_changed = True
            if comparisons:
                logger.info("Context ranking | %s", {k:v["stats"] for k,v in comparisons.items()})
        except Exception:
            logger.warning("Context review unavailable. Retained checkpoint.", exc_info=True)

    # Independent paper results never enter alert gating, live proof or promotion.
    if claims is not None:
        try:
            paired = paper_review.paired_books(
                state, paper_candidates, bars_1m, wall_start, model_fingerprints,
                "ensemble" if slot in ("xgb", "mae") else slot,
                champ_eval_th, PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS, time.time())
            if slot == "mae" or any(k in state for k in paper_review.MAE_MATCH):
                paired.update(paper_review.paired_books(
                    state, paper_candidates if LIVE_POLICY == MAE_POLICY else [], bars_1m, wall_start, model_fingerprints,
                    "mae", champ_eval_th, PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS,
                    time.time(), match=paper_review.MAE_MATCH))
            for previous in paper_review.LEGACY_MATCHES:
                if any(k in state for k in previous):
                    paired.update(paper_review.paired_books(
                        state, [], bars_1m, wall_start, model_fingerprints,
                        "mae", champ_eval_th, PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS,
                        time.time(), match=previous))
            json.dumps(paired, allow_nan=False)
            for key, book in paired.items():
                if book != state.get(key):
                    state[key] = book
                    state_changed = True
            logger.info("Forward TP1 review | %s", json.dumps({
                k:dict(gap=v["gap"], changed=v["model_changed"], stats=v["stats"])
                for k,v in paired.items()}, allow_nan=False))
        except Exception:
            logger.warning("Forward TP1 study unavailable. Retained checkpoint.", exc_info=True)
    for book_key in ((paper_review.KEY, paper_review.LIQUID_KEY) if claims is not None else ()):
        paper_book = state.get(book_key, {})
        if not paper_book and not paper_candidates:
            continue
        try:
            light = model_fingerprints.get("lgbm")
            identity = [light, ridge_snapshot[1]] if light and ridge_snapshot else None
            observations = paper_candidates
            if book_key == paper_review.LIQUID_KEY:
                observations = paper_review.liquid_candidates(
                    paper_candidates, data_cache, symbols, wall_start)
            reviewed = paper_review.advance(
                paper_book, observations, bars_1m, wall_start, identity,
                PORTFOLIO_RISK_CFG, MAX_ENTRY_DELAY_SECONDS, observed_at=time.time())
            if reviewed:
                json.dumps(reviewed, allow_nan=False)
                logger.info("Paper agreement 0.9R | %s gap=%s changed=%s stats=%s",
                            book_key, reviewed["gap"], reviewed["model_changed"], reviewed["stats"])
                if reviewed != paper_book:
                    state[book_key] = reviewed
                    state_changed = True
        except Exception:
            logger.warning("Paper study unavailable for %s. Retained checkpoint.", book_key, exc_info=True)

    _send_data_degraded_alert(state, token, chat_id, degraded_reasons, wall_start, send_telegram)
    if ml_enabled and ml_model.is_regression and model_fingerprints.get(slot):
        try:
            rivals = [(k, model_fingerprints.get(k), ml_model.model_thresholds.get(k, champ_eval_th))
                      for k in (*BASE_MODEL_ORDER, "ensemble") if k != slot]
            if slot == "mae":
                rivals = [("xgb", model_fingerprints["xgb"], MIN_ENTRY_R)] + [
                    item for item in rivals if item[0] != "xgb"]
            if ridge_snapshot:
                rivals.append((ridge_shadow.NAME, ridge_snapshot[1], MIN_ENTRY_R))
            pairs = arena.scoreboard(cohort_state, (slot, model_fingerprints[slot], champ_eval_th), rivals)
            if challenger is not None:
                try:
                    pair, quality = guard2_shadow.comparison(cohort_state, wall_start)
                    pairs["guard1"] = pair
                    logger.info("VECTOR Guard 2.0 active %s | observed=%d | %s",
                                guard2_shadow.SHA[:12], observed, quality)
                except (ValueError, TypeError, ArithmeticError, KeyError, AttributeError):
                    logger.warning("Guard 2.0 comparison unavailable")
            report = dict(policy=LIVE_POLICY, pairs=pairs, context=arena.diagnostics(matured))
            report["quant"] = vector_quant.evidence(cohort_state.get("__ledger__", []), wall_start, ENGINE_RELEASE)
            logger.info("B floor 70 | forward research %s", json.dumps(report, allow_nan=False))
            if report != state.get(arena.KEY):
                state[arena.KEY] = report
                state_changed = True
        except Exception:
            logger.warning("Shadow comparison unavailable", exc_info=True)
    save_state(state, state_path)
    if state_changed:
        _flag_ledger_upload_if_needed()

    if claims is not None:
        try:
            cohort = [r for r in policy_cohort(state)["__ledger__"] if r.get("watch_enabled") is True
                      and r.get("full_minutes_only") is True and not r.get("shadow_reason")
                      and model_fingerprints.get(slot)
                      and (r.get("model_fingerprints") or {}).get(slot) == model_fingerprints[slot]]
            stats = paper_review.summary(cohort, wall_start)
            if not stats["fills"]:
                stats.update(return_pct=None, max_dd_pct=None)
            logger.info("Delivered setups | candle outcomes only | %s", json.dumps(stats, allow_nan=False))
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError):
            logger.warning("Delivered setup metrics unavailable")
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if ml_enabled and ml_model.is_regression:
        avail_tag = ",".join(k for k in model_fingerprints if k != slot)
        ver_tag = str((ml_model.metadata or {}).get("model_version") or "?")
        ml_tag = f"ENTRY({ver_tag},tp1={LIVE_TP1_R:g}R,active={slot},shadow={avail_tag},gate={champ_eval_th:+.3f}R)"
    elif ml_enabled:
        ml_tag = f"ENS(lr={ml_model.lr_weight:.2f},lgb={ml_model.gbdt_weight:.2f},xgb={ml_model.xgb_weight:.2f},th={champ_eval_th:.3f})"
    else:
        ml_tag = "ML_UNAVAILABLE_ENTRIES_BLOCKED"
    sh_open_n = sum(1 for r in state.get("__shadow_ledger__", []) if isinstance(r, dict) and r.get("status", "OPEN") == "OPEN")
    tf_mix = ",".join(f"{s.timeframe.upper()}" for s in selected) if selected else "-"
    logger.info(
        "Scan done %.0fms | close->start=%.0fms fetch=%.0fms 1m=%.0fms compute=%.0fms intel=%.0fms tg=%.0fms close->tg=%.0fms w=%d/2400 | "
        "cov=%d/%d | tfs=%s | cand=%d->%d sent=%d[%s] shOpen=%d vetoSh=%d | dayR=%+.2fR dd=%.1f%% | proof=%s(%d/200) | ML=%s",
        elapsed_ms, close_to_start_ms, fetch_ms, ledger_1m_ms, compute_ms, intel_ms, tg_send_ms,
        close_to_tg_ms, WEIGHT_TRACKER.peak_1m, len(data_cache), len(needed_pairs),
        "+".join(t.upper() for t in timeframes),
        len(stage1_candidates), len(ranked_stage2), sent_count, tf_mix, sh_open_n, len(rule_vetoed_shadow),
        daily_r, current_dd_pct, proof["label"], proof["n"], ml_tag,
    )

    if send_heartbeat and not selected and not updates_sent:
        date_footer = f"{_format_ist('', None)} · {_active_session_label()}"
        msg = format_macro_heartbeat(
            macro=macro or MacroIntel(),
            btc_price=btc_price,
            btc_24h_pct=btc_24h_pct,
            btc_4h_bias=_bias_label(btc_4h_bias),
            btc_1h_bias=_bias_label(btc_1h_bias),
            scanned_pairs=len(symbols),
            elapsed_s=elapsed_ms / 1000.0,
            min_score=MIN_PULLBACK_SCORE,
            ist_now=f"{date_footer}\n<b>{ENGINE_NAME}</b>",
            live_record=live_record,
        )
        if in_fresh_window:
            msg += (f"\n🔎 {decisions['evaluated']} checks · {len(shortlist)} shortlisted"
                    f" · {decisions['no_trigger']} without a trigger"
                    f" · {decisions['score_or_direction']} below score or misaligned")
        _local_preview(msg, send_telegram)
        if send_telegram:
            send_telegram_alert(token, chat_id, msg)

    return selected


def build_verification_test_card() -> tuple[str, dict[str, Any]]:
    """Build a clearly labeled [SYSTEM VERIFICATION TEST] HTML card without touching state."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S+00:00")
    ml_model = select_model(MLMetaRanker.load())
    ml_enabled = ml_model.loaded and (ml_model.metadata.get("ml_enabled") is not False)
    ml_is_reg = ml_enabled and ml_model.is_regression
    ver = str((ml_model.metadata or {}).get("model_version") or "untrained")
    lbl = MAE_NAME if ver == MAE_VERSION else ml_model.active_components_label() if ml_enabled else "OFF"
    eval_th = float((ml_model.metadata or {}).get("eval_threshold", DEFAULT_MIN_ML_PROB))
    if ml_is_reg:
        eval_th = max(MIN_ENTRY_R, eval_th)
    avail = ml_model.available_base_models()
    sample_pool = {"linear": 0.012, "lgbm": 0.024, "xgb": 0.018, "mlp": 0.009, "tcn": -0.006}
    sample_preds = {k: sample_pool[k] for k in avail if k in sample_pool}
    sample_agree = str(compute_model_agreement(sample_preds, is_regression=ml_is_reg).get("label", "")) if sample_preds else ""
    ml_note = (
        f"ML ON {ver} {lbl} entry score · gate {eval_th:+.3f}R · shadow={','.join(avail)}"
        if ml_is_reg
        else (f"ML ON {ver} · th {eval_th * 100:.1f}%" if ml_enabled else "ML OFF")
    )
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
        leverage=5,
        entry=49500.0,
        entry_low=49395.0,
        entry_high=49540.0,
        stop_loss=48770.0,
        tp1=49500.0 + 730 * LIVE_TP1_R,
        tp1_r=LIVE_TP1_R,
        tp2=51325.0,
        tp3=52055.0,
        stop_pct=1.47,
        margin_risk_pct=7.4,
        tp1_price_pct=round(730 * LIVE_TP1_R / 495, 2),
        tp2_price_pct=3.68,
        tp3_price_pct=5.15,
        tp1_net_margin_pct=round((730 * LIVE_TP1_R / 495 - (ENTRY_MAKER_COST + TP_MAKER_COST)*100)*5, 1),
        tp2_net_margin_pct=17.5,
        tp3_net_margin_pct=24.9,
        suggested_wallet_margin_pct=6.0,
        approx_liq_price=40095.0,
        validity_mins=60,
        notes=[
            "Synthetic test preview: <ok> & verified",
            f"{ml_note} · 0.50% risk",
        ],
        ml_prob=sample_pool.get(ml_model.active_model_name, 0.021) if ml_is_reg else 0.520,
        ml_active=ml_enabled,
        ml_task="regression" if ml_is_reg else "classification",
        expected_r=sample_pool.get(ml_model.active_model_name, 0.021) if ml_is_reg else 0.22,
        model_version=ver if ml_enabled else "",
        model_label=lbl,
        model_preds=sample_preds if ml_is_reg else None,
        model_agreement=sample_agree if ml_is_reg else "",
        sweep_detected=True,
        mkt_breadth=0.73,
        ai_thesis="",
        vol_24h_usd=1_850_000_000.0,
        regime_label="Trending",
        funding_z=0.35,
        funding_source="okx_swap_ref",
        risk_pct=0.5,
    )
    header = "🧪 <b>[SYSTEM VERIFICATION TEST — NOT A TRADE]</b>\n"
    card = header + format_signal_card(sample)
    markup = build_signal_reply_markup(sample.symbol)
    return card, markup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=ENGINE_NAME)
    parser.add_argument("--symbols", nargs="+", default=SIGNAL_SYMBOLS)
    parser.add_argument("--timeframes", nargs="+", default=ACTIVE_TIMEFRAMES)
    parser.add_argument("--heartbeat", action="store_true", help="Send short status ping if 0 setups found")
    parser.add_argument("--no-telegram", action="store_true", help="Print signals without calling Telegram API")
    parser.add_argument("--allow-stale-bar", action="store_true", help="Allow scanning older closed 1h bar (dry-run only)")
    parser.add_argument("--send-test-alert", action="store_true", help="Print a local-only synthetic verification card; never send to Telegram")
    parser.add_argument("--state-file", type=Path, default=STATE_FILE)
    return parser.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    token = os.getenv("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN).strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID).strip()
    try:
        if args.send_test_alert:
            card, _ = build_verification_test_card()
            _local_preview(card, False)
            logger.info("Synthetic verification card is local-only; no Telegram delivery.")
            return
        if args.allow_stale_bar and not args.no_telegram:
            raise ValueError("--allow-stale-bar requires --no-telegram")
        scan_market_once(
            symbols=args.symbols,
            timeframes=args.timeframes,
            state_path=(args.state_file.with_suffix(".dry.json") if args.no_telegram and args.state_file == STATE_FILE else args.state_file),
            send_telegram=not args.no_telegram,
            send_heartbeat=args.heartbeat,
            token=token,
            chat_id=chat_id,
            allow_stale_bar=args.allow_stale_bar,
        )
    except Exception as exc:
        logger.exception("Fatal signal_bot error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
