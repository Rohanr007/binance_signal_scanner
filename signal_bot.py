"""Cloud-ready Signal-Only Telegram Scanner for Binance USDⓈ-M Futures & Spot scalping.

Uses ONLY public Binance market data endpoints (no exchange API keys needed)
with automatic fallback to Binance's non-geo-restricted public endpoint
(`data-api.binance.vision`) so scans stay fast and reliable from GitHub Actions.

Features:
- Scans 10 high-liquidity pairs (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, SUI)
  on fast 5m and 15m scalp timeframes (with 15m/1h higher-timeframe confirmation; no 4h)
- Evaluates high-conviction setups using Regime-Adaptive Hybrid, Trend-Following,
  Breakout/Momentum, and Mean Reversion strategies on strictly CLOSED candles
- Dynamic isolated leverage (5x or 10x) per asset, regime, and volatility
- Tight Max-Loss Guard: skips setups where Stop Loss exceeds 10% margin risk
- Minimum Target Filter: only alerts when TP2 (2.5R) offers >= +10% return on margin
- Clean iPhone-ready Telegram UI/UX cards with IST timestamps, Spot & Futures notes,
  exact Entry, Stop Loss, TP1/TP2/TP3 (price % & margin %), and trade management plan
- Deduplicates alerts using signal_state.json so the same bar never spams Telegram
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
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
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_CHAT_ID,
)
from data_fetcher import fetch_futures_klines
from logger_setup import setup_logger
from regime import MarketRegime, MarketRegimeDetector
from strategies import build_strategy

logger = logging.getLogger("binance_futures_bot.signal_bot")

STATE_FILE = BASE_DIR / "signal_state.json"

# IST timezone (UTC+05:30) for clean local timestamps in Telegram cards
IST = timezone(timedelta(hours=5, minutes=30))

# 10 high-liquidity Binance USDⓈ-M Futures pairs
SIGNAL_SYMBOLS: list[str] = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "SUIUSDT",
]

# Fast scalp execution timeframes (4h removed for quicker setups)
SCALP_TIMEFRAMES: list[str] = ["5m", "15m"]

# Higher-timeframe trend confirmation mapping (fetched internally only)
HTF_MAP: dict[str, str | None] = {
    "5m": "15m",
    "15m": "1h",
    "1h": None,
}

# Single-request lookback windows (<1000 bars each -> no pagination needed, super fast)
LOOKBACK_DAYS: dict[str, int] = {
    "5m": 2,    # ~576 bars
    "15m": 5,   # ~480 bars
    "1h": 14,   # ~336 bars
}

# Base isolated leverage preference per asset (5x or 10x)
ASSET_BASE_LEVERAGE: dict[str, int] = {
    "BTCUSDT": 10,
    "ETHUSDT": 10,
    "BNBUSDT": 10,
    "SOLUSDT": 5,
    "XRPUSDT": 5,
    "DOGEUSDT": 5,
    "ADAUSDT": 5,
    "AVAXUSDT": 5,
    "LINKUSDT": 5,
    "SUIUSDT": 5,
}

# Timeframe ATR% caps: if volatility exceeds these thresholds, step down 10x -> 5x
HIGH_VOL_ATR_PCT_THRESHOLD: dict[str, float] = {
    "5m": 0.55,
    "15m": 0.9,
    "1h": 1.8,
}

# Selective risk & conviction filters tuned for 5m/15m scalping
MAX_MARGIN_RISK_PCT: float = 10.0       # Skip setups with SL worse than -10% on margin
MIN_TP2_MARGIN_GAIN_PCT: float = 10.0   # Only alert when TP2 (2.5R) >= +10% on margin
MIN_CONVICTION_VOL_RATIO: float = 1.20  # Volume >= 1.20x 20-bar avg...
MIN_CONVICTION_ADX: float = 22.0        # ...OR trend strength ADX >= 22

# Active strategy priority for manual scalp signal scanning
SCAN_STRATEGIES: list[str] = [
    "regime_adaptive_hybrid",
    "trend_following",
    "breakout_momentum",
    "mean_reversion",
]


@dataclass
class TradeSignal:
    symbol: str
    timeframe: str
    strategy: str
    direction: str  # "LONG" or "SHORT"
    bar_ts: str
    regime: str
    ema_alignment: str
    adx: float | None
    atr_pct: float
    vol_ratio: float
    leverage: int
    entry: float
    stop_loss: float
    tp1: float
    tp2: float
    tp3: float
    stop_pct: float
    margin_risk_pct: float
    tp2_margin_gain_pct: float
    approx_liq_price: float
    rr_tp2: float = 2.5


def recommend_leverage(
    symbol: str,
    timeframe: str,
    regime: str,
    atr_pct: float,
    adx_val: float | None,
) -> int:
    """Choose 5x or 10x isolated leverage based on asset, regime, and volatility."""
    base = ASSET_BASE_LEVERAGE.get(symbol.upper(), 5)
    if base <= 5:
        return 5

    # Only allow 10x in clean, non-extreme trending conditions
    if regime not in (MarketRegime.TRENDING_UP.value, MarketRegime.TRENDING_DOWN.value):
        return 5
    if adx_val is None or adx_val < 23.0:
        return 5

    atr_cap = HIGH_VOL_ATR_PCT_THRESHOLD.get(timeframe, 1.5)
    if atr_pct >= atr_cap:
        return 5

    return 10


def passes_conviction_filter(
    vol_ratio: float,
    adx_val: float | None,
    regime: str,
) -> bool:
    """Require either elevated volume or strong ADX, and reject extreme high-vol spikes."""
    if regime == MarketRegime.HIGH_VOLATILITY.value:
        return False
    has_volume = vol_ratio >= MIN_CONVICTION_VOL_RATIO
    has_trend_strength = adx_val is not None and adx_val >= MIN_CONVICTION_ADX
    return has_volume or has_trend_strength


def _price_decimals(price: float) -> int:
    if price >= 1000:
        return 2
    if price >= 10:
        return 3
    if price >= 1:
        return 4
    return 5


def _format_ist(bar_ts: str) -> str:
    """Convert ISO/pandas UTC timestamp string into readable IST (HH:MM IST · DD MMM)."""
    try:
        dt = datetime.fromisoformat(bar_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ist_dt = dt.astimezone(IST)
        return ist_dt.strftime("%H:%M IST · %d %b")
    except ValueError:
        return bar_ts


def build_trade_signal(
    symbol: str,
    timeframe: str,
    strategy_name: str,
    direction: str,
    bar_ts: str,
    entry: float,
    atr_val: float,
    stop_mult: float,
    snapshot: dict[str, Any],
    vol_ratio: float,
    max_margin_risk_pct: float = MAX_MARGIN_RISK_PCT,
    min_tp2_margin_gain_pct: float = MIN_TP2_MARGIN_GAIN_PCT,
    enforce_filters: bool = True,
) -> TradeSignal | None:
    """Build a manual scalp setup enforcing max-loss and min-margin-target guards."""
    regime = str(snapshot.get("regime", MarketRegime.RANGING.value))
    adx_val = snapshot.get("adx")
    atr_pct = (atr_val / entry) * 100.0 if entry > 0 else 0.0

    # Clamp raw stop distance to tight scalp bounds (0.45% - 4.0%)
    raw_stop_dist = atr_val * max(1.4, min(stop_mult, 2.8))
    stop_dist = max(entry * 0.0045, min(raw_stop_dist, entry * 0.04))
    stop_pct = (stop_dist / entry) * 100.0

    leverage = recommend_leverage(symbol, timeframe, regime, atr_pct, adx_val)
    margin_risk_pct = stop_pct * leverage

    # Step down leverage if stop risk exceeds the max margin risk guard
    if margin_risk_pct > max_margin_risk_pct and leverage == 10:
        leverage = 5
        margin_risk_pct = stop_pct * leverage

    # Reject setups whose stop loss is still wider than the allowed margin risk
    if enforce_filters and margin_risk_pct > max_margin_risk_pct:
        logger.debug(
            "Filtered out %s %s %s: margin risk %.1f%% > max %.1f%%",
            symbol, timeframe, direction, margin_risk_pct, max_margin_risk_pct,
        )
        return None

    liq_move = max(0.01, (1.0 / leverage) - MAINTENANCE_MARGIN_RATE)

    if direction == "LONG":
        sl = entry - stop_dist
        tp1 = entry + stop_dist * 1.5
        tp2 = entry + stop_dist * 2.5
        tp3 = entry + stop_dist * 3.5
        approx_liq = entry * (1.0 - liq_move)
        tp2_price_pct = ((tp2 - entry) / entry) * 100.0
    else:
        sl = entry + stop_dist
        tp1 = entry - stop_dist * 1.5
        tp2 = entry - stop_dist * 2.5
        tp3 = entry - stop_dist * 3.5
        approx_liq = entry * (1.0 + liq_move)
        tp2_price_pct = ((entry - tp2) / entry) * 100.0

    tp2_margin_gain_pct = tp2_price_pct * leverage
    if enforce_filters and tp2_margin_gain_pct < min_tp2_margin_gain_pct:
        logger.debug(
            "Filtered out %s %s %s: TP2 margin gain %.1f%% < min %.1f%%",
            symbol, timeframe, direction, tp2_margin_gain_pct, min_tp2_margin_gain_pct,
        )
        return None

    return TradeSignal(
        symbol=symbol,
        timeframe=timeframe,
        strategy=strategy_name,
        direction=direction,
        bar_ts=bar_ts,
        regime=regime,
        ema_alignment=str(snapshot.get("ema_alignment", "MIXED")),
        adx=float(adx_val) if adx_val is not None else None,
        atr_pct=round(atr_pct, 2),
        vol_ratio=round(vol_ratio, 2),
        leverage=leverage,
        entry=entry,
        stop_loss=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        stop_pct=round(stop_pct, 2),
        margin_risk_pct=round(margin_risk_pct, 1),
        tp2_margin_gain_pct=round(tp2_margin_gain_pct, 1),
        approx_liq_price=approx_liq,
    )


def format_signal_card(s: TradeSignal) -> str:
    """Format a clean, scannable iPhone Telegram card with IST time, Futures & Spot guide."""
    dec = _price_decimals(s.entry)
    emoji = "🟢" if s.direction == "LONG" else "🔴"
    spot_tag = "✅ Spot Buy OK" if s.direction == "LONG" else "⛔ Futures Only"
    sign = 1 if s.direction == "LONG" else -1
    tp1_pct = sign * ((s.tp1 - s.entry) / s.entry) * 100.0
    tp2_pct = sign * ((s.tp2 - s.entry) / s.entry) * 100.0
    tp3_pct = sign * ((s.tp3 - s.entry) / s.entry) * 100.0
    adx_str = f"{s.adx:.1f}" if s.adx is not None else "N/A"
    ist_str = _format_ist(s.bar_ts)

    return (
        f"{emoji} <b>{s.direction} · {s.symbol} · {s.timeframe} SCALP</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚡ <b>Futures:</b> {s.leverage}x Isolated  |  {spot_tag}\n"
        f"📊 <b>Regime:</b> {s.regime} ({s.ema_alignment})\n"
        f"📈 ADX <code>{adx_str}</code> · Vol <code>{s.vol_ratio:.2f}x</code> · ATR <code>{s.atr_pct:.2f}%</code>\n"
        f"🧠 <code>{s.strategy}</code>\n\n"
        f"🎯 <b>ENTRY</b>      <code>{s.entry:.{dec}f}</code>\n"
        f"🛑 <b>STOP LOSS</b>  <code>{s.stop_loss:.{dec}f}</code>\n"
        f"    └ -{s.stop_pct:.2f}% price  |  <b>-{s.margin_risk_pct:.1f}% margin</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 <b>TP1 (1.5R)</b> <code>{s.tp1:.{dec}f}</code>  (+{tp1_pct:.2f}% | +{tp1_pct * s.leverage:.1f}% m)\n"
        f"💎 <b>TP2 (2.5R)</b> <code>{s.tp2:.{dec}f}</code>  (+{tp2_pct:.2f}% | <b>+{s.tp2_margin_gain_pct:.1f}% m</b>)\n"
        f"🚀 <b>TP3 (3.5R)</b> <code>{s.tp3:.{dec}f}</code>  (+{tp3_pct:.2f}% | +{tp3_pct * s.leverage:.1f}% m)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚠️ Est. Liq ({s.leverage}x): <code>{s.approx_liq_price:.{dec}f}</code>\n"
        f"💡 <b>Plan:</b> Book 50% at TP1 → move SL to Entry\n"
        f"🕒 {ist_str}\n"
        f"<i>Signal only — verify chart &amp; risk before trading</i>"
    )


def format_market_summary(
    symbols: list[str],
    summary_rows: list[str],
    signal_count: int,
) -> str:
    """Format a compact, easy-to-read Market Scan Summary with IST timestamp."""
    ist_now = datetime.now(IST).strftime("%H:%M IST · %d %b")
    header = (
        f"📊 <b>SCALP SCAN · {len(symbols)} PAIRS (5m / 15m)</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🕒 {ist_now}  |  Setups found: <b>{signal_count}</b>\n"
        f"🛡 Guards: SL ≤ -{MAX_MARGIN_RISK_PCT:.0f}% m  ·  TP2 ≥ +{MIN_TP2_MARGIN_GAIN_PCT:.0f}% m\n\n"
    )
    body = "\n".join(summary_rows[:24])
    return header + body


def load_state(path: Path = STATE_FILE) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_state(state: dict[str, str], path: Path = STATE_FILE) -> None:
    if len(state) > 300:
        keys = list(state.keys())[-300:]
        state = {k: state[k] for k in keys}
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def send_telegram_alert(token: str, chat_id: str, text: str) -> bool:
    if not token or not chat_id:
        logger.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set; printing signal only.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={
                "chat_id": chat_id,
                "text": text[:4000],
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            logger.error("Telegram API HTTP %d: %s", resp.status_code, resp.text[:250])
            return False
        return True
    except requests.RequestException as exc:
        logger.error("Telegram send error: %s", exc)
        return False


def scan_market_once(
    symbols: list[str] = SIGNAL_SYMBOLS,
    timeframes: list[str] = SCALP_TIMEFRAMES,
    state_path: Path = STATE_FILE,
    send_telegram: bool = True,
    send_summary: bool = False,
    token: str = TELEGRAM_BOT_TOKEN,
    chat_id: str = TELEGRAM_CHAT_ID,
) -> list[TradeSignal]:
    """Scan all symbols & fast scalp timeframes on Binance public mainnet endpoints."""
    state = load_state(state_path)
    detector = MarketRegimeDetector()
    new_signals: list[TradeSignal] = []
    summary_rows: list[str] = []

    data_cache: dict[tuple[str, str], pd.DataFrame] = {}

    def get_klines(sym: str, tf: str) -> pd.DataFrame:
        key = (sym, tf)
        if key not in data_cache:
            days = LOOKBACK_DAYS.get(tf, 5)
            data_cache[key] = fetch_futures_klines(
                symbol=sym,
                interval=tf,
                days=days,
                base_url=PUBLIC_FAPI_URL,
                use_cache=False,
            )
            time.sleep(0.05)
        return data_cache[key]

    for symbol in symbols:
        symbol_bits: list[str] = []
        last_price: float | None = None

        for tf in timeframes:
            try:
                df = get_klines(symbol, tf)
            except Exception as exc:
                logger.warning("Failed to fetch %s %s: %s", symbol, tf, exc)
                continue

            if len(df) < 210:
                logger.warning("Insufficient candles for %s %s (%d < 210)", symbol, tf, len(df))
                continue

            htf_name = HTF_MAP.get(tf)
            htf_df = None
            if htf_name:
                try:
                    raw_htf = get_klines(symbol, htf_name)
                    htf_df = raw_htf.iloc[:-1].copy() if len(raw_htf) > 5 else None
                except Exception as exc:
                    logger.warning("HTF fetch warning for %s %s: %s", symbol, htf_name, exc)

            # Strictly closed candle for signal integrity
            closed_df = df.iloc[:-1].copy()
            snapshot = detector.snapshot(closed_df)
            bar_ts = str(closed_df["timestamp"].iloc[-1])
            entry = float(df["close"].iloc[-1])
            last_price = entry
            vol_sma = float(closed_df["volume"].iloc[-21:-1].mean())
            last_vol = float(closed_df["volume"].iloc[-1])
            vol_ratio = (last_vol / vol_sma) if vol_sma > 0 else 1.0

            reg = str(snapshot.get("regime", "RANGING"))
            reg_short = (
                "🟢UP" if reg == "TRENDING_UP"
                else ("🔴DN" if reg == "TRENDING_DOWN"
                      else ("⚡VOL" if reg == "HIGH_VOLATILITY" else "⚪RNG"))
            )
            symbol_bits.append(f"{tf}:{reg_short}({snapshot.get('adx')})")

            # High-conviction check before sending alert
            if not passes_conviction_filter(
                vol_ratio=vol_ratio,
                adx_val=snapshot.get("adx"),
                regime=reg,
            ):
                continue

            emitted_for_bar = False
            for strat_name in SCAN_STRATEGIES:
                if emitted_for_bar:
                    break
                strat = build_strategy(strat_name)
                sig_df = strat.generate_signals(closed_df, htf_df=htf_df)
                last = sig_df.iloc[-1]
                sig = int(last["signal"])
                if sig == 0:
                    continue

                dedupe_key = f"{symbol}:{tf}"
                if state.get(dedupe_key) == f"{bar_ts}:{sig}":
                    logger.info("Duplicate signal skipped for %s (%s)", dedupe_key, bar_ts)
                    emitted_for_bar = True
                    continue

                atr_val = float(last["atr"]) if pd.notna(last["atr"]) else entry * 0.01
                stop_mult = float(last["atr_stop_mult"])
                direction = "LONG" if sig == 1 else "SHORT"

                trade_sig = build_trade_signal(
                    symbol=symbol,
                    timeframe=tf,
                    strategy_name=strat_name,
                    direction=direction,
                    bar_ts=bar_ts,
                    entry=entry,
                    atr_val=atr_val,
                    stop_mult=stop_mult,
                    snapshot=snapshot,
                    vol_ratio=vol_ratio,
                    enforce_filters=True,
                )
                if trade_sig is None:
                    continue

                card = format_signal_card(trade_sig)
                logger.info(
                    "NEW SIGNAL: %s %s %s (%s) lev=%dx entry=%.4f sl=-%.1f%%m tp2=+%.1f%%m",
                    trade_sig.direction,
                    symbol,
                    tf,
                    strat_name,
                    trade_sig.leverage,
                    trade_sig.entry,
                    trade_sig.margin_risk_pct,
                    trade_sig.tp2_margin_gain_pct,
                )
                print("\n" + card + "\n")

                if send_telegram:
                    sent = send_telegram_alert(token, chat_id, card)
                    if sent:
                        state[dedupe_key] = f"{bar_ts}:{sig}"
                else:
                    state[dedupe_key] = f"{bar_ts}:{sig}"

                new_signals.append(trade_sig)
                emitted_for_bar = True

        if last_price is not None and symbol_bits:
            dec = _price_decimals(last_price)
            summary_rows.append(
                f"<b>{symbol.replace('USDT', '')}</b> <code>{last_price:.{dec}f}</code> · {' | '.join(symbol_bits)}"
            )

    save_state(state, state_path)

    if send_summary and summary_rows:
        msg = format_market_summary(symbols, summary_rows, len(new_signals))
        print("\n" + msg + "\n")
        if send_telegram:
            send_telegram_alert(token, chat_id, msg)

    logger.info(
        "Scan complete: %d new signal(s) across %d symbols x %d timeframes.",
        len(new_signals),
        len(symbols),
        len(timeframes),
    )
    return new_signals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Binance USDⓈ-M Futures & Spot Scalp Signal Scanner (5m / 15m)"
    )
    parser.add_argument("--symbols", nargs="+", default=SIGNAL_SYMBOLS)
    parser.add_argument("--timeframes", nargs="+", default=SCALP_TIMEFRAMES)
    parser.add_argument("--summary", action="store_true", help="Send compact market summary even if 0 signals")
    parser.add_argument("--no-telegram", action="store_true", help="Print signals to console without calling Telegram API")
    parser.add_argument("--state-file", type=Path, default=STATE_FILE)
    return parser.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    token = os.getenv("TELEGRAM_BOT_TOKEN", TELEGRAM_BOT_TOKEN).strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", TELEGRAM_CHAT_ID).strip()

    try:
        scan_market_once(
            symbols=args.symbols,
            timeframes=args.timeframes,
            state_path=args.state_file,
            send_telegram=not args.no_telegram,
            send_summary=args.summary,
            token=token,
            chat_id=chat_id,
        )
    except Exception as exc:
        logger.exception("Fatal signal_bot error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
