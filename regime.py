"""Market regime detector using ADX trend strength and ATR/realized volatility."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from indicators import adx, atr, ema, realized_volatility


class MarketRegime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"


@dataclass
class RegimeConfig:
    adx_period: int = 14
    atr_period: int = 14
    vol_period: int = 20
    vol_lookback: int = 100
    trend_adx_threshold: float = 25.0
    range_adx_threshold: float = 20.0
    high_vol_ratio: float = 2.2  # ATR% > 2.2x rolling median ATR%


class MarketRegimeDetector:
    """Classifies market bars into trending, ranging, or high-volatility regimes."""

    def __init__(self, config: RegimeConfig | None = None) -> None:
        self.config = config or RegimeConfig()

    def classify(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        adx_val, plus_di, minus_di = adx(df, cfg.adx_period)
        atr_val = atr(df, cfg.atr_period)
        atr_pct = atr_val / df["close"].replace(0.0, np.nan)
        atr_pct_med = atr_pct.rolling(
            window=cfg.vol_lookback, min_periods=max(20, cfg.vol_lookback // 5)
        ).median()
        vol_ratio = atr_pct / atr_pct_med.replace(0.0, np.nan)
        rvol = realized_volatility(df["close"], cfg.vol_period)

        ema20 = ema(df["close"], 20)
        ema50 = ema(df["close"], 50)
        ema200 = ema(df["close"], 200)

        regime = pd.Series(MarketRegime.RANGING.value, index=df.index, dtype="object")
        is_high_vol = vol_ratio > cfg.high_vol_ratio
        is_trend_up = (adx_val >= cfg.trend_adx_threshold) & (plus_di > minus_di)
        is_trend_down = (adx_val >= cfg.trend_adx_threshold) & (minus_di > plus_di)

        regime = np.where(is_trend_up, MarketRegime.TRENDING_UP.value, regime)
        regime = np.where(is_trend_down, MarketRegime.TRENDING_DOWN.value, regime)
        regime = np.where(is_high_vol, MarketRegime.HIGH_VOLATILITY.value, regime)

        return pd.DataFrame(
            {
                "regime": regime,
                "adx": adx_val,
                "plus_di": plus_di,
                "minus_di": minus_di,
                "atr": atr_val,
                "atr_pct": atr_pct,
                "vol_ratio": vol_ratio,
                "realized_vol": rvol,
                "ema20": ema20,
                "ema50": ema50,
                "ema200": ema200,
            },
            index=df.index,
        )

    def snapshot(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return latest regime & trend summary dictionary for live bot logging."""
        classified = self.classify(df)
        if classified.empty:
            return {"regime": MarketRegime.RANGING.value}
        last = classified.iloc[-1]
        close = float(df["close"].iloc[-1])
        e20, e50, e200 = last["ema20"], last["ema50"], last["ema200"]
        if pd.notna(e20) and pd.notna(e50) and pd.notna(e200):
            if e20 > e50 > e200:
                alignment = "BULLISH"
            elif e20 < e50 < e200:
                alignment = "BEARISH"
            else:
                alignment = "MIXED"
        else:
            alignment = "WARMING_UP"

        return {
            "regime": str(last["regime"]),
            "close": round(close, 4),
            "adx": round(float(last["adx"]), 2) if pd.notna(last["adx"]) else None,
            "plus_di": round(float(last["plus_di"]), 2) if pd.notna(last["plus_di"]) else None,
            "minus_di": round(float(last["minus_di"]), 2) if pd.notna(last["minus_di"]) else None,
            "atr_pct": round(float(last["atr_pct"]) * 100.0, 3) if pd.notna(last["atr_pct"]) else None,
            "vol_ratio": round(float(last["vol_ratio"]), 2) if pd.notna(last["vol_ratio"]) else None,
            "ema_alignment": alignment,
        }
