"""Four distinct USDⓈ-M Futures strategy families for backtesting and live execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from indicators import adx, atr, bollinger_bands, donchian_channel, ema, rsi, sma
from regime import MarketRegime, MarketRegimeDetector, RegimeConfig


def _timestamps_to_ns(ts_series: pd.Series) -> np.ndarray:
    """Normalize UTC timestamps to int64 nanoseconds across pandas ms/ns dtypes."""
    dt = pd.to_datetime(ts_series, utc=True)
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns").astype("int64").to_numpy()
    return dt.astype("int64").to_numpy()


def _align_htf_trend(df: pd.DataFrame, htf_df: pd.DataFrame | None, fast: int = 20, slow: int = 50) -> pd.Series:
    """Align higher-timeframe EMA trend bias onto df index without lookahead."""
    if htf_df is None or htf_df.empty or "timestamp" not in df.columns or "timestamp" not in htf_df.columns:
        return pd.Series(0, index=df.index, dtype="int8")

    htf = htf_df[["timestamp", "close"]].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").copy()
    htf["htf_ema_fast"] = ema(htf["close"], fast)
    htf["htf_ema_slow"] = ema(htf["close"], slow)
    htf["htf_bias"] = np.where(
        htf["htf_ema_fast"] > htf["htf_ema_slow"],
        1,
        np.where(htf["htf_ema_fast"] < htf["htf_ema_slow"], -1, 0),
    )
    # Shift by 1 closed HTF bar so execution TF only sees completed HTF candle
    htf["htf_bias"] = htf["htf_bias"].shift(1).fillna(0).astype("int8")
    htf["_ts"] = _timestamps_to_ns(htf["timestamp"])

    base = pd.DataFrame({"_ts": _timestamps_to_ns(df["timestamp"]), "_pos": np.arange(len(df))}).sort_values("_ts")
    merged = pd.merge_asof(base, htf[["_ts", "htf_bias"]], on="_ts", direction="backward")
    vals = merged.sort_values("_pos")["htf_bias"].fillna(0).to_numpy(dtype="int8")
    return pd.Series(vals, index=df.index, dtype="int8")


class BaseStrategy(ABC):
    name: str = "base"
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        self.params = {**self.default_params, **(params or {})}

    @abstractmethod
    def generate_signals(
        self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        """Return signal DataFrame aligned with df.index."""


class TrendFollowingStrategy(BaseStrategy):
    """Multi-timeframe EMA (20/50/200) + ADX trend filter + ATR trailing stop."""

    name = "trend_following"
    default_params: ClassVar[dict[str, Any]] = {
        "ema_fast": 20,
        "ema_mid": 50,
        "ema_slow": 200,
        "adx_period": 14,
        "adx_threshold": 22.0,
        "atr_period": 14,
        "atr_stop_mult": 2.5,
        "use_htf_filter": True,
    }

    def generate_signals(
        self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        p = self.params
        close = df["close"]
        e_fast = ema(close, int(p["ema_fast"]))
        e_mid = ema(close, int(p["ema_mid"]))
        e_slow = ema(close, int(p["ema_slow"]))
        adx_val, plus_di, minus_di = adx(df, int(p["adx_period"]))
        atr_val = atr(df, int(p["atr_period"]))

        htf_bias = (
            _align_htf_trend(df, htf_df, int(p["ema_fast"]), int(p["ema_mid"]))
            if p.get("use_htf_filter", True) and htf_df is not None
            else pd.Series(0, index=df.index, dtype="int8")
        )
        htf_ok_long = (htf_bias >= 0) if p.get("use_htf_filter", True) and htf_df is not None else True
        htf_ok_short = (htf_bias <= 0) if p.get("use_htf_filter", True) and htf_df is not None else True

        trend_strength = adx_val >= float(p["adx_threshold"])
        long_cond = (
            (e_fast > e_mid)
            & (e_mid > e_slow)
            & (close > e_fast)
            & (plus_di > minus_di)
            & trend_strength
            & htf_ok_long
        )
        short_cond = (
            (e_fast < e_mid)
            & (e_mid < e_slow)
            & (close < e_fast)
            & (minus_di > plus_di)
            & trend_strength
            & htf_ok_short
        )

        # Trigger on fresh alignment or cross into trend
        prev_long = long_cond.shift(1, fill_value=False)
        prev_short = short_cond.shift(1, fill_value=False)
        signal = np.where(long_cond & ~prev_long, 1, np.where(short_cond & ~prev_short, -1, 0))

        exit_long = (e_fast < e_mid) | (minus_di > plus_di)
        exit_short = (e_fast > e_mid) | (plus_di > minus_di)

        return pd.DataFrame(
            {
                "signal": signal,
                "exit_long": exit_long.fillna(False),
                "exit_short": exit_short.fillna(False),
                "atr": atr_val,
                "atr_stop_mult": float(p["atr_stop_mult"]),
                "entry_fee_type": "taker",
                "regime": np.where(
                    trend_strength,
                    np.where(plus_di > minus_di, MarketRegime.TRENDING_UP.value, MarketRegime.TRENDING_DOWN.value),
                    MarketRegime.RANGING.value,
                ),
            },
            index=df.index,
        )


class MeanReversionStrategy(BaseStrategy):
    """Bollinger Bands + RSI oversold/overbought reversal, active only in ranging ADX."""

    name = "mean_reversion"
    default_params: ClassVar[dict[str, Any]] = {
        "bb_period": 20,
        "bb_std": 2.0,
        "rsi_period": 14,
        "rsi_oversold": 32.0,
        "rsi_overbought": 68.0,
        "adx_period": 14,
        "adx_max": 22.0,
        "atr_period": 14,
        "atr_stop_mult": 2.0,
    }

    def generate_signals(
        self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        p = self.params
        close = df["close"]
        bb_upper, bb_mid, bb_lower, _ = bollinger_bands(
            close, int(p["bb_period"]), float(p["bb_std"])
        )
        rsi_val = rsi(close, int(p["rsi_period"]))
        adx_val, _, _ = adx(df, int(p["adx_period"]))
        atr_val = atr(df, int(p["atr_period"]))

        ranging = adx_val <= float(p["adx_max"])
        long_cond = ranging & (close <= bb_lower) & (rsi_val <= float(p["rsi_oversold"]))
        short_cond = ranging & (close >= bb_upper) & (rsi_val >= float(p["rsi_overbought"]))

        prev_long = long_cond.shift(1, fill_value=False)
        prev_short = short_cond.shift(1, fill_value=False)
        signal = np.where(long_cond & ~prev_long, 1, np.where(short_cond & ~prev_short, -1, 0))

        # Mean-reversion targets the middle Bollinger Band or opposite RSI extreme
        exit_long = (close >= bb_mid) | (rsi_val >= 60.0) | (adx_val > float(p["adx_max"]) + 8.0)
        exit_short = (close <= bb_mid) | (rsi_val <= 40.0) | (adx_val > float(p["adx_max"]) + 8.0)

        return pd.DataFrame(
            {
                "signal": signal,
                "exit_long": exit_long.fillna(False),
                "exit_short": exit_short.fillna(False),
                "atr": atr_val,
                "atr_stop_mult": float(p["atr_stop_mult"]),
                "entry_fee_type": "maker",
                "regime": np.where(ranging, MarketRegime.RANGING.value, "NON_RANGING"),
            },
            index=df.index,
        )


class BreakoutMomentumStrategy(BaseStrategy):
    """Donchian Channel breakout with volume confirmation and ATR trailing stop."""

    name = "breakout_momentum"
    default_params: ClassVar[dict[str, Any]] = {
        "donchian_period": 20,
        "exit_period": 10,
        "volume_period": 20,
        "volume_mult": 1.4,
        "atr_period": 14,
        "atr_stop_mult": 2.2,
    }

    def generate_signals(
        self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        p = self.params
        close = df["close"]
        dc_upper, dc_lower, _ = donchian_channel(df, int(p["donchian_period"]))
        exit_upper, exit_lower, _ = donchian_channel(df, int(p["exit_period"]))
        vol_sma = sma(df["volume"], int(p["volume_period"])).shift(1)
        atr_val = atr(df, int(p["atr_period"]))

        vol_confirm = df["volume"] > (vol_sma * float(p["volume_mult"]))
        long_cond = (close > dc_upper) & vol_confirm
        short_cond = (close < dc_lower) & vol_confirm

        prev_long = long_cond.shift(1, fill_value=False)
        prev_short = short_cond.shift(1, fill_value=False)
        signal = np.where(long_cond & ~prev_long, 1, np.where(short_cond & ~prev_short, -1, 0))

        exit_long = close < exit_lower
        exit_short = close > exit_upper

        return pd.DataFrame(
            {
                "signal": signal,
                "exit_long": exit_long.fillna(False),
                "exit_short": exit_short.fillna(False),
                "atr": atr_val,
                "atr_stop_mult": float(p["atr_stop_mult"]),
                "entry_fee_type": "taker",
                "regime": np.where(
                    close > dc_upper,
                    "BREAKOUT_UP",
                    np.where(close < dc_lower, "BREAKOUT_DOWN", "CONSOLIDATION"),
                ),
            },
            index=df.index,
        )


class RegimeAdaptiveHybridStrategy(BaseStrategy):
    """Switches between Trend-Following and Mean Reversion based on ADX & volatility regime."""

    name = "regime_adaptive_hybrid"
    default_params: ClassVar[dict[str, Any]] = {
        "ema_fast": 20,
        "ema_mid": 50,
        "ema_slow": 200,
        "adx_period": 14,
        "trend_adx_threshold": 24.0,
        "range_adx_threshold": 20.0,
        "high_vol_ratio": 2.3,
        "bb_period": 20,
        "bb_std": 2.0,
        "rsi_period": 14,
        "rsi_oversold": 32.0,
        "rsi_overbought": 68.0,
        "atr_period": 14,
        "trend_atr_stop_mult": 2.5,
        "mr_atr_stop_mult": 2.0,
        "use_htf_filter": True,
    }

    def generate_signals(
        self, df: pd.DataFrame, htf_df: pd.DataFrame | None = None
    ) -> pd.DataFrame:
        p = self.params
        detector = MarketRegimeDetector(
            RegimeConfig(
                adx_period=int(p["adx_period"]),
                atr_period=int(p["atr_period"]),
                trend_adx_threshold=float(p["trend_adx_threshold"]),
                range_adx_threshold=float(p["range_adx_threshold"]),
                high_vol_ratio=float(p["high_vol_ratio"]),
            )
        )
        reg_df = detector.classify(df)
        regime = reg_df["regime"]

        trend_sig = TrendFollowingStrategy(
            {
                "ema_fast": p["ema_fast"],
                "ema_mid": p["ema_mid"],
                "ema_slow": p["ema_slow"],
                "adx_period": p["adx_period"],
                "adx_threshold": p["trend_adx_threshold"],
                "atr_period": p["atr_period"],
                "atr_stop_mult": p["trend_atr_stop_mult"],
                "use_htf_filter": p.get("use_htf_filter", True),
            }
        ).generate_signals(df, htf_df)

        mr_sig = MeanReversionStrategy(
            {
                "bb_period": p["bb_period"],
                "bb_std": p["bb_std"],
                "rsi_period": p["rsi_period"],
                "rsi_oversold": p["rsi_oversold"],
                "rsi_overbought": p["rsi_overbought"],
                "adx_period": p["adx_period"],
                "adx_max": p["range_adx_threshold"],
                "atr_period": p["atr_period"],
                "atr_stop_mult": p["mr_atr_stop_mult"],
            }
        ).generate_signals(df, htf_df)

        is_trend = regime.isin([MarketRegime.TRENDING_UP.value, MarketRegime.TRENDING_DOWN.value])
        is_range = regime == MarketRegime.RANGING.value
        is_high_vol = regime == MarketRegime.HIGH_VOLATILITY.value

        signal = np.where(
            is_trend,
            trend_sig["signal"],
            np.where(is_range, mr_sig["signal"], 0),
        )
        exit_long = np.where(
            is_trend,
            trend_sig["exit_long"],
            np.where(is_range, mr_sig["exit_long"], is_high_vol),
        )
        exit_short = np.where(
            is_trend,
            trend_sig["exit_short"],
            np.where(is_range, mr_sig["exit_short"], is_high_vol),
        )
        atr_stop_mult = np.where(
            is_trend,
            float(p["trend_atr_stop_mult"]),
            float(p["mr_atr_stop_mult"]),
        )
        entry_fee_type = np.where(is_range, "maker", "taker")

        return pd.DataFrame(
            {
                "signal": signal.astype(int),
                "exit_long": pd.Series(exit_long, index=df.index).fillna(False).astype(bool),
                "exit_short": pd.Series(exit_short, index=df.index).fillna(False).astype(bool),
                "atr": reg_df["atr"],
                "atr_stop_mult": atr_stop_mult,
                "entry_fee_type": entry_fee_type,
                "regime": regime,
            },
            index=df.index,
        )


STRATEGY_REGISTRY: dict[str, type[BaseStrategy]] = {
    TrendFollowingStrategy.name: TrendFollowingStrategy,
    MeanReversionStrategy.name: MeanReversionStrategy,
    BreakoutMomentumStrategy.name: BreakoutMomentumStrategy,
    RegimeAdaptiveHybridStrategy.name: RegimeAdaptiveHybridStrategy,
}


def build_strategy(name: str, params: dict[str, Any] | None = None) -> BaseStrategy:
    """Instantiate a strategy by registered name."""
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name](params)


def get_parameter_grid(name: str) -> list[dict[str, Any]]:
    """Compact parameter grid for multi-strategy backtest evaluation."""
    if name == "trend_following":
        return [
            {"adx_threshold": 20.0, "atr_stop_mult": 2.2, "use_htf_filter": True},
            {"adx_threshold": 25.0, "atr_stop_mult": 2.5, "use_htf_filter": True},
            {"adx_threshold": 22.0, "atr_stop_mult": 3.0, "use_htf_filter": False},
        ]
    if name == "mean_reversion":
        return [
            {"bb_std": 2.0, "rsi_oversold": 30.0, "rsi_overbought": 70.0, "adx_max": 20.0},
            {"bb_std": 2.0, "rsi_oversold": 35.0, "rsi_overbought": 65.0, "adx_max": 24.0},
            {"bb_std": 2.2, "rsi_oversold": 30.0, "rsi_overbought": 70.0, "adx_max": 22.0},
        ]
    if name == "breakout_momentum":
        return [
            {"donchian_period": 20, "exit_period": 10, "volume_mult": 1.3, "atr_stop_mult": 2.0},
            {"donchian_period": 20, "exit_period": 10, "volume_mult": 1.6, "atr_stop_mult": 2.5},
            {"donchian_period": 30, "exit_period": 15, "volume_mult": 1.4, "atr_stop_mult": 2.5},
        ]
    if name == "regime_adaptive_hybrid":
        return [
            {"trend_adx_threshold": 24.0, "range_adx_threshold": 20.0, "trend_atr_stop_mult": 2.5, "mr_atr_stop_mult": 2.0},
            {"trend_adx_threshold": 22.0, "range_adx_threshold": 19.0, "trend_atr_stop_mult": 2.8, "mr_atr_stop_mult": 2.0},
            {"trend_adx_threshold": 26.0, "range_adx_threshold": 21.0, "trend_atr_stop_mult": 2.5, "mr_atr_stop_mult": 1.8},
        ]
    return [{}]
