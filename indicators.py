"""Vectorized technical indicators using pure NumPy and Pandas."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    return series.rolling(window=period, min_periods=period).mean()


def _wilder_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothed moving average (alpha = 1 / period)."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range series (vectorized np.fmax matches pandas skipna max semantics)."""
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.Series(np.fmax(np.fmax(tr1.to_numpy(float), tr2.to_numpy(float)), tr3.to_numpy(float)), index=df.index)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    tr = true_range(df)
    return _wilder_rma(tr, period)


def adx(df: pd.DataFrame, period: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Average Directional Index (ADX), +DI, and -DI."""
    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
    )

    atr_val = atr(df, period).replace(0.0, np.nan)
    plus_di = 100.0 * (_wilder_rma(plus_dm, period) / atr_val)
    minus_di = 100.0 * (_wilder_rma(minus_dm, period) / atr_val)

    di_sum = plus_di + minus_di
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan))
    # Leave leading warmup NaNs intact so Wilder's RMA is not biased toward 0;
    # only fill 0.0 when both DIs are computed and literally equal to 0 (flat market).
    dx = dx.where(di_sum != 0.0, 0.0)
    adx_val = _wilder_rma(dx, period)
    return adx_val, plus_di, minus_di


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing; handles 100/0/50 edge cases and warmup NaNs)."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = _wilder_rma(gain, period)
    avg_loss = _wilder_rma(loss, period)

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi_val = 100.0 - (100.0 / (1.0 + rs))
    # Pure rally (avg_loss == 0, avg_gain > 0) -> 100.0; flat (both == 0) -> 50.0; warmup stays NaN
    rsi_val = rsi_val.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi_val = rsi_val.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi_val.where(series.notna() & avg_gain.notna() & avg_loss.notna(), np.nan)


def bollinger_bands(
    series: pd.Series, period: int = 20, std_dev: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands using population std (ddof=0, matching TradingView/TA-Lib)."""
    mid = sma(series, period)
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    bandwidth = (upper - lower) / mid.replace(0.0, np.nan)
    return upper, mid, lower, bandwidth


def donchian_channel(
    df: pd.DataFrame, period: int = 20
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Donchian Channel shifted by 1 bar to prevent lookahead bias."""
    upper = df["high"].rolling(window=period, min_periods=period).max().shift(1)
    lower = df["low"].rolling(window=period, min_periods=period).min().shift(1)
    mid = (upper + lower) / 2.0
    return upper, lower, mid


def realized_volatility(series: pd.Series, period: int = 20) -> pd.Series:
    """Rolling population std dev of log returns (guarded against non-positive prices)."""
    pos = series.where(series > 0.0, np.nan)
    log_ret = np.log(pos / pos.shift(1))
    return log_ret.rolling(window=period, min_periods=period).std(ddof=0)


def rolling_vwap(df: pd.DataFrame, period: int = 24) -> pd.Series:
    """Rolling Volume-Weighted Average Price (typical price weighted by volume)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    vol_sum = df["volume"].rolling(window=period, min_periods=min(6, period)).sum()
    return pv.rolling(window=period, min_periods=min(6, period)).sum() / vol_sum.replace(0.0, np.nan)


def kaufman_er(series: pd.Series, period: int = 14) -> pd.Series:
    """Kaufman Efficiency Ratio in [0, 1]: 1 = pure trend, 0 = pure chop."""
    direction = (series - series.shift(period)).abs()
    volatility = series.diff().abs().rolling(window=period, min_periods=period).sum()
    return (direction / volatility.replace(0.0, np.nan)).clip(0.0, 1.0).fillna(0.0)


def taker_buy_delta(df: pd.DataFrame) -> pd.Series:
    """Normalized aggressive orderflow delta in [-1, +1] from Binance taker_buy_base."""
    if "taker_buy_base" not in df.columns:
        return pd.Series(0.0, index=df.index, dtype=float)
    vol = pd.to_numeric(df["volume"], errors="coerce").replace(0.0, np.nan)
    tb = pd.to_numeric(df["taker_buy_base"], errors="coerce")
    ratio = (tb / vol).clip(0.0, 1.0)
    return ((2.0 * ratio) - 1.0).fillna(0.0)

