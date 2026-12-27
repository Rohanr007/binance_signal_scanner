"""5-year native Binance USDⓈ-M Futures Data Lake (Binance Vision + Apache Parquet).

Ingests compressed monthly/daily kline archives (`15m`, `1h`, `4h`) and monthly
8h fundingRate archives directly from `https://data.binance.vision`, cleans and
gap-checks timestamps, gracefully skips pre-listing HTTP 404s for younger altcoins,
and stores zstd-compressed Apache Parquet files with atomic incremental sync.

Also derives exact `30m` OHLCV + taker-buy orderflow candles losslessly from `15m`
Parquet files so the scanner and trainer share the same native Futures source.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import random
import threading
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

from config import BASE_DIR, PUBLIC_FAPI_URL, SIGNAL_SYMBOLS, TIMEFRAME_TO_MS
from data_fetcher import WEIGHT_TRACKER
from logger_setup import setup_logger
from market_access import DENIAL_STATUSES

logger = logging.getLogger("binance_futures_bot.data_lake")

VISION_BASE_URL = "https://data.binance.vision/data/futures/um"
SPOT_VISION_BASE_URL = "https://data.binance.vision/data/spot"
SPOT_REST_API_URL = "https://data-api.binance.vision"
DEFAULT_LAKE_DIR = BASE_DIR / "data_lake"
LAKE_TIMEFRAMES: tuple[str, ...] = ("15m", "1h", "4h")
METRICS_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)

KLINE_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
)
FUNDING_COLUMNS: tuple[str, ...] = (
    "calc_time",
    "funding_interval_hours",
    "last_funding_rate",
)

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_BLOCKED_LOCK = threading.Lock()
_BLOCKED_REST_HOSTS: set[str] = set()


def _to_utc_timestamp(raw: pd.Series) -> pd.Series:
    """Convert epoch ms (or µs) Series safely to UTC datetime64[ns, UTC]."""
    nums = pd.to_numeric(raw, errors="coerce")
    if nums.dropna().empty:
        return pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    # Binance archives occasionally emit microseconds (>= 1e14) vs milliseconds (~1.7e12)
    median_abs = float(nums.dropna().abs().median())
    unit = "us" if median_abs >= 1e14 else "ms"
    dt = pd.to_datetime(nums, unit=unit, utc=True, errors="coerce")
    if hasattr(dt.dt, "as_unit"):
        return dt.dt.as_unit("ns")
    return dt


def _iter_months(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[tuple[int, int]]:
    """Return inclusive chronological list of (year, month) tuples."""
    y, m = start_ym
    end_y, end_m = end_ym
    out: list[tuple[int, int]] = []
    while (y, m) <= (end_y, end_m):
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def _iter_days(start_d: date, end_d: date) -> list[date]:
    """Return inclusive chronological list of date objects."""
    if start_d > end_d:
        return []
    out: list[date] = []
    cur = start_d
    while cur <= end_d:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _shift_months(d: date, months_delta: int) -> tuple[int, int]:
    total = (d.year * 12 + (d.month - 1)) + months_delta
    return total // 12, (total % 12) + 1


def _has_csv_header(first_line: str) -> bool:
    tok = first_line.split(",", 1)[0].strip().lstrip("-+")
    return not tok.isdigit()


def parse_vision_kline_zip(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a Binance Vision monthly/daily kline zip into a clean DataFrame."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pd.DataFrame(columns=list(KLINE_COLUMNS))
        with zf.open(csv_names[0]) as fh:
            content = fh.read().decode("utf-8", errors="ignore")
    if not content.strip():
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    first_line = content.splitlines()[0]
    header = 0 if _has_csv_header(first_line) else None
    raw_df = pd.read_csv(
        io.StringIO(content),
        header=header,
        usecols=list(range(10)),
        low_memory=False,
    )
    if raw_df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    raw_df.columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
    ]
    out = pd.DataFrame(
        {
            "timestamp": _to_utc_timestamp(raw_df["open_time"]),
            "open": pd.to_numeric(raw_df["open"], errors="coerce").astype("float64"),
            "high": pd.to_numeric(raw_df["high"], errors="coerce").astype("float64"),
            "low": pd.to_numeric(raw_df["low"], errors="coerce").astype("float64"),
            "close": pd.to_numeric(raw_df["close"], errors="coerce").astype("float64"),
            "volume": pd.to_numeric(raw_df["volume"], errors="coerce").astype("float64"),
            "quote_volume": pd.to_numeric(raw_df["quote_volume"], errors="coerce").fillna(0.0).astype("float64"),
            "trades": pd.to_numeric(raw_df["trades"], errors="coerce").fillna(0.0).astype("float64"),
            "taker_buy_base": pd.to_numeric(raw_df["taker_buy_base"], errors="coerce").fillna(0.0).astype("float64"),
        }
    )
    return out


def parse_vision_funding_zip(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a Binance Vision monthly fundingRate zip into a clean DataFrame."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pd.DataFrame(columns=list(FUNDING_COLUMNS))
        with zf.open(csv_names[0]) as fh:
            content = fh.read().decode("utf-8", errors="ignore")
    if not content.strip():
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    first_line = content.splitlines()[0]
    header = 0 if _has_csv_header(first_line) else None
    raw_df = pd.read_csv(io.StringIO(content), header=header, low_memory=False)
    if raw_df.empty or raw_df.shape[1] < 2:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    if header == 0:
        cols = [str(c).strip().lower() for c in raw_df.columns]
        raw_df.columns = cols
        calc_col = raw_df["calc_time"] if "calc_time" in raw_df.columns else raw_df.iloc[:, 0]
        interval_col = (
            raw_df["funding_interval_hours"]
            if "funding_interval_hours" in raw_df.columns
            else pd.Series(8.0, index=raw_df.index)
        )
        rate_col = (
            raw_df["last_funding_rate"]
            if "last_funding_rate" in raw_df.columns
            else raw_df.iloc[:, -1]
        )
    else:
        calc_col = raw_df.iloc[:, 0]
        if raw_df.shape[1] >= 3:
            interval_col = raw_df.iloc[:, 1]
            rate_col = raw_df.iloc[:, 2]
        else:
            interval_col = pd.Series(8.0, index=raw_df.index)
            rate_col = raw_df.iloc[:, 1]
    out = pd.DataFrame(
        {
            "calc_time": _to_utc_timestamp(calc_col),
            "funding_interval_hours": pd.to_numeric(interval_col, errors="coerce").fillna(8.0).astype("float64"),
            "last_funding_rate": pd.to_numeric(rate_col, errors="coerce").astype("float64"),
        }
    )
    return out


def parse_vision_metrics_zip(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a Binance Vision daily futures/um metrics zip (5m OI, top-trader L/S, taker vol)."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return pd.DataFrame(columns=list(METRICS_COLUMNS))
        with zf.open(csv_names[0]) as fh:
            content = fh.read().decode("utf-8", errors="ignore")
    if not content.strip():
        return pd.DataFrame(columns=list(METRICS_COLUMNS))
    raw_df = pd.read_csv(io.StringIO(content), low_memory=False)
    if raw_df.empty or "create_time" not in raw_df.columns:
        return pd.DataFrame(columns=list(METRICS_COLUMNS))
    ts = pd.to_datetime(raw_df["create_time"], utc=True, errors="coerce")
    if hasattr(ts.dt, "as_unit"):
        ts = ts.dt.as_unit("ns")
    out = pd.DataFrame({"timestamp": ts})
    for col in METRICS_COLUMNS[1:]:
        out[col] = pd.to_numeric(raw_df.get(col), errors="coerce").astype("float64")
    # Downsample 5m metrics to 1h (last observation inside each hour) to stay lightweight & aligned
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
    out = out.resample("1h", label="left", closed="left").last().dropna(how="all").reset_index()
    return out[list(METRICS_COLUMNS)]


def clean_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=list(METRICS_COLUMNS))
    out = df[list(METRICS_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if hasattr(out["timestamp"].dt, "as_unit"):
        out["timestamp"] = out["timestamp"].dt.as_unit("ns")
    out = out.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def clean_klines_df(df: pd.DataFrame, timeframe: str, now_ms: int | None = None) -> pd.DataFrame:
    """Validate, drop unclosed/corrupt rows, deduplicate, and sort ascending."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    out = df[list(KLINE_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    if hasattr(out["timestamp"].dt, "as_unit"):
        out["timestamp"] = out["timestamp"].dt.as_unit("ns")
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    valid = (
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out["low"])
        & (out["volume"] >= 0)
    )
    out = out[valid]
    if now_ms is not None and timeframe in TIMEFRAME_TO_MS:
        tf_ms = TIMEFRAME_TO_MS[timeframe]
        open_ms = (out["timestamp"].astype("int64") // 1_000_000)
        out = out[(open_ms + tf_ms) <= now_ms]
    out = out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return out


def clean_funding_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, deduplicate, and sort historical funding rates ascending."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(FUNDING_COLUMNS))
    out = df[list(FUNDING_COLUMNS)].copy()
    out["calc_time"] = pd.to_datetime(out["calc_time"], utc=True, errors="coerce")
    if hasattr(out["calc_time"].dt, "as_unit"):
        out["calc_time"] = out["calc_time"].dt.as_unit("ns")
    out = out.dropna(subset=["calc_time", "last_funding_rate"])
    out = out[np.isfinite(out["last_funding_rate"])]
    out = out.drop_duplicates(subset=["calc_time"], keep="last").sort_values("calc_time").reset_index(drop=True)
    return out


def compute_kline_gaps(df: pd.DataFrame, timeframe: str) -> tuple[int, float]:
    """Return (missing_bars_count, max_gap_hours) across consecutive candle timestamps."""
    if df is None or len(df) < 2 or timeframe not in TIMEFRAME_TO_MS:
        return 0, 0.0
    tf_ms = TIMEFRAME_TO_MS[timeframe]
    ts = pd.to_datetime(df["timestamp"], utc=True)
    if hasattr(ts.dt, "as_unit"):
        ts = ts.dt.as_unit("ns")
    ts_ms = (ts.astype("int64") // 1_000_000).to_numpy()
    diffs = np.diff(np.sort(ts_ms))
    missing = np.maximum(0, (diffs // tf_ms) - 1)
    max_gap_h = float(diffs.max() / 3_600_000.0) if len(diffs) > 0 else 0.0
    return int(missing.sum()), round(max_gap_h, 2)


def resample_klines(df_15m: pd.DataFrame, target_tf: str = "30m") -> pd.DataFrame:
    """Losslessly derive `30m` (or `1h`/`4h`) OHLCV + taker_buy_base from `15m` klines."""
    if df_15m is None or df_15m.empty:
        return pd.DataFrame(columns=list(KLINE_COLUMNS))
    rule_map = {"30m": ("30min", 2), "1h": ("1h", 4), "4h": ("4h", 16)}
    if target_tf not in rule_map:
        raise ValueError(f"Unsupported resample target: {target_tf}")
    rule, min_bars = rule_map[target_tf]
    indexed = df_15m.sort_values("timestamp").set_index("timestamp")
    counts = indexed["close"].resample(rule, label="left", closed="left").count()
    agg = indexed.resample(rule, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "quote_volume": "sum",
            "trades": "sum",
            "taker_buy_base": "sum",
        }
    )
    agg = agg[counts >= min_bars].dropna(subset=["open", "high", "low", "close"]).reset_index()
    return agg[list(KLINE_COLUMNS)].reset_index(drop=True)


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Atomically write a zstd-compressed Apache Parquet file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, engine="pyarrow", compression="zstd", compression_level=6, index=False)
    os.replace(tmp_path, path)


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    """Atomically write JSON metadata file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


@dataclass
class SyncStats:
    symbols_synced: int = 0
    total_candles: int = 0
    total_funding_rows: int = 0
    new_candles: int = 0
    new_funding_rows: int = 0
    total_gaps: int = 0
    http_404_skipped: int = 0
    http_errors: int = 0
    date_min: str | None = None
    date_max: str | None = None


class BinanceVisionDataLake:
    """Async bulk + incremental 5-year Binance Vision Parquet data lake (Spot or Futures)."""

    def __init__(
        self,
        lake_dir: Path = DEFAULT_LAKE_DIR,
        symbols: list[str] | tuple[str, ...] = SIGNAL_SYMBOLS,
        timeframes: tuple[str, ...] = LAKE_TIMEFRAMES,
        lookback_years: int = 5,
        concurrency: int = 24,
        use_rest_tail: bool = True,
        vision_base_url: str | None = None,
        rest_base_url: str | None = None,
        market: str = "futures",
        backfill: bool = False,
    ) -> None:
        self.market = market.lower()
        if self.market not in ("futures", "spot"):
            raise ValueError(f"Unsupported market '{market}' (expected 'futures' or 'spot')")
        self.lake_dir = Path(lake_dir)
        self.klines_dir = self.lake_dir / ("spot_klines" if self.market == "spot" else "klines")
        self.funding_dir = self.lake_dir / "funding"
        self.metrics_dir = self.lake_dir / "metrics"
        self.manifest_path = self.lake_dir / ("spot_manifest.json" if self.market == "spot" else "manifest.json")
        self.symbols = [s.upper() for s in symbols]
        self.timeframes = tuple(timeframes)
        self.lookback_years = max(1, int(lookback_years))
        self.backfill = bool(backfill)
        self.concurrency = max(1, int(concurrency))
        self.use_rest_tail = bool(use_rest_tail)
        default_vis = SPOT_VISION_BASE_URL if self.market == "spot" else VISION_BASE_URL
        default_rest = SPOT_REST_API_URL if self.market == "spot" else PUBLIC_FAPI_URL
        self.vision_base_url = (vision_base_url or default_vis).rstrip("/")
        self.rest_base_url = (rest_base_url or default_rest).rstrip("/")

    def kline_path(self, symbol: str, timeframe: str) -> Path:
        return self.klines_dir / f"{symbol.upper()}_{timeframe}.parquet"

    def funding_path(self, symbol: str) -> Path:
        return self.funding_dir / f"{symbol.upper()}.parquet"

    def metrics_path(self, symbol: str) -> Path:
        return self.metrics_dir / f"{symbol.upper()}.parquet"

    def load_klines(self, symbol: str, timeframe: str) -> pd.DataFrame | None:
        """Load cleaned Parquet klines (deriving `30m` losslessly from `15m`)."""
        sym = symbol.upper()
        if timeframe == "30m":
            df_15m = self.load_klines(sym, "15m")
            return resample_klines(df_15m, "30m") if df_15m is not None and not df_15m.empty else None
        path = self.kline_path(sym, timeframe)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            return clean_klines_df(df, timeframe)
        except Exception as exc:
            logger.warning("Failed reading %s: %s", path, exc)
            return None

    def load_funding(self, symbol: str) -> pd.DataFrame | None:
        path = self.funding_path(symbol.upper())
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            return clean_funding_df(df)
        except Exception as exc:
            logger.warning("Failed reading %s: %s", path, exc)
            return None

    def load_metrics(self, symbol: str) -> pd.DataFrame | None:
        path = self.metrics_path(symbol.upper())
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path, engine="pyarrow")
            return clean_metrics_df(df)
        except Exception as exc:
            logger.warning("Failed reading %s: %s", path, exc)
            return None

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    async def _fetch_bytes(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        url: str,
        stats: SyncStats,
        retries: int = 3,
    ) -> bytes | None:
        for attempt in range(retries):
            try:
                async with sem, session.get(url) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    if resp.status == 404:
                        stats.http_404_skipped += 1
                        return None
                    if resp.status in _RETRYABLE_STATUS and attempt + 1 < retries:
                        backoff = (0.4 * (2 ** attempt)) + random.uniform(0.05, 0.35)
                        await asyncio.sleep(backoff)
                        continue
                    stats.http_errors += 1
                    logger.debug("Vision HTTP %s for %s", resp.status, url)
                    return None
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt + 1 < retries:
                    await asyncio.sleep((0.4 * (2 ** attempt)) + random.uniform(0.05, 0.35))
                    continue
                stats.http_errors += 1
                logger.debug("Vision fetch failed for %s: %s", url, exc)
                return None
        return None

    async def _fetch_rest_klines_tail(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        symbol: str,
        timeframe: str,
        start_ms: int,
        now_ms: int,
    ) -> pd.DataFrame:
        with _BLOCKED_LOCK:
            blocked = self.rest_base_url in _BLOCKED_REST_HOSTS
        if blocked or not self.use_rest_tail or (
            self.market == "futures" and os.getenv("GITHUB_ACTIONS", "").lower() == "true"
        ):
            return pd.DataFrame(columns=list(KLINE_COLUMNS))
        tf_ms = TIMEFRAME_TO_MS[timeframe]
        cursor = start_ms
        chunks: list[list[Any]] = []
        is_spot = self.market == "spot"
        page_limit = 1000 if is_spot else 1500
        path_ep = "/api/v3/klines" if is_spot else "/fapi/v1/klines"
        for _ in range(15):
            if cursor + tf_ms > now_ms:
                break
            url = f"{self.rest_base_url}{path_ep}?symbol={symbol}&interval={timeframe}&startTime={cursor}&limit={page_limit}"
            try:
                async with sem, session.get(url, timeout=aiohttp.ClientTimeout(total=8), allow_redirects=False) as resp:
                    WEIGHT_TRACKER.record(resp.headers)
                    if resp.status in DENIAL_STATUSES:
                        with _BLOCKED_LOCK:
                            _BLOCKED_REST_HOSTS.add(self.rest_base_url)
                        break
                    if resp.status != 200:
                        break
                    rows = await resp.json()
                    if not isinstance(rows, list) or not rows:
                        break
                    chunks.extend(rows)
                    last_open = int(rows[-1][0])
                    if last_open <= cursor or len(rows) < page_limit:
                        break
                    cursor = last_open + tf_ms
            except Exception:
                break
        if not chunks:
            return pd.DataFrame(columns=list(KLINE_COLUMNS))
        raw = pd.DataFrame(chunks).iloc[:, :10]
        raw.columns = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base",
        ]
        return pd.DataFrame(
            {
                "timestamp": _to_utc_timestamp(raw["open_time"]),
                "open": pd.to_numeric(raw["open"], errors="coerce").astype("float64"),
                "high": pd.to_numeric(raw["high"], errors="coerce").astype("float64"),
                "low": pd.to_numeric(raw["low"], errors="coerce").astype("float64"),
                "close": pd.to_numeric(raw["close"], errors="coerce").astype("float64"),
                "volume": pd.to_numeric(raw["volume"], errors="coerce").astype("float64"),
                "quote_volume": pd.to_numeric(raw["quote_volume"], errors="coerce").fillna(0.0).astype("float64"),
                "trades": pd.to_numeric(raw["trades"], errors="coerce").fillna(0.0).astype("float64"),
                "taker_buy_base": pd.to_numeric(raw["taker_buy_base"], errors="coerce").fillna(0.0).astype("float64"),
            }
        )

    async def _fetch_rest_funding_tail(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        symbol: str,
        start_ms: int,
    ) -> pd.DataFrame:
        with _BLOCKED_LOCK:
            blocked = PUBLIC_FAPI_URL in _BLOCKED_REST_HOSTS
        if blocked or not self.use_rest_tail or os.getenv("GITHUB_ACTIONS", "").lower() == "true":
            return pd.DataFrame(columns=list(FUNDING_COLUMNS))
        url = f"{PUBLIC_FAPI_URL}/fapi/v1/fundingRate?symbol={symbol}&startTime={start_ms}&limit=1000"
        try:
            async with sem, session.get(url, timeout=aiohttp.ClientTimeout(total=8), allow_redirects=False) as resp:
                WEIGHT_TRACKER.record(resp.headers)
                if resp.status in DENIAL_STATUSES:
                    with _BLOCKED_LOCK:
                        _BLOCKED_REST_HOSTS.add(PUBLIC_FAPI_URL)
                    return pd.DataFrame(columns=list(FUNDING_COLUMNS))
                if resp.status != 200:
                    return pd.DataFrame(columns=list(FUNDING_COLUMNS))
                rows = await resp.json()
        except Exception:
            return pd.DataFrame(columns=list(FUNDING_COLUMNS))
        if not isinstance(rows, list) or not rows:
            return pd.DataFrame(columns=list(FUNDING_COLUMNS))
        raw = pd.DataFrame(rows)
        return pd.DataFrame(
            {
                "calc_time": _to_utc_timestamp(raw["fundingTime"]),
                "funding_interval_hours": 8.0,
                "last_funding_rate": pd.to_numeric(raw["fundingRate"], errors="coerce").astype("float64"),
            }
        )

    def _plan_kline_urls(
        self,
        symbol: str,
        timeframe: str,
        existing_last_ts: pd.Timestamp | None,
        now_utc: datetime,
    ) -> tuple[list[str], list[str]]:
        """Return (monthly_urls, daily_urls) for bulk or incremental sync."""
        today = now_utc.date()
        prev_month_end = _shift_months(today, -1)
        cur_month_start = date(today.year, today.month, 1)
        yesterday = today - timedelta(days=1)

        if existing_last_ts is not None:
            last_dt = existing_last_ts.to_pydatetime().astimezone(timezone.utc)
            last_d = last_dt.date()
            start_ym = (last_d.year, last_d.month)
            daily_start = max(cur_month_start, last_d)
        else:
            start_ym = _shift_months(today, -(self.lookback_years * 12))
            daily_start = cur_month_start

        if self.backfill:
            # Explicit full-range repair/backfill, including gaps before the cache begins.
            start_ym = _shift_months(today, -(self.lookback_years * 12))
            daily_start = cur_month_start
        start_ym = max(start_ym, (2017, 7) if self.market == "spot" else (2019, 9))
        monthly_urls = [
            f"{self.vision_base_url}/monthly/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{y:04d}-{m:02d}.zip"
            for y, m in _iter_months(start_ym, prev_month_end)
        ]
        daily_urls = [
            f"{self.vision_base_url}/daily/klines/{symbol}/{timeframe}/{symbol}-{timeframe}-{d.isoformat()}.zip"
            for d in _iter_days(daily_start, yesterday)
        ]
        return monthly_urls, daily_urls

    def _plan_funding_urls(
        self,
        symbol: str,
        existing_last_ts: pd.Timestamp | None,
        now_utc: datetime,
    ) -> list[str]:
        today = now_utc.date()
        prev_month_end = _shift_months(today, -1)
        if existing_last_ts is not None:
            last_d = existing_last_ts.to_pydatetime().astimezone(timezone.utc).date()
            start_ym = (last_d.year, last_d.month)
        else:
            start_ym = _shift_months(today, -(self.lookback_years * 12))
        if self.backfill:
            start_ym = _shift_months(today, -(self.lookback_years * 12))
        start_ym = max(start_ym, (2019, 9))
        funding_base = VISION_BASE_URL if "data.binance.vision" in self.vision_base_url else self.vision_base_url
        return [
            f"{funding_base}/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{y:04d}-{m:02d}.zip"
            for y, m in _iter_months(start_ym, prev_month_end)
        ]

    async def _sync_symbol_timeframe(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        symbol: str,
        timeframe: str,
        now_utc: datetime,
        stats: SyncStats,
    ) -> dict[str, Any]:
        path = self.kline_path(symbol, timeframe)
        existing = self.load_klines(symbol, timeframe)
        existing_rows = len(existing) if existing is not None else 0
        existing_last_ts = existing["timestamp"].iloc[-1] if existing is not None and not existing.empty else None
        now_ms = int(now_utc.timestamp() * 1000)

        monthly_urls, daily_urls = self._plan_kline_urls(symbol, timeframe, existing_last_ts, now_utc)
        all_urls = monthly_urls + daily_urls

        frames: list[pd.DataFrame] = []
        if existing is not None and not existing.empty:
            frames.append(existing)

        if all_urls:
            payloads = await asyncio.gather(
                *(self._fetch_bytes(session, sem, u, stats) for u in all_urls)
            )
            for raw in payloads:
                if not raw:
                    continue
                try:
                    parsed = parse_vision_kline_zip(raw)
                    if not parsed.empty:
                        frames.append(parsed)
                except Exception as exc:
                    stats.http_errors += 1
                    logger.warning("Corrupt zip for %s %s: %s", symbol, timeframe, exc)

        # Optional REST tail from last closed bar up to now (gracefully skipped if 418/451)
        if self.use_rest_tail:
            tf_ms = TIMEFRAME_TO_MS[timeframe]
            if frames:
                tail_candidates = [
                    int(f["timestamp"].max().value // 1_000_000)
                    for f in frames
                    if not f.empty and f["timestamp"].notna().any()
                ]
                start_ms = (max(tail_candidates) + tf_ms) if tail_candidates else int(
                    (now_utc - timedelta(days=3)).timestamp() * 1000
                )
            else:
                start_ms = int((now_utc - timedelta(days=3)).timestamp() * 1000)
            if start_ms + tf_ms <= now_ms:
                tail_df = await self._fetch_rest_klines_tail(session, sem, symbol, timeframe, start_ms, now_ms)
                if not tail_df.empty:
                    frames.append(tail_df)

        merged = clean_klines_df(pd.concat(frames, ignore_index=True), timeframe, now_ms=now_ms) if frames else pd.DataFrame(columns=list(KLINE_COLUMNS))
        if not merged.empty:
            atomic_write_parquet(merged, path)
            gaps, max_gap_h = compute_kline_gaps(merged, timeframe)
            new_rows = max(0, len(merged) - existing_rows)
            stats.total_candles += len(merged)
            stats.new_candles += new_rows
            stats.total_gaps += gaps
            return {
                "rows": int(len(merged)),
                "new_rows": int(new_rows),
                "min_ts": merged["timestamp"].iloc[0].isoformat(),
                "max_ts": merged["timestamp"].iloc[-1].isoformat(),
                "gaps": int(gaps),
                "max_gap_hours": float(max_gap_h),
            }
        return {"rows": 0, "new_rows": 0, "min_ts": None, "max_ts": None, "gaps": 0, "max_gap_hours": 0.0}

    async def _sync_symbol_funding(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        symbol: str,
        now_utc: datetime,
        stats: SyncStats,
    ) -> dict[str, Any]:
        path = self.funding_path(symbol)
        existing = self.load_funding(symbol)
        existing_rows = len(existing) if existing is not None else 0
        existing_last_ts = existing["calc_time"].iloc[-1] if existing is not None and not existing.empty else None

        urls = self._plan_funding_urls(symbol, existing_last_ts, now_utc)
        frames: list[pd.DataFrame] = []
        if existing is not None and not existing.empty:
            frames.append(existing)

        if urls:
            payloads = await asyncio.gather(*(self._fetch_bytes(session, sem, u, stats) for u in urls))
            for raw in payloads:
                if not raw:
                    continue
                try:
                    parsed = parse_vision_funding_zip(raw)
                    if not parsed.empty:
                        frames.append(parsed)
                except Exception as exc:
                    stats.http_errors += 1
                    logger.warning("Corrupt funding zip for %s: %s", symbol, exc)

        # Vision has no daily fundingRate zips -> pull current month tail from REST if reachable
        if self.use_rest_tail:
            cur_month_start = datetime(now_utc.year, now_utc.month, 1, tzinfo=timezone.utc)
            if existing_last_ts is not None:
                start_ms = max(int(cur_month_start.timestamp() * 1000), int(existing_last_ts.value // 1_000_000) + 1)
            else:
                start_ms = int(cur_month_start.timestamp() * 1000)
            tail = await self._fetch_rest_funding_tail(session, sem, symbol, start_ms)
            if not tail.empty:
                frames.append(tail)

        merged = clean_funding_df(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame(columns=list(FUNDING_COLUMNS))
        if not merged.empty:
            atomic_write_parquet(merged, path)
            new_rows = max(0, len(merged) - existing_rows)
            stats.total_funding_rows += len(merged)
            stats.new_funding_rows += new_rows
            return {
                "rows": int(len(merged)),
                "new_rows": int(new_rows),
                "min_ts": merged["calc_time"].iloc[0].isoformat(),
                "max_ts": merged["calc_time"].iloc[-1].isoformat(),
            }
        return {"rows": 0, "new_rows": 0, "min_ts": None, "max_ts": None}

    async def sync_async(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Run bulk/incremental async sync across all configured symbols & timeframes."""
        now_dt = now_utc or datetime.now(timezone.utc)
        stats = SyncStats()
        entries: dict[str, dict[str, Any]] = {}

        connector = aiohttp.TCPConnector(limit=self.concurrency, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(total=25)
        sem = asyncio.Semaphore(self.concurrency)

        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            for sym in self.symbols:
                sym_info: dict[str, Any] = {"timeframes": {}, "funding": {}}
                tf_tasks = [
                    self._sync_symbol_timeframe(session, sem, sym, tf, now_dt, stats)
                    for tf in self.timeframes
                ]
                fr_task = self._sync_symbol_funding(session, sem, sym, now_dt, stats)
                results = await asyncio.gather(*tf_tasks, fr_task)
                for tf, info in zip(self.timeframes, results[:-1], strict=True):
                    sym_info["timeframes"][tf] = info
                sym_info["funding"] = results[-1]
                entries[sym] = sym_info
                if any(v["rows"] > 0 for v in sym_info["timeframes"].values()):
                    stats.symbols_synced += 1

        prev_manifest = self.load_manifest()
        merged_entries: dict[str, dict[str, Any]] = dict(prev_manifest.get("symbols") or {})
        merged_entries.update(entries)

        all_candles = 0
        all_funding = 0
        all_gaps = 0
        all_synced = 0
        all_min_dates: list[str] = []
        all_max_dates: list[str] = []
        for s_info in merged_entries.values():
            tfs = s_info.get("timeframes") or {}
            has_data = False
            for t_info in tfs.values():
                rows = int(t_info.get("rows", 0))
                if rows > 0:
                    has_data = True
                all_candles += rows
                all_gaps += int(t_info.get("gaps", 0))
                if t_info.get("min_ts"):
                    all_min_dates.append(str(t_info["min_ts"]))
                if t_info.get("max_ts"):
                    all_max_dates.append(str(t_info["max_ts"]))
            all_funding += int((s_info.get("funding") or {}).get("rows", 0))
            if has_data:
                all_synced += 1

        stats.date_min = min(all_min_dates) if all_min_dates else None
        stats.date_max = max(all_max_dates) if all_max_dates else None

        manifest = {
            "schema_version": 2,
            "market": self.market,
            "synced_at": now_dt.isoformat(),
            "lookback_years": self.lookback_years,
            "symbols_requested": len(self.symbols),
            "symbols_synced": all_synced,
            "timeframes": list(self.timeframes),
            "total_candles": all_candles,
            "new_candles": stats.new_candles,
            "total_funding_rows": all_funding,
            "new_funding_rows": stats.new_funding_rows,
            "total_gaps": all_gaps,
            "http_404_skipped": stats.http_404_skipped,
            "http_errors": stats.http_errors,
            "date_min": stats.date_min,
            "date_max": stats.date_max,
            "symbols": merged_entries,
        }
        atomic_write_json(manifest, self.manifest_path)
        logger.info(
            "Data lake (%s) synced: %d/%d symbols | %d candles (+%d new) | %d funding (+%d new) | %d gaps | %s -> %s",
            self.market,
            all_synced,
            len(merged_entries),
            all_candles,
            stats.new_candles,
            all_funding,
            stats.new_funding_rows,
            all_gaps,
            (stats.date_min or "N/A")[:10],
            (stats.date_max or "N/A")[:10],
        )
        return manifest

    def sync(self, now_utc: datetime | None = None) -> dict[str, Any]:
        """Synchronous entrypoint wrapping `sync_async()`."""
        return asyncio.run(self.sync_async(now_utc=now_utc))

    async def _sync_symbol_metrics(
        self,
        session: aiohttp.ClientSession,
        sem: asyncio.Semaphore,
        symbol: str,
        start_date: date,
        end_date: date,
        stats: SyncStats,
    ) -> int:
        path = self.metrics_path(symbol)
        existing = self.load_metrics(symbol)
        frames: list[pd.DataFrame] = []
        if existing is not None and not existing.empty:
            frames.append(existing)
            last_d = existing["timestamp"].iloc[-1].to_pydatetime().astimezone(timezone.utc).date()
            start_d = max(start_date, last_d)
        else:
            start_d = start_date
        urls = [
            f"{VISION_BASE_URL}/daily/metrics/{symbol}/{symbol}-metrics-{d.isoformat()}.zip"
            for d in _iter_days(start_d, end_date)
        ]
        if urls:
            payloads = await asyncio.gather(*(self._fetch_bytes(session, sem, u, stats) for u in urls))
            for raw in payloads:
                if not raw:
                    continue
                try:
                    parsed = parse_vision_metrics_zip(raw)
                    if not parsed.empty:
                        frames.append(parsed)
                except Exception as exc:
                    stats.http_errors += 1
                    logger.debug("Corrupt metrics zip for %s: %s", symbol, exc)
        if not frames:
            return 0
        merged = clean_metrics_df(pd.concat(frames, ignore_index=True))
        if not merged.empty:
            atomic_write_parquet(merged, path)
            return len(merged)
        return 0

    async def sync_metrics_async(
        self,
        start_date: date | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, int]:
        """Sync daily futures/um metrics (OI, top-trader L/S, taker vol) resampled to 1h."""
        now_dt = now_utc or datetime.now(timezone.utc)
        end_d = now_dt.date() - timedelta(days=1)
        s_date = start_date or date(2023, 6, 1)
        stats = SyncStats()
        out: dict[str, int] = {}
        connector = aiohttp.TCPConnector(limit=self.concurrency, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(total=20)
        sem = asyncio.Semaphore(self.concurrency)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            for sym in self.symbols:
                rows = await self._sync_symbol_metrics(session, sem, sym, s_date, end_d, stats)
                out[sym] = rows
                logger.info("Metrics %s: %d hourly rows (404s=%d)", sym, rows, stats.http_404_skipped)
        return out

    def sync_metrics(self, start_date: date | None = None, now_utc: datetime | None = None) -> dict[str, int]:
        return asyncio.run(self.sync_metrics_async(start_date=start_date, now_utc=now_utc))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sync 5-year Binance Vision Parquet data lake (Spot or Futures)")
    p.add_argument("--market", choices=["spot", "futures"], default="spot", help="Kline market source (default: spot)")
    p.add_argument("--years", type=int, default=5, help="Lookback years (default: 5)")
    p.add_argument("--backfill", action="store_true", help="Explicitly request all archive months in the lookback even if a cache exists")
    p.add_argument("--lake-dir", type=Path, default=DEFAULT_LAKE_DIR, help="Output directory for Parquet lake")
    p.add_argument("--symbols", nargs="+", default=None, help="Override symbol list")
    p.add_argument("--timeframes", nargs="+", default=["1h", "4h"], help="Kline timeframes")
    p.add_argument("--concurrency", type=int, default=24, help="Max concurrent HTTP downloads")
    p.add_argument("--no-rest-tail", action="store_true", help="Skip REST tail catch-up (Vision zips only)")
    p.add_argument("--sync-metrics", action="store_true", help="Also sync daily OI/L-S/taker metrics from 2023-06")
    return p.parse_args()


def main() -> None:
    setup_logger()
    args = parse_args()
    lake = BinanceVisionDataLake(
        lake_dir=args.lake_dir,
        symbols=args.symbols or SIGNAL_SYMBOLS,
        timeframes=tuple(args.timeframes),
        lookback_years=args.years,
        concurrency=args.concurrency,
        use_rest_tail=not args.no_rest_tail,
        market=args.market,
        backfill=args.backfill,
    )
    lake.sync()
    if args.sync_metrics:
        lake.sync_metrics()


if __name__ == "__main__":
    main()
