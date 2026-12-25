"""Historical OHLCV kline fetcher for Binance USDⓈ-M Futures public endpoints."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from config import CACHE_DIR, PUBLIC_FAPI_URL, TIMEFRAME_TO_MS

logger = logging.getLogger("binance_futures_bot.data_fetcher")

KLINE_COLUMNS = [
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
    "taker_buy_quote",
    "ignore",
]


def _normalize_df(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=KLINE_COLUMNS)
    if df.empty:
        return df
    numeric_cols = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trades"] = pd.to_numeric(df["trades"], errors="coerce").fillna(0).astype(int)
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = (
        df[["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]]
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return df


_THREAD_LOCAL = threading.local()
_BLOCKED_LOCK = threading.Lock()
_BLOCKED_HOSTS: set[str] = set()
VISION_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
BINANCE_WEIGHT_LIMIT_1M = 2400


class BinanceWeightTracker:
    """Thread/async-safe monitor for Binance `X-MBX-USED-WEIGHT-1M` IP rate-limit headers."""

    def __init__(self, limit_1m: int = BINANCE_WEIGHT_LIMIT_1M) -> None:
        self.limit_1m = limit_1m
        self._lock = threading.Lock()
        self._used_1m: int = 0
        self._peak_1m: int = 0
        self._warned_bucket: int = -1

    def reset_peak(self) -> None:
        with self._lock:
            self._peak_1m = 0

    def record(self, headers: object) -> int:
        if not headers:
            return 0
        raw = headers.get("X-MBX-USED-WEIGHT-1M") or headers.get("x-mbx-used-weight-1m") or headers.get("X-MBX-USED-WEIGHT")
        if not raw:
            return 0
        try:
            used = int(raw)
        except (ValueError, TypeError):
            return 0
        now_min = int(time.time() // 60)
        with self._lock:
            self._used_1m = used
            if used > self._peak_1m:
                self._peak_1m = used
            should_warn = used >= int(self.limit_1m * 0.75) and self._warned_bucket != now_min
            if should_warn:
                self._warned_bucket = now_min
        if should_warn:
            logger.warning(
                "Binance IP weight elevated: %d/%d (%.0f%%) in current 1m window",
                used,
                self.limit_1m,
                (used / self.limit_1m) * 100.0,
            )
        return used

    def recommended_sleep_s(self, used: int | None = None) -> float:
        cur = self._used_1m if used is None else used
        if cur < int(self.limit_1m * 0.875):
            return 0.0
        sec_into_min = time.time() % 60.0
        return min(5.0, max(0.5, 60.5 - sec_into_min))

    @property
    def peak_1m(self) -> int:
        with self._lock:
            return self._peak_1m


WEIGHT_TRACKER = BinanceWeightTracker()


def _parse_retry_after(header_val: str | None, default_wait: float, cap: float = 30.0) -> float:
    if header_val:
        try:
            return min(cap, max(0.5, float(header_val)))
        except (ValueError, TypeError):
            pass
    return min(cap, default_wait * random.uniform(0.5, 1.0))


def _resolve_endpoints(base_url: str, market: str = "spot") -> list[str]:
    if market == "spot":
        return [VISION_KLINES_URL]
    primary_url = f"{base_url.rstrip('/')}/fapi/v1/klines"
    if os.getenv("GITHUB_ACTIONS", "").lower() == "true" and "fapi.binance.com" in primary_url:
        fallback_urls = [VISION_KLINES_URL, primary_url]
    else:
        fallback_urls = [primary_url, VISION_KLINES_URL]
    deduped = list(dict.fromkeys(fallback_urls))
    with _BLOCKED_LOCK:
        active = [u for u in deduped if u not in _BLOCKED_HOSTS]
    return active or deduped


def _get_pooled_session() -> requests.Session:
    """Return a thread-local persistent HTTP Keep-Alive session with connection pooling."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(
            {
                "User-Agent": "binance-signal-engine/5.0",
                "Connection": "keep-alive",
                "Accept-Encoding": "gzip, deflate",
            }
        )
        _THREAD_LOCAL.session = session
    return session


def fetch_futures_klines(
    symbol: str,
    interval: str,
    days: int = 90,
    base_url: str = PUBLIC_FAPI_URL,
    limit_per_request: int = 1500,
    use_cache: bool = True,
    cache_dir: Path = CACHE_DIR,
    max_retries: int = 5,
    timeout: int = 8,
    market: str = "futures",
) -> pd.DataFrame:
    """Fetch paginated historical klines from Binance public market-data endpoints."""
    symbol = symbol.upper().replace("/", "").replace(":USDT", "")
    if interval not in TIMEFRAME_TO_MS:
        raise ValueError(f"Unsupported interval: {interval}")

    cache_path = cache_dir / f"{symbol}_{interval}_{days}d.csv"
    if use_cache and cache_path.exists():
        age_seconds = time.time() - cache_path.stat().st_mtime
        if age_seconds < 3600:
            logger.info("Loading cached klines from %s", cache_path.name)
            df = pd.read_csv(cache_path, parse_dates=["timestamp"])
            if "taker_buy_base" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                return df.sort_values("timestamp").reset_index(drop=True)
            logger.info("Cached %s missing taker_buy_base; re-fetching fresh orderflow.", cache_path.name)

    tf_ms = TIMEFRAME_TO_MS[interval]
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - int(days * 86_400_000)

    endpoints = _resolve_endpoints(base_url, market=market)
    endpoint_idx = 0
    url = endpoints[endpoint_idx]
    session = _get_pooled_session()

    all_rows: list[list] = []
    cursor = start_ms

    while cursor < end_ms:
        effective_limit = min(limit_per_request, 1000) if "data-api.binance.vision" in url else limit_per_request
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": effective_limit,
        }
        batch: list[list] | None = None
        switched_endpoint = False

        for attempt in range(1, max_retries + 1):
            try:
                resp = session.get(url, params=params, timeout=timeout)
                used_w = WEIGHT_TRACKER.record(resp.headers)
                if resp.status_code in (451, 403, 418):
                    with _BLOCKED_LOCK:
                        first_trip = url not in _BLOCKED_HOSTS
                        _BLOCKED_HOSTS.add(url)
                    if endpoint_idx + 1 < len(endpoints):
                        endpoint_idx += 1
                        new_url = endpoints[endpoint_idx]
                        if first_trip:
                            logger.warning(
                                "HTTP %d from %s (%s %s); tripping host breaker -> %s",
                                resp.status_code, url, symbol, interval, new_url,
                            )
                        url = new_url
                        switched_endpoint = True
                        break
                    raise RuntimeError(
                        f"HTTP {resp.status_code} geo-block/forbidden from {url} and no fallbacks left"
                    )
                if resp.status_code == 429:
                    wait = _parse_retry_after(resp.headers.get("Retry-After"), float(2 ** attempt))
                    logger.warning("HTTP 429 rate limit on %s %s; sleeping %.2fs", symbol, interval, wait)
                    time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    wait = min(20.0, float(2 ** attempt)) * random.uniform(0.5, 1.0)
                    logger.warning(
                        "HTTP %d from %s (%s %s), retry %d/%d in %.2fs",
                        resp.status_code, url, symbol, interval, attempt, max_retries, wait,
                    )
                    time.sleep(wait)
                    continue
                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()
                batch = resp.json()
                pace_s = WEIGHT_TRACKER.recommended_sleep_s(used_w)
                if pace_s > 0:
                    time.sleep(pace_s)
                break
            except requests.HTTPError:
                raise
            except requests.RequestException as exc:
                wait = min(20.0, float(2 ** attempt)) * random.uniform(0.5, 1.0)
                logger.warning(
                    "Request error for %s %s (%d/%d): %s; retrying in %.2fs",
                    symbol, interval, attempt, max_retries, exc, wait,
                )
                time.sleep(wait)

        if switched_endpoint:
            continue
        if batch is None:
            raise RuntimeError(f"Failed to fetch klines for {symbol} {interval} after {max_retries} retries")
        if not batch:
            break

        all_rows.extend(batch)
        last_open_time = int(batch[-1][0])
        next_cursor = last_open_time + tf_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(batch) < effective_limit:
            break
        time.sleep(0.15)

    df = _normalize_df(all_rows)
    if use_cache and not df.empty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info("Saved %d klines to %s", len(df), cache_path.name)
    return df


async def _fetch_single_kline_async(
    session,
    sem: asyncio.Semaphore,
    symbol: str,
    interval: str,
    days: int | None,
    base_url: str,
    max_retries: int,
    timeout_s: float,
    *,
    market: str = "spot",
    limit_bars: int | None = 1000,
) -> tuple[tuple[str, str], pd.DataFrame | None]:
    """Fetch live klines concurrently via aiohttp + Semaphore (single-call limit=1000 on Spot)."""
    import aiohttp

    sym = symbol.upper().replace("/", "").replace(":USDT", "")
    tf_ms = TIMEFRAME_TO_MS[interval]
    endpoints = _resolve_endpoints(base_url, market=market)
    ep_idx = 0
    url = endpoints[ep_idx]

    # Single-call snapshot (fastest & exact indicator warmup: 1000 1h = 41.7d, 1000 4h = 166.7d)
    if limit_bars is not None and days is None:
        eff_limit = min(int(limit_bars), 1000 if "data-api.binance.vision" in url else 1500)
        params: dict[str, int | str] = {"symbol": sym, "interval": interval, "limit": eff_limit}
        for attempt in range(1, max_retries + 1):
            try:
                async with sem:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                        used_w = WEIGHT_TRACKER.record(resp.headers)
                        if resp.status in (451, 403, 418):
                            with _BLOCKED_LOCK:
                                _BLOCKED_HOSTS.add(url)
                            if ep_idx + 1 < len(endpoints):
                                ep_idx += 1
                                url = endpoints[ep_idx]
                                continue
                            return (symbol, interval), None
                        if resp.status == 429:
                            wait = _parse_retry_after(resp.headers.get("Retry-After"), float(2 ** attempt), cap=12.0)
                            logger.warning("HTTP 429 async %s %s; sleeping %.2fs", sym, interval, wait)
                            await asyncio.sleep(wait)
                            continue
                        if resp.status >= 500:
                            await asyncio.sleep(min(6.0, float(1.5 ** attempt)) * random.uniform(0.5, 1.0))
                            continue
                        if resp.status >= 400:
                            logger.warning("HTTP %d async %s %s", resp.status, sym, interval)
                            return (symbol, interval), None
                        batch = await resp.json()
                        pace_s = WEIGHT_TRACKER.recommended_sleep_s(used_w)
                        if pace_s > 0:
                            await asyncio.sleep(pace_s)
                        df = _normalize_df(batch) if batch else None
                        return (symbol, interval), (df if (df is not None and not df.empty) else None)
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt == max_retries:
                    logger.warning("Async fetch failed %s %s: %s", sym, interval, exc)
                    return (symbol, interval), None
                await asyncio.sleep(min(4.0, float(1.5 ** attempt)) * random.uniform(0.5, 1.0))
        return (symbol, interval), None

    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = end_ms - int((days or 18) * 86_400_000)
    all_rows: list[list] = []
    cursor = start_ms

    while cursor < end_ms:
        eff_limit = 1000 if "data-api.binance.vision" in url else 1500
        params = {"symbol": sym, "interval": interval, "startTime": cursor, "endTime": end_ms, "limit": eff_limit}
        batch = None
        switched = False

        for attempt in range(1, max_retries + 1):
            try:
                async with sem:
                    async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
                        used_w = WEIGHT_TRACKER.record(resp.headers)
                        if resp.status in (451, 403, 418):
                            with _BLOCKED_LOCK:
                                first_trip = url not in _BLOCKED_HOSTS
                                _BLOCKED_HOSTS.add(url)
                            if ep_idx + 1 < len(endpoints):
                                ep_idx += 1
                                if first_trip:
                                    logger.warning(
                                        "HTTP %d from %s (%s %s); tripping host breaker -> %s",
                                        resp.status, url, sym, interval, endpoints[ep_idx],
                                    )
                                url = endpoints[ep_idx]
                                switched = True
                                break
                            return (symbol, interval), None
                        if resp.status == 429:
                            wait = _parse_retry_after(resp.headers.get("Retry-After"), float(2 ** attempt), cap=12.0)
                            logger.warning("HTTP 429 async %s %s; sleeping %.2fs", sym, interval, wait)
                            await asyncio.sleep(wait)
                            continue
                        if resp.status >= 500:
                            await asyncio.sleep(min(8.0, float(1.5 ** attempt)) * random.uniform(0.5, 1.0))
                            continue
                        if resp.status >= 400:
                            logger.warning("HTTP %d async %s %s", resp.status, sym, interval)
                            return (symbol, interval), None
                        batch = await resp.json()
                        pace_s = WEIGHT_TRACKER.recommended_sleep_s(used_w)
                        if pace_s > 0:
                            await asyncio.sleep(pace_s)
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt == max_retries:
                    logger.warning("Async fetch failed %s %s: %s", sym, interval, exc)
                    return (symbol, interval), None
                await asyncio.sleep(min(4.0, float(1.5 ** attempt)) * random.uniform(0.5, 1.0))

        if switched:
            continue
        if not batch:
            break
        all_rows.extend(batch)
        next_cursor = int(batch[-1][0]) + tf_ms
        if next_cursor <= cursor or len(batch) < eff_limit:
            break
        cursor = next_cursor

    df = _normalize_df(all_rows) if all_rows else None
    return (symbol, interval), (df if (df is not None and not df.empty) else None)


async def fetch_klines_batch_async(
    pairs: list[tuple[str, str]],
    lookback_days: dict[str, int] | None = None,
    base_url: str = PUBLIC_FAPI_URL,
    max_concurrency: int = 28,
    max_retries: int = 3,
    timeout_s: float = 6.0,
    *,
    market: str = "spot",
    limit_bars: int | None = 1000,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Concurrently fetch live klines for many (symbol, tf) pairs under a rate-safe semaphore."""
    import aiohttp

    WEIGHT_TRACKER.reset_peak()
    sem = asyncio.Semaphore(max_concurrency)
    connector = aiohttp.TCPConnector(limit=max_concurrency, ttl_dns_cache=300, keepalive_timeout=30)
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    headers = {"User-Agent": "binance-signal-engine/5.0", "Accept-Encoding": "gzip, deflate"}
    out: dict[tuple[str, str], pd.DataFrame] = {}

    async with aiohttp.ClientSession(connector=connector, timeout=timeout, headers=headers) as session:
        tasks = [
            _fetch_single_kline_async(
                session,
                sem,
                sym,
                tf,
                (lookback_days.get(tf) if lookback_days else None) if limit_bars is None else None,
                base_url,
                max_retries,
                timeout_s,
                market=market,
                limit_bars=limit_bars,
            )
            for sym, tf in pairs
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for item in results:
            if isinstance(item, tuple) and item[1] is not None:
                out[item[0]] = item[1]
    return out


def fetch_klines_batch(
    pairs: list[tuple[str, str]],
    lookback_days: dict[str, int] | None = None,
    base_url: str = PUBLIC_FAPI_URL,
    max_concurrency: int = 28,
    *,
    market: str = "spot",
    limit_bars: int | None = 1000,
) -> dict[tuple[str, str], pd.DataFrame]:
    """Fetch batch of live klines using asyncio+aiohttp, falling back to threads if unavailable."""
    try:
        import aiohttp  # noqa: F401
        return asyncio.run(
            fetch_klines_batch_async(
                pairs=pairs,
                lookback_days=lookback_days,
                base_url=base_url,
                max_concurrency=max_concurrency,
                market=market,
                limit_bars=limit_bars,
            )
        )
    except (ImportError, RuntimeError):
        logger.debug("Falling back to ThreadPoolExecutor for batch kline fetch.")
        out: dict[tuple[str, str], pd.DataFrame] = {}

        def _sync(pair: tuple[str, str]) -> tuple[tuple[str, str], pd.DataFrame | None]:
            sym, tf = pair
            try:
                days = (lookback_days or {}).get(tf, 42 if tf == "1h" else 170)
                return pair, fetch_futures_klines(
                    symbol=sym,
                    interval=tf,
                    days=days,
                    base_url=base_url,
                    use_cache=False,
                    timeout=6,
                    market=market,
                )
            except Exception as exc:
                logger.warning("Fetch failed %s %s: %s", sym, tf, exc)
                return pair, None

        with ThreadPoolExecutor(max_workers=min(max_concurrency, max(1, len(pairs)))) as pool:
            for pair, df in pool.map(_sync, pairs):
                if df is not None and not df.empty:
                    out[pair] = df
        return out


def fetch_1m_klines_since(
    symbol: str,
    since_ts: float,
    *,
    max_bars: int = 3000,
    timeout: int = 6,
) -> pd.DataFrame:
    """Fetch Spot 1m candles starting from the candle containing `since_ts` (inclusive)."""
    sym = symbol.upper().replace("/", "").replace(":USDT", "")
    start_ms = max(0, (int(since_ts) // 60) * 60 * 1000)
    now_ms = int(time.time() * 1000)
    session = _get_pooled_session()
    rows: list[list] = []
    cursor = start_ms
    pages = max(1, (max_bars + 999) // 1000)
    for _ in range(pages):
        if cursor > now_ms:
            break
        try:
            resp = session.get(
                VISION_KLINES_URL,
                params={"symbol": sym, "interval": "1m", "startTime": cursor, "limit": 1000},
                timeout=timeout,
            )
            WEIGHT_TRACKER.record(resp.headers)
            if resp.status_code != 200:
                logger.warning("Spot 1m fetch HTTP %d for %s", resp.status_code, sym)
                break
            batch = resp.json()
        except requests.RequestException as exc:
            logger.warning("Spot 1m fetch error for %s: %s", sym, exc)
            break
        if not isinstance(batch, list) or not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1][0]) + 60_000
        if next_cursor <= cursor or len(batch) < 1000 or len(rows) >= max_bars:
            break
        cursor = next_cursor
    return _normalize_df(rows) if rows else pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]
    )


def fetch_1m_klines_batch(
    since_by_symbol: dict[str, float],
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Fetch 1m Spot klines concurrently only for symbols with OPEN ledger signals."""
    if not since_by_symbol:
        return {}
    out: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(since_by_symbol))) as pool:
        futs = {pool.submit(fetch_1m_klines_since, sym, ts): sym for sym, ts in since_by_symbol.items()}
        for fut, sym in futs.items():
            try:
                df = fut.result()
                if not df.empty:
                    out[sym] = df
            except Exception as exc:
                logger.warning("1m batch error for %s: %s", sym, exc)
    return out


def fetch_universe_klines(
    symbols: list[str],
    timeframes: list[str],
    days: int = 60,
    use_cache: bool = True,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Fetch klines for all symbols and timeframes into nested dict[symbol][tf]."""
    data: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in symbols:
        data[symbol] = {}
        for tf in timeframes:
            logger.info("Fetching %s %s (%d days)...", symbol, tf, days)
            data[symbol][tf] = fetch_futures_klines(
                symbol=symbol,
                interval=tf,
                days=days,
                use_cache=use_cache,
            )
    return data
