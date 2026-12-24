"""Historical OHLCV kline fetcher for Binance USDⓈ-M Futures public endpoints."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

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


_THREAD_LOCAL = __import__("threading").local()
_BLOCKED_LOCK = __import__("threading").Lock()
_BLOCKED_HOSTS: set[str] = set()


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
                "User-Agent": "binance-futures-suite/2.0",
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
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch paginated historical klines from Binance USDⓈ-M Futures public API.

    Args:
        symbol: Contract symbol, e.g. 'BTCUSDT'.
        interval: Kline interval, e.g. '15m', '1h', '4h'.
        days: Lookback window in days.
        base_url: Binance Futures REST base URL.
        limit_per_request: Max klines per API call (Binance cap is 1500).
        use_cache: Whether to read/write local CSV cache.
        cache_dir: Directory for cached CSV files.
        max_retries: Retries on 429 / 5xx / network errors.
        timeout: HTTP timeout in seconds.
    """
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

    import os

    primary_url = f"{base_url.rstrip('/')}/fapi/v1/klines"
    vision_url = "https://data-api.binance.vision/api/v3/klines"
    if os.getenv("GITHUB_ACTIONS", "").lower() == "true" and "fapi.binance.com" in primary_url:
        # US GitHub Actions runners are geo-blocked (HTTP 451) by fapi.binance.com;
        # start directly on Binance's fast public market-data host to save RTT.
        fallback_urls = [vision_url, primary_url]
    else:
        fallback_urls = [primary_url, vision_url]

    # Preserve order while deduplicating; skip any host already tripped by 451/403/418 this run
    deduped = list(dict.fromkeys(fallback_urls))
    with _BLOCKED_LOCK:
        active = [u for u in deduped if u not in _BLOCKED_HOSTS]
    endpoints = active or deduped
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
        batch: Optional[list[list]] = None
        switched_endpoint = False

        for attempt in range(1, max_retries + 1):
            try:
                resp = session.get(url, params=params, timeout=timeout)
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
                                resp.status_code,
                                url,
                                symbol,
                                interval,
                                new_url,
                            )
                        url = new_url
                        switched_endpoint = True
                        break
                    raise RuntimeError(
                        f"HTTP {resp.status_code} geo-block/forbidden from {url} and no fallbacks left"
                    )
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
                    logger.warning(
                        "HTTP 429 rate limit on %s %s; sleeping %.1fs",
                        symbol,
                        interval,
                        retry_after,
                    )
                    time.sleep(retry_after)
                    continue
                if resp.status_code >= 500:
                    wait = min(2 ** attempt, 20)
                    logger.warning(
                        "HTTP %d from %s (%s %s), retry %d/%d in %ds",
                        resp.status_code,
                        url,
                        symbol,
                        interval,
                        attempt,
                        max_retries,
                        wait,
                    )
                    time.sleep(wait)
                    continue
                if 400 <= resp.status_code < 500:
                    # Do not retry client errors
                    resp.raise_for_status()
                batch = resp.json()
                break
            except requests.HTTPError:
                raise
            except requests.RequestException as exc:
                wait = min(2 ** attempt, 20)
                logger.warning(
                    "Request error for %s %s (%d/%d): %s; retrying in %ds",
                    symbol,
                    interval,
                    attempt,
                    max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        if switched_endpoint:
            # Retry the current cursor immediately using the fallback endpoint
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
        # Gentle pacing to respect Binance IP weight limits
        time.sleep(0.15)

    df = _normalize_df(all_rows)
    if use_cache and not df.empty:
        cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info("Saved %d klines to %s", len(df), cache_path.name)

    return df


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
