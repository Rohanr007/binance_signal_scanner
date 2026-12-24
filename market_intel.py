"""Free, open-access Crypto Macro, Derivatives & Headline Intelligence module.

Aggregates real-time public market intelligence with zero paid API keys required:
- Crypto Fear & Greed Index (alternative.me)
- BTC Dominance % & Total Market Cap 24h % (CoinGecko public global API)
- Open Interest (USD) & 4h OI Change % (OKX public rubik / Binance fapi)
- Long / Short Account Ratio (OKX public rubik / Binance fapi)
- Taker Buy / Sell Volume Flow over last 4h (OKX public rubik: [ts, sellVol, buyVol])
- Perpetual Funding Rate % (OKX public / Binance fapi)
- Recent Filled Liquidations (long vs short count & notional USD, OKX public)
- Breaking Headlines Scan (Cointelegraph RSS + Cryptonews RSS via stdlib XML)
- Optional CoinGlass CME BTC Futures OI hook (auto-activates if COINGLASS_API_KEY is set)

All network calls use tight timeouts and fail gracefully so a single slow endpoint
never delays or breaks trade signal alerts.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import requests

from config import PUBLIC_FAPI_URL

logger = logging.getLogger("binance_futures_bot.market_intel")

HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; CryptoSignalBot/2.0)",
    "Connection": "keep-alive",
    "Accept-Encoding": "gzip, deflate",
}
_INTEL_TL = threading.local()


def _get_session() -> requests.Session:
    s = getattr(_INTEL_TL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)
        s.mount("https://", adapter)
        s.headers.update(HTTP_HEADERS)
        _INTEL_TL.session = s
    return s

COIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "BTCUSDT": ("bitcoin", "btc"),
    "ETHUSDT": ("ethereum", "eth", "ether"),
    "SOLUSDT": ("solana", "sol"),
    "BNBUSDT": ("bnb", "binance"),
    "XRPUSDT": ("xrp", "ripple"),
    "DOGEUSDT": ("dogecoin", "doge"),
    "ADAUSDT": ("cardano", "ada"),
    "AVAXUSDT": ("avalanche", "avax"),
    "LINKUSDT": ("chainlink", "link"),
    "SUIUSDT": ("sui ", "sui's", "sui network", "sui token"),
    "TRXUSDT": ("tron", "trx"),
    "DOTUSDT": ("polkadot", "dot "),
    "LTCUSDT": ("litecoin", "ltc"),
    "BCHUSDT": ("bitcoin cash", "bch"),
    "UNIUSDT": ("uniswap", "uni "),
    "NEARUSDT": ("near protocol", "near "),
    "APTUSDT": ("aptos", "apt "),
    "ARBUSDT": ("arbitrum", "arb "),
    "OPUSDT": ("optimism", "op "),
    "ATOMUSDT": ("cosmos", "atom "),
    "AAVEUSDT": ("aave",),
    "FILUSDT": ("filecoin", "fil "),
    "INJUSDT": ("injective", "inj "),
    "TIAUSDT": ("celestia", "tia "),
    "SEIUSDT": ("sei ", "sei network"),
    "ETCUSDT": ("ethereum classic", "etc "),
    "ICPUSDT": ("internet computer", "icp"),
    "RENDERUSDT": ("render", "rndr"),
    "FETUSDT": ("fetch.ai", "artificial superintelligence", "fet "),
    "WIFUSDT": ("dogwifhat", "wif"),
    "HBARUSDT": ("hedera", "hbar"),
    "XLMUSDT": ("stellar", "xlm"),
    "ALGOUSDT": ("algorand", "algo"),
}
# Verified OKX USDT-SWAP contract sizes (base coin per contract) for exact liquidation USD math
OKX_CT_VAL: dict[str, float] = {
    "BTC": 0.01, "ETH": 0.1, "SOL": 1.0, "XRP": 100.0, "BNB": 0.01,
    "NEAR": 10.0, "DOGE": 1000.0, "TRX": 1000.0, "ADA": 100.0, "SUI": 1.0,
    "UNI": 1.0, "LTC": 1.0, "LINK": 1.0, "AVAX": 1.0, "AAVE": 0.1,
    "ARB": 10.0, "INJ": 0.1, "ALGO": 10.0, "FET": 10.0, "HBAR": 100.0,
    "XLM": 100.0, "BCH": 0.1, "ICP": 0.01, "OP": 1.0, "FIL": 0.1,
    "RENDER": 1.0, "DOT": 1.0, "TIA": 1.0, "APT": 1.0, "ATOM": 1.0,
}
COIN_NEWS_QUERIES: dict[str, str] = {
    "BTCUSDT": "Bitcoin+BTC+crypto+when:2d",
    "ETHUSDT": "Ethereum+ETH+crypto+when:2d",
    "SOLUSDT": "Solana+SOL+crypto+when:2d",
    "XRPUSDT": "XRP+Ripple+crypto+when:2d",
    "BNBUSDT": "BNB+Binance+crypto+when:2d",
    "NEARUSDT": "NEAR+Protocol+crypto+when:3d",
    "DOGEUSDT": "Dogecoin+DOGE+crypto+when:2d",
    "TRXUSDT": "TRON+TRX+crypto+when:3d",
    "ADAUSDT": "Cardano+ADA+crypto+when:2d",
    "SUIUSDT": "Sui+crypto+token+when:3d",
    "UNIUSDT": "Uniswap+UNI+crypto+when:3d",
    "LTCUSDT": "Litecoin+LTC+crypto+when:3d",
    "LINKUSDT": "Chainlink+LINK+crypto+when:3d",
    "AVAXUSDT": "Avalanche+AVAX+crypto+when:3d",
    "AAVEUSDT": "Aave+crypto+DeFi+when:3d",
    "ARBUSDT": "Arbitrum+ARB+crypto+when:3d",
    "INJUSDT": "Injective+INJ+crypto+when:3d",
    "ALGOUSDT": "Algorand+ALGO+crypto+when:3d",
    "FETUSDT": "Fetch.ai+FET+crypto+when:3d",
    "HBARUSDT": "Hedera+HBAR+crypto+when:3d",
    "XLMUSDT": "Stellar+XLM+crypto+when:3d",
    "BCHUSDT": "Bitcoin+Cash+BCH+crypto+when:3d",
    "ICPUSDT": "Internet+Computer+ICP+crypto+when:3d",
    "OPUSDT": "Optimism+OP+crypto+when:3d",
    "FILUSDT": "Filecoin+FIL+crypto+when:3d",
    "RENDERUSDT": "Render+RNDR+crypto+when:3d",
    "DOTUSDT": "Polkadot+DOT+crypto+when:3d",
    "TIAUSDT": "Celestia+TIA+crypto+when:3d",
    "APTUSDT": "Aptos+APT+crypto+when:3d",
    "ATOMUSDT": "Cosmos+ATOM+crypto+when:3d",
}
COIN_X_QUERIES: dict[str, str] = {
    "BTCUSDT": 'site:x.com (Bitcoin OR "$BTC") when:2d',
    "ETHUSDT": 'site:x.com (Ethereum OR "$ETH") when:2d',
    "SOLUSDT": 'site:x.com (Solana OR "$SOL") when:2d',
    "XRPUSDT": 'site:x.com (Ripple OR "$XRP") when:2d',
    "BNBUSDT": 'site:x.com ("BNB Chain" OR "$BNB" OR Binance) when:2d',
    "NEARUSDT": 'site:x.com ("NEAR Protocol" OR "$NEAR") when:3d',
    "DOGEUSDT": 'site:x.com (Dogecoin OR "$DOGE") when:3d',
    "TRXUSDT": 'site:x.com ("TRON" crypto OR "$TRX") when:3d',
    "ADAUSDT": 'site:x.com (Cardano OR "$ADA") when:3d',
    "SUIUSDT": 'site:x.com ("Sui Network" OR "Sui" crypto OR "$SUI") when:3d',
    "UNIUSDT": 'site:x.com (Uniswap OR "$UNI") when:3d',
    "LTCUSDT": 'site:x.com (Litecoin OR "$LTC") when:3d',
    "LINKUSDT": 'site:x.com (Chainlink OR "$LINK") when:3d',
    "AVAXUSDT": 'site:x.com (Avalanche crypto OR "$AVAX") when:3d',
    "AAVEUSDT": 'site:x.com (Aave OR "$AAVE") when:3d',
    "ARBUSDT": 'site:x.com (Arbitrum OR "$ARB") when:3d',
    "INJUSDT": 'site:x.com (Injective crypto OR "$INJ") when:3d',
    "ALGOUSDT": 'site:x.com (Algorand OR "$ALGO") when:3d',
    "FETUSDT": 'site:x.com ("Fetch.ai" OR "$FET" OR "ASI Alliance") when:3d',
    "HBARUSDT": 'site:x.com (Hedera OR "$HBAR") when:3d',
    "XLMUSDT": 'site:x.com (Stellar crypto OR "$XLM") when:3d',
    "BCHUSDT": 'site:x.com ("Bitcoin Cash" OR "$BCH") when:3d',
    "ICPUSDT": 'site:x.com ("Internet Computer" OR "$ICP") when:3d',
    "OPUSDT": 'site:x.com (Optimism crypto OR "$OP") when:3d',
    "FILUSDT": 'site:x.com (Filecoin OR "$FIL") when:3d',
    "RENDERUSDT": 'site:x.com ("Render Network" OR "$RENDER" OR "$RNDR") when:3d',
    "DOTUSDT": 'site:x.com (Polkadot OR "$DOT") when:3d',
    "TIAUSDT": 'site:x.com (Celestia crypto OR "$TIA") when:3d',
    "APTUSDT": 'site:x.com (Aptos crypto OR "$APT") when:3d',
    "ATOMUSDT": 'site:x.com (Cosmos crypto OR "$ATOM") when:3d',
}
NEWS_NOISE_TERMS: tuple[str, ...] = (
    "price on ", "prediction market", "robinhood", "polymarket", "kalshi",
    "best crypto to buy", "sponsored", "press release", "price prediction",
    "prediction:", "should you buy", "live price, news, chart", "live price",
    "price history", "quote, news", "price today", "quotes & news",
)
X_NOISE_TERMS: tuple[str, ...] = (
    "reposted", "giveaway", "airdrop", "giga bullish", "100x", "dm me",
    "join my", "free signals", "injective function", "bijective function",
    "theorem", "1/5", "1/6", "1/7", "1/8", "1/9", "1/10", "🧵",
    "sign up", "referral", "promo code", "are whales finally buying",
)
MACRO_KEYWORDS: tuple[str, ...] = (
    "fed", "fomc", "cpi", "inflation", "rate hike", "rate cut",
    "sec ", "etf", "hack", "exploit", "tariff", "liquidation", "ban",
)


@dataclass
class MacroIntel:
    fear_greed_value: int | None = None
    fear_greed_label: str | None = None
    fear_greed_prev: int | None = None
    btc_dominance_pct: float | None = None
    mcap_24h_pct: float | None = None
    btc_oi_usd: float | None = None
    btc_oi_4h_pct: float | None = None
    btc_ls_ratio: float | None = None
    btc_taker_buy_pct: float | None = None
    btc_funding_pct: float | None = None
    btc_liq_longs_usd: float | None = None
    btc_liq_shorts_usd: float | None = None
    cme_btc_oi_usd: float | None = None
    headlines: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CoinDerivatives:
    symbol: str
    oi_usd: float | None = None
    oi_4h_pct: float | None = None
    ls_ratio: float | None = None
    taker_buy_pct: float | None = None
    funding_pct: float | None = None
    liq_longs_usd: float | None = None
    liq_shorts_usd: float | None = None
    matched_headlines: list[str] = field(default_factory=list)


def _base_ccy(symbol: str) -> str:
    clean = symbol.upper().replace("/", "").replace(":USDT", "")
    return clean[:-4] if clean.endswith("USDT") else clean


def _fmt_compact_usd(val: float | None) -> str:
    if val is None:
        return "N/A"
    abs_v = abs(val)
    if abs_v >= 1e9:
        return f"${val / 1e9:.2f}B"
    if abs_v >= 1e6:
        return f"${val / 1e6:.2f}M"
    if abs_v >= 1e3:
        return f"${val / 1e3:.0f}K"
    return f"${val:.0f}"


def _is_ci() -> bool:
    return os.getenv("GITHUB_ACTIONS", "").lower() == "true"


def fetch_fear_greed(timeout: int = 5) -> tuple[int | None, str | None, int | None]:
    try:
        r = _get_session().get("https://api.alternative.me/fng/?limit=2", headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return None, None, None
        data = r.json().get("data") or []
        if not data:
            return None, None, None
        val = int(data[0]["value"])
        label = str(data[0].get("value_classification", ""))
        prev = int(data[1]["value"]) if len(data) > 1 else None
        return val, label, prev
    except Exception as exc:
        logger.debug("Fear & Greed fetch failed: %s", exc)
        return None, None, None


def fetch_global_market(timeout: int = 5) -> tuple[float | None, float | None]:
    try:
        r = _get_session().get("https://api.coingecko.com/api/v3/global", headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return None, None
        d = r.json().get("data") or {}
        btc_dom = d.get("market_cap_percentage", {}).get("btc")
        mcap_24h = d.get("market_cap_change_percentage_24h_usd")
        return (
            round(float(btc_dom), 2) if btc_dom is not None else None,
            round(float(mcap_24h), 2) if mcap_24h is not None else None,
        )
    except Exception as exc:
        logger.debug("CoinGecko global fetch failed: %s", exc)
        return None, None


def fetch_funding_rate_pct(symbol: str, timeout: int = 4) -> float | None:
    endpoints = ["okx", "binance"] if _is_ci() else ["binance", "okx"]
    ccy = _base_ccy(symbol)
    for src in endpoints:
        try:
            if src == "binance":
                r = _get_session().get(
                    f"{PUBLIC_FAPI_URL}/fapi/v1/premiumIndex",
                    params={"symbol": symbol},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                )
                if r.status_code == 200:
                    rate = r.json().get("lastFundingRate")
                    if rate is not None:
                        return round(float(rate) * 100.0, 4)
            else:
                r = _get_session().get(
                    "https://www.okx.com/api/v5/public/funding-rate",
                    params={"instId": f"{ccy}-USDT-SWAP"},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                )
                if r.status_code == 200:
                    data = r.json().get("data") or []
                    if data and data[0].get("fundingRate") is not None:
                        return round(float(data[0]["fundingRate"]) * 100.0, 4)
        except Exception:
            continue
    return None


def fetch_okx_oi_and_change(symbol: str, timeout: int = 5) -> tuple[float | None, float | None]:
    """Return (current_oi_usd, oi_4h_change_pct) from OKX public rubik API."""
    ccy = _base_ccy(symbol)
    try:
        r = _get_session().get(
            "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume",
            params={"ccy": ccy, "period": "1H"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, None
        rows = r.json().get("data") or []
        if not rows:
            return None, None
        # Rows are newest-first: [ts, oiUsd, volUsd]
        cur_oi = float(rows[0][1])
        oi_4h_pct = None
        if len(rows) >= 5:
            prev_oi = float(rows[4][1])
            if prev_oi > 0:
                oi_4h_pct = round(((cur_oi - prev_oi) / prev_oi) * 100.0, 2)
        return cur_oi, oi_4h_pct
    except Exception as exc:
        logger.debug("OKX OI fetch failed for %s: %s", symbol, exc)
        return None, None


def fetch_okx_ls_ratio(symbol: str, timeout: int = 5) -> float | None:
    """Return global accounts Long/Short ratio from OKX public rubik API."""
    ccy = _base_ccy(symbol)
    try:
        r = _get_session().get(
            "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio",
            params={"ccy": ccy, "period": "1H"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        rows = r.json().get("data") or []
        if not rows:
            return None
        return round(float(rows[0][1]), 2)
    except Exception as exc:
        logger.debug("OKX L/S ratio fetch failed for %s: %s", symbol, exc)
        return None


def fetch_okx_taker_buy_pct(symbol: str, buckets: int = 4, timeout: int = 5) -> float | None:
    """Return aggressive taker buy share (%) over the last N 1H buckets.

    IMPORTANT: Per OKX docs, rubik/stat/taker-volume returns [ts, sellVol, buyVol] (sell FIRST!).
    """
    ccy = _base_ccy(symbol)
    try:
        r = _get_session().get(
            "https://www.okx.com/api/v5/rubik/stat/taker-volume",
            params={"ccy": ccy, "instType": "CONTRACTS", "period": "1H"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        rows = (r.json().get("data") or [])[:buckets]
        if not rows:
            return None
        sell_sum = sum(float(row[1]) for row in rows)
        buy_sum = sum(float(row[2]) for row in rows)
        total = buy_sum + sell_sum
        if total <= 0:
            return None
        return round((buy_sum / total) * 100.0, 1)
    except Exception as exc:
        logger.debug("OKX taker volume fetch failed for %s: %s", symbol, exc)
        return None


def fetch_okx_liquidations(symbol: str, timeout: int = 5) -> tuple[float | None, float | None]:
    """Return (long_liq_usd, short_liq_usd) across recent filled OKX perp liquidation orders."""
    ccy = _base_ccy(symbol)
    try:
        r = _get_session().get(
            "https://www.okx.com/api/v5/public/liquidation-orders",
            params={"instType": "SWAP", "uly": f"{ccy}-USDT", "state": "filled", "limit": 50},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, None
        groups = r.json().get("data") or []
        long_usd = 0.0
        short_usd = 0.0
        for g in groups:
            for d in g.get("details") or []:
                pos_side = str(d.get("posSide") or "").lower()
                px = float(d.get("bkPx") or 0.0)
                sz = float(d.get("sz") or 0.0)
                # Verified OKX SWAP contract sizes (base coins per contract)
                ct_mult = OKX_CT_VAL.get(ccy, 1.0)
                notional = px * sz * ct_mult
                if pos_side == "long":
                    long_usd += notional
                elif pos_side == "short":
                    short_usd += notional
        return round(long_usd, 0), round(short_usd, 0)
    except Exception as exc:
        logger.debug("OKX liquidation fetch failed for %s: %s", symbol, exc)
        return None, None


def fetch_coinglass_cme_btc_oi(timeout: int = 5) -> float | None:
    """Optional hook: fetches CME BTC Futures OI if COINGLASS_API_KEY is configured."""
    api_key = os.getenv("COINGLASS_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        r = _get_session().get(
            "https://open-api-v4.coinglass.com/api/futures/open-interest/exchange-list",
            params={"symbol": "BTC"},
            headers={"CG-API-KEY": api_key, **HTTP_HEADERS},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        for row in r.json().get("data") or []:
            if str(row.get("exchange", "")).upper() == "CME":
                oi = row.get("open_interest_usd") or row.get("openInterest")
                if oi is not None:
                    return float(oi)
    except Exception as exc:
        logger.debug("CoinGlass CME OI fetch failed: %s", exc)
    return None


def fetch_recent_headlines(max_age_hours: int = 12, timeout: int = 5) -> list[dict[str, str]]:
    """Fetch recent crypto headlines from public RSS feeds (Cointelegraph + Cryptonews)."""
    feeds = [
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("Cryptonews", "https://cryptonews.com/news/feed/"),
    ]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    results: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    for source, url in feeds:
        try:
            r = _get_session().get(url, headers=HTTP_HEADERS, timeout=timeout)
            if r.status_code != 200:
                continue
            root = ET.fromstring(r.content)
            for item in root.findall("./channel/item")[:15]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if not title or title.lower() in seen_titles:
                    continue
                if pub:
                    try:
                        dt = parsedate_to_datetime(pub)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if dt < cutoff:
                            continue
                    except Exception:
                        pass
                seen_titles.add(title.lower())
                results.append({"source": source, "title": title, "pubDate": pub})
        except Exception as exc:
            logger.debug("RSS fetch failed (%s): %s", source, exc)
    return results


def _clean_google_headline(raw_title: str) -> str:
    """Format 'Headline - Source' cleanly as 'Headline (Source)' and trim gently."""
    title = raw_title.strip()
    source = ""
    if " - " in title:
        parts = title.rsplit(" - ", 1)
        if 2 <= len(parts[1]) <= 28:
            title, source = parts[0].strip(), parts[1].strip()
    if len(title) > 84:
        title = title[:81].rstrip(" ,;:-") + "…"
    return f"{title} ({source})" if source else title


_AMBIGUOUS_TICKERS: frozenset[str] = frozenset({
    "NEAR", "OP", "LINK", "ATOM", "DOT", "UNI", "APT", "ARB", "FIL",
    "TIA", "INJ", "FET", "SEI", "ETC", "SOL", "ADA", "SUI", "RENDER",
    "ALGO", "TRX", "TON", "ICE", "ONE", "RUN", "OM", "ETH", "GAS",
})


def _headline_matches_coin(symbol: str, raw_title: str) -> bool:
    """Strictly match a headline to a coin using word boundaries (and uppercase for English-word tickers)."""
    sym = symbol.upper()
    ccy = _base_ccy(sym)
    title_low = raw_title.lower()
    # Explicit $TICKER mention (e.g. $SOL, $NEAR, $OP) always matches
    if re.search(rf"\${re.escape(ccy)}\b", raw_title, flags=re.IGNORECASE):
        return True
    for kw in COIN_KEYWORDS.get(sym, ()):
        k = kw.strip().lower()
        if not k:
            continue
        # Short / English-word ticker symbols must appear uppercase (e.g. "NEAR" not "near", "OP" not "op")
        if k == ccy.lower() and ccy in _AMBIGUOUS_TICKERS:
            if re.search(rf"\b{re.escape(ccy)}\b", raw_title):
                return True
        elif k == "render":
            if re.search(r"\b(?:RENDER|Render)\b", raw_title):
                return True
        elif k == "ripple":
            if re.search(r"\b(?:Ripple|RIPPLE)\b", raw_title):
                return True
        elif k in ("sui", "etc", "near", "link", "atom", "dot", "uni", "op", "sei", "fet", "fil"):
            if re.search(rf"\b{re.escape(k.upper())}\b", raw_title):
                return True
        else:
            if re.search(rf"\b{re.escape(k)}\b", title_low):
                return True
    return False


def fetch_coin_news(symbol: str, limit: int = 2, timeout: int = 4) -> list[str]:
    """Fetch fresh, genuinely ticker-specific headlines via Google News RSS (free, no key)."""
    query = COIN_NEWS_QUERIES.get(symbol.upper()) or f"{_base_ccy(symbol)}+crypto+when:2d"
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    hits: list[str] = []
    seen: set[str] = set()
    try:
        r = _get_session().get(url, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.content)
        for item in root.findall("./channel/item")[:10]:
            raw = (item.findtext("title") or "").strip()
            if not raw:
                continue
            low = raw.lower()
            if any(noise in low for noise in NEWS_NOISE_TERMS):
                continue
            if not _headline_matches_coin(symbol, raw):
                continue
            cleaned = _clean_google_headline(raw)
            norm = cleaned.lower()[:45]
            if norm in seen:
                continue
            seen.add(norm)
            hits.append(cleaned)
            if len(hits) >= limit:
                break
    except Exception as exc:
        logger.debug("Google News RSS failed for %s: %s", symbol, exc)
    return hits


def _format_age_tag(dt: datetime | None, now: datetime | None = None) -> str:
    if dt is None:
        return ""
    ref = now or datetime.now(timezone.utc)
    secs = max(0, int((ref - dt).total_seconds()))
    if secs < 3600:
        return f"{max(1, secs // 60)}m ago"
    if secs < 86400:
        return f"{secs // 3600}h ago"
    return f"{secs // 86400}d ago"


def _clean_x_post(raw_title: str, max_len: int = 132) -> str:
    """Strip trailing ' - X', t.co links, and collapse whitespace to a crisp mobile preview."""
    text = raw_title.strip()
    if text.endswith(" - X"):
        text = text[:-4].strip()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" ·|-:")
    if len(text) > max_len:
        cut = text[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
        text = (cut if len(cut) >= 60 else text[: max_len - 3].rstrip(" ,;:-")) + "…"
    return text


_X_ALPHA_RE = re.compile(
    r"\b(?:just in|breaking|update|alert|new:|etf|sec|dump(?:ed|s)?|buy(?:s|ing)?|"
    r"burn(?:s|ed)?|launch(?:ed|es)?|live|upgrade|hack|exploit|listing|whale|"
    r"mainnet|partnership|inflow|outflow|acquire|billion|million)\b|\$[0-9]",
    flags=re.IGNORECASE,
)


def _score_x_lead(cleaned: str, dt: datetime | None, now: datetime) -> float:
    """Rank breaking, factual, recent X leads above casual opinion rants or questions."""
    age_h = (now - dt).total_seconds() / 3600.0 if dt is not None else 48.0
    score = max(0.0, 36.0 - age_h) * 0.4  # recency bonus (up to +14.4)
    if _X_ALPHA_RE.search(cleaned):
        score += 10.0
    if re.match(r"^(?:just in|breaking|update|alert|new:)\b", cleaned, flags=re.IGNORECASE):
        score += 6.0
    if re.match(r"^(?:why |what |how |should |do you |is it |are we )", cleaned, flags=re.IGNORECASE):
        score -= 8.0
    return score


def fetch_coin_x_news(
    symbol: str,
    limit: int = 1,
    max_age_hours: int = 72,
    timeout: int = 4,
) -> list[str]:
    """Fetch fresh, breaking X (Twitter) posts indexed in public Google News RSS (100% free, no login)."""
    sym = symbol.upper()
    query = COIN_X_QUERIES.get(sym) or f'site:x.com ("${_base_ccy(sym)}" OR "{_base_ccy(sym)}" crypto) when:3d'
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)
    candidates: list[tuple[float, datetime | None, str]] = []
    seen: set[str] = set()
    try:
        r = _get_session().get(url, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.content)
        for item in root.findall("./channel/item")[:25]:
            raw = (item.findtext("title") or "").strip()
            if not raw:
                continue
            low = raw.lower()
            if any(noise in low for noise in NEWS_NOISE_TERMS) or any(noise in low for noise in X_NOISE_TERMS):
                continue
            if "live member report" in low or "ripple of " in low or "ripple effect" in low:
                continue
            cleaned = _clean_x_post(raw)
            if len(cleaned) < 28 or cleaned.startswith("@"):
                continue
            # Match strictly within the visible preview so multi-coin spam lists don't leak in
            if not _headline_matches_coin(sym, cleaned):
                continue
            dt: datetime | None = None
            pub = (item.findtext("pubDate") or "").strip()
            if pub:
                try:
                    parsed = parsedate_to_datetime(pub)
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    if parsed < cutoff:
                        continue
                    dt = parsed
                except Exception:
                    dt = None
            norm = re.sub(r"[^a-z0-9]", "", cleaned.lower())[:40]
            if norm in seen:
                continue
            seen.add(norm)
            candidates.append((_score_x_lead(cleaned, dt, now), dt, cleaned))
    except Exception as exc:
        logger.debug("Indexed X RSS fetch failed for %s: %s", symbol, exc)
        return []

    candidates.sort(key=lambda triple: triple[0], reverse=True)
    out: list[str] = []
    for _, dt, cleaned in candidates[:limit]:
        age = _format_age_tag(dt, now=now)
        out.append(f"𝕏 {cleaned} ({age})" if age else f"𝕏 {cleaned}")
    return out


def match_headlines(symbol: str, headlines: list[dict[str, str]], limit: int = 2, allow_macro_fallback: bool = False) -> list[str]:
    """Match strictly coin-specific headlines (macro fallback opt-in only for BTC/Market Pulse)."""
    hits: list[str] = []
    for h in headlines:
        raw = h["title"]
        t_low = raw.lower()
        if any(noise in t_low for noise in NEWS_NOISE_TERMS):
            continue
        if _headline_matches_coin(symbol, raw):
            hits.append(_clean_google_headline(raw))
            if len(hits) >= limit:
                return hits
    if allow_macro_fallback:
        for h in headlines:
            raw = h["title"]
            t_low = raw.lower()
            if any(noise in t_low for noise in NEWS_NOISE_TERMS):
                continue
            if any(re.search(rf"\b{re.escape(kw.strip())}\b", t_low) for kw in MACRO_KEYWORDS):
                cleaned = _clean_google_headline(raw)
                if cleaned not in hits:
                    hits.append(cleaned)
                    if len(hits) >= limit:
                        return hits
    return hits


def fetch_macro_intel() -> MacroIntel:
    """Fetch global sentiment, BTC dominance, BTC derivatives, optional CME OI, and headlines."""
    intel = MacroIntel()
    with ThreadPoolExecutor(max_workers=9) as pool:
        f_fg = pool.submit(fetch_fear_greed)
        f_gl = pool.submit(fetch_global_market)
        f_oi = pool.submit(fetch_okx_oi_and_change, "BTCUSDT")
        f_ls = pool.submit(fetch_okx_ls_ratio, "BTCUSDT")
        f_tk = pool.submit(fetch_okx_taker_buy_pct, "BTCUSDT")
        f_fr = pool.submit(fetch_funding_rate_pct, "BTCUSDT")
        f_lq = pool.submit(fetch_okx_liquidations, "BTCUSDT")
        f_cm = pool.submit(fetch_coinglass_cme_btc_oi)
        f_nw = pool.submit(fetch_recent_headlines)

        intel.fear_greed_value, intel.fear_greed_label, intel.fear_greed_prev = f_fg.result()
        intel.btc_dominance_pct, intel.mcap_24h_pct = f_gl.result()
        intel.btc_oi_usd, intel.btc_oi_4h_pct = f_oi.result()
        intel.btc_ls_ratio = f_ls.result()
        intel.btc_taker_buy_pct = f_tk.result()
        intel.btc_funding_pct = f_fr.result()
        intel.btc_liq_longs_usd, intel.btc_liq_shorts_usd = f_lq.result()
        intel.cme_btc_oi_usd = f_cm.result()
        intel.headlines = f_nw.result()
    return intel


def fetch_coin_derivatives(symbol: str, macro: MacroIntel | None = None) -> CoinDerivatives:
    """Fetch coin-level OI, L/S ratio, taker flow, funding, liquidations, X leads, and ticker news."""
    if symbol == "BTCUSDT" and macro is not None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_x = pool.submit(fetch_coin_x_news, "BTCUSDT", 1)
            f_n = pool.submit(fetch_coin_news, "BTCUSDT", 1)
            btc_news = f_x.result() or f_n.result() or match_headlines("BTCUSDT", macro.headlines, limit=1)
        return CoinDerivatives(
            symbol=symbol,
            oi_usd=macro.btc_oi_usd,
            oi_4h_pct=macro.btc_oi_4h_pct,
            ls_ratio=macro.btc_ls_ratio,
            taker_buy_pct=macro.btc_taker_buy_pct,
            funding_pct=macro.btc_funding_pct,
            liq_longs_usd=macro.btc_liq_longs_usd,
            liq_shorts_usd=macro.btc_liq_shorts_usd,
            matched_headlines=btc_news,
        )

    cd = CoinDerivatives(symbol=symbol)
    with ThreadPoolExecutor(max_workers=7) as pool:
        f_oi = pool.submit(fetch_okx_oi_and_change, symbol)
        f_ls = pool.submit(fetch_okx_ls_ratio, symbol)
        f_tk = pool.submit(fetch_okx_taker_buy_pct, symbol)
        f_fr = pool.submit(fetch_funding_rate_pct, symbol)
        f_lq = pool.submit(fetch_okx_liquidations, symbol)
        f_x = pool.submit(fetch_coin_x_news, symbol, 1)
        f_nw = pool.submit(fetch_coin_news, symbol, 1)

        cd.oi_usd, cd.oi_4h_pct = f_oi.result()
        cd.ls_ratio = f_ls.result()
        cd.taker_buy_pct = f_tk.result()
        cd.funding_pct = f_fr.result()
        cd.liq_longs_usd, cd.liq_shorts_usd = f_lq.result()
        coin_news = f_x.result() or f_nw.result()

    if not coin_news and macro is not None and macro.headlines:
        coin_news = match_headlines(symbol, macro.headlines, limit=1, allow_macro_fallback=False)
    cd.matched_headlines = coin_news
    return cd


def analyze_derivative_warnings(direction: str, cd: CoinDerivatives) -> list[str]:
    """Generate concise, honest crowding / squeeze / news flags for a trade alert."""
    notes: list[str] = []
    if cd.funding_pct is not None:
        if direction == "LONG" and cd.funding_pct > 0.05:
            notes.append(f"High funding ({cd.funding_pct:+.3f}%) — longs crowded")
        elif direction == "SHORT" and cd.funding_pct < -0.05:
            notes.append(f"Neg funding ({cd.funding_pct:+.3f}%) — shorts crowded")

    if cd.ls_ratio is not None:
        if direction == "LONG" and cd.ls_ratio >= 2.5:
            notes.append(f"Retail heavily long (L/S {cd.ls_ratio:.2f}) — watch flush")
        elif direction == "SHORT" and cd.ls_ratio <= 0.55:
            notes.append(f"Retail heavily short (L/S {cd.ls_ratio:.2f}) — squeeze risk")

    if cd.oi_4h_pct is not None:
        if direction == "LONG" and cd.oi_4h_pct <= -1.0:
            notes.append(f"OI falling ({cd.oi_4h_pct:+.2f}%) — short covering")
        elif direction == "SHORT" and cd.oi_4h_pct <= -1.0:
            notes.append(f"OI falling ({cd.oi_4h_pct:+.2f}%) — long flush")

    return notes


_SEVERE_RISK_RE = re.compile(
    r"\b(?:hack(?:ed|er|s)?|stole|stolen|exploit(?:ed)?|delist(?:ed|ing)?|insolvent|bankrupt(?:cy)?|"
    r"lawsuit|sued|indict(?:ed|ment)?|sec charges?|halted|outage|breach|rug ?pull|"
    r"bans?|banned)\b",
    flags=re.IGNORECASE,
)
_BEARISH_NEWS_RE = re.compile(
    r"\b(?:dump(?:ed|s)?|crash(?:ed|es)?|outflows?|token unlock|sell-?off|liquidat(?:ed|ions?))\b",
    flags=re.IGNORECASE,
)
_BULLISH_NEWS_RE = re.compile(
    r"\b(?:etf approv(?:ed|al)|inflows?|buyback|burns?|mainnet|partnership|listing)\b",
    flags=re.IGNORECASE,
)
_RHETORICAL_NEWS_RE = re.compile(
    r"^(?:what would happen|could |will |is |would )",
    flags=re.IGNORECASE,
)


def analyze_headline_warnings(direction: str, headlines: list[str] | None) -> list[str]:
    """Return at most 1 concise risk or directional-conflict warning from X/news leads."""
    if not headlines:
        return []
    for raw in headlines:
        # Normalize stylized Unicode bold/italic fonts (common on X) and strip wrapper tags
        text = unicodedata.normalize("NFKC", raw)
        text = re.sub(r"^𝕏\s*", "", text).strip()
        text = re.sub(r"\s*\(\d+[mhd]\s+ago\)\s*$", "", text).strip()
        if _RHETORICAL_NEWS_RE.search(text):
            continue
        m = _SEVERE_RISK_RE.search(text)
        if m:
            kw = m.group(0).lower()
            return [f"Risk headline ('{kw}') — verify before entry"]
        if direction == "LONG":
            m_bear = _BEARISH_NEWS_RE.search(text)
            if m_bear:
                kw = m_bear.group(0).lower()
                return [f"Bearish headline ('{kw}') vs LONG — cautious"]
        elif direction == "SHORT":
            m_bull = _BULLISH_NEWS_RE.search(text)
            if m_bull:
                kw = m_bull.group(0).lower()
                return [f"Bullish headline ('{kw}') vs SHORT — cautious"]
    return []


def _oi_tag(oi_4h_pct: float | None) -> str:
    if oi_4h_pct is None:
        return ""
    if oi_4h_pct >= 0.6:
        return f" (<code>{oi_4h_pct:+.1f}%</code> · Build)"
    if oi_4h_pct <= -0.6:
        return f" (<code>{oi_4h_pct:+.1f}%</code> · Unwind)"
    return f" (<code>{oi_4h_pct:+.1f}%</code> · Flat)"


def _html_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def format_derivatives_block(cd: CoinDerivatives, macro: MacroIntel | None) -> str:
    """Crisp, iPhone-width HTML block with dynamic OI read, flow, liquidations & ticker news."""
    lines: list[str] = []

    oi_part = f"OI <code>{_fmt_compact_usd(cd.oi_usd)}</code>{_oi_tag(cd.oi_4h_pct)}"
    ls_part = f"L/S <code>{cd.ls_ratio:.2f}</code>" if cd.ls_ratio is not None else "L/S <code>N/A</code>"
    lines.append(f"🧲 {oi_part} · {ls_part}")

    flow_parts: list[str] = []
    if cd.taker_buy_pct is not None:
        flow_parts.append(f"Taker Buy <code>{cd.taker_buy_pct:.1f}%</code>")
    if cd.funding_pct is not None:
        flow_parts.append(f"Fund <code>{cd.funding_pct:+.3f}%</code>")
    if flow_parts:
        lines.append("💸 " + " · ".join(flow_parts))

    if cd.liq_longs_usd is not None and cd.liq_shorts_usd is not None and (cd.liq_longs_usd + cd.liq_shorts_usd) > 0:
        lines.append(
            f"💥 Liqs: L <code>{_fmt_compact_usd(cd.liq_longs_usd)}</code> · "
            f"S <code>{_fmt_compact_usd(cd.liq_shorts_usd)}</code>"
        )

    if macro is not None:
        m_parts: list[str] = []
        if macro.fear_greed_value is not None:
            m_parts.append(f"F&amp;G <code>{macro.fear_greed_value}</code> ({macro.fear_greed_label})")
        if macro.btc_dominance_pct is not None:
            m_parts.append(f"BTC.D <code>{macro.btc_dominance_pct:.1f}%</code>")
        if macro.cme_btc_oi_usd is not None:
            m_parts.append(f"CME <code>{_fmt_compact_usd(macro.cme_btc_oi_usd)}</code>")
        if m_parts:
            lines.append("🌍 " + " · ".join(m_parts))

    if cd.matched_headlines:
        lead = cd.matched_headlines[0]
        if lead.startswith("𝕏 "):
            lines.append(f"𝕏 <i>{_html_escape(lead[2:])}</i>")
        else:
            lines.append(f"📰 <i>{_html_escape(lead)}</i>")

    return "\n".join(lines)


def format_macro_heartbeat(
    macro: MacroIntel,
    btc_price: float | None,
    btc_24h_pct: float | None,
    btc_4h_bias: str,
    btc_1h_bias: str,
    scanned_pairs: int,
    elapsed_s: float,
    min_score: int,
    ist_now: str,
) -> str:
    """Clean Market Pulse card sent on manual heartbeat when 0 setups trigger."""
    fg_str = "N/A"
    if macro.fear_greed_value is not None:
        delta = ""
        if macro.fear_greed_prev is not None:
            d = macro.fear_greed_value - macro.fear_greed_prev
            delta = f" ({d:+d})"
        fg_str = f"<b>{macro.fear_greed_value}</b> — {macro.fear_greed_label}{delta}"

    btc_px_str = f"<code>${btc_price:,.2f}</code>" if btc_price is not None else "N/A"
    btc_chg_str = f" ({btc_24h_pct:+.2f}%)" if btc_24h_pct is not None else ""
    dom_str = f"<code>{macro.btc_dominance_pct:.1f}%</code>" if macro.btc_dominance_pct is not None else "N/A"
    mcap_str = f"<code>{macro.mcap_24h_pct:+.2f}%</code>" if macro.mcap_24h_pct is not None else "N/A"
    oi_str = f"<code>{_fmt_compact_usd(macro.btc_oi_usd)}</code>{_oi_tag(macro.btc_oi_4h_pct)}"
    ls_str = f"<code>{macro.btc_ls_ratio:.2f}</code>" if macro.btc_ls_ratio is not None else "N/A"
    tk_str = f"<code>{macro.btc_taker_buy_pct:.1f}%</code>" if macro.btc_taker_buy_pct is not None else "N/A"
    fr_str = f"<code>{macro.btc_funding_pct:+.3f}%</code>" if macro.btc_funding_pct is not None else "N/A"

    lines = [
        "🧭 <b>MARKET PULSE</b> · No Setup Right Now",
        "━━━━━━━━━━━━━━━━━━━━",
        f"₿ <b>BTC</b> {btc_px_str}{btc_chg_str}",
        f"📊 4H <b>{btc_4h_bias}</b> · 1H <b>{btc_1h_bias}</b>",
        f"😱 F&amp;G: {fg_str}",
        f"🌐 BTC.D {dom_str} · MCap 24h {mcap_str}",
        "━━━━━━━━━━━━━━━━━━━━",
        f"🧲 OI {oi_str}",
        f"⚖️ L/S {ls_str} · Taker Buy {tk_str}",
        f"💸 Funding {fr_str}",
    ]
    if macro.btc_liq_longs_usd is not None and macro.btc_liq_shorts_usd is not None:
        lines.append(
            f"💥 Liqs: L <code>{_fmt_compact_usd(macro.btc_liq_longs_usd)}</code> · "
            f"S <code>{_fmt_compact_usd(macro.btc_liq_shorts_usd)}</code>"
        )
    if macro.cme_btc_oi_usd is not None:
        lines.append(f"🏛 CME OI: <code>{_fmt_compact_usd(macro.cme_btc_oi_usd)}</code>")

    if macro.headlines:
        rel = match_headlines("BTCUSDT", macro.headlines, limit=1, allow_macro_fallback=True)
        chosen = rel[0] if rel else _clean_google_headline(macro.headlines[0]["title"])
        lines.append(f"\n📰 <i>{_html_escape(chosen)}</i>")

    lines.append(f"\n<i>{scanned_pairs} pairs · {elapsed_s:.1f}s · Min {min_score}/100</i>")
    lines.append(f"📅 {ist_now}")
    return "\n".join(lines)
