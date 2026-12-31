"""Public-endpoint Crypto Macro, Derivatives & Headline Intelligence module.

Aggregates real-time public market intelligence with no paid API keys required:
- Crypto Fear & Greed Index (alternative.me)
- BTC Dominance % & Total Market Cap 24h % (CoinGecko public global API)
- Open Interest (USD) & 4h OI Change % (OKX public rubik / Binance fapi)
- Long / Short Account Ratio (OKX public rubik / Binance fapi)
- Taker Buy / Sell Volume Flow over last 4h (OKX public rubik: [ts, sellVol, buyVol])
- Perpetual funding reference and settlement z-score (OKX SWAP only on GitHub Actions)
- Recent Filled Liquidations (long vs short count & notional USD, OKX public)
- Breaking Headlines Scan (Cointelegraph RSS + Cryptonews RSS via stdlib XML)
- Optional CoinGlass CME BTC Futures OI hook (auto-activates if COINGLASS_API_KEY is set)

All network calls use tight timeouts and fail gracefully so a single slow endpoint
never delays or breaks trade signal alerts.
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import requests

from config import PUBLIC_FAPI_URL
from market_access import DENIAL_STATUSES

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
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        retry = Retry(
            total=1,
            backoff_factor=0.35,
            status_forcelist=(429, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry)
        s.mount("https://", adapter)
        # Do not hide a denial (including 429 + Retry-After) from the funding guard.
        for prefix in (f"{PUBLIC_FAPI_URL}/fapi/", "https://www.okx.com/api/v5/public/funding-rate"):
            s.mount(prefix, HTTPAdapter(max_retries=0))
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
    "ZECUSDT": ("zcash", "zec"),
    "HYPEUSDT": ("hyperliquid", "hype"),
    "STRKUSDT": ("starknet", "strk"),
    "TAOUSDT": ("bittensor", "tao"),
    "ENAUSDT": ("ethena", "ena"),
    "DASHUSDT": ("dash",),
    "WLDUSDT": ("worldcoin", "wld"),
    "ARKMUSDT": ("arkham", "arkm"),
    "ONDOUSDT": ("ondo",),
    "ZROUSDT": ("layerzero", "zro"),
    "ZENUSDT": ("horizen", "zen"),
    "QNTUSDT": ("quant", "qnt"),
    "POLUSDT": ("polygon", "pol"),
    "ETHFIUSDT": ("ether.fi", "ethfi"),
    "LDOUSDT": ("lido", "ldo"),
    "ARUSDT": ("arweave", "ar"),
    "CRVUSDT": ("curve", "crv"),
    "STXUSDT": ("stacks", "stx"),
    "JUPUSDT": ("jupiter", "jup"),
}
# Verified OKX USDT-SWAP contract sizes (base coin per contract) for exact liquidation USD math
OKX_CT_VAL: dict[str, float] = {
    "BTC": 0.01, "ETH": 0.1, "SOL": 1.0, "XRP": 100.0, "BNB": 0.01,
    "NEAR": 10.0, "DOGE": 1000.0, "TRX": 1000.0, "ADA": 100.0, "SUI": 1.0,
    "UNI": 1.0, "LTC": 1.0, "LINK": 1.0, "AVAX": 1.0, "AAVE": 0.1,
    "ARB": 10.0, "INJ": 0.1, "ALGO": 10.0, "FET": 10.0, "HBAR": 100.0,
    "XLM": 100.0, "BCH": 0.1, "ICP": 0.01, "OP": 1.0, "FIL": 0.1,
    "RENDER": 1.0, "DOT": 1.0, "TIA": 1.0, "APT": 1.0, "ATOM": 1.0,
    "ZEC": 0.01, "HYPE": 0.1, "STRK": 1.0, "TAO": 0.01, "ENA": 10.0,
    "DASH": 0.01, "WLD": 1.0, "ARKM": 1.0, "ONDO": 10.0, "ZRO": 1.0,
    "ZEN": 0.1, "QNT": 1.0, "POL": 10.0, "ETHFI": 1.0, "LDO": 1.0,
    "AR": 0.1, "CRV": 1.0, "ETC": 10.0, "STX": 10.0, "JUP": 10.0,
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
    "ZECUSDT": "Zcash+ZEC+crypto+when:2d",
    "HYPEUSDT": "Hyperliquid+HYPE+crypto+when:2d",
    "STRKUSDT": "Starknet+STRK+crypto+when:2d",
    "TAOUSDT": "Bittensor+TAO+crypto+when:2d",
    "ENAUSDT": "Ethena+ENA+crypto+when:2d",
    "DASHUSDT": "Dash+DASH+crypto+when:2d",
    "WLDUSDT": "Worldcoin+WLD+crypto+when:2d",
    "ARKMUSDT": "Arkham+ARKM+crypto+when:2d",
    "ONDOUSDT": "Ondo+ONDO+crypto+when:2d",
    "ZROUSDT": "LayerZero+ZRO+crypto+when:2d",
    "ZENUSDT": "Horizen+ZEN+crypto+when:2d",
    "QNTUSDT": "Quant+QNT+crypto+when:2d",
    "POLUSDT": "Polygon+POL+crypto+when:2d",
    "ETHFIUSDT": "Ether.fi+ETHFI+crypto+when:2d",
    "LDOUSDT": "Lido+LDO+crypto+when:2d",
    "ARUSDT": "Arweave+AR+crypto+when:2d",
    "CRVUSDT": "Curve+CRV+crypto+when:2d",
    "ETCUSDT": "Ethereum+Classic+ETC+crypto+when:2d",
    "STXUSDT": "Stacks+STX+crypto+when:2d",
    "JUPUSDT": "Jupiter+JUP+crypto+when:2d",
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
    "ZECUSDT": 'site:x.com (Zcash crypto OR "$ZEC") when:3d',
    "HYPEUSDT": 'site:x.com (Hyperliquid crypto OR "$HYPE") when:3d',
    "STRKUSDT": 'site:x.com (Starknet crypto OR "$STRK") when:3d',
    "TAOUSDT": 'site:x.com (Bittensor crypto OR "$TAO") when:3d',
    "ENAUSDT": 'site:x.com (Ethena crypto OR "$ENA") when:3d',
    "DASHUSDT": 'site:x.com (Dash crypto OR "$DASH") when:3d',
    "WLDUSDT": 'site:x.com (Worldcoin crypto OR "$WLD") when:3d',
    "ARKMUSDT": 'site:x.com (Arkham crypto OR "$ARKM") when:3d',
    "ONDOUSDT": 'site:x.com (Ondo crypto OR "$ONDO") when:3d',
    "ZROUSDT": 'site:x.com (LayerZero crypto OR "$ZRO") when:3d',
    "ZENUSDT": 'site:x.com (Horizen crypto OR "$ZEN") when:3d',
    "QNTUSDT": 'site:x.com (Quant crypto OR "$QNT") when:3d',
    "POLUSDT": 'site:x.com (Polygon crypto OR "$POL") when:3d',
    "ETHFIUSDT": 'site:x.com (Ether.fi crypto OR "$ETHFI") when:3d',
    "LDOUSDT": 'site:x.com (Lido crypto OR "$LDO") when:3d',
    "ARUSDT": 'site:x.com (Arweave crypto OR "$AR") when:3d',
    "CRVUSDT": 'site:x.com (Curve crypto OR "$CRV") when:3d',
    "ETCUSDT": 'site:x.com (Ethereum Classic crypto OR "$ETC") when:3d',
    "STXUSDT": 'site:x.com (Stacks crypto OR "$STX") when:3d',
    "JUPUSDT": 'site:x.com (Jupiter crypto OR "$JUP") when:3d',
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
    btc_top_acct_ls: float | None = None
    btc_top_pos_ls: float | None = None
    btc_taker_buy_pct: float | None = None
    btc_funding_pct: float | None = None
    btc_basis_bps: float | None = None
    btc_book_imbalance: float | None = None
    btc_spread_bps: float | None = None
    btc_micro_bps: float | None = None
    btc_liq_longs_usd: float | None = None
    btc_liq_shorts_usd: float | None = None
    cme_btc_oi_usd: float | None = None
    dxy_price: float | None = None
    dxy_chg_pct: float | None = None
    vix_level: float | None = None
    vix_chg_pct: float | None = None
    spx_chg_pct: float | None = None
    stables_usd: float | None = None
    stables_7d_pct: float | None = None
    ethbtc_bias: str | None = None
    ethbtc_chg_pct: float | None = None
    mkt_breadth_4h_pct: float | None = None
    headlines: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CoinDerivatives:
    symbol: str
    oi_usd: float | None = None
    oi_4h_pct: float | None = None
    ls_ratio: float | None = None
    top_acct_ls: float | None = None
    top_pos_ls: float | None = None
    taker_buy_pct: float | None = None
    funding_pct: float | None = None
    basis_bps: float | None = None
    book_imbalance: float | None = None
    spread_bps: float | None = None
    micro_bps: float | None = None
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


_FAPI_LOCK = threading.Lock()
_FAPI_BLOCKED = False
_OKX_FUNDING_BLOCKED = False


def _funding_sources():
    """Both previews and settled history observe the same per-process access rules."""
    with _FAPI_LOCK:
        native = not _is_ci() and not _FAPI_BLOCKED
    if native:
        yield "binance"
    with _FAPI_LOCK:
        reference = not _OKX_FUNDING_BLOCKED
    if reference:
        yield "okx"


def _funding_ok(source: str, status: int) -> bool:
    global _FAPI_BLOCKED, _OKX_FUNDING_BLOCKED
    if status in DENIAL_STATUSES:
        with _FAPI_LOCK:
            if source == "binance":
                _FAPI_BLOCKED = True
            else:
                _OKX_FUNDING_BLOCKED = True
    return status == 200


def fetch_funding_rate_pct(symbol: str, timeout: int = 4) -> float | None:
    """Indicative rate for crowding warnings, distinct from settled feature history."""
    ccy = _base_ccy(symbol)
    for src in _funding_sources():
        try:
            if src == "binance":
                r = _get_session().get(
                    f"{PUBLIC_FAPI_URL}/fapi/v1/premiumIndex",
                    params={"symbol": symbol},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                    allow_redirects=False,
                )
                if not _funding_ok(src, r.status_code):
                    continue
                row = r.json()
                if row.get("symbol") != symbol:
                    continue
                rate = row.get("lastFundingRate")
            else:
                r = _get_session().get(
                    "https://www.okx.com/api/v5/public/funding-rate",
                    params={"instId": f"{ccy}-USDT-SWAP"},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                    allow_redirects=False,
                )
                if not _funding_ok(src, r.status_code):
                    continue
                payload = r.json()
                data = payload.get("data") or []
                if str(payload.get("code")) != "0" or len(data) != 1 or data[0].get("instId") != f"{ccy}-USDT-SWAP":
                    continue
                rate = data[0].get("fundingRate")
            if rate is not None and not isinstance(rate, bool) and math.isfinite(float(rate) * 100):
                return round(float(rate) * 100.0, 4)
        except Exception:
            continue
    return None


def _funding_window(rows: list[dict], now_ms: int, *, rate_key: str = "fundingRate") -> list[float]:
    """Use the training window, minimum observations and 12h as-of tolerance."""

    try:
        if any(isinstance(row[rate_key], bool) for row in rows):
            return []
        points = sorted((int(row["fundingTime"]), float(row[rate_key])) for row in rows)
    except (TypeError, ValueError, KeyError, OverflowError):
        return []
    if len(points) < 15 or not 0 <= now_ms - points[-1][0] <= 43_200_000:
        return []
    window = points[-90:]
    if len({ts for ts, _ in window}) != len(window):
        return []
    if any(ts <= 0 or not math.isfinite(rate) for ts, rate in window):
        return []
    return [rate for _, rate in window]


def fetch_funding_history_and_z(
    symbol: str,
    limit: int = 100,
    timeout: int = 5,
) -> tuple[float | None, float | None, str]:
    """Settled feature history, rolling z-score and explicit venue, or missing."""

    sym = symbol.upper().replace("/", "").replace(":USDT", "")
    ccy = _base_ccy(sym)
    for src in _funding_sources():
        try:
            if src == "binance":
                r = _get_session().get(
                    f"{PUBLIC_FAPI_URL}/fapi/v1/fundingRate",
                    params={"symbol": sym, "limit": max(30, min(1000, limit))},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                    allow_redirects=False,
                )
                if not _funding_ok(src, r.status_code):
                    continue
                rows = r.json()
                if any(row.get("symbol") != sym for row in rows):
                    continue
                src_label = "binance_fapi"
                rate_key = "fundingRate"
            else:
                r = _get_session().get(
                    "https://www.okx.com/api/v5/public/funding-rate-history",
                    params={"instId": f"{ccy}-USDT-SWAP", "limit": max(30, min(100, limit))},
                    headers=HTTP_HEADERS,
                    timeout=timeout,
                    allow_redirects=False,
                )
                if not _funding_ok(src, r.status_code):
                    continue
                payload = r.json()
                rows = payload.get("data") or []
                if str(payload.get("code")) != "0" or any(row.get("instId") != f"{ccy}-USDT-SWAP" for row in rows):
                    continue
                src_label = "okx_swap_ref"
                # OKX v5 funding-rate-history labels its *forecast* fundingRate.
                # Never substitute a forecast for a missing settlement.
                rate_key = "realizedRate"

            window = _funding_window(rows, int(datetime.now(timezone.utc).timestamp() * 1000), rate_key=rate_key)
            if not window:
                continue
            latest = window[-1]
            mean_r = sum(window) / len(window)
            var_r = sum((v - mean_r) ** 2 for v in window) / len(window)
            std_r = math.sqrt(var_r)
            fz = max(-4.0, min(4.0, (latest - mean_r) / std_r)) if std_r > 1e-12 else 0.0
            return latest, fz, src_label
        except Exception as exc:
            logger.debug("Funding history (%s) failed for %s: %s", src, sym, exc)
            continue
    return None, None, "none"


def _recent_hourly(rows, n, now_ms):
    """Require distinct, consecutive hourly observations. Reject stale or invalid feeds."""
    if not isinstance(rows, list) or not 1 <= n <= len(rows):
        return []
    try:
        points = sorted(rows, key=lambda row: int(row[0]), reverse=True)[:n]
        latest = int(points[0][0])
        if not 0 <= now_ms-latest <= 7200000:
            return []
        for index, row in enumerate(points):
            if int(row[0]) != latest-3600000*index or len(row) < 3:
                return []
            if any(isinstance(v, bool) or not 0 <= float(v) < math.inf for v in row[1:3]):
                return []
        return points
    except (IndexError, TypeError, ValueError, KeyError, OverflowError):
        return []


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
        rows = _recent_hourly(r.json().get("data"), 5, datetime.now(timezone.utc).timestamp()*1000)
        if not rows:
            return None, None
        cur, prev = float(rows[0][1]), float(rows[4][1])
        if min(cur, prev) <= 0 or not math.isfinite(100*cur/prev):
            return None, None
        return cur, round(100*(cur/prev-1), 2)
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
        rows = _recent_hourly(r.json().get("data"), buckets, datetime.now(timezone.utc).timestamp()*1000)
        if not rows:
            return None
        sell_sum = sum(float(row[1]) for row in rows)
        buy_sum = sum(float(row[2]) for row in rows)
        total = buy_sum + sell_sum
        if not 0 < total < math.inf:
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
        ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("Cryptonews", "https://cryptonews.com/news/feed/"),
    ]
    observed = datetime.now(timezone.utc)
    cutoff = observed - timedelta(hours=max_age_hours)
    results: list[dict[str, str]] = []
    seen_titles: set[str] = set()

    def _pull(feed: tuple[str, str]) -> list[dict[str, str]]:
        source, url = feed
        out: list[dict[str, str]] = []
        try:
            r = _get_session().get(url, headers=HTTP_HEADERS, timeout=timeout)
            if r.status_code != 200:
                return out
            root = ET.fromstring(r.content)
            for item in root.findall("./channel/item")[:15]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if not title or not pub:
                    continue
                try:
                    dt = parsedate_to_datetime(pub)
                    if dt.tzinfo is None or not cutoff <= dt <= observed:
                        continue
                except (TypeError, ValueError, OverflowError):
                    continue
                out.append({"source": source, "title": title, "pubDate": pub})
        except Exception as exc:
            logger.debug("RSS fetch failed (%s): %s", source, exc)
        return out

    with ThreadPoolExecutor(max_workers=len(feeds)) as pool:
        for batch in pool.map(_pull, feeds):
            for entry in batch:
                key = entry["title"].lower()
                if key in seen_titles:
                    continue
                seen_titles.add(key)
                results.append(entry)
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
    "ALGO", "TRX", "TON", "ICE", "ONE", "RUN", "HYPE", "AR", "DASH", "ZEN", "POL", "TAO", "OM", "ETH", "GAS",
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
        elif k == "optimism":
            if re.search(r"\b(?:Optimism|OPTIMISM)\b", raw_title):
                return True
        elif k == "stellar":
            if re.search(r"\b(?:Stellar|STELLAR)\b", raw_title):
                return True
        elif k in ("sui", "etc", "near", "link", "atom", "dot", "uni", "op", "sei", "fet", "fil"):
            if re.search(rf"\b{re.escape(k.upper())}\b", raw_title):
                return True
        else:
            if re.search(rf"\b{re.escape(k)}\b", title_low):
                return True
    return False


def fetch_coin_news(symbol: str, limit: int = 2, max_age_hours: int = 72, timeout: int = 4) -> list[str]:
    """Fetch fresh, genuinely ticker-specific headlines via Google News RSS (public, no key)."""
    query = COIN_NEWS_QUERIES.get(symbol.upper()) or quote_plus(f"{_base_ccy(symbol)} crypto when:2d")
    url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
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
            pub = (item.findtext("pubDate") or "").strip()
            if pub:
                try:
                    dt = parsedate_to_datetime(pub)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < cutoff:
                        continue
                except Exception:
                    pass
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
    """Fetch fresh, breaking X (Twitter) posts indexed in public Google News RSS (no API login)."""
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


def _fetch_okx_ratio(symbol: str, endpoint: str, timeout: int = 4) -> float | None:
    inst = f"{_base_ccy(symbol)}-USDT-SWAP"
    try:
        r = _get_session().get(
            endpoint,
            params={"instId": inst, "period": "1H", "limit": 1},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code == 200:
            rows = r.json().get("data") or []
            if rows and len(rows[0]) >= 2:
                return round(float(rows[0][1]), 2)
    except Exception as exc:
        logger.debug("OKX top-trader L/S failed (%s): %s", symbol, exc)
    return None


def _fetch_okx_px(symbol: str, url: str, params: dict[str, str], field_name: str, timeout: int = 4) -> float:
    try:
        r = _get_session().get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
        if r.status_code == 200:
            d = r.json().get("data") or []
            if d:
                return float(d[0].get(field_name) or 0.0)
    except Exception as exc:
        logger.debug("OKX basis leg failed (%s): %s", symbol, exc)
    return 0.0


def _basis_bps_from_px(mark_px: float, idx_px: float) -> float | None:
    if mark_px > 0 and idx_px > 0:
        return round((mark_px - idx_px) / idx_px * 10000.0, 1)
    return None


_OKX_TOP_ACCT_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-account-ratio-contract-top-trader"
_OKX_TOP_POS_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/long-short-position-ratio-contract-top-trader"
_OKX_MARK_URL = "https://www.okx.com/api/v5/public/mark-price"
_OKX_INDEX_URL = "https://www.okx.com/api/v5/market/index-tickers"


def fetch_okx_top_trader_ratios(symbol: str, timeout: int = 4) -> tuple[float | None, float | None]:
    """Fetch OKX top-trader (whale) account & position Long/Short ratios in parallel."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_fetch_okx_ratio, symbol, _OKX_TOP_ACCT_URL, timeout)
        f2 = pool.submit(_fetch_okx_ratio, symbol, _OKX_TOP_POS_URL, timeout)
        return f1.result(), f2.result()


def fetch_okx_basis_bps(symbol: str, timeout: int = 4) -> float | None:
    """Fetch perpetual mark-price minus spot index-price basis in bps (+ = perp premium)."""
    ccy = _base_ccy(symbol)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_m = pool.submit(_fetch_okx_px, symbol, _OKX_MARK_URL, {"instType": "SWAP", "instId": f"{ccy}-USDT-SWAP"}, "markPx", timeout)
        f_i = pool.submit(_fetch_okx_px, symbol, _OKX_INDEX_URL, {"instId": f"{ccy}-USDT"}, "idxPx", timeout)
        return _basis_bps_from_px(f_m.result(), f_i.result())


def fetch_orderbook_imbalance(symbol: str, timeout: int = 4) -> tuple[float | None, float | None]:
    return _depth_snapshot(symbol, timeout)[:2]


def _depth_snapshot(symbol: str, timeout: int = 4):
    """Fetch top-50 orderbook bid/ask USD imbalance in [-1, +1] and spread in bps.

    Only OKX swap depth belongs in this panel.
    """
    ccy = _base_ccy(symbol)
    s = _get_session()
    try:
        r = s.get(
            "https://www.okx.com/api/v5/market/books",
            params={"instId": f"{ccy}-USDT-SWAP", "sz": 50},
            headers=HTTP_HEADERS,
            timeout=timeout, allow_redirects=False,
        )
        if r.status_code == 200:
            data = r.json().get("data") or []
            if data:
                age = datetime.now(timezone.utc).timestamp() - int(data[0]["ts"]) / 1000
                if not -2 <= age <= 30:
                    return None, None, None
                bids = data[0].get("bids") or []
                asks = data[0].get("asks") or []
                if bids and asks:
                    for levels, side in ((bids, -1), (asks, 1)):
                        if any(not (0 < float(x[0]) < math.inf and 0 < float(x[1]) < math.inf)
                               for x in levels):
                            return None, None, None
                        if any(side*(float(b[0])-float(a[0])) <= 0 for a,b in zip(levels, levels[1:])):
                            return None, None, None
                    best_bid = float(bids[0][0])
                    best_ask = float(asks[0][0])
                    if not 0 < best_bid < best_ask < float("inf"):
                        return None, None, None
                    mid = (best_bid + best_ask) / 2.0
                    spread_bps = ((best_ask - best_bid) / mid * 10000.0) if mid > 0 else 0.0
                    ct_mult = OKX_CT_VAL.get(ccy, 1.0)
                    bid_usd = sum(float(b[0]) * float(b[1]) * ct_mult for b in bids)
                    ask_usd = sum(float(a[0]) * float(a[1]) * ct_mult for a in asks)
                    tot = bid_usd + ask_usd
                    if not 0 < min(bid_usd, ask_usd) <= tot < float("inf"):
                        return None, None, None
                    imb = (bid_usd - ask_usd) / tot
                    bid_qty, ask_qty = float(bids[0][1]), float(asks[0][1])
                    micro = spread_bps * .5 * (bid_qty-ask_qty)/(bid_qty+ask_qty)
                    return round(imb, 3), round(spread_bps, 2), round(micro, 4)
    except Exception as exc:
        logger.debug("OKX orderbook failed (%s): %s", symbol, exc)

    return None, None, None


def fetch_yahoo_quote(ticker: str, timeout: int = 4) -> tuple[float | None, float | None]:
    """Fetch latest price and 1-day % change from Yahoo Finance public chart API."""
    try:
        r = _get_session().get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
            params={"range": "5d", "interval": "1d"},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, None
        res = (r.json().get("chart", {}).get("result") or [None])[0]
        if not res:
            return None, None
        meta = res.get("meta") or {}
        closes = [float(x) for x in ((res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []) if x is not None]
        if not closes:
            return None, None
        px = float(meta.get("regularMarketPrice") or closes[-1])
        prev = closes[-2] if len(closes) >= 2 else meta.get("chartPreviousClose")
        chg = ((px - float(prev)) / float(prev) * 100.0) if (prev and float(prev) > 0) else None
        return round(px, 2), (round(chg, 2) if chg is not None else None)
    except Exception as exc:
        logger.debug("Yahoo quote failed (%s): %s", ticker, exc)
        return None, None


def fetch_stablecoin_supply(timeout: int = 5) -> tuple[float | None, float | None]:
    """Fetch total crypto stablecoin supply (USD) and 7-day % change from DefiLlama."""
    try:
        r = _get_session().get(
            "https://stablecoins.llama.fi/stablecoincharts/all",
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, None
        rows = r.json()
        if not isinstance(rows, list) or len(rows) < 8:
            return None, None
        cur = float(rows[-1]["totalCirculatingUSD"]["peggedUSD"])
        prev7 = float(rows[-8]["totalCirculatingUSD"]["peggedUSD"])
        chg7 = ((cur - prev7) / prev7 * 100.0) if prev7 > 0 else None
        return cur, (round(chg7, 2) if chg7 is not None else None)
    except Exception as exc:
        logger.debug("DefiLlama stablecoins failed: %s", exc)
        return None, None


def fetch_ethbtc_regime(timeout: int = 4) -> tuple[str | None, float | None]:
    """Fetch ETH/BTC 4H trend bias (ALT RISK-ON vs BTC SQUEEZE) & 24h % change."""
    try:
        r = _get_session().get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": "ETHBTC", "interval": "4h", "limit": 60},
            headers=HTTP_HEADERS,
            timeout=timeout,
        )
        if r.status_code != 200:
            return None, None
        rows = r.json()
        if not isinstance(rows, list) or len(rows) < 55:
            return None, None
        closes = [float(x[4]) for x in rows[:-1]]  # closed bars only
        # Simple EMA20 vs EMA50
        def _ema(vals: list[float], span: int) -> float:
            alpha = 2.0 / (span + 1.0)
            e = vals[0]
            for v in vals[1:]:
                e = alpha * v + (1.0 - alpha) * e
            return e
        e20, e50 = _ema(closes, 20), _ema(closes, 50)
        bias = "ALT+" if e20 > e50 * 1.001 else ("BTC+" if e20 < e50 * 0.999 else "FLAT")
        chg24 = ((closes[-1] - closes[-7]) / closes[-7] * 100.0) if len(closes) >= 7 and closes[-7] > 0 else None
        return bias, (round(chg24, 2) if chg24 is not None else None)
    except Exception as exc:
        logger.debug("ETHBTC regime fetch failed: %s", exc)
        return None, None


def fetch_macro_intel() -> MacroIntel:
    """Fetch global sentiment, TradFi macro (DXY/VIX/SPX), stablecoin liquidity, ETH/BTC, BTC whale/book data & headlines."""
    intel = MacroIntel()
    with ThreadPoolExecutor(max_workers=19) as pool:
        f_fg = pool.submit(fetch_fear_greed)
        f_gl = pool.submit(fetch_global_market)
        f_oi = pool.submit(fetch_okx_oi_and_change, "BTCUSDT")
        f_ls = pool.submit(fetch_okx_ls_ratio, "BTCUSDT")
        f_ta = pool.submit(_fetch_okx_ratio, "BTCUSDT", _OKX_TOP_ACCT_URL)
        f_tp = pool.submit(_fetch_okx_ratio, "BTCUSDT", _OKX_TOP_POS_URL)
        f_tk = pool.submit(fetch_okx_taker_buy_pct, "BTCUSDT")
        f_fr = pool.submit(fetch_funding_rate_pct, "BTCUSDT")
        f_bm = pool.submit(_fetch_okx_px, "BTCUSDT", _OKX_MARK_URL, {"instType": "SWAP", "instId": "BTC-USDT-SWAP"}, "markPx")
        f_bi = pool.submit(_fetch_okx_px, "BTCUSDT", _OKX_INDEX_URL, {"instId": "BTC-USDT"}, "idxPx")
        f_ob = pool.submit(_depth_snapshot, "BTCUSDT")
        f_lq = pool.submit(fetch_okx_liquidations, "BTCUSDT")
        f_cm = pool.submit(fetch_coinglass_cme_btc_oi)
        f_dx = pool.submit(fetch_yahoo_quote, "DX-Y.NYB")
        f_vx = pool.submit(fetch_yahoo_quote, "%5EVIX")
        f_sp = pool.submit(fetch_yahoo_quote, "%5EGSPC")
        f_st = pool.submit(fetch_stablecoin_supply)
        f_eb = pool.submit(fetch_ethbtc_regime)
        f_nw = pool.submit(fetch_recent_headlines)

        intel.fear_greed_value, intel.fear_greed_label, intel.fear_greed_prev = f_fg.result()
        intel.btc_dominance_pct, intel.mcap_24h_pct = f_gl.result()
        intel.btc_oi_usd, intel.btc_oi_4h_pct = f_oi.result()
        intel.btc_ls_ratio = f_ls.result()
        intel.btc_top_acct_ls, intel.btc_top_pos_ls = f_ta.result(), f_tp.result()
        intel.btc_taker_buy_pct = f_tk.result()
        intel.btc_funding_pct = f_fr.result()
        intel.btc_basis_bps = _basis_bps_from_px(f_bm.result(), f_bi.result())
        intel.btc_book_imbalance, intel.btc_spread_bps, intel.btc_micro_bps = f_ob.result()
        intel.btc_liq_longs_usd, intel.btc_liq_shorts_usd = f_lq.result()
        intel.cme_btc_oi_usd = f_cm.result()
        intel.dxy_price, intel.dxy_chg_pct = f_dx.result()
        intel.vix_level, intel.vix_chg_pct = f_vx.result()
        _, intel.spx_chg_pct = f_sp.result()
        intel.stables_usd, intel.stables_7d_pct = f_st.result()
        intel.ethbtc_bias, intel.ethbtc_chg_pct = f_eb.result()
        intel.headlines = f_nw.result()
    return intel


def fetch_coin_derivatives(symbol: str, macro: MacroIntel | None = None) -> CoinDerivatives:
    """Fetch coin-level OI, retail & whale L/S, basis, orderbook depth, taker flow, funding, liqs, X leads & news."""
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
            top_acct_ls=macro.btc_top_acct_ls,
            top_pos_ls=macro.btc_top_pos_ls,
            taker_buy_pct=macro.btc_taker_buy_pct,
            funding_pct=macro.btc_funding_pct,
            basis_bps=macro.btc_basis_bps,
            book_imbalance=macro.btc_book_imbalance,
            spread_bps=macro.btc_spread_bps,
            micro_bps=macro.btc_micro_bps,
            liq_longs_usd=macro.btc_liq_longs_usd,
            liq_shorts_usd=macro.btc_liq_shorts_usd,
            matched_headlines=btc_news,
        )

    ccy = _base_ccy(symbol)
    cd = CoinDerivatives(symbol=symbol)
    with ThreadPoolExecutor(max_workers=12) as pool:
        f_oi = pool.submit(fetch_okx_oi_and_change, symbol)
        f_ls = pool.submit(fetch_okx_ls_ratio, symbol)
        f_ta = pool.submit(_fetch_okx_ratio, symbol, _OKX_TOP_ACCT_URL)
        f_tp = pool.submit(_fetch_okx_ratio, symbol, _OKX_TOP_POS_URL)
        f_tk = pool.submit(fetch_okx_taker_buy_pct, symbol)
        f_fr = pool.submit(fetch_funding_rate_pct, symbol)
        f_bm = pool.submit(_fetch_okx_px, symbol, _OKX_MARK_URL, {"instType": "SWAP", "instId": f"{ccy}-USDT-SWAP"}, "markPx")
        f_bi = pool.submit(_fetch_okx_px, symbol, _OKX_INDEX_URL, {"instId": f"{ccy}-USDT"}, "idxPx")
        f_ob = pool.submit(_depth_snapshot, symbol)
        f_lq = pool.submit(fetch_okx_liquidations, symbol)
        f_x = pool.submit(fetch_coin_x_news, symbol, 1)
        f_nw = pool.submit(fetch_coin_news, symbol, 1)

        cd.oi_usd, cd.oi_4h_pct = f_oi.result()
        cd.ls_ratio = f_ls.result()
        cd.top_acct_ls, cd.top_pos_ls = f_ta.result(), f_tp.result()
        cd.taker_buy_pct = f_tk.result()
        cd.funding_pct = f_fr.result()
        cd.basis_bps = _basis_bps_from_px(f_bm.result(), f_bi.result())
        cd.book_imbalance, cd.spread_bps, cd.micro_bps = f_ob.result()
        cd.liq_longs_usd, cd.liq_shorts_usd = f_lq.result()
        coin_news = f_x.result() or f_nw.result()

    if not coin_news and macro is not None and macro.headlines:
        coin_news = match_headlines(symbol, macro.headlines, limit=1, allow_macro_fallback=False)
    cd.matched_headlines = coin_news
    return cd


def analyze_derivative_warnings(direction: str, cd: CoinDerivatives) -> list[str]:
    """Generate concise, honest crowding / squeeze / whale-divergence flags for a trade alert."""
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

    if cd.top_pos_ls is not None and cd.ls_ratio is not None:
        if direction == "LONG" and cd.ls_ratio >= 2.2 and cd.top_pos_ls <= 0.95:
            notes.append(f"Top traders net short ({cd.top_pos_ls:.2f}) vs retail ({cd.ls_ratio:.2f})")
        elif direction == "SHORT" and cd.ls_ratio <= 0.7 and cd.top_pos_ls >= 1.25:
            notes.append(f"Top traders net long ({cd.top_pos_ls:.2f}) vs retail ({cd.ls_ratio:.2f})")

    if cd.oi_4h_pct is not None and cd.oi_4h_pct <= -1.0:
        notes.append(f"OKX open interest down {abs(cd.oi_4h_pct):.2f}% in USD over 4h")

    return notes


def compute_live_intel_adjustment(
    direction: str,
    cd: CoinDerivatives,
    macro: MacroIntel | None,
) -> tuple[float, list[str], list[str]]:
    """Quantify real-time whale, orderbook, basis, flow, macro & news conviction delta.

    Returns (intel_delta in [-28, +18], reasons_for, risks_against) used BEFORE final
    top-K selection so live institutional orderflow genuinely re-ranks candidates.
    """
    d = 1.0 if direction == "LONG" else -1.0
    delta = 0.0
    pros: list[str] = []
    cons: list[str] = []

    # 1. Whale / Top-trader position bias (public smart-money positioning)
    if cd.top_pos_ls is not None:
        if (d > 0 and cd.top_pos_ls >= 1.20) or (d < 0 and cd.top_pos_ls <= 0.85):
            delta += 4.5
            pros.append(f"Whales {cd.top_pos_ls:.2f}")
        elif (d > 0 and cd.top_pos_ls <= 0.82) or (d < 0 and cd.top_pos_ls >= 1.25):
            delta -= 5.0
            cons.append(f"Whales oppose ({cd.top_pos_ls:.2f})")

    # 2. Retail vs whale trap divergence
    if cd.ls_ratio is not None:
        if d > 0 and cd.ls_ratio >= 2.6:
            delta -= 3.5 if (cd.top_pos_ls is None or cd.top_pos_ls > 1.0) else 6.0
        elif d < 0 and cd.ls_ratio <= 0.55:
            delta -= 3.5 if (cd.top_pos_ls is None or cd.top_pos_ls < 1.0) else 6.0
        elif (d > 0 and cd.ls_ratio <= 0.9) or (d < 0 and cd.ls_ratio >= 2.2):
            delta += 3.0
            pros.append("Contrarian retail")

    # 3. Real-time Taker Buy/Sell flow alignment
    if cd.taker_buy_pct is not None:
        aligned_flow = (cd.taker_buy_pct - 50.0) * d
        if aligned_flow >= 5.0:
            delta += 4.0
            pros.append(f"Taker {cd.taker_buy_pct:.0f}% buy" if d > 0 else f"Taker {100.0 - cd.taker_buy_pct:.0f}% sell")
        elif aligned_flow <= -6.0:
            delta -= 4.5
            cons.append(f"Taker flow against ({cd.taker_buy_pct:.0f}% buy)")

    # 4. Orderbook depth imbalance
    if cd.book_imbalance is not None:
        imb_aligned = cd.book_imbalance * d
        if imb_aligned >= 0.22:
            delta += 3.0
            pros.append(f"Book {cd.book_imbalance * 100:+.0f}%")
        elif imb_aligned <= -0.25:
            delta -= 3.0
            cons.append(f"Book wall ({cd.book_imbalance * 100:+.0f}%)")

    # 5. OI build vs unwind
    if cd.oi_4h_pct is not None:
        if cd.oi_4h_pct >= 0.8:
            delta += 2.5
            pros.append(f"OI {cd.oi_4h_pct:+.1f}% build")
        elif cd.oi_4h_pct <= -1.2:
            delta -= 3.0
            cons.append(f"OI {cd.oi_4h_pct:+.1f}% unwind")

    # 6. Funding & Perp-Spot Basis overheating
    if cd.funding_pct is not None and (cd.funding_pct * d) > 0.05:
        delta -= 3.0
    if cd.basis_bps is not None:
        b_aligned = cd.basis_bps * d
        if b_aligned > 18.0:
            delta -= 2.5
            cons.append(f"Overheated basis ({cd.basis_bps:+.0f}bps)")
        elif b_aligned < -12.0:
            delta += 2.0
            pros.append(f"Favorable basis ({cd.basis_bps:+.0f}bps)")

    # 7. Cross-market TradFi & liquidity regime
    if macro is not None:
        if macro.dxy_chg_pct is not None:
            if macro.dxy_chg_pct >= 0.6:
                delta += -3.0 * d  # strong USD hurts LONGs, helps SHORTs
            elif macro.dxy_chg_pct <= -0.5:
                delta += 2.5 * d
        if macro.vix_chg_pct is not None and macro.vix_chg_pct >= 10.0:
            delta += -3.0 * d
        if macro.spx_chg_pct is not None:
            if macro.spx_chg_pct >= 0.7:
                delta += 2.0 * d
            elif macro.spx_chg_pct <= -0.8:
                delta += -2.5 * d
        if macro.stables_7d_pct is not None:
            if macro.stables_7d_pct >= 0.8:
                delta += 1.5 * d
            elif macro.stables_7d_pct <= -0.8:
                delta += -1.5 * d

    # 8. Severe risk / conflicting X & news headlines (always surface FIRST in thesis!)
    h_warns = analyze_headline_warnings(direction, cd.matched_headlines)
    if h_warns:
        if "risk headline" in h_warns[0].lower():
            delta -= 16.0
            cons.insert(0, "Event risk headline")
        else:
            delta -= 6.0
            cons.insert(0, "News conflict")

    return float(max(-28.0, min(18.0, delta))), pros[:4], cons[:3]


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


def _fmt_signed_pct(val: float, decimals: int = 1) -> str:
    """Format signed percent while preventing ugly '-0.0%' / '-0.00%' output."""
    threshold = 0.5 * (10 ** (-decimals))
    clean = 0.0 if abs(val) < threshold else val
    return f"{clean:+.{decimals}f}%"


def format_derivatives_block(cd: CoinDerivatives, macro: MacroIntel | None) -> str:
    """Crisp, iPhone-width HTML block with whale/retail L/S, book depth, basis, macro & ticker X/news."""
    lines: list[str] = []

    positioning = []
    if cd.oi_usd is not None and cd.oi_usd > 0:
        positioning.append(f"OI <code>{_fmt_compact_usd(cd.oi_usd)}</code>{_oi_tag(cd.oi_4h_pct)}")
    if cd.ls_ratio is not None and cd.ls_ratio > 0:
        positioning.append(f"L/S <code>{cd.ls_ratio:.2f}</code>")
    if positioning:
        lines.append("🧲 " + " · ".join(positioning))

    smart_parts: list[str] = []
    if cd.top_pos_ls is not None:
        smart_parts.append(f"Top positions L/S <code>{cd.top_pos_ls:.2f}</code>")
    if cd.book_imbalance is not None:
        smart_parts.append(f"OKX book <code>{cd.book_imbalance * 100:+.0f}%</code>")
    if cd.basis_bps is not None:
        smart_parts.append(f"Basis <code>{cd.basis_bps:+.0f}bp</code>")
    if cd.spread_bps is not None:
        smart_parts.append(f"OKX spread <code>{cd.spread_bps:.1f}bp</code>")
    if smart_parts:
        lines.append("🐳 " + " · ".join(smart_parts))

    flow_parts: list[str] = []
    if cd.taker_buy_pct is not None:
        flow_parts.append(f"Taker Buy <code>{cd.taker_buy_pct:.1f}%</code>")
    if cd.funding_pct is not None:
        flow_parts.append(f"Funding preview <code>{cd.funding_pct:+.3f}%</code>")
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
            m_parts.append(f"F&amp;G <code>{macro.fear_greed_value}</code>")
        if macro.btc_dominance_pct is not None:
            m_parts.append(f"BTC.D <code>{macro.btc_dominance_pct:.1f}%</code>")
        if macro.dxy_chg_pct is not None:
            m_parts.append(f"DXY <code>{_fmt_signed_pct(macro.dxy_chg_pct, 1)}</code>")
        if macro.vix_level is not None:
            m_parts.append(f"VIX <code>{macro.vix_level:.1f}</code>")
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
    live_record: str = "",
) -> str:
    """Clean Market Pulse card sent on manual heartbeat when 0 setups trigger."""
    fg_str = "N/A"
    if macro.fear_greed_value is not None:
        delta = ""
        if macro.fear_greed_prev is not None:
            d = macro.fear_greed_value - macro.fear_greed_prev
            delta = f" ({d:+d})"
        fg_label = _html_escape(macro.fear_greed_label or "")
        fg_str = f"<b>{macro.fear_greed_value}</b> — {fg_label}{delta}"

    btc_px_str = f"<code>${btc_price:,.2f}</code>" if btc_price is not None else "N/A"
    btc_chg_str = f" ({_fmt_signed_pct(btc_24h_pct, 2)})" if btc_24h_pct is not None else ""
    dom_str = f"<code>{macro.btc_dominance_pct:.1f}%</code>" if macro.btc_dominance_pct is not None else "N/A"
    mcap_str = f"<code>{_fmt_signed_pct(macro.mcap_24h_pct, 2)}</code>" if macro.mcap_24h_pct is not None else "N/A"
    oi_str = f"<code>{_fmt_compact_usd(macro.btc_oi_usd)}</code>{_oi_tag(macro.btc_oi_4h_pct)}"
    ls_str = f"<code>{macro.btc_ls_ratio:.2f}</code>" if macro.btc_ls_ratio is not None else "N/A"
    tk_str = f"<code>{macro.btc_taker_buy_pct:.1f}%</code>" if macro.btc_taker_buy_pct is not None else "N/A"
    fr_str = f"<code>{macro.btc_funding_pct:+.3f}%</code>" if macro.btc_funding_pct is not None else "N/A"

    lines = [
        "🧭 <b>VECTOR Pulse</b> · No Setup Right Now",
        "━━━━━━━━━━━━━━━━━━━━",
        f"₿ <b>BTC</b> {btc_px_str}{btc_chg_str}",
        f"📊 4H <b>{btc_4h_bias}</b> · 1H <b>{btc_1h_bias}</b>"
        + (f" · Breadth <code>{macro.mkt_breadth_4h_pct:.0f}%</code>" if macro.mkt_breadth_4h_pct is not None else ""),
        f"😱 F&amp;G: {fg_str}",
        f"🌐 BTC.D {dom_str} · MCap 24h {mcap_str}",
    ]
    macro_mkt: list[str] = []
    if macro.dxy_chg_pct is not None:
        macro_mkt.append(f"DXY <code>{_fmt_signed_pct(macro.dxy_chg_pct, 2)}</code>")
    if macro.vix_level is not None:
        macro_mkt.append(f"VIX <code>{macro.vix_level:.1f}</code>")
    if macro.spx_chg_pct is not None:
        macro_mkt.append(f"SPX <code>{_fmt_signed_pct(macro.spx_chg_pct, 2)}</code>")
    if macro.ethbtc_bias is not None:
        macro_mkt.append(f"ETH/BTC <b>{macro.ethbtc_bias}</b>")
    if macro_mkt:
        lines.append("🏛 " + " · ".join(macro_mkt))
    if macro.stables_usd is not None and macro.stables_7d_pct is not None:
        lines.append(f"💵 Stables <code>{_fmt_compact_usd(macro.stables_usd)}</code> (7d <code>{_fmt_signed_pct(macro.stables_7d_pct, 2)}</code>)")

    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(f"🧲 OI {oi_str}")
    whale_part = f" · Top positions L/S <code>{macro.btc_top_pos_ls:.2f}</code>" if macro.btc_top_pos_ls is not None else ""
    lines.append(f"⚖️ L/S {ls_str}{whale_part} · Taker Buy {tk_str}")
    book_part = f" · OKX book <code>{macro.btc_book_imbalance * 100:+.0f}%</code>" if macro.btc_book_imbalance is not None else ""
    lines.append(f"💸 Funding preview {fr_str}{book_part}")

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

    rec_line = f" · Record {live_record}" if live_record else ""
    lines.append(f"\n<i>{scanned_pairs} pairs · {elapsed_s:.1f}s · Min {min_score}/100{rec_line}</i>")
    lines.append(f"📅 {ist_now}")
    return "\n".join(lines)
