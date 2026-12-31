"""Hourly execution-quality filter. No model promotion, orders or delivery."""
import asyncio
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from config import PUBLIC_SPOT_API_URL
from data_fetcher import fetch_klines_batch_async

LIMIT = 50
KEY = "__universe_v1__"
# Reviewed 2026-12-31: trading Binance spot and USD-M perpetual, live
# linear OKX USDT swap. Values are base units per OKX contract.
CONTRACTS = {
    "0G": 1.0, "1INCH": 1.0, "2Z": 10.0, "A": 10.0, "AAVE": 0.1,
    "ACH": 100.0, "ACT": 1.0, "ADA": 100.0, "AERO": 10.0, "AEVO": 1.0,
    "AGLD": 1.0, "AIXBT": 10.0, "ALGO": 10.0, "ALLO": 10.0, "ANIME": 10.0,
    "APE": 0.1, "API3": 1.0, "APT": 1.0, "AR": 0.1, "ARB": 10.0,
    "ARKM": 1.0, "ASTER": 1.0, "AT": 10.0, "ATOM": 1.0, "AUCTION": 0.1,
    "AVAX": 1.0, "AVNT": 1.0, "AXS": 0.1, "BABY": 10.0, "BAND": 1.0,
    "BARD": 1.0, "BAT": 10.0, "BB": 1.0, "BCH": 0.1, "BERA": 0.1,
    "BICO": 1.0, "BIGTIME": 10.0, "BIO": 1.0, "BLUR": 10.0, "BNB": 0.01,
    "BOME": 1000.0, "BREV": 1.0, "BTC": 0.01, "CELO": 1.0, "CFX": 10.0,
    "CHIP": 100.0, "CHZ": 10.0, "COMP": 0.1, "CRV": 1.0, "CVX": 1.0,
    "DASH": 0.01, "DOGE": 1000.0, "DOT": 1.0, "DYDX": 1.0, "EDEN": 1.0,
    "EGLD": 0.1, "EIGEN": 1.0, "ENA": 10.0, "ENJ": 10.0, "ENS": 0.1,
    "ENSO": 1.0, "ESP": 100.0, "ETC": 10.0, "ETH": 0.1, "ETHFI": 1.0,
    "F": 100.0, "FET": 10.0, "FIL": 0.1, "FLOW": 10.0, "FOGO": 10.0,
    "GALA": 10.0, "GAS": 1.0, "GIGGLE": 0.01, "GLM": 10.0, "GMT": 1.0,
    "GMX": 0.1, "GPS": 10.0, "GRAM": 1.0, "GRT": 10.0, "HBAR": 100.0,
    "HMSTR": 100.0, "HOME": 100.0, "HUMA": 100.0, "HYPE": 0.1, "ICP": 0.01,
    "IMX": 1.0, "INJ": 0.1, "IOST": 1000.0, "IOTA": 10.0, "JTO": 1.0,
    "JUP": 10.0, "KAITO": 1.0, "KAT": 100.0, "KITE": 10.0, "KMNO": 100.0,
    "KSM": 0.1, "LA": 10.0, "LAYER": 1.0, "LDO": 1.0, "LINEA": 100.0,
    "LINK": 1.0, "LPT": 0.1, "LQTY": 1.0, "LTC": 1.0, "MAGIC": 1.0,
    "MANA": 10.0, "MASK": 1.0, "ME": 1.0, "MEGA": 10.0, "MEME": 100.0,
    "MET": 1.0, "METIS": 0.1, "MINA": 1.0, "MMT": 10.0, "MON": 10.0,
    "MORPHO": 1.0, "MOVE": 10.0, "MUBARAK": 100.0, "NEAR": 10.0, "NEIRO": 1000.0,
    "NEO": 1.0, "NIGHT": 100.0, "NMR": 0.1, "NOT": 100.0, "ONDO": 10.0,
    "ONE": 100.0, "ONT": 10.0, "OP": 1.0, "OPG": 10.0, "OPN": 10.0,
    "ORDI": 0.1, "PARTI": 10.0, "PENDLE": 1.0, "PENGU": 100.0, "PEOPLE": 100.0,
    "PLUME": 10.0, "POL": 10.0, "PROVE": 1.0, "PUMP": 1000.0, "PYTH": 10.0,
    "QNT": 1.0, "QTUM": 1.0, "RE": 10.0, "RENDER": 1.0, "RESOLV": 10.0,
    "ROBO": 100.0, "RSR": 100.0, "S": 10.0, "SAHARA": 10.0, "SAND": 10.0,
    "SAPIEN": 10.0, "SEI": 10.0, "SENT": 100.0, "SHELL": 10.0, "SIGN": 100.0,
    "SKY": 100.0, "SNX": 1.0, "SOL": 1.0, "SPK": 100.0, "SSV": 0.1,
    "STRK": 1.0, "STX": 10.0, "SUI": 1.0, "SUSHI": 1.0, "SYRUP": 10.0,
    "TAO": 0.01, "THETA": 10.0, "TIA": 1.0, "TRB": 0.1, "TRUMP": 0.1,
    "TRX": 1000.0, "TURBO": 10000.0, "UMA": 0.1, "UNI": 1.0, "VANA": 0.1,
    "VIRTUAL": 1.0, "W": 1.0, "WAL": 10.0, "WCT": 10.0, "WIF": 1.0,
    "WLD": 1.0, "WLFI": 10.0, "WOO": 10.0, "XLM": 100.0, "XPL": 10.0,
    "XRP": 100.0, "XTZ": 1.0, "YB": 1.0, "YFI": 0.0001, "YGG": 1.0,
    "ZAMA": 10.0, "ZBT": 1.0, "ZEC": 0.01, "ZEN": 0.1, "ZIL": 100.0,
    "ZK": 10.0, "ZKP": 10.0, "ZRO": 1.0, "ZRX": 10.0,
}
POOL = frozenset(base + "USDT" for base in CONTRACTS)


def _book(row, swap, now):
    keys = (("bidPx", "askPx", "bidSz", "askSz", "ts", "volCcy24h") if swap else
            ("bidPrice", "askPrice", "bidQty", "askQty", "closeTime", "quoteVolume"))
    bid, ask, bsize, asize, stamp, volume = values = tuple(float(row[k]) for k in keys)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("invalid market")
    if ask < bid or not -10 <= now - stamp / 1000 <= 180:
        raise ValueError("crossed or stale book")
    mid = (bid + ask) / 2
    multiplier = CONTRACTS[row["instId"][:-10]] if swap else 1
    depth = min(bid*bsize, ask*asize)*multiplier
    return mid, 1e4*(ask-bid)/mid, depth, volume*mid if swap else volume


def books(rows, swap, now):
    out, seen = {}, set()
    for row in rows:
        try:
            key = row["instId" if swap else "symbol"]
            if swap and not key.endswith("-USDT-SWAP"):
                continue
            symbol = key[:-10]+"USDT" if swap else key
            if symbol not in POOL:
                continue
            if symbol in seen:
                out.pop(symbol, None)
                continue
            seen.add(symbol)
            out[symbol] = _book(row, swap, now)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            continue
    return out


def _history(frame, expected):
    """Match the latest closed window exactly, allowing a forming candle."""
    if frame is None or len(frame) < len(expected):
        return None
    end = len(frame)
    last = frame.timestamp.iloc[-1]
    if last > expected[-1]:
        if last != expected[-1] + expected.freq:
            return None
        end -= 1
    if end < len(expected):
        return None
    history = frame.iloc[end-len(expected):end]
    if pd.DatetimeIndex(history.timestamp).equals(expected):
        return history
    return None


def _expected(now, tf, count):
    end = pd.Timestamp(now, unit="s", tz="UTC").floor(tf)
    return pd.date_range(end=end, periods=count+1, freq=tf)[:-1]


def quality(frame, spot, swap, now):
    history = _history(frame, _expected(now, "1h", 672))
    return _quality(history, spot, swap) if history is not None else None


def _quality(history, spot, swap):
    """Use closed hours for history and current executable quotes for costs."""
    mid, spread, depth, turnover = spot
    mark, perp_spread, perp_depth, perp_turnover = swap
    if (spread > 20 or perp_spread > 15 or abs(mark/mid-1) > .025
            or min(depth, perp_depth) < 20 or min(turnover, perp_turnover) < 1e6):
        return None
    values = history[["quote_volume", "close", "trades"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        return None
    vol, price, trades = values.T
    typical = np.median(vol)
    low = np.quantile(vol, .1)
    returns = np.diff(np.log(price))
    spikes = max(abs(returns[-24:]))
    activity = np.median(trades)
    if (typical < 25000 or low < 5000 or activity < 100
            or spikes > .15 or turnover > 12*24*typical or abs(mid/price[-1]-1) > .1):
        return None
    # Limit the influence of any one ticker or a short-lived volume burst.
    return (typical, low, activity, perp_turnover, min(depth, perp_depth),
            -spread, -perp_spread, -spikes, -abs(mark/mid-1))


def select(cache, spots, swaps, now, prior=(), *, reserve=0):
    observed = POOL.intersection(spots, swaps)
    expected = _expected(now, "1h", 672)
    covered = 0
    features = {}
    for s in sorted(observed):
        try:
            history = _history(cache.get((s, "1h")), expected)
            if history is None:
                continue
            covered += 1
            row = _quality(history, spots[s], swaps[s])
            if row and np.isfinite(row).all():
                features[s] = row
        except (ValueError, AttributeError, KeyError, TypeError, OverflowError):
            continue
    if covered < .75*len(POOL):
        raise ValueError(f"insufficient paired coverage {covered}/{len(POOL)}")
    if len(features) < 25:
        raise ValueError(f"only {len(features)} eligible markets")
    ranks = pd.DataFrame.from_dict(features, orient="index").rank(pct=True)
    scores = ranks @ [.25, .15, .08, .12, .08, .12, .08, .07, .05]
    # A small retention margin never overrides a failed eligibility check.
    ordered = sorted(features, key=lambda s: (-(scores[s]+.025*(s in prior)), s))
    chosen = ordered[:LIMIT+reserve]
    return dict(at=int(now), covered=covered, eligible=len(features), symbols=chosen,
                scores={s:round(float(scores[s]), 5) for s in chosen})


def _get(url):
    response = requests.get(url, timeout=(3, 6), allow_redirects=False)
    if response.status_code != 200:
        raise ValueError(f"market snapshot HTTP {response.status_code}")
    return response.json()


async def _hourly():
    return await asyncio.wait_for(fetch_klines_batch_async(
        pairs=[(s,"1h") for s in sorted(POOL)], base_url=PUBLIC_SPOT_API_URL,
        market="spot", max_concurrency=18, max_retries=1, timeout_s=7,
        limit_bars=1000), timeout=45)


def refresh(start, prior):
    with ThreadPoolExecutor(max_workers=2) as pool:
        spot = pool.submit(_get, PUBLIC_SPOT_API_URL+"/api/v3/ticker/24hr")
        perp = pool.submit(_get, "https://www.okx.com/api/v5/market/tickers?instType=SWAP")
        cache = asyncio.run(_hourly())
        spot_rows, swaps = spot.result(), perp.result()
    now = time.time()
    if swaps.get("code") != "0" or int(start//3600) != int(now//3600):
        raise ValueError("invalid snapshot or changed hour")
    report = select(cache, books(spot_rows, False, now), books(swaps["data"], True, now), now, prior, reserve=10)
    return report, cache


def _windows(now):
    return (("1h", _expected(now, "1h", 672)), ("4h", _expected(now, "4h", 336)))


def ready(cache, symbol, now, windows=None):
    """Leave enough contiguous data for the daily bias derived from 4H."""
    for tf, expected in (windows or _windows(now)):
        closed = _history(cache.get((symbol, tf)), expected)
        if closed is None:
            return False
        prices = closed[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            return False
        opening, high, low, close, _ = prices.T
        if (low > np.minimum(opening, close)).any() or (high < np.maximum(opening, close)).any():
            return False
    return True


def finalize(report, cache, now):
    """Promote complete reserves in rank order, without loosening any gate."""
    windows = _windows(now)
    usable = []
    for checked, symbol in enumerate(report["symbols"], 1):
        try:
            if ready(cache, symbol, now, windows):
                usable.append(symbol)
                if len(usable) == LIMIT:
                    break
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            continue
    if len(usable) < 25:
        raise ValueError(f"only {len(usable)} markets with complete timeframes")
    return dict(report, symbols=usable, checked=checked,
                scores={s:report["scores"][s] for s in usable})
