"""Optional evidence for the operator. Never treat missing provider data as zero."""
from datetime import datetime, timezone
import logging

import requests

from entry_policy import finite_real

# Pin provider IDs as well as tickers. Never resolve a token from ticker alone.
IDS = {
    "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana", "XRP": "ripple", "BNB": "binancecoin",
    "NEAR": "near", "DOGE": "dogecoin", "TRX": "tron", "ADA": "cardano", "SUI": "sui",
    "UNI": "uniswap", "LTC": "litecoin", "LINK": "chainlink", "AVAX": "avalanche-2", "AAVE": "aave",
    "ARB": "arbitrum", "INJ": "injective-protocol", "ALGO": "algorand", "FET": "fetch-ai",
    "HBAR": "hedera-hashgraph", "XLM": "stellar", "BCH": "bitcoin-cash", "ICP": "internet-computer",
    "OP": "optimism", "FIL": "filecoin", "RENDER": "render-token", "DOT": "polkadot",
    "TIA": "celestia", "APT": "aptos", "ATOM": "cosmos",
    "ZEC": "zcash", "HYPE": "hyperliquid", "STRK": "starknet",
    "TAO": "bittensor", "ENA": "ethena", "DASH": "dash",
    "WLD": "worldcoin-wld", "ARKM": "arkham", "ONDO": "ondo-finance",
    "ZRO": "layerzero", "ZEN": "zencash", "QNT": "quant-network",
    "POL": "polygon-ecosystem-token", "ETHFI": "ether-fi", "LDO": "lido-dao",
    "AR": "arweave", "CRV": "curve-dao-token", "ETC": "ethereum-classic",
    "STX": "blockstack", "JUP": "jupiter-exchange-solana",
    "0G": "zero-gravity", "1INCH": "1inch", "2Z": "doublezero",
    "A": "vaulta", "ACH": "alchemy-pay", "ACT": "act-i-the-ai-prophecy",
    "AERO": "aerodrome-finance", "AEVO": "aevo-exchange", "AGLD": "adventure-gold",
    "AIXBT": "aixbt", "ALLO": "allora", "ANIME": "anime",
    "APE": "apecoin", "API3": "api3", "ASTER": "aster-2",
    "AT": "apro", "AUCTION": "auction", "AVNT": "avantis",
    "AXS": "axie-infinity", "BABY": "babylon", "BAND": "band-protocol",
    "BARD": "lombard-protocol", "BAT": "basic-attention-token", "BB": "bouncebit",
    "BERA": "berachain-bera", "BICO": "biconomy", "BIGTIME": "big-time",
    "BIO": "bio-protocol", "BLUR": "blur", "BOME": "book-of-meme",
    "BREV": "brevis", "CELO": "celo", "CFX": "conflux-token",
    "CHIP": "chip-2", "CHZ": "chiliz", "COMP": "compound-governance-token",
    "CVX": "convex-finance", "DYDX": "dydx-chain", "EDEN": "openeden",
    "EGLD": "elrond-erd-2", "EIGEN": "eigenlayer", "ENJ": "enjincoin",
    "ENS": "ethereum-name-service", "ENSO": "enso", "ESP": "espresso",
    "F": "synfutures", "FLOW": "flow", "FOGO": "fogo",
    "GALA": "gala", "GAS": "gas", "GIGGLE": "giggle-fund",
    "GLM": "golem", "GMT": "stepn", "GMX": "gmx",
    "GPS": "goplus-security", "GRAM": "the-open-network", "GRT": "the-graph",
    "HMSTR": "hamster-kombat", "HOME": "home", "HUMA": "huma-finance",
    "IMX": "immutable-x", "IOST": "iostoken", "IOTA": "iota",
    "JTO": "jito-governance-token", "KAITO": "kaito", "KAT": "katana-network-token",
    "KITE": "kite-2", "KMNO": "kamino", "KSM": "kusama",
    "LA": "lagrange", "LAYER": "solayer", "LINEA": "linea",
    "LPT": "livepeer", "LQTY": "liquity", "MAGIC": "magic",
    "MANA": "decentraland", "MASK": "mask-network", "ME": "magic-eden",
    "MEGA": "megaeth", "MEME": "memecoin-2", "MET": "meteora",
    "METIS": "metis-token", "MINA": "mina-protocol", "MMT": "momentum-3",
    "MON": "monad", "MORPHO": "morpho", "MOVE": "movement",
    "MUBARAK": "mubarak", "NEIRO": "neiro-3", "NEO": "neo",
    "NIGHT": "midnight-3", "NMR": "numeraire", "NOT": "notcoin",
    "ONE": "harmony", "ONT": "ontology", "OPG": "opengradient",
    "OPN": "opinion", "ORDI": "ordinals", "PARTI": "particle-network",
    "PENDLE": "pendle", "PENGU": "pudgy-penguins", "PEOPLE": "constitutiondao",
    "PLUME": "plume", "PROVE": "succinct", "PUMP": "pump-fun",
    "PYTH": "pyth-network", "QTUM": "qtum", "RE": "re",
    "RESOLV": "resolv", "ROBO": "robo-token-2", "RSR": "reserve-rights-token",
    "S": "sonic-3", "SAHARA": "sahara-ai", "SAND": "the-sandbox",
    "SAPIEN": "sapien-2", "SEI": "sei-network", "SENT": "sentient",
    "SHELL": "myshell", "SIGN": "sign-global", "SKY": "sky",
    "SNX": "havven", "SPK": "spark-2", "SSV": "ssv-network",
    "SUSHI": "sushi", "SYRUP": "syrup", "THETA": "theta-token",
    "TRB": "tellor", "TRUMP": "official-trump", "TURBO": "turbo",
    "UMA": "uma", "VANA": "vana", "VIRTUAL": "virtual-protocol",
    "W": "wormhole", "WAL": "walrus-2", "WCT": "connect-token-wct",
    "WIF": "dogwifcoin", "WLFI": "world-liberty-financial", "WOO": "woo-network",
    "XPL": "plasma", "XTZ": "tezos", "YB": "yield-basis",
    "YFI": "yearn-finance", "YGG": "yield-guild-games", "ZAMA": "zama",
    "ZBT": "zerobase", "ZIL": "zilliqa", "ZK": "zksync",
    "ZKP": "zkpass", "ZRX": "0x",
}


def valuations(rows, now):
    result, seen = {}, set()
    if not isinstance(rows, list):
        return result
    for row in rows:
        try:
            base = row["symbol"].upper()
            if base not in IDS or row["id"] != IDS[base]:
                continue
            key = base + "USDT"
            if key in seen:
                result.pop(key, None)
                continue
            seen.add(key)
            ts = datetime.fromisoformat(row["last_updated"])
            if ts.tzinfo is None or not 0 <= now-ts.timestamp() <= 1800:
                continue
            cap, fdv, volume = (row.get(k) for k in ("market_cap", "fully_diluted_valuation", "total_volume"))
            if not finite_real(cap) or not 0 < cap < 1e16:
                continue
            result[key] = dict(asof=int(ts.timestamp()), cap=cap,
                               dilution=round(fdv/cap, 2) if finite_real(fdv) and cap <= fdv <= 1000*cap else None,
                               turnover=round(100*volume/cap, 2) if finite_real(volume) and 0 <= volume <= 1000*cap else None)
        except (TypeError, ValueError, AttributeError, KeyError, OverflowError, OSError):
            continue
    return result


def fetch_valuations(symbols=None):
    """One bounded batch for the universe, with no per-token fallback requests."""
    if symbols is None:
        from config import SIGNAL_SYMBOLS
        symbols = SIGNAL_SYMBOLS
    requested = sorted({IDS[s[:-4]] for s in symbols if s.endswith("USDT") and s[:-4] in IDS})
    if not requested:
        return {}
    try:
        response = requests.get("https://api.coingecko.com/api/v3/coins/markets",
                                params={"vs_currency":"usd", "ids":",".join(requested), "sparkline":"false"},
                                timeout=(2, 3), allow_redirects=False)
        if response.status_code == 200:
            return valuations(response.json(), datetime.now(timezone.utc).timestamp())
    except (requests.RequestException, ValueError):
        pass
    logging.getLogger(__name__).info("Valuation snapshot unavailable")
    return {}


def valuation_line(snapshot):
    cap = snapshot["cap"]
    unit, scale = ("B", 1e9) if cap >= 1e9 else ("M", 1e6)
    parts = [f"CoinGecko cap ${cap/scale:.2f}{unit}"]
    if snapshot["dilution"] is not None:
        parts.append(f"FDV/cap {snapshot['dilution']:.2f}×")
    if snapshot["turnover"] is not None:
        parts.append(f"24h volume/cap {snapshot['turnover']:.1f}%")
    return " · ".join(parts)


def thesis(sig, cd):
    """Summarize support and contrary evidence separately for long and short setups."""
    d = 1 if sig.direction == "LONG" else -1
    raw = sig._raw_eval
    if not raw:
        return ""
    reasons = []
    if sig.setup_type == "Volume Breakout":
        reasons.append(f"20-bar range break on {sig.vol_ratio:.2f}× volume")
    elif sig.setup_type == "Breakout Retest":
        reasons.append(f"First defended retest on {sig.vol_ratio:.2f}× volume")
    elif sig.setup_type == "Liquidity Sweep":
        reasons.append("Reclaimed a prior low" if d == 1 else "Rejected a prior high")
    else:
        reasons.append("EMA20 held on the close" if d == 1 else "Close back below EMA20")
    if finite_real(raw.get("vwap_z")):
        reasons.append(f"{raw['vwap_z']*d:+.2f} ATR vs VWAP")
    if sig.symbol != "BTCUSDT" and abs(sig.rs_btc_24) >= .8:
        reasons.append(f"{sig.rs_btc_24:+.1f} pp vs BTC over 24 bars")
    if all(finite_real(raw.get(k)) for k in ("td1","td5")):
        one, five = d*raw["td1"], d*raw["td5"]
        if min(one, five) > 0:
            reasons.append("Spot taker flow agrees")
        elif max(one, five) < 0:
            reasons.append("Spot taker flow opposes")
        elif one*five < 0:
            reasons.append("Spot taker flow mixed")
    if finite_real(cd.oi_4h_pct) and finite_real(cd.taker_buy_pct):
        side = d*(cd.taker_buy_pct-50)
        if cd.oi_4h_pct >= 1 and abs(side) >= 2:
            reasons.append("OKX OI rising with " + ("supporting" if side > 0 else "opposing") + " taker flow")
    if finite_real(sig.funding_rate_pct) and sig.funding_rate_pct*d > 0 and sig.funding_z*d >= 1.5:
        reasons.append("Elevated funding against this side")
    return " · ".join(reasons)


def execution_caution(sig, cd):
    """A reference venue can cap suggested leverage, never increase the risk budget."""
    d = 1 if sig.direction == "LONG" else -1
    width_bps = 10000*abs(sig.entry-sig.stop_loss)/sig.entry
    if finite_real(cd.spread_bps) and 0 < width_bps <= 10*cd.spread_bps:
        return f"OKX spread is {100*cd.spread_bps/width_bps:.0f}% of stop distance"
    if (finite_real(cd.oi_4h_pct) and cd.oi_4h_pct >= 1
            and finite_real(cd.taker_buy_pct) and d*(cd.taker_buy_pct-50) <= -5
            and finite_real(getattr(sig, "funding_rate_pct", None))
            and d*sig.funding_rate_pct > 0 and d*sig.funding_z >= 1.5):
        return "Crowded funding and opposing OKX taker flow as open interest rises"
    return ""
