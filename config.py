"""Central configuration and environment loading for Binance USDⓈ-M Futures Suite."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

try:
    from dotenv import load_dotenv
except ImportError:  # Optional in minimal runtime environments
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

BASE_DIR: Final[Path] = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Paths
CACHE_DIR: Final[Path] = BASE_DIR / "data_cache"
LOG_DIR: Final[Path] = BASE_DIR / "logs"
LOG_FILE: Final[Path] = LOG_DIR / "trading.log"
BEST_CONFIG_PATH: Final[Path] = BASE_DIR / "best_config.json"

# Market universe & timeframes
DEFAULT_SYMBOLS: Final[list[str]] = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
# USDT scan universe shared by live scans and research. Keep the original 30 first.
SIGNAL_SYMBOLS: Final[list[str]] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "BNBUSDT",
    "NEARUSDT", "DOGEUSDT", "TRXUSDT", "ADAUSDT", "SUIUSDT",
    "UNIUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "AAVEUSDT",
    "ARBUSDT", "INJUSDT", "ALGOUSDT", "FETUSDT", "HBARUSDT",
    "XLMUSDT", "BCHUSDT", "ICPUSDT", "OPUSDT", "FILUSDT",
    "RENDERUSDT", "DOTUSDT", "TIAUSDT", "APTUSDT", "ATOMUSDT",
    "ZECUSDT", "HYPEUSDT", "STRKUSDT", "TAOUSDT", "ENAUSDT",
    "DASHUSDT", "WLDUSDT", "ARKMUSDT", "ONDOUSDT", "ZROUSDT",
    "ZENUSDT", "QNTUSDT", "POLUSDT", "ETHFIUSDT", "LDOUSDT",
    "ARUSDT", "CRVUSDT", "ETCUSDT", "STXUSDT", "JUPUSDT",
]
DEFAULT_TIMEFRAMES: Final[list[str]] = ["15m", "1h", "4h"]
SYMBOL_CCXT_MAP: Final[dict[str, str]] = {
    "BTCUSDT": "BTC/USDT:USDT",
    "ETHUSDT": "ETH/USDT:USDT",
    "SOLUSDT": "SOL/USDT:USDT",
}

# Binance USDⓈ-M Futures endpoints (sandbox guard prevents accidental mainnet execution)
PUBLIC_FAPI_URL: Final[str] = "https://fapi.binance.com"
PUBLIC_SPOT_API_URL: Final[str] = "https://data-api.binance.vision"
TESTNET_REST_URL: Final[str] = os.getenv(
    "TESTNET_REST_URL", "https://demo-fapi.binance.com"
).rstrip("/")
TESTNET_WS_URL: Final[str] = os.getenv(
    "TESTNET_WS_URL", "wss://demo-fstream.binance.com"
).rstrip("/")

# Allowed sandbox hosts guard (identifiers preserved for backwards compatibility)
ALLOWED_TESTNET_HOSTS: Final[tuple[str, ...]] = (
    "demo-fapi.binance.com",
    "testnet.binancefuture.com",
)

# Backtest & risk defaults
DEFAULT_INITIAL_CAPITAL: Final[float] = 10_000.0
DEFAULT_LEVERAGE: Final[int] = 5
DEFAULT_MARGIN_MODE: Final[str] = "isolated"
TAKER_FEE_RATE: Final[float] = 0.0004  # 0.04%
MAKER_FEE_RATE: Final[float] = 0.0002  # 0.02%
DEFAULT_SLIPPAGE_RATE: Final[float] = 0.0005  # 0.05% (5 bps)
MAINTENANCE_MARGIN_RATE: Final[float] = 0.005  # 0.5% approx.

# API & Bot runtime defaults
DEFAULT_RECV_WINDOW: Final[int] = 5000
POLL_INTERVAL_SECONDS: Final[int] = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
RISK_PER_TRADE_PCT: Final[float] = float(os.getenv("RISK_PER_TRADE_PCT", "0.005"))
LOG_LEVEL: Final[str] = os.getenv("LOG_LEVEL", "INFO").upper()
DRY_RUN: Final[bool] = os.getenv("DRY_RUN", "false").lower() in ("1", "true", "yes")

# Telegram bot & alert settings (optional; auto-disabled if token/chat_id empty)
TELEGRAM_BOT_TOKEN: Final[str] = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID: Final[str] = os.getenv("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_ENABLED: Final[bool] = os.getenv("TELEGRAM_ENABLED", "true").lower() in ("1", "true", "yes")


TIMEFRAME_TO_MS: Final[dict[str, int]] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

TIMEFRAME_ANNUALIZATION: Final[dict[str, float]] = {
    "15m": 365 * 24 * 4,
    "1h": 365 * 24,
    "4h": 365 * 6,
    "1d": 365,
}
