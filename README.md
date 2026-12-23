# Binance Futures & Spot 5m/15m Scalp Signal Scanner

Free, automated Telegram signal scanner running on **GitHub Actions** (public repo = **unlimited free minutes**). Uses only public Binance market data endpoints (`fapi.binance.com` with automatic fallback to `data-api.binance.vision`) — **no exchange API keys required**.

## Features
- Scans **10 liquid pairs**: `BTC`, `ETH`, `SOL`, `BNB`, `XRP`, `DOGE`, `ADA`, `AVAX`, `LINK`, `SUI`
- Fast **`5m` & `15m`** scalp timeframes with `15m`/`1h` higher-timeframe trend confirmation
- 4 strategy families: Regime-Adaptive Hybrid, Trend-Following, Breakout/Momentum, and Mean Reversion
- Dynamic **`5x` / `10x` Isolated** leverage suggestion per asset and volatility regime
- Risk & profit guards: Stop Loss capped at **`≤ -10%` margin**, TP2 (`2.5R`) **`≥ +10%` margin**, conviction gate (`volume ≥ 1.20x` or `ADX ≥ 22`)
- Clean Telegram trade cards with **IST timestamps**, **Futures & Spot suitability**, **Entry**, **Stop Loss**, **TP1/TP2/TP3** (price % & margin %), and estimated liquidation price
- Automatic deduplication via cached `signal_state.json`

## Setup (Your Own Fork)
1. Add two encrypted **Repository Secrets** under **Settings → Secrets and variables → Actions**:
   - `TELEGRAM_BOT_TOKEN` (from `@BotFather`)
   - `TELEGRAM_CHAT_ID` (from `@userinfobot`)
2. Go to **Actions → Binance Futures Signal Scanner → Enable workflow → Run workflow**.
   GitHub Actions encrypts all secrets and masks them in logs even on public repositories.

*Disclaimer: Manual trade signal alerts only — not financial advice. Always manage risk and verify charts before trading.*
