# Binance Futures & Spot — Confluence Signal Scanner (v2)

100% free, zero-secret Telegram trade-setup scanner running on **GitHub Actions** (public repo = **unlimited free minutes**). Uses only public market-data endpoints (`fapi.binance.com`, `data-api.binance.vision`, and `okx.com` for funding rate) — **no exchange API keys required**.

## Backtest-Validated Strategy (60-Day Real Data, Net of 0.08% Fees)
| Timeframe | Strategy | Win Rate | Profit Factor | Avg R / Trade | Total R | H1 / H2 OOS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`30m` (Primary)** | Trend-Pullback (`Score ≥ 80`) | **53.8%** | **1.80** | **`+0.375R`** | **`+89.9R`** | PF `2.00` / `1.62` |
| **`1h` (Secondary)** | Trend-Pullback (`Score ≥ 80`) | **53.3%** | **1.71** | **`+0.334R`** | **`+60.8R`** | PF `2.11` / `1.34` |

*(Breakouts are only alerted at `Score ≥ 86`; all 10 pairs tested net-positive.)*

## Features
- **10 high-liquidity pairs:** `BTC`, `ETH`, `SOL`, `BNB`, `XRP`, `DOGE`, `ADA`, `AVAX`, `LINK`, `SUI`
- **0–100 Confluence Engine** checking `4h` HTF EMA alignment, `EMA 20/50/200` structure, `ADX`/`DI`, `RSI`, `MACD` momentum, volume expansion, candle body quality, and **BTC 4H market-beta guard**
- **Structural + ATR Stop Loss** capped at **`≤ -10%` isolated margin** (auto step-down `10x → 5x`)
- **Fee-aware targets** (`TP1 1.5R`, `TP2 2.5R`, `TP3 3.5R` net of `0.08%` round-trip fees) + **exact wallet margin sizing** (`1.5%` account risk)
- **Live Perpetual Funding Rate** check for crowded-trade warnings
- **Zero spam:** No summary lists on scheduled cron runs; sends at most the **top 2 highest-scoring setups** per scan with cooldown deduplication
- **Ultra-fast parallel fetching:** `ThreadPoolExecutor(max_workers=8)` + smart CI endpoint routing (skips geo-blocked US HTTP 451 round-trips)

## Setup
1. Add two encrypted **Repository Secrets** under **Settings → Secrets and variables → Actions**:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
2. Enable **Actions → Binance Futures Signal Scanner**. Scheduled runs execute every 15 minutes automatically and only message you when a Grade `A` / `A+` setup triggers.

*Disclaimer: Signal alerts for educational/manual trading only — not financial advice. Past backtest results do not guarantee future performance.*
