# Binance Futures & Spot — AI/ML Confluence Signal Scanner

100% free, zero-secret Telegram trade-setup scanner running on **GitHub Actions** (public repo = **unlimited free minutes**). Uses only public market-data endpoints (`fapi.binance.com`, `data-api.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, and RSS news feeds) — **no exchange API keys required**.

## 90-Day Walk-Forward ML Validation (30 Verified Pairs, Net of 0.08% Fees)
Trained chronologically on **Days 1–60** (`4,655` samples) and evaluated strictly **out-of-sample on Days 61–90** (`2,294` unseen trades):

| Filter | OOS Trades | Win Rate | Profit Factor | Avg R | Total R |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (no ML) | 2,294 | 38.6% | 0.82 | `-0.110R` | `-252.5R` |
| **`ML P(Win) ≥ 0.50`** | 273 | **45.8%** | **1.02** | `+0.009R` | `+2.5R` |
| **`ML P(Win) ≥ 0.53`** | 109 | **45.0%** | **1.13** | `+0.072R` | `+7.8R` |
| **`ML P(Win) ≥ 0.55`** | 46 | **52.2%** | **1.50** | `+0.238R` | `+10.9R` |
| **`ML P(Win) ≥ 0.58`** | 7 | **57.1%** | **1.69** | `+0.309R` | `+2.2R` |

## Features
- **30 verified high-liquidity pairs** active identically on Binance Spot, Binance USDⓈ-M Futures, and OKX Perpetuals (`BTC`, `ETH`, `SOL`, `XRP`, `BNB`, `NEAR`, `DOGE`, `TRX`, `ADA`, `SUI`, `UNI`, `LTC`, `LINK`, `AVAX`, `AAVE`, `ARB`, `INJ`, `ALGO`, `FET`, `HBAR`, `XLM`, `BCH`, `ICP`, `OP`, `FIL`, `RENDER`, `DOT`, `TIA`, `APT`, `ATOM`)
- **Hybrid AI/ML + Confluence Ranking:** Pure-NumPy L2 Logistic Regression meta-labeler (`20` stationary features including `4H` HTF & `BTC` bias, ADX/DI, RSI slope, MACD accel, BB squeeze, volume ratio, adverse wick, liquidity sweeps, vol regime, and UTC session encoding)
- **Grade Tiers (`A+` → `C`) with Tiered Wallet Risk:** `A+`/`A` (`1.50%`), `B+` (`1.00%`), `B` (`0.75%`), `C+` (`0.50%`), `C` (`0.35%`) — up to **5 top-ranked calls/scan** (max 1 per coin)
- **Low-Latency Architecture:** Thread-local HTTP Keep-Alive connection pooling + `16` parallel workers + compact single-request lookbacks + parallel macro/derivatives fetching (`~1.6s` total fetch for all **90 charts** = `~17ms/chart` effective!)
- **Live Market Intel:** Fear & Greed Index, `BTC.D`, `OI` & `4h Δ%`, `L/S` ratio, `Taker Buy %`, `Funding %`, exact-multiplier `Liquidations`, breaking RSS headlines, and optional `COINGLASS_API_KEY` hook for CME BTC OI

*Disclaimer: Signal alerts for educational/manual trading only — not financial advice. Past backtest results do not guarantee future performance.*
