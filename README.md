# Binance Futures & Spot — AI/ML Confluence Signal Scanner (v3)

Public, secret-free signal scanner triggered on the exact minute (`:00` / `:30` UTC) by the `binance-signal-cron` Cloudflare Worker into GitHub Actions.
Uses only free public market-data endpoints (`fapi.binance.com` / `data-api.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, DefiLlama, Yahoo Finance, and RSS/X feeds).

## Architecture
- **30 verified pairs** active identically on Binance Spot, Binance USDⓈ-M Futures, and OKX Perpetuals (`config.SIGNAL_SYMBOLS`)
- **Closed-candle integrity:** Evaluates strictly closed `30m`/`1h` candles (`iloc[-2]` with live rollover check) confirmed by `4h` HTF and BTC `4h`/`1h` bias
- **31-feature pure-NumPy ML Ensemble (`ml_ranker.py` / `train_ml.py` / `ml_weights.json`):** L2 Logistic Regression + shallow regularized GBDT across 3 symmetric setup families (`Trend Pullback`, `Volume Breakout`, `Liquidity Sweep`), retrained weekly every Sunday (`02:00 UTC`)
  - Latest 90-day walk-forward validation (`8,717` samples, `2,877` untouched OOS, net of `0.08%` fees): Baseline PF `0.87` → `ENS ≥ 0.50` PF **`1.81`** → `ENS ≥ 0.53` PF **`2.18`**
- **Async Low-Latency Fetch:** `asyncio` + `aiohttp` concurrent kline batching (`Semaphore(25)`) + host circuit breaker + jittered exponential backoff (`429`/`418`/`503`) running concurrently with macro/whale/orderbook/news fetching (`~1.0–1.5s` for all 90 charts)
- **Cached CI Virtualenv:** `actions/cache@v4` caches `.venv` across runs for minimal cold-start overhead
- **Quality & Anti-Spam:** Grades `C+` → `A+` (`C` removed); `Low Edge` (`ML < 45%`) allowed when live intel confirms; **48h per-ticker same-direction lock** with **flip-only invalidation** (`LONG ↔ SHORT`); atomic `signal_state.json` persistence
- **Telegram UX:** HTML-escaped mobile cards with `1.5R / 2.5R / 3.5R` targets, regime label, zero-cost `24h` quote volume, and 1-tap **Binance Futures** & **TradingView** inline URL buttons
