# Binance Futures & Spot — AI/ML Confluence Signal Scanner (v4)

Public, secret-free signal scanner triggered on the exact minute (`:00` / `:30` UTC) by the `binance-signal-cron` Cloudflare Worker into GitHub Actions.
Uses only free public endpoints (`data.binance.vision`, `fapi.binance.com` / `data-api.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, DefiLlama, Yahoo Finance, and RSS/𝕏 feeds).

## Architecture
- **30 verified pairs** active identically on Binance Spot, Binance USDⓈ-M Futures, and OKX Perpetuals (`config.SIGNAL_SYMBOLS`)
- **Closed-candle integrity:** Evaluates strictly closed `30m`/`1h` candles confirmed by `4h` HTF and BTC `4h`/`1h` bias
- **5-Year Native Futures MLOps Pipeline (`data_lake.py` / `train_ml.py` / `model_registry.py`):**
  - Automated twice weekly (`ml_retrain.yml`, Sunday & Wednesday `00:00 UTC`) using an isolated `.venv-ml` cache (`requirements-ml.txt`: `pyarrow`, `lightgbm`, `xgboost-cpu`) and incremental `zstd`-compressed **Apache Parquet** storage (Actions Cache + rolling `ml-data-lake` GitHub Release backup)
  - Trains regularized **`L2 LogReg + LightGBM + XGBoost`** on **36 strictly stationary features** (including `rsi_z`, `log_ret_6`, `atr_pct_norm`, `funding_level`, `funding_z` — zero raw prices) with 18-month exponential decay weights, 4-fold **Purged & Embargoed Walk-Forward CV**, ±20% parameter drift clamping, strict **Champion vs. Challenger gate** (+5% Sharpe/PF, Max DD ≤ +1% abs & hard cap, min trades, PSI drift), last-5 versioning (`models/vYYYYMMDD_HHMM/`), live drawdown auto-rollback, and HTML **Telegram Retraining Digest**
  - Exports exact decision trees to portable **69 KB pure-NumPy JSON** (`ml_weights.json`) so the 30-minute live scanner runs in **`~0.49 ms`/call** with zero heavy ML deps
  - Champion `v20261225_0401` (`30` pairs, `6,497,014` bars, `158,027` funding rows, `2021-12-01 → 2026-12-23`, net of `0.04%` taker / `0.02%` maker, `0.05%` slippage & exact 8h funding): untouched 1-year OOS (`5,788` `1h` HTF+BTC candidates) Baseline PF `0.99` / Sharpe `-0.17` → **Champion PF `1.35` / Sharpe `1.16` / WR `51.3%` / Max DD `19.9%` (`150` trades, PSI `0.017`/`0.051`)**
- **Async Low-Latency Scan:** `asyncio` + `aiohttp` kline batching (`Semaphore(25)`) + cached ultra-light `.venv` (`requirements.txt` only)
- **Quality & Anti-Spam:** Grades `C+` → `A+` (`C` removed); `Low Edge` allowed when live intel confirms; **48h per-ticker same-direction lock** with **flip-only invalidation** (`LONG ↔ SHORT`)
- **Telegram UX:** HTML-escaped mobile cards with `1.5R / 2.5R / 3.5R` targets, regime label, `24h` volume, and 1-tap **Binance Futures** & **TradingView** inline URL buttons
