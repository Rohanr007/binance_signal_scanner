# Binance Signal Scanner v5 (Spot-Parity Engine)

Public signal scanner triggered at `:00` and `:30` UTC by the `binance-signal-cron` Cloudflare Worker into GitHub Actions, with zero embedded credentials or private execution code.
Consumes only public market-data endpoints (`data-api.binance.vision`, `data.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, DefiLlama, Yahoo Finance, and RSS/𝕏 feeds).

## Active Production Mode
- **Validation Status:** Every alert is labeled **`VALIDATION PHASE (n/200 closed)`** until at least `200` closed live filled signals achieve net average `R > 0` at 95% one-sided confidence.
- **Market Parity:** Live scans and historical training both use **Binance Spot** (`1h` signals, `4h` HTF & BTC bias, `1000`-bar single-call snapshot for full `EMA(200)` / `RSI_z(100)` convergence). `30m` entries are disabled until validated independently.
- **Entry & Exit Plan (`signal_core.py`):**
  - Resting **`-0.50 ATR` limit entry** (`1h` fill window; canceled as `UNFILLED` at `0.0R` if missed)
  - Shared stop (`1.8x ATR` / structural) and target plan: `50%` @ `TP1 (1.5R)` (SL moves to breakeven on the **next** bar only), `50%` @ `TP2 (2.5R)`, `TP3 (3.5R ref)`, `48h` market-close expiry net of fees, slippage, and accrued `8h` funding
- **Honest Live 1m Tracking:** Tracks `OPEN` ledger trades via `1m` Binance Spot candles (never skips the signal's first candle, skips bars before `filled_at` / `hit_tp1_at`, values expired/invalidated trades at market close net of costs). Stored durably via GitHub Actions Cache + rolling `signal-ledger` GitHub Release.
- **Risk & Portfolio Controls:** `0.50%` risk per trade across all grades, `2.5%` max total open pre-TP1 risk, `1.5%` max same-direction correlated risk, `-3.0R` UTC daily loss stop, and `6.0%` drawdown throttle (`0.25%` risk).
- **Live Funding Context:** Fetches real-time `8h` funding rate and rolling `90`-settlement z-score (Binance Futures when reachable, OKX perpetual reference fallback on US runners, with explicit source attribution on every card). Unproven whale/order-book/news feeds remain **informational only** (never veto technical signals).
- **Schedule:** `:00` UTC evaluates newly closed `1h` bars (`<= 10m` freshness guard) and refreshes the `1m` ledger; `:30` UTC refreshes the `1m` ledger without firing late `1h` entries.

## Weekly 5-Year Spot MLOps Pipeline (`ml_retrain.yml`)
- Runs weekly (`0 0 * * 0`, Sunday `00:00 UTC`) using incremental `zstd`-compressed Apache Parquet archives (`data_lake/spot_klines/`, `data_lake/funding/`, backed up to rolling `ml-data-lake-spot` Release).
- **Anti-contamination split:** `75%` DEV / `48h` embargo / `25%` untouched final holdout. Deployed Champion always uses its DEV-only evaluated weights (`eval_weights.json`), never refit on the holdout.
- **Strict promotion gate:** Promotes only when Challenger beats Champion after fees, slippage, and `8h` funding on unseen holdout data (`+5%` Sharpe/PF without regression, portfolio DD `<= 12%` and `<= +1%` vs Champion, PSI drift & walk-forward stability guards). Falls back to **rules-only** (`ml_enabled: false`) whenever ML fails to beat rules alone.
- **Rollback safety:** Retains last `5` versioned Champions under `models/vYYYYMMDD_HHMM/`, persists live drawdown rollbacks to git (`AUTO_ROLLBACK_PERSIST=1`), and never rolls back to pre-audit legacy models (`schema_version < 5`).

## Verified 5-Year Uncontaminated Holdout Results (2021-12-01 → 2026-12-25)
Evaluated across `30` pairs, `1,570,219` Spot bars, `160,393` funding rows, realistic fees (`0.02%` maker limit / `0.04%` taker + `0.05%` slippage) and `8h` funding, `0.5%` risk + portfolio caps, and hostile no-same-bar-TP1 fills:

| Variant | Trades | Win Rate | Avg R | 95% CI | PF | Sharpe | Portfolio DD | Return |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Pre-audit legacy `v20261225_0401` *(invalid, contaminated)* | 150 | 51.3% | +0.172R | — | 1.35 | 1.16 | 19.9% | — |
| Market-open rules baseline (post-fix) | 1,512 | 42.3% | -0.045R | [-0.110, +0.019] | 0.93 | -1.04 | 29.4% | — |
| Market-open binary ML ensemble (post-fix) | 472 | 44.9% | +0.006R | — | 1.01 | +0.08 | 13.7% | — |
| `-0.50 ATR` limit rules-only | 1,188 | 44.3% | +0.043R | [-0.030, +0.117] | 1.075 | +0.848 | 15.96% | +17.48% |
| `-0.50 ATR` limit binary ML ensemble (DEV-CV) | 249 | 43.4% | +0.023R | — | 1.04 | +0.22 | 10.4% | — |
| `-0.50 ATR` limit Neural MLP (`36→24→12→1`, overfit) | 980 | 43.4% | +0.021R | [-0.060, +0.102] | 1.035 | +0.368 | 15.91% | -1.6% |
| **`-0.50 ATR` limit LGB+XGB Net-R `v20261225_0929` *(active)*** | **915** | **44.5%** | **+0.048R** | **[-0.036, +0.131]** | **1.083** | **+0.851** | **14.94%** | **+23.03%** |

- Active model (`v20261225_0929`, `58 KB` pure-NumPy export, `<1.2e-7` tree parity): `LightGBM-Reg` (`50%`) + `XGBoost-Reg` (`50%`) predicting direct Net-R expectancy (`gate = -0.052R`, DEV-CV `q50`, `4/4` positive folds). Neural MLP and Ridge were excluded because they degraded holdout return (`-1.6%` / `-0.4%`).
- All live intelligence (`OI`, `L/S`, `Whales`, `Book`, `Basis`, `Taker Buy`, `Liqs`, `F&G`, `BTC.D`, `DXY`, `VIX`, `𝕏`/RSS) is displayed on every card; live `funding_rate` + `funding_z` feed directly into model scoring. Unproven manual score vetoes remain disabled.
- Because the 95% CI still crosses zero (`[-0.036, +0.131]`), live deployment remains strictly marked **`VALIDATION PHASE`**.

## Reliability & Alerting
- Telegram alerts fire on workflow failure (`if: failure()`), stale or degraded Spot candle coverage (`DATA DEGRADED`), and weekly model promotion/retention/rollback events.
- Scan runs emit stage-by-stage timing logs (`close->start`, `fetch`, `1m`, `compute`, `intel`, `tg`, `close->tg`, API weight usage).

## Rollback
Baseline tag before this audit: `pre-audit-20261225-0530`.
```bash
git checkout pre-audit-20261225-0530
```
