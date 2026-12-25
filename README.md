# Binance Signal Scanner v5 (Spot-Parity Engine)

Public signal scanner triggered at `:00` and `:30` UTC by the `binance-signal-cron` Cloudflare Worker into GitHub Actions, with zero embedded credentials or private execution code.
Consumes only public market-data endpoints (`data-api.binance.vision`, `data.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, DefiLlama, Yahoo Finance, and RSS/𝕏 feeds).

## Active Production Mode
- **AI/ML Live + Shadow Suite:** ML stays **ON** continuously; every candidate setup runs all 5 pure-NumPy models (`Linear` Ridge, `LightGBM`, `XGBoost`, `MLP`, dilated causal `1D TCN` over `16×8` stationary channels). Active Champion **`v20261225_0929`** calls live setups with `LGB+XGB Net-R` (`50%/50%`, `gate=-0.05222R`); all other models run in shadow inside `__shadow_ledger__`.
- **Telegram Card Fields:** Displays direction, `-0.50 ATR` limit entry band, stop, TP1/TP2/TP3, active model version (`v20261225_0929`), dynamic conviction label (`🟢 High Confidence` / `🟡 Medium Edge` / `🔴 Low Edge`), and live 5-model agreement line.
- **Market Parity:** Live scans and historical training both use **Binance Spot** (`1h` signals, `4h` HTF & BTC bias, `1000`-bar single-call snapshot for full `EMA(200)` / `RSI_z(100)` convergence). `1h` stays active after benchmarking `5m`, `15m`, `30m`, `1h`, `2h`, `4h`, and `1d` (table below).
- **Entry & Exit Plan (`signal_core.py`):**
  - Resting **`-0.50 ATR` limit entry** (`1h` fill window; canceled as `UNFILLED` at `0.0R` if missed)
  - Shared stop (`1.8x ATR` / structural) and target plan: `50%` @ `TP1 (1.5R)` (SL moves to breakeven on the **next** bar only), `50%` @ `TP2 (2.5R)`, `TP3 (3.5R ref)`, `48h` market-close expiry net of fees, slippage, and accrued `8h` funding
- **Honest Live 1m Tracking (Live + Shadow):** Tracks both `OPEN` live trades (`__ledger__`) and shadow candidates (`__shadow_ledger__`, incl. ML-filtered, risk-skipped, and up to 4 rule-vetoed setups/scan) via `1m` Binance Spot candles (never skips the signal's first candle, skips bars before `filled_at` / `hit_tp1_at`, values expired/invalidated trades at market close net of costs). Stored durably via GitHub Actions Cache + rolling `signal-ledger` GitHub Release.
- **Risk & Portfolio Controls:** `0.50%` risk per trade across all grades, `2.5%` max total open pre-TP1 risk, `1.5%` max same-direction correlated risk, `-3.0R` UTC daily loss stop, and `6.0%` drawdown throttle (`0.25%` risk). Stops, risk limits, and data checks remain fixed rules.
- **Live Funding Context:** Fetches real-time `8h` funding rate and rolling `90`-settlement z-score (Binance Futures when reachable, OKX perpetual reference fallback on US runners, with explicit source attribution on every card). Unproven whale/order-book/news feeds remain **informational only** (never veto technical signals).
- **Schedule:** `:00` UTC evaluates newly closed `1h` bars (`<= 10m` freshness guard) and refreshes the `1m` live + shadow ledgers; `:30` UTC refreshes `1m` tracking without firing late `1h` entries.

## Weekly 5-Year Spot MLOps Pipeline (`ml_retrain.yml`)
- Runs weekly (`0 0 * * 0`, Sunday `00:00 UTC`) using incremental `zstd`-compressed Apache Parquet archives (`data_lake/spot_klines/`, `data_lake/funding/`, backed up to rolling `ml-data-lake-spot` Release).
- **Anti-contamination split:** `75%` DEV / `48h` embargo / `25%` untouched final holdout. Every week trains all 5 families (`Linear`, `LightGBM`, `XGBoost`, `MLP`, `1D TCN`) in Net-R regression mode, picks the winner strictly on DEV purged CV, and deploys DEV-only weights (`eval_weights.json`), never refit on the holdout.
- **Shadow-aware promotion gate:** Promotes only when Challenger beats Champion after fees, slippage, and `8h` funding on unseen holdout data (`+5%` Sharpe/PF without regression, portfolio DD `<= 12%` and `<= +1%` vs Champion, PSI drift & walk-forward stability guards) **and** does not trail the live model on live shadow results once `>= 20` closed shadow trades exist. If Champion is retained, only non-calling shadow slots are refreshed so live decisions stay frozen.
- **Weekly Telegram Scoreboard:** Reports Champion vs. Challenger metrics, per-model Holdout Scoreboard (`Lin/LGB/XGB/MLP/TCN/ENS/Rules`), Live Shadow Scoreboard (incl. `rule_pass` vs `rule_vetoed`), and warns clearly if ML trails the rules baseline while keeping ML ON.
- **Rollback safety:** Retains last `5` versioned Champions under `models/vYYYYMMDD_HHMM/`, persists live drawdown rollbacks to git (`AUTO_ROLLBACK_PERSIST=1`), and never rolls back to pre-audit legacy models (`schema_version < 5`).

## Verified 5-Year Uncontaminated Holdout Results (2021-12-01 → 2026-12-25)
Evaluated across `30` pairs, `1,570,219` Spot bars, `160,393` funding rows, realistic fees (`0.02%` maker limit / `0.04%` taker + `0.05%` slippage) and `8h` funding, `0.5%` risk + portfolio caps, and hostile no-same-bar-TP1 fills:

| Variant | Trades | Win Rate | Avg R | 95% CI | PF | Sharpe | Portfolio DD | Return |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Pre-audit legacy `v20261225_0401` *(invalid — removed)* | 150 | 51.3% | +0.172R | — | 1.35 | 1.16 | 19.9% | — |
| Market-open rules baseline (post-fix) | 1,512 | 42.3% | -0.045R | [-0.110, +0.019] | 0.93 | -1.04 | 29.4% | — |
| `-0.50 ATR` limit rules-only | 1,188 | 44.3% | +0.043R | [-0.030, +0.117] | 1.075 | +0.848 | 15.96% | +17.48% |
| `-0.50 ATR` limit Linear Ridge *(shadow)* | 940 | 42.8% | +0.014R | [-0.069, +0.097] | 1.024 | +0.243 | 17.77% | -0.71% |
| `-0.50 ATR` limit LightGBM *(latest weekly challenger)* | 938 | 43.9% | +0.036R | [-0.047, +0.119] | 1.061 | +0.633 | 15.98% | +6.96% |
| `-0.50 ATR` limit XGBoost *(latest weekly challenger)* | 935 | 44.5% | +0.050R | [-0.033, +0.133] | 1.087 | +0.893 | 15.86% | +24.55% |
| `-0.50 ATR` limit MLP `36→24→12→1` *(shadow)* | 933 | 44.3% | +0.036R | [-0.046, +0.118] | 1.062 | +0.598 | 14.12% | +2.41% |
| `-0.50 ATR` limit 1D TCN `16×8` *(shadow)* | 914 | 41.6% | -0.022R | [-0.104, +0.061] | 0.964 | -0.367 | 17.73% | -12.42% |
| `-0.50 ATR` limit `ens_lgb_xgb` *(challenger, retained)* | 938 | 43.9% | +0.040R | [-0.043, +0.122] | 1.068 | +0.700 | 16.04% | +19.14% |
| **`-0.50 ATR` limit LGB+XGB Net-R `v20261225_0929` *(active)*** | **915** | **44.5%** | **+0.048R** | **[-0.036, +0.131]** | **1.083** | **+0.851** | **14.94%** | **+23.03%** |

## 7-Timeframe Benchmark (`2025-10-18 → 2026-12-24` Holdout, `-0.50 ATR` Limit)
Same 30 Spot pairs, fees + slippage + `8h` funding, `0.5%` risk + portfolio caps:

| TF (Hold) | Cost/Trade | News/Spike AvgR | Rules Ret (DD) | `ens_lgb_xgb` HO AvgR | `ens_lgb_xgb` Ret (DD) | DEV `cvQ50` |
|---|---:|---:|---:|---:|---:|---:|
| `5m` (`12h`) | `0.162R` | `-0.139R` | `-86.7%` (`88.5%`) | `-0.130R` | `-78.8%` (`82.2%`) | `-0.062R` |
| `15m` (`48h`) | `0.110R` | `-0.083R` | `-47.5%` (`50.1%`) | `-0.059R` | `-32.1%` (`45.5%`) | `+0.004R` |
| `30m` (`48h`) | `0.080R` | `-0.021R` | `+4.3%` (`22.5%`) | `+0.002R` | `-3.6%` (`24.0%`) | `+0.021R` |
| **`1h` (`48h`, live)** | **`0.061R`** | **`+0.056R`** | **`+36.4%` (`16.1%`)** | **`+0.058R`** | **`+30.3%` (`15.8%`)** | **`+0.069R`** |
| `2h` (`96h`) | `0.042R` | `+0.141R` | `+17.7%` (`9.9%`) | `+0.171R` | `+31.5%` (`8.5%`) | `+0.002R` |
| `4h` (`8d`) | `0.033R` | `+0.225R` | `+24.0%` (`9.4%`) | `+0.147R` | `+18.2%` (`7.7%`) | `-0.105R` |
| `1d` (`21d`) | `0.028R` | `-0.435R` | `-7.5%` (`11.1%`) | `-0.159R` | `-7.0%` (`8.7%`) | `-0.239R` |

- **`1h` remains live:** Over the full 5 years (`2021–2026`), `1h` beat both `2h` and `4h` on raw expectancy (`-0.020R` vs. `-0.031R` / `-0.045R`) and walk-forward CV (`+0.069R` vs. `+0.002R` / `-0.105R`). `2h` and `4h` excelled specifically in the 2026 trending window and are retained as future swing research candidates.
- Active Champion (`v20261225_0929`, `96 KB` schema-v6 pure-NumPy export with refreshed shadow models `linear`, `mlp`, `tcn`): `LightGBM-Reg` (`50%`) + `XGBoost-Reg` (`50%`) predicting Net-R expectancy (`gate = -0.05222R`, DEV-CV `q50`, `4/4` positive folds). Shadow-only models run live on every setup without altering live trade decisions.
- Calendar-aligned rule-vs-ML ablation (`2025-10-18` holdout cutoff): standard rule filters (`ens_lgb_xgb +0.0760R`, `Ret +29.37%`) outperformed relaxing filters (`+0.0437R`, `Ret +16.00%`); rule-vetoed setups are tracked in `__shadow_ledger__` to validate continuously live.
- All live intelligence (`OI`, `L/S`, `Whales`, `Book`, `Basis`, `Taker Buy`, `Liqs`, `F&G`, `BTC.D`, `DXY`, `VIX`, `𝕏`/RSS) is displayed on every card; live `funding_rate` + `funding_z` feed directly into model scoring. Unproven manual score vetoes remain disabled.
- Statistical proof tracking continues internally in the ledger until `200+` closed live signals achieve net average `R > 0` at 95% confidence.

## Reliability & Alerting
- Telegram alerts fire on workflow failure (`if: failure()`), stale or degraded Spot candle coverage (`DATA DEGRADED`), and weekly model promotion/retention/scoreboard/rollback events.
- Scan runs emit stage-by-stage timing logs (`close->start`, `fetch`, `1m`, `compute`, `intel`, `tg`, `close->tg`, API weight usage).


## Rollback
Baseline tag before this audit: `pre-audit-20261225-0530`.
```bash
git checkout pre-audit-20261225-0530
```
