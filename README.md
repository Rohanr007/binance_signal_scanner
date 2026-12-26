# Binance Signal Scanner v6 (Dual-Timeframe 1H + 4H, Spot-Parity Engine)

> **Production hardening:** The live eligibility contract is finite, funding-aware predicted Net-R strictly greater than zero, plus any higher DEV-selected threshold. Rules-only, invalid/missing models, missing funding history, and non-positive predictions are excluded from entry alerts. PSI reference profiles use the same frozen model, reject incomplete/non-finite data, and include maximum individual-feature drift. Archived metrics describe previous policies; the extended-history evaluation below is a separate experiment.

## Latest extended-history evaluation — 2026-12-25

Data: 30/30 pairs, 2,205,620 spot candles, 193,653 funding records, 1,449 reported gaps; archive range 2017-08-17 to 2026-12-25 (individual listings differ). [Reproducible run](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/51825497233).

| Holdout metric | Retained Champion | Challenger |
|---|---:|---:|
| Trades | 1,021 | 926 |
| Win rate | 46.9% | 46.8% |
| Profit factor | 1.19 | 1.20 |
| Mean Net-R | +0.104 | +0.107 |
| Sharpe | 1.75 | 1.68 |
| Portfolio max DD | 11.9% | 12.14% |

Challenger rejected: drawdown above 12%, max feature PSI 0.827 above 0.50, and inadequate improvement. TCN's holdout score is exploratory, not a promotion criterion. Limit-fill selection, spot/perpetual parity, missing historical funding, exact shadow identity and live drift coverage still require separate validation. No new weights promoted. The scan schedule is not a persistent WebSocket connection.



Public signal scanner triggered at `:00` and `:30` UTC by the `binance-signal-cron` Cloudflare Worker into GitHub Actions, with zero embedded credentials or private execution code.
Consumes only public market-data endpoints (`data-api.binance.vision`, `data.binance.vision`, `okx.com`, `alternative.me`, `coingecko.com`, DefiLlama, Yahoo Finance, and RSS/𝕏 feeds).

## Active Production Mode (Hybrid Hardened Architecture)
- **Dual-Timeframe (`1H` + `4H SWING` + `1H+4H`):** Runs both `1h` (`4h` HTF/BTC bias) and standalone `4h` (`1d` HTF/BTC bias resampled strictly from complete 6-bar closed `4h` UTC days — **zero extra REST calls**, `cov=60/60`, `w=122/2400`).
  - Aligned same-symbol `1h` + `4h` setups merge into a single **`1H+4H`** confluence card (`1h` execution plan, single `0.50%` risk slot).
  - Conflicting directions suppress the lower-conviction timeframe (logged in `__shadow_ledger__` as `tf_conflict`).
- **Fail-Closed Safety & Integrity Layer:**
  - Strict live eligibility: finite, funding-aware predicted Net-R **strictly `> 0.0R`** (overriding legacy artifact threshold `-0.05222R`). Zero silent calling-model fallbacks (`NaN` if a calling model is missing).
  - **Closed-bar anchor parity:** Live and training both anchor limit setup evaluation at `close[i]`, remove premature shortlist truncation prior to live funding fetch, and defer active-position override checks until after funded Stage 2 scoring (shadow-logging skipped candidates as `active_position`).
  - **Exact candidate identity & per-TF live drift:** SHA-256 `model_fingerprints()` stamped on every ledger record; bounded per-TF live PSI telemetry (`drift_monitor.py`) persisted via Actions Cache without causing Release upload churn on quiet scans.
  - **PSI v2 fail-closed:** `valid: False` on missing/non-finite data, constant-feature bucket fix, and `max_feature_psi <= 0.50`.
  - **Operational safety:** `--send-test-alert` is local-only (use `telegram_smoke.yml` for remote checks); `--allow-stale-bar` requires `--no-telegram`.
- **AI/ML Live + Shadow Suite:** ML stays **ON** continuously; every candidate setup runs all 5 pure-NumPy models (`Linear` Ridge, `LightGBM`, `XGBoost`, `MLP`, dilated causal `1D TCN` over `16×8` stationary channels). Active Champion **`v20261225_0929`** calls live setups with `LGB+XGB Net-R` (`50%/50%`); all other models run in shadow inside `__shadow_ledger__`.
- **Telegram Card Fields:** Clearly tags each alert **`1H`**, **`4H SWING`**, or **`1H+4H`** with dynamic HTF label (`4H` for `1H`/`1H+4H`, `1D` for `4H SWING`), direction, `-0.50 ATR pullback` limit entry band, stop, TP1/TP2/TP3 (computed from actual stop distance), active model version (`v20261225_0929`), dynamic conviction label (`🟢 High Confidence` / `🟡 Medium Edge` / `🟡 Positive Edge` / `🔴 Low Edge`), live 5-model agreement line (`✅ Agree` / `🤝 Mostly Agree` / `⚖️ Split`), `🔗` confluence badge, and `⚠️` risk/crowding warnings. No static validation-phase line is displayed.
- **Entry & Exit Plan (`signal_core.py`):**
  - Resting **`-0.50 ATR` limit entry** (`1h` fill window on `1H`/`1H+4H`, `4h` fill window on `4H SWING`; canceled as `UNFILLED` at `0.0R` if missed)
  - Shared stop (`1.8x ATR` / structural) and target plan: `50%` @ `TP1 (1.5R)` (SL moves to breakeven on the **next** bar only), `50%` @ `TP2 (2.5R)`, `TP3 (3.5R ref)`, market-close expiry net of fees, slippage, and accrued `8h` funding (`48h` on `1H`/`1H+4H`, `192h [8d]` on `4H SWING`)
- **Honest Live 1m Tracking (Live + Shadow):** Tracks both `OPEN` live trades (`__ledger__`) and shadow candidates (`__shadow_ledger__`, incl. ML-filtered, risk-skipped, `active_position`, `tf_conflict`, and up to 4 rule-vetoed setups/scan) incrementally via `1m` Binance Spot candles (`last_checked_ts - 120s`, `max_bars=12,000` fallback for 8-day `4h` trades). `UNFILLED` limit opportunities remain strictly separated from filled-trade `taken_n`, `win_rate_pct`, `avg_r`, and `profit_factor` while reporting `unfilled_n`, `fill_rate_pct`, and `avg_r_per_alert`. Stored durably via GitHub Actions Cache + rolling `signal-ledger` GitHub Release.
- **Risk & Portfolio Controls:** **`0.50%` risk** on `1H` / `1H+4H`, **`0.25%` risk** on standalone `4H SWING` (rationale: strong 2025–2026 `4h` holdout vs. negative 5Y DEV CV and 8d hold), `2.5%` max total open pre-TP1 risk, `1.5%` max same-direction correlated risk, `-3.0R` UTC daily loss stop (exit-ordered using stored per-trade `risk_pct`), and `6.0%` drawdown throttle (halves risk to `0.25%` / `0.125%`). Stops, risk limits, and data checks remain fixed rules.
- **Live Funding Context:** Fetches real-time `8h` funding rate and rolling `90`-settlement z-score (Binance Futures when reachable, OKX perpetual reference fallback on US runners, with explicit source attribution on every card). Unproven whale/order-book/news feeds remain **informational only** (never veto technical signals).
- **Schedule:** `:00` UTC evaluates newly closed `1h` bars every hour (`<= 10m` freshness guard) **plus** newly closed `4h` bars at `00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC` (`05:30, 09:30, 13:30, 17:30, 21:30, 01:30` IST); `:30` UTC refreshes `1m` tracking only without firing late entries.

## Model Artifacts & Rollback Consistency
- **Root `ml_weights.json` (`97,561 B`, `version: 6`)** — Active runtime file loaded by `signal_bot.py` (`v20261225_0929` `LGB+XGB` calling boosters plus refreshed shadow-only slots `linear_model`, `mlp`, and `tcn`).
- **`models/v20261225_0929/ml_weights.json` (`58,311 B`, `version: 4`)** — Immutable Champion rollback archive (byte-identical to `eval_weights.json`). Calling predictions (`LGB+XGB` 50/50) match root `ml_weights.json` with **`0.0` drift**.

## Weekly 10-Year Spot MLOps Pipeline (`ml_retrain.yml`)
- Runs weekly (`0 0 * * 0`, Sunday `00:00 UTC` / `05:30 AM` IST) using `.venv-ml` caching, `zstd`-compressed Apache Parquet archives (`data_lake/spot_klines/`, `data_lake/funding/`, backed up to rolling `ml-data-lake-spot` Release), and `signal-ledger` Release download.
- **Safe scheduled default:** Scheduled runs execute with `dry_run=true` (fail-closed — never auto-push weights without explicit `workflow_dispatch` `dry_run=false`), upload `weekly-ml-research` artifact, refresh the rolling Spot data lake Release backup, and deliver the Sunday HTML Telegram scoreboard digest clearly labeled `DRY-RUN RESEARCH — LIVE CHAMPION UNCHANGED`.
- **Strict funding & unbiased opportunity modeling:** Historical funding requires valid data within `12h` of bar close (`NaN` exclusion prevents 2017–2019 missing funding from zero-filling and tripping PSI). Unfilled limit setups enter as `0.0R` opportunities (`filled=False`) while portfolio reporting separates `alerts`/`fill_rate_pct` from `filled_trades`/`filled_win_rate_pct`/`avg_r_per_filled`.
- **Sample-uniqueness + time-decay weighting:** `compute_sample_weights` multiplies 18-month exponential decay weights by `O(N log N)` sweep-line symbol-level uniqueness weights (`1 / mean_concurrency`), down-weighting clustered consecutive `i += 1` overlapping bars without penalizing independent cross-asset setups.
- **Anti-contamination split & exact-shadow gate:** `75%` DEV / `192h (8d)` embargo / `25%` untouched final holdout. `require_exact_shadow=True` blocks Champion replacement until the exact frozen candidate SHA-256 fingerprint accumulates `>= 20` resolved live shadow trades matching/beating live.
- **Weekly Telegram Scoreboard:** Reports Champion vs. Challenger metrics, per-model Holdout Scoreboard (`Lin/LGB/XGB/MLP/TCN/ENS/Rules`), **Holdout & Live Timeframe Breakdowns (`1H` / `4H` / `1H+4H` / `ALL`)**, Live Shadow Scoreboard (incl. `rule_pass` vs `rule_vetoed`), and warns clearly if ML trails the rules baseline while keeping ML ON.
- **Rollback safety:** Retains last `5` versioned Champions under `models/vYYYYMMDD_HHMM/`, persists live drawdown rollbacks to git (`AUTO_ROLLBACK_PERSIST=1`), and never rolls back to pre-audit legacy models (`schema_version < 5`).

## Archived 5-Year Holdout Results (previous policy) (2021-12-01 → 2026-12-25)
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
| **`1h` (`48h`, live @ `0.50%`)** | **`0.061R`** | **`+0.056R`** | **`+36.4%` (`16.1%`)** | **`+0.058R`** | **`+30.3%` (`15.8%`)** | **`+0.069R`** |
| `2h` (`96h`) | `0.042R` | `+0.141R` | `+17.7%` (`9.9%`) | `+0.171R` | `+31.5%` (`8.5%`) | `+0.002R` |
| **`4h` (`8d`, live @ `0.25%`)** | **`0.033R`** | **`+0.225R`** | **`+24.0%` (`9.4%`)** | **`+0.147R`** | **`+18.2%` (`7.7%`)** | **`-0.105R`** |
| `1d` (`21d`) | `0.028R` | `-0.435R` | `-7.5%` (`11.1%`) | `-0.159R` | `-7.0%` (`8.7%`) | `-0.239R` |

## Archived Unified Dual-Timeframe (`1H` + `4H`) Holdout (`2025-10-18 → 2026-12-24`, `431` days, `8d` embargo)
Exact close-timestamp causality (`ref_close_ts <= df_close_ts`), closed `1d` HTF from complete 6-bar closed `4h` UTC days, same-symbol exposure lock, maker `0.02%` limit entry, and `1h+4h` confluence merging (`21,229` candidates: `16,779` `1h` + `4,450` `4h`):

| Model / Sleeve | Trades (Rate) | Win Rate | Avg R | 95% CI | PF | Sharpe | DD | Return |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `rules_comb` (1h+4h) | 1,087 (`2.52/d`) | 43.5% | +0.029R | [-0.048, +0.105] | 1.049 | +0.57 | 11.64% | +3.49% |
| `Linear` Ridge | 981 (`2.28/d`) | 43.3% | +0.011R | [-0.069, +0.091] | 1.018 | +0.19 | 19.81% | +1.18% |
| `LightGBM` | 968 (`2.25/d`) | 44.0% | +0.028R | [-0.053, +0.109] | 1.048 | +0.51 | 15.59% | +2.47% |
| `XGBoost` | 972 (`2.25/d`) | 43.6% | +0.027R | [-0.054, +0.108] | 1.045 | +0.49 | 14.86% | +11.63% |
| `MLP` `36→24→12→1` | 945 (`2.19/d`) | 41.8% | -0.019R | [-0.100, +0.062] | 0.969 | -0.34 | 14.92% | -7.14% |
| `1D TCN` `16×8` | 885 (`2.05/d`) | 42.0% | +0.001R | [-0.084, +0.086] | 1.001 | +0.01 | 12.98% | -7.48% |
| **`ens_lgb_xgb` (combined)** | **963 (`2.23/d`)** | **43.7%** | **+0.030R** | **[-0.051, +0.112]** | **1.052** | **+0.55** | **15.37%** | **+10.63%** |
| ↳ `1h` sleeve | 798 (`1.85/d`) | 43.5% | +0.021R | [-0.068, +0.110] | 1.035 | — | — | — |
| ↳ `4h` sleeve *(live @ `0.25%` risk)* | 146 (`0.34/d`) | 42.5% | +0.003R | [-0.202, +0.208] | 1.005 | — | — | — |
| ↳ `1h+4h` confluence *(small sample)* | 19 (`0.04/d`) | 63.2% | +0.650R | [+0.008, +1.291] | 2.649 | — | — | — |

- **`0.25%` risk on standalone `4H SWING`:** Caps exposure while collecting live `1m` ledger data across `1H`, `4H SWING`, and `1H+4H` separately. `1H` and `1H+4H` stay at `0.50%` risk.
- Active Champion (`v20261225_0929`, `96 KB` schema-v6 pure-NumPy export with refreshed shadow models `linear`, `mlp`, `tcn`): `LightGBM-Reg` (`50%`) + `XGBoost-Reg` (`50%`) predicting Net-R expectancy (overridden by strict live `> 0.0R` policy). Shadow-only models run live on every setup without altering live trade decisions.
- Calendar-aligned rule-vs-ML ablation (`2025-10-18` holdout cutoff): standard rule filters (`ens_lgb_xgb +0.0760R`, `Ret +29.37%`) outperformed relaxing filters (`+0.0437R`, `Ret +16.00%`); rule-vetoed setups are tracked in `__shadow_ledger__` to validate continuously live.
- All live intelligence (`OI`, `L/S`, `Whales`, `Book`, `Basis`, `Taker Buy`, `Liqs`, `F&G`, `BTC.D`, `DXY`, `VIX`, `𝕏`/RSS) is displayed on every card; live `funding_rate` + `funding_z` feed directly into model scoring. Unproven manual score vetoes remain disabled.
- Statistical proof tracking continues internally in the ledger until `200+` closed live signals achieve net average `R > 0` at 95% confidence.

## Reliability, Benchmarks & Alerting
- Telegram alerts fire on workflow failure (`if: failure()`), stale or degraded Spot candle coverage (`DATA DEGRADED`), and weekly model promotion/retention/scoreboard/rollback events.
- `market_research.yml` runs on manual dispatch or PR changes only (daily cron removed); `native-parity` failure gating requires explicit `require_live_futures=true` so US-runner `HTTP 451` blocks stay surfaced in warnings without breaking PR CI.
- `market_benchmark.py` adds pre-selection `1H+4H` confluence checks, `+5 bps/leg` cost stress, calendar-month cluster bootstrap CIs (`>= 12` months, `>= 100` trades), and volume-ablation challengers.
- Scan runs emit stage-by-stage timing logs (`close->start`, `fetch`, `1m`, `compute`, `intel`, `tg`, `close->tg`, API weight usage, live PSI status, and active `tfs`/`sent` breakdown).

## Rollback
Rollback tags on both repos: `pre-hybrid-20261226-0706`, `pre-dualtf-20261225-1533`, `pre-finalpass-20261225-1352`, `pre-phase12-20261225-1332`, `pre-audit-20261225-0530`.
```bash
git checkout pre-hybrid-20261226-0706
```

## Reproducible research (no live alerts)

Use the extended public Binance Vision archive, limited by actual listing dates and data availability. Explicit backfill re-requests historical archive months even if an existing cache begins later. Spot candles and futures funding remain separately identified; missing archives are not fabricated.

```bash
python -m pip install -r requirements-ml.txt
python data_lake.py --market spot --years 10 --backfill --timeframes 1h 4h --concurrency 24
python train_ml.py --years 10 --skip-sync --dry-run --save-report research_report.json
python -m pytest -q tests
```

The research report is not a live trading result. Do not change the Champion or risk policy until independent holdout and walk-forward evidence passes the promotion gates. The existing Cloudflare trigger dispatches the live scanner at :00 and :30 UTC; entry signals use closed 1H/4H candles only. GitHub runner start and upstream data latency are not guaranteed. Use `telegram_smoke.yml` (`workflow_dispatch`) for remote Telegram verification; no credential is required for the isolated quality workflow.
