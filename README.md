<p align="center">
  <img src="docs/vector-mark.svg" width="88" height="88" alt="VECTOR mark">
</p>
<h1 align="center">VECTOR</h1>
<h3 align="center">Markets move. VECTOR observes. Confluence decides.</h3>
<p align="center"><strong>By Rohan Aditya</strong></p>
<p align="center">AI/ML signal intelligence · quantitative research · live model portfolio analytics</p>

<p align="center">
  <a href="https://vectorobserves.pages.dev"><strong>OPEN THE LIVE TERMINAL ↗</strong></a>
</p>
<p align="center">
  <a href="https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/signal_scanner.yml">Scanner runs</a>
  &nbsp; · &nbsp; <a href="docs/DEDICATED_MARKETS.md">Market research</a>
  &nbsp; · &nbsp; <a href="https://github.com/Rohanr007/binance_signal_scanner/tree/showcase/vector-terminal/vector-terminal">Terminal source</a>
</p>

<p align="center"><a href="https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml"><img src="https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml/badge.svg?event=pull_request" alt="Quality gates"></a></p>

---

VECTOR reviews 199 markets every hour and selects up to 50 for 1H and 4H signal checks. The [terminal](https://vectorobserves.pages.dev) tracks delivered setups against a modeled $10,000 portfolio. Live OKX marks are indicative. Fills and exits come from candle replay.

[Market selection](#hourly-market-selection) · [Signal rules](#how-an-alert-qualifies) · [Risk limits](#portfolio-controls) · [Local setup](#run-safely)

### What informs a decision

- **Price action.** The 1H and 4H scanner uses completed bars, higher-timeframe bias, swing structure, volume, volatility, momentum, market breadth and relative strength. The thesis distinguishes price distance in ATR units from a statistical z-score.
- **Participation.** Spot taker flow is compared over one and five bars. The OKX reference uses consecutive hourly buckets for taker volume and USD open interest. Falling open interest alone cannot identify who closed.
- **Execution.** The scanner distinguishes settled funding from the preview. A spread at least one tenth of stop distance caps suggested leverage at 3×. The same cap applies if adverse funding is elevated by at least 1.5 standard deviations, four-hour USD open interest grows at least 1%, and the opposing side accounts for at least 55% of taker volume. The cap cannot increase the wallet risk budget. The reference venue may differ from the user's venue.
- **Fundamentals.** A single [CoinGecko market snapshot](https://docs.coingecko.com/demo/reference/coins-markets) supplies market cap, fully diluted valuation relative to cap, and 24-hour volume relative to cap when available. The scanner checks both provider ID and ticker and excludes snapshots over 30 minutes old. These ratios provide context only. They cannot establish token unlock dates or intrinsic value.
- **Evidence.** The terminal's last entry scan explains the latest completed checks, even when no setup clears the rules. Open the panel for the breakdown. Missing optional data remains unavailable and cannot generate a positive vote.

The private companion project runs separate simulations and sandbox tests. Neither project places automatic orders.

## Architecture

```mermaid
flowchart TD
  A["Market data"] --> B["VECTOR Confluence"]
  B --> C["Risk & delivery gates"]
  C --> D["Telegram alerts"]
  C --> E["Modeled signal ledger"]
  E --> F["Read-only edge mirror"]
  F --> G["VECTOR terminal"]
  H["Live reference marks"] --> G
```

The public scanner is the only production Telegram sender. The terminal never dispatches scans, changes the Champion, sends Telegram messages or places orders.

| Path | Current status |
| --- | --- |
| **Alerts** | LONG and SHORT with spot-reference candles, funding source shown on the card |
| **Decision engine** | VECTOR Confluence |
| **Live Champion** | VECTOR Guard 2.0 · `v20261231-guard2` · operator selection under forward validation |
| **Primary Challenger** | VECTOR Guard 1.0 · `v20261229-mae12` · observation only |
| **Registered comparison** | `v20261225_0929` · LightGBM and XGBoost ensemble · 1.5R first target |
| **Monitoring** | One-minute candle replay, setup warnings and persistent delivery receipts |
| **Research only** | Independent spot BUY and SELL exits, native USD-M LONG and SHORT models |

A LONG alert does not authorize a separate spot purchase. Native futures data parity remains unverified. A scan can complete successfully with zero alerts. No simulated result guarantees live profitability.

[Previous benchmarks](https://github.com/Rohanr007/binance_signal_scanner/blob/2a8e9c82ed16fdf01c9ef669189c45cb73abd2d9/README.md)

---

## Hourly market selection

At each fresh hourly entry window, [VECTOR](universe_live.py) ranks up to **50 USDT pairs** from a reviewed pool of 199 Binance spot and perpetual markets with corresponding OKX swaps (31 December 2026). Membership changes automatically within that pool. New listings require identity and contract checks before admission. Half-hour monitoring continues independently, including trades that leave the shortlist. Explicit `--symbols` runs use the requested list.

The selector uses 28 complete days of hourly spot history and fresh Binance spot and OKX swap quotes. It rejects missing data, extreme moves, volume bursts, wide spreads and weak two-sided liquidity. Cross-sectional ranks weight typical and quiet-hour turnover (40%), trade count (8%), swap turnover (12%), top-of-book size (8%), spreads (20%), recent jumps (7%) and spot/swap divergence (5%). A 2.5 percentage point retention bonus reduces churn for eligible recent selections. Passing fewer than 50 markets leaves empty slots. At least 150 markets need paired quotes and continuous hourly history. The scanner pauses new entries if fewer than 25 eligible markets have complete 1H and 4H data. Monitoring continues during a pause. Each shortlisted market still needs usable 1H and 4H history, funding and the existing model and risk checks.

The selector uses explicit rules. VECTOR Guard scores trade setups downstream. The [fixed 50](config.py) remain the training and historical comparison set. Archived 5, 10, 15, 20, 30 and 50 pair liquidity screens do not reproduce live spreads, depth or hourly rotation. Earlier returns and drawdowns cannot establish performance for this selection policy.

## How an alert qualifies

**New setups require B or better.** B starts at 70, B+ at 75, A at 80 and A+ at 90. Existing positions still receive protection. Historical results include all previously delivered grades.

On a 4H card, BTC 1D and BTC 4H compare the 20 and 50 exponential moving averages on closed Bitcoin candles. A 1H or combined card uses BTC 4H and BTC 1H. Opposing labels mean the trends differ. The XGBoost entry score uses the original 1.5R training labels. Treat it as a ranking signal. It does not estimate win probability or calibrated returns for the new exits.


1. Cloudflare dispatches the public scanner at **00 and 30 minutes past each UTC hour**. The runner has a ten-minute entry window after a candle closes. Monitoring continues outside that window.
2. The scanner checks closed 1H and 4H candles. Aligned ideas share one 1H+4H card. Opposing ideas compete for a single slot.
3. A new entry needs valid funding inputs and a finite entry score of **at least +0.010R**, or a higher model threshold. One R represents the planned loss at the stop before costs. Protective updates do not require a positive forecast.
4. The scanner checks the risk budget and records a claim before Telegram delivery. An uncertain claim suppresses retries to avoid duplicates. Review delivery receipts before intervening.

## Forward model comparisons

The terminal shows VECTOR Guard 2.0 as Champion and the December 29 Guard as the primary Challenger. Matched comparisons use setups scored by both models with frozen weights. It includes eligible shadow observations. Each side chooses its own entries, so fill counts can differ. The 20-fill minimum for each side is one requirement for a review. The scoreboard cannot replace the Champion.

A candidate can also qualify with one material economic improvement and a win rate at least two percentage points higher if no other measured return, expectancy, profit factor, Sharpe or drawdown worsens in the matched comparison. The standard profitability, stressed-cost, drift, walk-forward and forward evidence checks still apply. Weekly scheduled research runs in dry-run mode.

### VECTOR Confluence 1.3 · Direction and risk

- Flat 4H EMA trends give half a vote to each side. The scanner skips stale 4H breadth inputs. The 4H setup uses the latest complete UTC day assembled from six closed candles. Missing daily context is neutral.
- The same score rule applies to longs and shorts. Opposing setups with equal final priority are withheld. Volatility is checked before display rounding.
- If a combined 1H and 4H plan cannot fit the portfolio budget, an independently qualified, aligned 4H setup can compete at its own entry, stop, score and smaller risk. The scanner rechecks the portfolio before delivery. Exposure caps, the daily loss stop and the 12% modeled drawdown ceiling are unchanged.
- VECTOR Guard retains the 0.75R adverse movement cutoff and +0.010R minimum predicted net return. Scan logs count otherwise positive breakout forecasts rejected between 0.75R inclusive and 0.80R exclusive by side. These counts cannot authorize entries.
- There is no mandatory wait after a position resolves. Duplicate decisions and unresolved symbols stay locked. The 48-hour 1H and 192-hour 4H windows limit holding time. The separate 192-hour training embargo keeps validation samples away from training outcomes. A training-only 1H run uses 48 hours.

Confluence 1.3 changed ranking and risk checks while retaining the Guard 2.0 weights. Its historical replay covers a fixed market list. Live hourly rotation needs separate forward evidence.

### VECTOR Confluence 1.2 · Quantitative ranking

For candidates in the same 0.02R score band with equal confirmations, VECTOR first prefers a setup whose signed hourly returns have less than 0.80 correlation with every reserved position. It then compares predicted R after an additional half-spread stress using OKX swap quotes. Both comparisons require data for all peers. Missing observations disable that comparison. Selection updates after each reservation. Original model scores, grade gates and wallet limits remain unchanged.

The scanner uses 168 contiguous closed hourly returns. Alert diagnostics include the average of the nine worst directional hourly losses (ES95), a two-state volatility filter with fixed transition assumptions, signed exposure correlation and the best-size weighted quote midpoint relative to mid. The ledger records lag-one autocorrelation. High-volatility probabilities describe the filter state, not the chance of winning. Spread stress is a scenario, not an exchange fill.

VECTOR Arena records daily realized modeled P&L sensitivity to 5, 20 and 50 hypothetical independent trials after 60 days with 30 active settlement days. These deflated Sharpe estimates assume independent days and null Sharpe dispersion of 1/√(n−1). They cannot promote a model. Earlier results predate this release. No new ranking performance is claimed.

Method reference · [Quant Trading Math](https://github.com/51bodila/quant-trading-math), levels 3, 8, 9 and 10. Calculations run locally using existing scanner dependencies.

### VECTOR Guard 2.0 production policy

On December 31, 2026 (IST), the operator selected Guard 2.0 before 20 matched forward outcomes. This one-time exception does not change future promotion rules. The 12% modeled drawdown ceiling, sizing, grades and exits remain in force. Guard 2.0 checks volume breakouts and first retests. Missing or incomplete hourly history blocks these entries. Loss probabilities are diagnostic only. The December 29 model independently scores eligible paired breakout observations. If its snapshot fails verification, comparison pauses while a verified Champion can continue. VECTOR Edge still supplies the entry score.

Guard 2.0’s 80 trees use 41 inputs including timeframe, retest status, hourly volatility regime, directional tail losses and autocorrelation. Training used 11,645 breakouts and 60 retests. A later block of 2,972 fills calibrated the loss estimate after a 192-hour embargo.

[Frozen Guard replay](models/guard2_report.json) · [January 2 workflow](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/53184429960). The fixed 50-market study matched 10,220 opportunities from October 25, 2025 through November 29, 2026 UTC. All 7,418 breakout and retest candidates had usable Guard inputs. Both policies use the same entry scorer, 1.2R first target, risk rules and 0.75R adverse-movement cutoff. Stress adds 0.05R per fill and recalculates every portfolio decision. The hourly market rotation and live order books require separate forward validation.

| Market and filter | Fills | Win rate | Return | Max drawdown | Mean net R | Stress return | Stress drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spot Guard 1.0 | 1,204 | 51.58% | 37.96% | 10.86% | 0.0909 | 5.96% | 11.98% |
| Spot Guard 2.0 | 1,128 | 49.20% | 34.02% | 11.83% | 0.0325 | 21.19% | 11.95% |
| Futures Guard 1.0 | 668 | 48.35% | 14.42% | 11.97% | 0.0037 | 3.74% | 11.93% |
| Futures Guard 2.0 | 691 | 50.07% | 31.76% | 11.94% | 0.0284 | 19.51% | 11.94% |

Guard 2.0 improved futures return but trailed Guard 1.0 on ordinary spot return and expectancy. Under stress, Guard 2.0 averaged +0.0089R on futures and +0.0092R on spot, both with profit factor 1.017. The small margins and drawdowns close to 12% warrant caution. The [earlier study](https://github.com/Rohanr007/binance_signal_scanner/blob/ea03395e9e7d87a2eccd0752d2dd79e43ec433c9/models/guard2_report.json) covered fewer opportunities. Changes between studies cannot be attributed to the missing-history fix.

Adverse movement error fell from 0.2997R to 0.2923R over 3,773 filled futures examples, including only 16 retests. The loss estimate scored worse than a constant baseline (Brier 0.2516 vs 0.2499, lower is better). Live profitability is unproven.

### Historical research

[Previous benchmarks and context study](https://github.com/Rohanr007/binance_signal_scanner/blob/45ed87a293df7d675b8c5ad169df320ff6fc2c5e/README.md#december-29-guard-benchmark-historical) cover earlier model versions and fixed market lists. The current hourly selector requires separate forward validation.

### Isolated margin

The scanner can suggest up to 10× for BTC, ETH and BNB. The top tier requires A+, the existing trend and volatility checks, an entry score of at least +0.05R, four passing base models, estimated reward after trading costs of at least 1.25 times stop risk, moderate funding, a tight recent book and recent headline coverage outside flagged events. Lower tiers apply otherwise. The margin estimate includes a stop and trading-cost allowance of at most 10% of isolated margin, with wallet risk unchanged. Funding, gaps and exchange liquidation rules can produce larger losses.

## Portfolio controls

| Check | Rule for new alerts |
| --- | --- |
| Planned risk | 0.50% for 1H or combined signals, 0.25% for 4H |
| Reserved risk through final exit | 2.50% total and 1.50% per direction |
| Daily closed signal loss | Pause at −3R for the UTC day |
| Drawdown from peak | Use half risk at 6% and quarter risk at 8% |
| Projected drawdown | Block above **12%** after reserving 1.25 stops per unresolved setup and the new candidate |

An open setup keeps its symbol locked across 1H and 4H through the last exit or expiry. The original risk stays reserved after the first target. A new limit never sets the exit price of an earlier setup.

When a bar opens through the stop, both archive and minute replay use the worse opening price plus modeled costs. After TP1 this applies only to the remaining fraction. An opening gap can exceed the drawdown budget.

The ledger models closed signals and carries equity and its peak across history trims. Never reset the peak to restore alerts. Actual losses can exceed the estimate because the scanner cannot observe wallet equity, other positions, manual fills, exchange outages or gap losses.

## Evidence for replacing the Champion

A replacement must earn positive net expectancy and portfolio return with profit factor above one. **51% wins is a target.** Promotion requires a shared time window and opportunity set, the 192-hour embargo, separate risk-aware replays with at least 120 fills apiece, and a material overall improvement. Both ordinary and stressed candidate drawdowns must stay within **12% before rounding**. Stress charges another 0.05R per fill and recalculates decisions. Missing inputs, inadequate walk-forward results, excess drift or fewer than 20 exact paired forward outcomes block replacement.

Read the latest [matched evaluation](.github/workflows/champion_review.yml) artifact. Check `incumbent_policy`, `incumbent_fingerprint`, `tp1_r` and `guard_missing_history` in `gate_summary.json` before comparing models. Compare the 5, 10, 15, 20 and 30 pair rankings and unrestricted baseline in `universe_report.json`. Funding accrues only after entry and on the quantity remaining after the first target. These simulations cannot establish realized returns. Check the [independent native study](docs/DEDICATED_MARKETS.md) separately because dates, execution and costs differ.

### Following a delivered setup

Read **limit, stop, risk and validity** before the targets. Check the actual contract price on your exchange. Estimated liquidation and candle touches can differ from account activity. The scanner retains one-minute checks through expiry. A gap in required minutes defers affected decisions. Missing or stale BTC context or less than 85% candle coverage pauses new entries. Monitoring continues. Live entries require a current forming bar whose range has yet to touch the proposed limit. Depth comes from the named OKX book only. Scheduled logs omit the full alert card. Check access to the ledger and model files separately. At shadow capacity, the scanner counts skipped admissions and preserves existing observations. The logs separate `Delivered setups` for the current model from `Paired forecasts` and the simulation study.

**Simulation tracking only** · The [exit study](paper_review.py) keeps separate top-five and all-pair ledgers, up to 500 observations each. Both require LightGBM and Ridge to predict at least +0.010R. They use half risk, take 50% at 0.90R and target 2.50R on the remainder. Ranking reuses downloaded candles. Missing minutes or changed model fingerprints pause new observations. Search for `Paper agreement 0.9R` in the scanner logs.

Archive scores for the frozen pair of models were trained on the original exits. The earlier first target is a sensitivity test. Forward monitoring uses complete one-minute candles and a funding estimate. These ledgers cannot promote a model, issue alerts or place orders.

## What changes each week

The [Sunday research job](.github/workflows/ml_retrain.yml) runs at 05:30 IST. Manual and scheduled research both run read-only. A report can recommend review. Changing a frozen policy requires a separate operator decision.

- **Policy comparison** in `gate_summary.json` uses the pinned XGBoost score, Guard 2.0 filter and 1.2R first target. The weekly candidate trains on 1.2R exits and competes on the same fixed-list spot holdout. Guard 1.0 also receives its own portfolio replay. Each portfolio starts flat and runs again with 0.05R extra cost per fill. Incomplete breakout history blocks Guard 2.0. The report counts affected positive-edge opportunities.
- **Forward evidence** comes from the private ledger in the weekly job. Only the matching exit target, version and policy fingerprint enter the comparison. The Guard pair uses filled, resolved breakouts. The candidate also needs matching stored predictions. Pull request runs have no private ledger, so forward checks cannot pass there.
- **Liquidity and exit studies** in `universe_report.json` use the older registered ensemble and separate Ridge experiments. They explore fixed lists, weekly liquidity ranks and half-risk exits. Historical candles cannot recreate live books, hourly selection, delivery timing or every fill.

### Drift monitoring

The scanner tracks XGBoost entry scores and Guard 2.0 adverse-movement estimates separately on 1H and 4H. The [XGBoost reference](models/xgb_drift_baselines.json) covers 36 inputs. The [Guard reference](models/guard2_drift_baselines.json) covers 41, including the five breakout-specific inputs, from 31,443 hourly and 6,542 four-hour examples. Both use pre-holdout observations and require a matching fingerprint. The registered ensemble keeps its own research reference.

Each stream warms up over 50 distinct observations and retains at most 256. Logs name the three features with the highest PSI and count consecutive high readings on distinct samples. The comparison thresholds are 0.20 for predictions, 0.25 for mean feature PSI and 0.50 for any feature. These are diagnostic in live scans. The training gate separately checks candidate drift. Missing references and invalid samples cannot establish stability.

### Research jobs

- [Matched replay](.github/workflows/champion_review.yml) runs the registered comparison study and checks the weekly policy benchmark. It never writes weights.
- [Weekly training](.github/workflows/ml_retrain.yml) runs Sundays at 05:30 IST in dry-run mode. A scheduled run cannot replace the Champion.
- [Market research](.github/workflows/market_research.yml) checks separate spot and futures candidates after a successful scheduled training run. Read the parity result separately from historical performance.

## Run safely

Use Python 3.12 in an isolated environment. The tests and local sample card need no Telegram credentials.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-ml.txt pytest
python -m pytest -q tests
python signal_bot.py --send-test-alert
```

The sample card prints locally. For a read-only market scan with a separate local ledger, run `python signal_bot.py --no-telegram`. Public data availability depends on the network and provider. Leave unavailable data missing.

<details>
<summary>Reproduce archive research</summary>

```bash
python data_lake.py --market spot --years 10 --backfill --timeframes 1h 4h --concurrency 12 --no-rest-tail
python train_ml.py --years 10 --skip-sync --dry-run --save-report research_report.json
```

Coverage varies with listing dates. Check dates, funding source, costs, fill count and risk assumptions before comparing runs.

</details>

## Operations

- **Ledger recovery.** Preserve the private ledger and the `signal-delivery-claims` branch. The scanner requires schema version 2. An unknown version or invalid portfolio state blocks new entries and ledger replacement. Recognizable positions can still receive protective reviews when their data is available. Recover the last verified snapshot and reconcile outstanding claims, original exits, reserved risk, equity and peak before resuming. Never initialize a new live ledger to clear a block.
- **Model recovery.** Invalid model metadata, hashes or weights pause entries. Valid ledger replay and protective reviews continue. Restore the pinned files and confirm the next scan reports the expected policy, version and fingerprint. A green workflow alone does not establish that entries were enabled.
- **Drawdown review.** The scanner records a review flag when the retained, delivered cohort for the active policy has at least ten completed fills and a peak-to-trough decline of 8R or more. This is a review in trade-risk units. The 12% portfolio admission limit separately uses all positions, the equity checkpoint and reserved risk.
- **Rollback.** Only after explicit operator approval, change `LIVE_POLICY` in [production_policy.py](production_policy.py) through a reviewed commit. Guard 2.0 uses `MAE_POLICY` (c8b83fe2ebb2), Guard 1.0 uses `LEGACY_POLICY` (10115b3889c5), and standalone Edge uses `"xgb-12-v1"` (8d5c2059fbd2). Each keeps TP1 at 1.2R. Verify the chosen snapshot and run the safety suite before merging. Check the next scan and private ledger read-back. Open positions retain their own terms. No drawdown event can switch the policy automatically.
- Keep credentials in the deployment secret store. Local ledgers, caches and generated research outputs stay out of commits.

### Reading the chart

On contiguous closed candles the scanner marks swing highs and lows after two bars of confirmation on each side. It projects unbroken rising support and falling resistance through the two most recent pivots. Alert cards show the swing direction and, when available, the trendline and nearest opposing pivot in units of initial risk. When model scores tie, aligned structure ranks ahead of mixed or opposing structure. Grade, expected return, breakout risk, freshness and portfolio limits still apply.

The **Breakout Retest** signal checks the first return to a 20-bar breakout level over the next five bars. It requires agreement between swing structure, EMA direction and higher timeframe, no opposing BTC bias, volume confirmation and a close back on the breakout side. When no standard trigger wins the score comparison, a retest can enter the live shortlist at the breakout score floor. The limit sits 0.1 ATR inside the breakout side and the stop extends 0.4 ATR beyond the level or retest extreme. The signal shares the portfolio limits, funding checks, grade floor and breakout model gates. The frozen models use the breakout feature for retests. Their performance on retests is unvalidated. The independent simulation still records raw opportunities and cannot send alerts. Historical results predate this combination.

Look for `Entry decisions` in each scan log. The private ledger retains 48 recent entry-window summaries. A half-hour monitoring run is generally outside the ten-minute entry window. Early rule rejections, missing inputs, model vetoes, missed limits and portfolio restrictions have separate counters. A retest count records patterns before funding and portfolio checks.

[Entry selection review](https://github.com/Rohanr007/binance_signal_scanner/blob/45ed87a293df7d675b8c5ad169df320ff6fc2c5e/README.md#entry-selection-review--29-december-2026) · [Breakout replay guide](docs/DEDICATED_MARKETS.md#breakout-risk-replay)
