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

## Explore VECTOR

**[VECTOR's live public terminal](https://vectorobserves.pages.dev)** brings the production scanner's Telegram-delivered signals to life as a transparent virtual portfolio. Follow modeled limit entries, stops, partial take-profits, exits and expiry as the scanner publishes its results. Monitor live indicative marks, portfolio equity and the execution journal.

### VECTOR Confluence · Decision engine
- VECTOR Guard screens 1H and 4H breakouts and first retests alongside XGBoost entry scoring.
- Closed-candle signals, confirmed delivery and minute replay.

### What informs a decision

- **Price action.** The 1H and 4H scanner uses completed bars, higher-timeframe bias, swing structure, volume, volatility, momentum, market breadth and relative strength. The thesis distinguishes price distance in ATR units from a statistical z-score.
- **Participation.** Spot taker flow is compared over one and five bars. The OKX reference uses consecutive hourly buckets for taker volume and USD open interest. Falling open interest alone cannot identify who closed.
- **Execution.** The scanner distinguishes settled funding from the preview. A spread at least one tenth of stop distance caps suggested leverage at 3×. The same cap applies if adverse funding is elevated by at least 1.5 standard deviations, four-hour USD open interest grows at least 1%, and the opposing side accounts for at least 55% of taker volume. The cap cannot increase the wallet risk budget. The reference venue may differ from the user's venue.
- **Fundamentals.** A single [CoinGecko market snapshot](https://docs.coingecko.com/demo/reference/coins-markets) supplies market cap, fully diluted valuation relative to cap, and 24-hour volume relative to cap when available. The scanner checks both provider ID and ticker and excludes snapshots over 30 minutes old. These ratios provide context only. They cannot establish token unlock dates or intrinsic value.
- **Evidence.** The terminal's last entry scan explains the latest completed checks, even when no setup clears the rules. Open the panel for the breakdown. Missing optional data remains unavailable and cannot generate a positive vote.

### Quantitative research terminal
- Virtual $10,000 starting portfolio, equity curve, trade history and active positions.
- Real Telegram-delivered setups only; live OKX spot reference prices.

### Risk and validation
- Win rate, profit factor, average Net-R expectancy, cumulative return and drawdown.
- Risk-aware Champion–Challenger research with a 12% modeled admission ceiling.

**This is the public-facing signal and research project, not a live brokerage account or automated order-execution service.** Live OKX spot marks are indicative; fills, costs and exits follow the scanner's modeled ledger, not exchange executions. The terminal uses Cloudflare's global edge network with layered request protection, anonymous browser sessions, minimized public data and strict browser security policies.

## Public and private development

### Public VECTOR
- Open signal intelligence, reproducible research and public quantitative research terminal.
- Production Telegram signals and read-only modeled trade tracking.
- No automatic real orders.

### Private companion project
- Separate private strategy research, validation, backtesting and execution-development work.
- Workstation-capable simulation-only strategy loop and isolated sandbox testing.
- Automatic real orders deliberately disabled; live execution would require separate development, risk validation and authorization.

Private source, credentials and unpublished research are not exposed by this repository. The public production workflow is independent of the private strategy loop.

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

The selector uses 28 complete days of hourly spot history and fresh Binance spot and OKX swap quotes. It rejects missing data, extreme moves, volume bursts, wide spreads and weak two-sided liquidity. Cross-sectional ranks weight typical and quiet-hour turnover (40%), trade count (8%), swap turnover (12%), top-of-book size (8%), spreads (20%), recent jumps (7%) and spot/swap divergence (5%). A 2.5 percentage point retention bonus reduces churn for eligible recent selections. Passing fewer than 50 markets leaves empty slots. Insufficient feed coverage pauses entries. Each shortlisted market still needs usable 1H and 4H history, funding and the existing model and risk checks.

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

Model weights and fingerprints are unchanged. Earlier replay results do not establish the performance of this release.

### VECTOR Confluence 1.2 · Quantitative ranking

For candidates in the same 0.02R score band with equal confirmations, VECTOR first prefers a setup whose signed hourly returns have less than 0.80 correlation with every reserved position. It then compares predicted R after an additional half-spread stress using OKX swap quotes. Both comparisons require data for all peers. Missing observations disable that comparison. Selection updates after each reservation. Original model scores, grade gates and wallet limits remain unchanged.

The scanner uses 168 contiguous closed hourly returns. Alert diagnostics include the average of the nine worst directional hourly losses (ES95), a two-state volatility filter with fixed transition assumptions, signed exposure correlation and the best-size weighted quote midpoint relative to mid. The ledger records lag-one autocorrelation. High-volatility probabilities describe the filter state, not the chance of winning. Spread stress is a scenario, not an exchange fill.

VECTOR Arena records daily realized modeled P&L sensitivity to 5, 20 and 50 hypothetical independent trials after 60 days with 30 active settlement days. These deflated Sharpe estimates assume independent days and null Sharpe dispersion of 1/√(n−1). They cannot promote a model. Earlier results predate this release. No new ranking performance is claimed.

Method reference · [Quant Trading Math](https://github.com/51bodila/quant-trading-math), levels 3, 8, 9 and 10. Calculations run locally using existing scanner dependencies.

### VECTOR Guard 2.0 production policy

On December 31, 2026 (IST), the operator selected Guard 2.0 before 20 matched forward outcomes. This one-time exception does not change future promotion rules. The 12% modeled drawdown ceiling, sizing, grades and exits remain in force. Guard 2.0 checks volume breakouts and first retests. Missing or incomplete hourly history blocks these entries. Loss probabilities are diagnostic only. The December 29 model scores the same opportunities independently. VECTOR Edge still supplies the entry score.

Guard 2.0’s 80 trees use 41 inputs including timeframe, retest status, hourly volatility regime, directional tail losses and autocorrelation. Training used 11,645 breakouts and 60 retests. A later block of 2,972 fills calibrated the loss estimate after a 192-hour embargo.

[Paired historical replay](models/guard2_report.json) across 6,149 opportunities from October 25, 2025 through November 28, 2026 UTC. Both policies use the same entry scorer, risk rules and 0.75R adverse movement limit. Stress adds 0.05R in costs per fill. These simulations isolate the filter and do not reproduce every live ranking or fill.

| Market and model | Fills | Return | Max drawdown | Mean net R | Stress return | Stress drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spot Guard | 946 | 40.01% | 11.33% | 0.1195 | 15.64% | 11.96% |
| Spot Guard 2.0 | 929 | 40.58% | 10.94% | 0.1046 | 21.85% | 11.97% |
| Futures Guard | 892 | 29.24% | 11.22% | 0.1235 | 14.36% | 11.54% |
| Futures Guard 2.0 | 866 | 30.40% | 11.45% | 0.0884 | 12.30% | 11.95% |

Adverse movement error fell from 0.2991R to 0.2909R over 2,283 filled futures examples, including only five retests. Loss probability scored worse than a constant baseline (Brier 0.2508 vs 0.2499, lower is better). Stressed futures expectancy fell from 0.0616R to 0.0025R. Live profitability is unproven. Arena compares resolved paired opportunities, including setups the Champion declined. Future promotion still requires forward validation, input stability, walk-forward checks and drawdown within 12%.

### December 29 Guard benchmark (historical)

VECTOR Guard combines the VECTOR Edge XGBoost score with an adverse movement filter. VECTOR Confluence 1.1 adds first retests and context ranking. Its release number tracks the decision rules separately from the model weights. Future training includes eligible retests using their defended limit. Historical comparison datasets keep their original scope.

The Champion retains the frozen XGBoost entry score and the +0.010R floor. For volume breakouts and first retests it also predicts the maximum adverse price move in units of initial stop risk, capped at 1R in training. A forecast of **0.75R or higher** blocks entry. Missing breakout estimates block entry. Other setups keep the previous entry rules. The threshold is a forecast filter, not a new stop or an exit instruction.

The [paired replay](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52471063591) compared 6,127 eligible signals from 25 October 2025 through 28 November 2026 on historical USD-M perpetual candles. Each policy applied its own portfolio limits and an additional 0.05R per fill in the stress test.

| Policy | Fills | Win rate | Mean net R | Profit factor | Return | Max drawdown | Stressed return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VECTOR Guard | 883 | 53.79% | +0.1130 | 1.235 | +29.12% | 11.22% | +12.92% |
| VECTOR Edge | 1,029 | 52.87% | +0.0925 | 1.189 | +23.51% | 11.17% | +4.63% |

This operator selection used previously examined history. The normal drawdown increased by 0.05 percentage points. Stressed drawdown was 11.54% versus 11.97%. These are simulated outcomes. Live monitoring still uses spot-reference candles. The scanner cannot confirm exchange fills. [Portable model verification](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52473459910) compares the frozen model with native predictions.

### Earlier spot-reference replay

A [30-pair archive replay](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52369235158) compared the same entry window from October 2025 through November 2026. Results below are cumulative portfolio simulations at standard risk. Stress charges another 0.05R per fill and reruns the exposure decisions.

| Policy | Fills | Net wins | Mean net R | Profit factor | Return | Max drawdown | Stressed return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier floor of 65 | 1,071 | 46.03% | +0.0793 | 1.142 | +29.43% | 11.33% | −8.63% |
| Registered ensemble, B or better | 989 | 45.50% | +0.0621 | 1.111 | +21.72% | 11.66% | −6.98% |
| XGBoost, B or better, first target at 1.2R | 1,067 | 52.48% | +0.1033 | 1.210 | +41.51% | 11.10% | +22.31% |

The December 29 Guard now runs as the primary Challenger. Forward profitability remains unproven.

**New signals** take 50% at 1.2R and 50% at 2.5R. The stop moves to entry on the bar after the first target. The 3.5R level is a reference only. Each row keeps its own first target through final settlement. Earlier positions keep 1.5R. All open exposure and historical drawdown still count.

The terminal compares matched forecasts under the current policy fingerprint. VECTOR Guard and VECTOR Edge also maintain independent simulation books with 1.2R first targets. Existing open trades retain their original terms and stay in portfolio totals. A separate simulation study compares XGBoost at 1.2R with the ensemble at 1.5R using independent exposure. Weekly registered-model evaluation retains the original 1.5R cohort. Missing or changed model fingerprints block new signals.

**Rollback** to the December 29 policy requires reverting this release through review, preserving both ledgers. An alternative emergency switch requires changing `LIVE_POLICY` in `production_policy.py` to `"xgb-12-v1"` for VECTOR Edge or `"registered"` for the original ensemble and deploying through the normal reviewed workflow. Keep the ledger and original model files intact.

### Context study

On eligible scans, a separate model estimates net R and win probability from previously resolved, filled setups. It compares current conditions with similar past observations and halves the influence of each observation every 14 days. It abstains below 60 fills, below ten examples of either outcome or below 25 effective observations. Later results score the frozen predictions against the prior win rate using Brier loss. These forecasts cannot change entries, position sizing or promotions.

Inputs include OKX top-trader positioning, taker flow, spread, basis and open interest, plus volatility, funding, BTC trend disagreement, market breadth, dollar and VIX context. Missing values have separate flags. Top-trader ratios are exchange aggregates. They do not identify wallets. Dated RSS items flag rates, policy, conflict and security topics for two hours. Coverage is incomplete. Indexed X mentions are display-only. The [tentative Fed calendar](https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm) covers decisions through January 2028 and needs review when dates change.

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

Read [the matched evaluation](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52139856828) for the incumbent and candidate in `gate_summary.json`. Compare the 5, 10, 15, 20 and 30 pair rankings and unrestricted baseline in `universe_report.json`. Funding accrues only after entry and on the quantity remaining after the first target. These simulations cannot establish realized returns. Check the [independent native study](docs/DEDICATED_MARKETS.md) separately because dates, execution and costs differ.

### Following a delivered setup

Read **limit, stop, risk and validity** before the targets. Check the actual contract price on your exchange. Estimated liquidation and candle touches can differ from account activity. The scanner retains one-minute checks through expiry. A gap in required minutes defers affected decisions. Missing or stale BTC context or less than 85% candle coverage pauses new entries. Monitoring continues. Live entries require a current forming bar whose range has yet to touch the proposed limit. Depth comes from the named OKX book only. Scheduled logs omit the full alert card. Check access to the ledger and model files separately. At shadow capacity, the scanner counts skipped admissions and preserves existing observations. The logs separate `Delivered setups` for the current model from `Paired forecasts` and the simulation study.

**Simulation tracking only** · The [exit study](paper_review.py) keeps separate top-five and all-pair ledgers, up to 500 observations each. Both require LightGBM and Ridge to predict at least +0.010R. They use half risk, take 50% at 0.90R and target 2.50R on the remainder. Ranking reuses downloaded candles. Missing minutes or changed model fingerprints pause new observations. Search for `Paper agreement 0.9R` in the scanner logs.

Archive scores for the frozen pair of models were trained on the original exits. The earlier first target is a sensitivity test. Forward monitoring uses complete one-minute candles and a funding estimate. These ledgers cannot promote a model, issue alerts or place orders.

## What changes each week

The [Sunday research job](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/ml_retrain.yml) runs in the public repository at 05:30 IST. Its [comparison code](universe_review.py) writes `universe_report.json` inside the weekly artifact. No additional signal scheduler is needed.

1. Rebuild historical weekly rankings and train a separate Ridge model on the earlier exit policy. Each fit uses only resolved examples entered more than 192 hours before that week. Older examples lose half their weight every 180 days.
2. Review delivered, filled alerts for the same model. Estimate forecast error over 12 weeks, putting more weight on recent observations. Compare prior-week outcomes with the correction available before each alert. Missing history stays unknown.
3. Compare the frozen Champion at half risk with an earlier first target of 1.20R across every liquidity tier, including an extra 0.05R per fill. This diagnostic cannot change live exits.
4. Save a research snapshot, historical scores and extra-cost results. Check the latest archive date because funding data can lag live alerts. Current weights stay frozen unless a replacement passes independent checks.

### Drift monitoring

XGBoost and the registered ensemble use separate 1H and 4H reference histograms from pre-evaluation candidates. The [XGBoost reference](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52395848019) uses 49,914 hourly and 11,442 four-hour observations. They require the same model fingerprint. Each timeframe needs 50 distinct observations before reporting PSI and retains the latest 256. Unknown drift is never recorded as a zero reading. Drift telemetry does not certify the expected return of an individual alert.

### Research jobs

- [Matched replay](.github/workflows/champion_review.yml) compares the registered snapshot, frozen baselines and alternative exit levels. It never writes weights.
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

- Preserve the private durable ledger and `signal-delivery-claims` branch in the public scanner. The scanner restores and writes raw state through an identity-restricted storage service; the public terminal serves only a minimized, modeled view. Missing state requires investigation; never initialize an empty live ledger.
- Keep the active `ml_weights.json`, the [registry](models/registry.json) and versioned evaluation snapshots together. Verify active model predictions after a rollback.
- Keep credentials in the deployment secret store. Local ledgers, caches and generated research outputs stay out of commits.

### Reading the chart

On contiguous closed candles the scanner marks swing highs and lows after two bars of confirmation on each side. It projects unbroken rising support and falling resistance through the two most recent pivots. Alert cards show the swing direction and, when available, the trendline and nearest opposing pivot in units of initial risk. When model scores tie, aligned structure ranks ahead of mixed or opposing structure. Grade, expected return, breakout risk, freshness and portfolio limits still apply.

The **Breakout Retest** signal checks the first return to a 20-bar breakout level over the next five bars. It requires agreement between swing structure, EMA direction and higher timeframe, no opposing BTC bias, volume confirmation and a close back on the breakout side. When no standard trigger wins the score comparison, a retest can enter the live shortlist at the breakout score floor. The limit sits 0.1 ATR inside the breakout side and the stop extends 0.4 ATR beyond the level or retest extreme. The signal shares the portfolio limits, funding checks, grade floor and breakout model gates. The frozen models use the breakout feature for retests. Their performance on retests is unvalidated. The independent simulation still records raw opportunities and cannot send alerts. Historical results below predate this combination.

Look for `Entry decisions` in each scan log. The private ledger retains 48 recent entry-window summaries. A half-hour monitoring run is generally outside the ten-minute entry window. Early rule rejections, missing inputs, model vetoes, missed limits and portfolio restrictions have separate counters. A retest count records patterns before funding and portfolio checks.

### Entry selection review · 29 December 2026

[Matched replay and cost sensitivity](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52507866587) used 30 spot markets with historical funding from 25 October 2025 through 28 November 2026. The model weights and 1.2R first target stayed fixed. These observed windows are exploratory. They differ from the perpetual-candle comparison above.

| Selection | Filled | Win rate | Average R | Profit factor | Modeled return | Max drawdown | Return with extra 0.05R per fill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing ranking | 945 | 53.23% | 0.1220 | 1.251 | 41.68% | 11.33% | 14.51% |
| Reconsider near-threshold pullbacks using limit room | 957 | 52.87% | 0.1135 | 1.231 | 38.46% | 11.33% | 11.91% |
| Rank similar scores by context | 840 | 53.69% | 0.1443 | 1.299 | 45.91% | 11.33% | 8.73% |
| Both changes | 935 | 52.73% | 0.1076 | 1.229 | 33.37% | 11.33% | 6.26% |

Risk controls run again after costs, so the set of fills can change. In the later window from May 2026, the existing and context rankings both lost money under stress (−1.53% and −1.21%). The live scanner keeps the grade and model floors. Within each 0.02R band it prioritizes trend, taker flow, breadth, relative strength and funding confirmations, then exact predicted return and swing alignment. The context ranking had a lower stressed return over the full window. Below-grade pullbacks remain excluded. A separate paper pair checks the broader 0.02R ranking bands against unmodified model order using the same eligible signals, separate risk budgets and completed minutes. Neither book sends trades or promotes itself.
