# Binance signal scanner

[![Quality gates](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml/badge.svg?event=pull_request)](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml) · [Scanner runs](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/signal_scanner.yml) · [Market research](docs/DEDICATED_MARKETS.md) · [Live VECTOR terminal](https://rohan-aditya-vector.ndtjv86c8s.workers.dev) · [Previous benchmarks](https://github.com/Rohanr007/binance_signal_scanner/blob/2a8e9c82ed16fdf01c9ef669189c45cb73abd2d9/README.md)

The public scanner is the only production Telegram sender. It evaluates closed candles, ranks setups and monitors previously delivered alerts. This workflow has no order execution step.

| Path | Current status |
| --- | --- |
| **Alerts** | LONG and SHORT with spot-reference candles, funding source shown on the card |
| **Champion** | `v20261225_0929` · LightGBM and XGBoost ensemble |
| **Monitoring** | One-minute candle replay, setup warnings and persistent delivery receipts |
| **Research only** | Independent spot BUY and SELL exits, native USD-M LONG and SHORT models |

A LONG alert does not authorize a separate spot purchase. Native futures data parity remains unverified. A scan can complete successfully with zero alerts.

## VECTOR — live AI paper-trading terminal

**[Open VECTOR by Rohan Aditya](https://rohan-aditya-vector.ndtjv86c8s.workers.dev)** · [Showcase source code](https://github.com/Rohanr007/binance_signal_scanner/tree/showcase/vector-terminal/vector-terminal)

VECTOR is the public, read-only companion to the Binance Signal Scanner. It follows only validated Telegram-delivered setups and visualizes their modeled lifecycle: limit entries, stop-losses, partial take-profits, exits, expiry and portfolio performance. The terminal includes a virtual $10,000 starting balance, realized modeled equity, win rate, profit factor, average Net-R expectancy, drawdown and an execution journal.

Live OKX spot reference prices update indicative open-position P&L. Confirmed modeled fills and exits come from the published scanner ledger, not the reference quote stream or a Binance account. The dashboard's independent read-only mirror does not dispatch the scanner, change the Champion, send Telegram messages or place real orders.

Hosted on Cloudflare's free tier with rate limits, anonymous signed browser sessions, strict content security policies and minimized public data. No login or CAPTCHA is required. Publicly displayed information is not immune to scraping; free-tier usage limits apply.

**Paper simulation only. No real funds, exchange executions, or guaranteed returns.**

## How an alert qualifies

1. Cloudflare dispatches the public scanner at **00 and 30 minutes past each UTC hour**. The runner has a ten-minute entry window after a candle closes. Monitoring continues outside that window.
2. The scanner checks closed 1H and 4H candles. Aligned ideas share one 1H+4H card. Opposing ideas compete for a single slot.
3. A new entry needs valid funding inputs and finite predicted Net-R of **at least +0.010R**, or a higher model threshold. One R represents the planned loss at the stop before costs. Protective updates do not require a positive forecast.
4. The scanner checks the risk budget and records a claim before Telegram delivery. An uncertain claim suppresses retries to avoid duplicates. Review delivery receipts before intervening.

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

Read **limit, stop, risk and validity** before the targets. Check the actual contract price on your exchange. Estimated liquidation and candle touches can differ from account activity. The scanner retains one-minute checks through expiry. A gap in required minutes defers affected decisions. Missing or stale BTC context or less than 85% candle coverage pauses new entries. Monitoring continues. Live entries require a current forming bar whose range has yet to touch the proposed limit. Depth comes from the named OKX book only. Scheduled logs omit the full alert card. Check access to the ledger and model files separately. At shadow capacity, the scanner counts skipped admissions and preserves existing observations. The logs separate `Delivered setups` for the current model from `Paired forecasts` and the paper study.

**Paper tracking only** · The [exit study](paper_review.py) keeps separate top-five and all-pair ledgers, up to 500 observations each. Both require LightGBM and Ridge to predict at least +0.010R. They use half risk, take 50% at 0.90R and target 2.50R on the remainder. Ranking reuses downloaded candles. Missing minutes or changed model fingerprints pause new observations. Search for `Paper agreement 0.9R` in the scanner logs.

Archive scores for the frozen pair of models were trained on the original exits. The earlier first target is a sensitivity test. Forward monitoring uses complete one-minute candles and a funding estimate. These ledgers cannot promote a model, issue alerts or place orders.

## What changes each week

The [Sunday research job](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/ml_retrain.yml) runs in the public repository at 05:30 IST. Its [comparison code](universe_review.py) writes `universe_report.json` inside the weekly artifact. No additional signal scheduler is needed.

1. Rebuild historical weekly rankings and train a separate Ridge model on the earlier exit policy. Each fit uses only resolved examples entered more than 192 hours before that week. Older examples lose half their weight every 180 days.
2. Review delivered, filled alerts for the same model. Estimate forecast error over 12 weeks, putting more weight on recent observations. Compare prior-week outcomes with the correction available before each alert. Missing history stays unknown.
3. Compare the frozen Champion at half risk with an earlier first target of 1.20R across every liquidity tier, including an extra 0.05R per fill. This diagnostic cannot change live exits.
4. Save a research snapshot, historical scores and extra-cost results. Check the latest archive date because funding data can lag live alerts. Current weights stay frozen unless a replacement passes independent checks.

### Drift monitoring

The incumbent uses separate 1H and 4H reference histograms reconstructed from pre-evaluation candidates. They require the same model fingerprint. Each timeframe needs 50 distinct observations before reporting PSI and retains the latest 256. Unknown drift is never recorded as a zero reading. Drift telemetry does not certify the expected return of an individual alert.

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

- Preserve the `signal-ledger` release and `signal-delivery-claims` branch in the public scanner. Missing state requires investigation.
- Keep the active `ml_weights.json`, the [registry](models/registry.json) and versioned evaluation snapshots together. Verify active model predictions after a rollback.
- Keep credentials in the deployment secret store. Local ledgers, caches and generated research outputs stay out of commits.
