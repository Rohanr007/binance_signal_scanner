# Binance signal scanner

[![Quality gates](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml/badge.svg?event=pull_request)](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/quality.yml) · [Scanner runs](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/signal_scanner.yml) · [Market research](docs/DEDICATED_MARKETS.md) · [Previous benchmarks](https://github.com/Rohanr007/binance_signal_scanner/blob/2a8e9c82ed16fdf01c9ef669189c45cb73abd2d9/README.md)

The public scanner is the only production Telegram sender. It evaluates closed candles, ranks setups and monitors previously delivered alerts. This workflow has no order execution step.

| Path | Current status |
| --- | --- |
| **Alerts** | LONG and SHORT with spot-reference candles, funding source shown on the card |
| **Champion** | `v20261225_0929` · LightGBM and XGBoost ensemble |
| **Monitoring** | One-minute candle replay, setup warnings and persistent delivery receipts |
| **Research only** | Independent spot BUY and SELL exits, native USD-M LONG and SHORT models |

A LONG alert does not authorize a separate spot purchase. Native futures data parity remains unverified. A scan can complete successfully with zero alerts.

## How an alert qualifies

1. Cloudflare dispatches the public scanner at **00 and 30 minutes past each UTC hour**. The runner has a ten-minute entry window after a candle closes. Monitoring continues outside that window.
2. The scanner checks closed 1H and 4H candles. Aligned ideas share one 1H+4H card. Opposing ideas compete for a single slot.
3. A new entry needs valid funding inputs and finite predicted Net-R of **at least +0.010R**, or a higher model threshold. One R represents the planned loss at the stop before costs. Protective updates do not require a positive forecast.
4. The scanner checks the risk budget and records a claim before Telegram delivery. An uncertain claim suppresses retries to avoid duplicates. Review delivery receipts before intervening.

## Portfolio controls

| Check | Rule for new alerts |
| --- | --- |
| Planned risk | 0.50% for 1H or combined signals, 0.25% for 4H |
| Open risk before the first target | 2.50% total and 1.50% per direction |
| Daily realized loss | Pause at −3R for the UTC day |
| Drawdown from peak | Halve risk at 6% |
| Projected drawdown | Reject above **14.99%**, reserving one stop per open pre-target setup and the candidate |

The signal ledger models closed results using the recorded risk. It carries equity and its peak through future history trims. It cannot recover previously discarded records. It has no view of actual wallet equity, other positions or manual fills. Gaps, fees, funding, slippage and unrealized losses can take account drawdown beyond this estimate. If the budget is exhausted, review the ledger before resuming. Do not reset the peak to restore alerts.

## Evidence for replacing the Champion

The training gate needs at least **120 out-of-sample fills**, **51% net wins** using exact counts, positive expectancy and portfolio return, profit factor above one and maximum modeled drawdown of **12% or less**. The stricter promotion limit leaves room below the alert budget. Walk-forward, drift and relative performance checks also apply. Missing drift data blocks promotion.

The forward comparison needs at least 20 resolved fills on each side, with the exact candidate passing the win and profit checks. Unfilled limits do not count as wins. These are selection criteria. No future win rate is guaranteed.

### Matched archive replay

[GitHub Actions evidence](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/51992376475) · 30 symbols · 17,917 candidate records · 25 Oct 2025 to 1 Dec 2026

| Policy | Fills | Net wins | Modeled return | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Active ensemble, standard risk | 937 | 45.57% | +28.19% | 13.53% |
| Active ensemble, half risk | 1,352 | 44.67% | +14.75% | 11.92% |
| LightGBM and Ridge agree, half risk | 761 | 47.04% | +19.10% | 8.20% |
| Same agreement, first target at 0.90R, half risk | 818 | 57.21% | +13.30% | 9.27% |

The last row traded some return for a higher hit rate. In the later window from May 2026, it earned +1.98% with 56.31% net wins over 483 fills. Both windows have been examined during development. Repeating the replay checks reproducibility and supplies no new forward evidence.

### Does a shorter watchlist help?

[Weekly liquidity replay](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52026399264) · Each Sunday, rank the original 30 symbols by median hourly USDT turnover over the prior 28 days. Require at least 99% coverage and the last closed hourly candle. The 30-symbol context still supplies market breadth. The filter changes entry eligibility only.

| Eligible pairs | Champion return | Paper fills | Paper win rate | Paper return | Paper max DD | Paper return with extra costs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 5 | −4.85% | 268 | 53.73% | +4.45% | 4.65% | +1.12% |
| Top 10 | −1.55% | 441 | 55.10% | +6.49% | 6.38% | −1.03% |
| Top 15 | −9.37% | 560 | 56.79% | +5.34% | 6.94% | −2.33% |
| All 30 | +28.19% | 818 | 57.21% | +13.30% | 9.27% | +0.79% |

**Interpretation** · All 30 stay eligible for the live scanner. The top five produced lower drawdown in the paper strategy. The extra cost replay deducts another 0.05R per fill and recalculates risk limits. This can change which trades qualify. At that cost the all-pair paper profit factor fell to 0.991 despite a positive sized return. These results are sensitive to costs, the selected universe and the period studied.

**Paper tracking only** · The [exit study](paper_review.py) keeps separate top-five and all-pair ledgers, up to 500 observations each. Both require LightGBM and Ridge to predict at least +0.010R. They use half risk, take 50% at 0.90R and target 2.50R on the remainder. Ranking reuses downloaded candles. Missing minutes or changed model fingerprints pause new observations. Search for `Paper agreement 0.9R` in the scanner logs.

Archive scores for the frozen pair of models were trained on the original exits. The earlier first target is a sensitivity test. Forward monitoring uses complete one-minute candles and a funding estimate. These ledgers cannot promote a model, issue alerts or place orders.

## What changes each week

The [Sunday research job](https://github.com/Rohanr007/binance_signal_scanner/actions/workflows/ml_retrain.yml) runs in the public repository at 05:30 IST. Its [comparison code](universe_review.py) writes `universe_report.json` inside the weekly artifact. No additional signal scheduler is needed.

1. Rebuild historical weekly rankings and train a separate Ridge model on the earlier exit policy. Each fit uses only resolved examples entered more than 192 hours before that week. Older examples lose half their weight every 180 days.
2. Review delivered, filled alerts for the same model. Estimate forecast error over 12 weeks, putting more weight on recent observations. Compare prior-week outcomes with the correction available before each alert. Missing history stays unknown.
3. Save a research snapshot, historical scores and extra-cost results. Check the latest archive date because funding data can lag live alerts. Current weights stay frozen unless a replacement passes independent checks.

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
