# Independent spot and USD-M research

**Decision on 27 December 2026** · Keep both native models in research. The public alert scanner uses the registered Champion with spot candles. The private project has no production schedule. Neither research job can submit orders or replace the Champion.

## Reusable evidence

| Study | What to compare |
| --- | --- |
| [Maximum archive history](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52069899250) | Spot starts in August 2017 and USD-M in January 2020. Availability depends on listing dates. Missing prices invalidate the longer rolling comparisons. |
| [Matched native replay](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52104366842) | Both books use 1 December 2025 through 29 November 2026 at 16:00 UTC, end excluded. Compare five weekly universe sizes with and without an extra entry buffer. |
| [Discrete drift check](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/52139972816) | The five-symbol validation retains binary features in the drift check. Both markets failed historical eligibility. |

Spot BUY opens a hypothetical long. SELL exits a tracked BUY. USD-M allows LONG and SHORT, although the matched replay selected only longs. Each study uses its own closed candles, weekly rankings and funding rules. The independent 1H and 4H predictions must agree. The matched replay risks 0.25% per R, takes one position at a time, enters at the next open and holds for at most six hourly bars. A gap through the stop uses the adverse open. A surviving trade exits at the time limit.

The fee per side is 10 bp for spot or 5 bp for USD-M. Slippage starts at 5 bp per side. Stress adds a further 5 bp per side. Futures settlement rates come from archives with funding estimated on entry notional. Spot has no funding. Only the standard five-pair USD-M book stayed positive under stress, with five fills. This sample is too small to authorize a switch.

## Data boundaries and release checks

- The public market study follows successful scheduled weekly training and also supports isolated reviews. The private scanner stays manual. A green workflow means a study completed. Check the separate statistical, forward and parity decisions.
- Hosted runners use Binance Vision archives for USD-M. The [native API probe](https://github.com/Rohanr007/binance_signal_scanner/actions/runs/51834316246) returned HTTP 451. Never substitute spot candles for missing futures data. A spot fallback must retain spot identity. Never reroute a denied request.
- The public scanner can use the labeled OKX swap reference. [OKX funding history](https://www.okx.com/docs-v5/en/#public-data-rest-api-get-funding-rate-history) distinguishes historical realized rates from forecasts. An alternate venue cannot establish Binance contract parity. No new funding provider was enabled.
- Require independent positive out-of-time performance after costs, adequate samples, known drift, a verified venue and contract, fresh closed bars, matching settlement times and durable delivery reconciliation before deployment. Missing or undersized PSI remains unknown.
- The research SQLite outbox requires persistent shared storage. Preserve the existing public delivery claims. Treat an ambiguous acknowledgement as claimed and reconcile it before retrying. Protective exits remain independent of entry forecasts.

## Data attribution

Derived research aggregates use [Binance Public Data](https://github.com/binance/binance-public-data), CC BY-NC-SA 4.0, subject to the [Vision dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md). Keep raw archives, credentials, weights from experiments and position files out of public artifacts.


## Breakout risk replay

Run the **Breakout risk replay** workflow. It uses public archives and emits aggregate results only. No secrets, Telegram messages, account orders or model writes are needed.

The Guard comparison checks the frozen XGBoost and ensemble fingerprints and loads both deployed Guard snapshots. Both use a 1.2R first target. Incomplete hourly data blocks Guard 2.0 breakouts and retests, even when Guard 1.0 would pass them. The report includes the missing-history count and unrounded portfolio drawdown. The workflow also emits Guard reference histograms from development rows that exited before the training cutoff. The original evaluation window has already been inspected. This study cannot promote a model. Require independent forward evidence and a maximum modeled drawdown of 12% under ordinary and stressed costs before considering any live change.

### Reading the report

- Compare each variant with perp_control. The spot_reference uses identical eligible signals and levels on the shared calendar. Fill differences count eligible candidates before portfolio constraints. Neither candle series reproduces a user's demo account queue or order timestamp.
- Four auxiliary trees estimate stop before TP1 among fills, stop-capped adverse movement among fills, incremental net R from waiting, and incremental net R from closing after the first completed fill bar. The first two veto forecasts of at least 55% and 0.75R respectively. The last two require a forecast benefit above 0.05R. These are exploratory thresholds. The risk label includes the exit candle, so intrabar ordering and movement after exit can affect it.
- A delayed signal needs a completed channel retest and reclaim, then uses the original limit for one bar. This is a new entry policy with a later validity window. The original final deadline remains fixed. Early exits model the next open with fees and accrued funding. The combined arm applies both vetoes, then chooses delay or the immediate entry with early exit.
- Context arms are independent. Confirmation checks prior perpetual direction. Relative strength compares six-bar returns against BTC, ETH and a manually grouped peer median where available. Crowding requires over 5% open-interest growth in six hours and a directional account ratio above 1.5. The liquidation check uses over 80% forced flow in the breakout direction in the prior hour. Published snapshots may be incomplete. Missing observations retain the control decision. A cancellation needs a closed five-minute bar back inside the channel before a touch.
- Each replay restarts from flat with the scanner portfolio limits. Stress subtracts an extra 0.05R per fill. Monthly comparisons use realized log returns by exit month. Drawdown uses realized equity and cannot bound intrabar losses. The replay uses hourly and four-hour paths, without live depth, message latency or guaranteed fills.
