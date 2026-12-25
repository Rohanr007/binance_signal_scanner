# Dedicated market signals — research branch only

The current production scanner is unchanged. It uses an incumbent spot-reference model for futures-oriented signals; it must not be misrepresented as an independently validated futures-native model. This candidate uses distinct archived spot and USD-M futures candles, chronological train/holdout windows, separate side/timeframe ridge regression models, conservative fixed fee/slippage assumptions, and archived funding for futures only. The 1H+4H trend statistic is causal higher-timeframe context. The separate independent-confirmation statistic and shadow selection require positive same-direction predictions from both models at the same closed-bar decision; one setup is selected per market/symbol/time. Spot SELL is an exit of a tracked hypothetical BUY, not a short or a claim about the user's balance. New entries reject nonfinite or nonpositive expected R. Protective exits never require a positive entry score.

The first run covers five liquid pairs, two years, and two disjoint forward holdouts. This is a pilot, not a promotion test. Portfolio simulation assumes a single open research position per market, next-open execution, 0.5% of portfolio equity per R, stop-first with gap handling, six-bar maximum hold, no leverage/liquidations, and no actual orders. Actual fees, execution and missed fills differ. Futures labels require contiguous funding coverage. No feature may use a future bar. Fixed parameters are not selected on holdout. Future work: broader universe, full-history stress tests, benchmark, uncertainty, PSI profile, out-of-time model freeze and full confirmation-policy stress testing.

Telegram card rendering, market-specific identity and SQLite durable delivery claims are tested locally, including concurrent duplicate claims. SQLite requires a shared persistent disk; GitHub-hosted runners are ephemeral. The delivery claim intentionally suppresses retries on ambiguous delivery (at-most-once, possibly missed message), not exactly-once delivery. Do not connect this outbox to production until shared durable storage and reconciliation are tested. The shadow probe uses public GET endpoints only, sends no alerts and does not claim actual positions. Optional explicit paper-fill positions can be supplied via --paper-positions; protective exits run independently of entry models and do not accept a prediction input. Missing position candle coverage fails closed for reconciliation. Futures API unavailability must remain a deployment blocker, not a fallback to spot prices.

Deployment gates: validate spot BUY and protective SELL lifecycle including actual alert/fill distinction; confirm market-specific native data and execution parity; independent OOS and walk-forward positive cost-adjusted edge, risk cap and drift; persistent shared dedupe, retry/reconciliation, dry-run routing and Telegram-only connectivity. Keep original Champion, schedules, secrets and currently deployed worker unchanged until all gates pass. Neither workflow nor CLI can submit orders, edit production weights, schedule scans, or send Telegram messages.

## Follow-up engineering validation

The second-stage research job runs an extended native archive backtest and an
independent REST/archive parity probe; public GitHub-hosted standard runners
only, read-only token, no secrets, no order or Telegram code invoked. A daily
04:17 UTC schedule is research-only and runs in the public repository; the
private repository job is skipped. Native parity remains a distinct failed
check if either market is unavailable. It is not overridden by a passing
historical job. No REST candles are appended to the archive used for parity.

The fixed training cutoff is 2026-12-26 UTC; future labeled rows are reported
separately. Model hashes expose retraining or archive corrections; these are
not immutable deployed model artifacts. Missing or undersized PSI is unknown,
not zero, and blocks the research statistical gate. Historical gate thresholds
are predeclared minimum sample and positive per-side net R, PF > 1, and PSI
limits. They are necessary, not sufficient, for a release. A passing pilot
never switches the Champion. No automatic promotion exists. Claim identity is
one entry per market/symbol/closed decision across timeframes and sides, and
one SELL per tracked position. Ambiguous send or acknowledgement remains
claimed and is not retried. Existing production signal IDs are unaffected.
