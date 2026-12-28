# VECTOR — by Rohan Aditya

Public read-only paper-trading terminal: https://rohan-aditya-vector.ndtjv86c8s.workers.dev

VECTOR follows the scanner's existing `signal-ledger` release asset, not a separate strategy or a Telegram bot token. Only Telegram-confirmed, minute-verified, non-shadow USD-M limit setups are retained. An allowlist strips non-public fields before storing/displaying the trade lifecycle. No exchange API or order route exists. Nothing in this directory dispatches the production scanner or sends Telegram messages.

## Rebuild and test

From this directory, run:

```sh
node --test tests/model.test.mjs
node build.mjs
node --check dist/worker.mjs
```

Optionally supply a locally downloaded production ledger as `VECTOR_QA_LEDGER=/path/to/signal_state.json` to exercise the real-data test. Never commit the raw ledger, secrets, or credentials.

Cloudflare deployment: use the generated `dist/worker.mjs` as the module of Worker `rohan-aditya-vector`, with D1 binding `DB` pointing to `rohan-vector-paper-ledger`. The schema is in `schema.sql`. The separate dashboard mirror uses cron `1,3,6,15,31,33,36,45 * * * *`. It only reads the published release; the existing production scanner and its twice-hourly scheduler are unchanged. Don't merge or deploy this as a replacement for the scanner.

## Data semantics and limitations

- Starting virtual balance is USD 10,000. Realized equity compounds the scanner-recorded net R and risk percentage at settlement. This is a modeled portfolio, not a live exchange balance; open indicative P&L is separate. There are no real orders or funds.
- Live marks are public OKX spot WebSocket quotes; they are not Binance futures execution prices and cannot confirm fills. Entry, partial profit, stop, expiry, and final modeled outcomes follow the ledger. Settled results update after the scanner publishes and the read-only mirror synchronizes.
- The API is GET/HEAD only, cached at the edge, and the page refreshes metadata every 15s while visible. The archive persists older rows; current display and statistics use at most the latest 1,000 setups (a warning is displayed if truncated).
- Free-tier design: Workers and D1 only, plus public WebSocket market data. Monitor platform quotas if public traffic becomes substantial. No paid resource or domain required.
- 12% drawdown ceiling is an informational reference in VECTOR; the scanner retains responsibility for its existing risk policy. No change to strategy, training, or portfolio gates is made by this showcase.
