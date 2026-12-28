# VECTOR — by Rohan Aditya

Public read-only paper-trading terminal: https://rohan-aditya-vector.ndtjv86c8s.workers.dev

VECTOR follows the scanner's existing `signal-ledger` release asset, not a separate strategy or a Telegram bot token. Only Telegram-confirmed, minute-verified, non-shadow USD-M limit setups are retained. An allowlist strips non-public fields before storing/displaying the trade lifecycle. No exchange API or order route exists. Nothing in this directory dispatches the production scanner or sends Telegram messages.

## Rebuild and test

From this directory, run:

```sh
node build.mjs
node --test tests/*.test.mjs
node --check dist/worker.mjs
```

Optionally supply a locally downloaded production ledger as `VECTOR_QA_LEDGER=/path/to/signal_state.json` to exercise the real-data test. Never commit the raw ledger, secrets, or credentials.

Cloudflare deployment: use the generated `dist/worker.mjs` as the module of Worker `rohan-aditya-vector`, with D1 binding `DB` pointing to `rohan-vector-paper-ledger`. The schema is in `schema.sql`. The separate dashboard mirror uses cron `1,3,6,15,31,33,36,45 * * * *`. It only reads the published release; the existing production scanner and its twice-hourly scheduler are unchanged. Don't merge or deploy this as a replacement for the scanner.

## Data semantics and limitations

- Starting virtual balance is USD 10,000. Realized equity compounds the scanner-recorded net R and risk percentage at settlement. This is a modeled portfolio, not a live exchange balance; open indicative P&L is separate. There are no real orders or funds.
- Live marks are public OKX spot WebSocket quotes; they are not Binance futures execution prices and cannot confirm fills. Entry, partial profit, stop, expiry, and final modeled outcomes follow the ledger. Settled results update after the scanner publishes and the read-only mirror synchronizes.
- The trade API is GET-only, cached internally at the edge (public-facing data responses are private/no-store), and the page refreshes metadata every 15s while visible. The archive persists older rows; current display and statistics use at most the latest 1,000 setups (a warning is displayed if truncated).
- Free-tier design: Workers and D1 only, plus public WebSocket market data. Monitor platform quotas if public traffic becomes substantial. No paid resource or domain required.
- 12% drawdown ceiling is an informational reference in VECTOR; the scanner retains responsibility for its existing risk policy. No change to strategy, training, or portfolio gates is made by this showcase.

## Public-terminal security

The showcase is frictionless: no CAPTCHA or sign-in. It issues a strictly scoped, expiring and signed anonymous browser cookie. Only a validated same-origin session may access the read-only data API. The cookie is not proof of human identity; public data can still be collected using real browser automation. The scanner's pre-existing public release asset is outside this site's access controls.

- Dedicated Cloudflare Worker rate-limit bindings: `REQUEST_LIMIT` (general per IP), `API_LIMIT` (API per IP), `SESSION_LIMIT` (per anonymous session), and `REGION_LIMIT` (per edge location), each with a unique namespace. Use the current deployed settings, do not reuse namespaces with other Workers. These are approximate, per-location limits, not an account-wide daily cap.
- Preserve `SESSION_SECRET` as an encrypted Cloudflare secret binding on future deploys. Use a cryptographically strong random secret at provisioning; never store it here or reveal it. Do not replace or remove the secret when updating source. Keep preview URLs disabled.
- The API has no cross-origin CORS access, no mutation methods, no user-controlled SQL or fetch destination, and no public internal-cache route. On rate limiting the browser backs off. Browser headers restrict content loading, embedding, and indexing. The upstream release download only follows allowlisted HTTPS GitHub redirects and enforces bounded input.
- Raw source metadata and internal scoring fields are withheld from the public API. Bulk CSV export is intentionally removed from the public showcase. All otherwise visible trades and search/filter/detail views remain intact.
- No security setting is changed on the production scanner. Never enable orders, access the trading credentials, or modify the production scheduler as part of showroom maintenance.
- Public accessibility means absolute prevention of scraping or DDoS is impossible. Traffic consuming the Workers free-tier quota may still temporarily affect service availability.

## Forward comparison panel

The scanner publishes aggregate matchups separately from trade history. The terminal accepts only six known challenger names, bounded counts, wins, average net R and a context sample count. The smaller fill count measures progress toward review. The panel never adds shadow rows to portfolio history. Without a valid report it displays a waiting state.
