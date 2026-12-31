# VECTOR · by Rohan Aditya

**Markets move. VECTOR observes. Confluence decides.**

[Open the live terminal](https://vectorobserves.pages.dev) · [Signal scanner](https://github.com/Rohanr007/binance_signal_scanner)

VECTOR Confluence 1.3 counts flat market trends neutrally, withholds exact directional ties and rechecks independently qualified 4H setups against the available risk budget. It compares signed exposure correlation and spread stress within equally confirmed score bands. The terminal tracks modeled outcomes of delivered signals. It receives the active policy from the scanner. VECTOR Guard 2.0 is the selected Champion. Guard 1.0 is the primary Challenger. VECTOR Edge (XGBoost) supplies the entry score. New volume breakouts and first retests require an estimated adverse move below 0.75R and an entry score of at least +0.010R. The first target remains 1.2R.

## Exploring the terminal

- Use 24H or 7D for the booked change over the available part of that period. The headline remains the total modeled balance.
- Search by asset, side or status. For example, `BTC/USDT long` finds matching long setups. Reset filters restores the full history.
- Open the last entry scan to see which checks limited delivery. Each symbol can contribute one check per timeframe.

## Reading the comparison

The Champion and Challenger can take different subsets of the same scored opportunities. The comparison includes eligible unpublished observations. Only delivered setups enter the modeled portfolio. The latest Champion summary uses its own version. Portfolio totals retain earlier models and open positions keep their original levels. Live indicative OKX spot marks can differ from perpetual futures prices.

## Public build

Run `node build.mjs`, `node --check dist/worker.mjs` and `node --test tests/*.test.mjs` in this directory. For local development the optional FIXTURE binding exposes a read method returning a synthetic JSON Response. The production data adapter and private ledger remain separate. Never commit ledger snapshots or credentials.

The terminal is read-only and cannot send Telegram alerts, dispatch scans, place orders or promote models. It exposes a restricted trade summary and aggregate comparisons. Production retains signed anonymous sessions, rate limits and same-origin API access.

### Last entry scan

The terminal shows the latest published entry window, including scans with zero alerts. Expand it to see why checks stopped. One symbol can contribute a 1H and a 4H check. The public projection includes aggregate counts and scan time only. Eligible first retests can reach Telegram. Separate paper observations never count as delivered trades. The public build uses the fixture adapter. Production coin artwork and the private ledger adapter remain on the edge.

### VECTOR Guard 2.0

Arena shows Guard 2.0 as the active policy and the December 29 Guard as the Challenger. The operator selected Guard 2.0 before 20 matched forward outcomes. The comparison uses resolved fills with both forecasts recorded before the outcome. Each side counts the fills it would accept. These totals can differ from delivered signals. The December 29 Guard has no authority over alerts or sizing.
