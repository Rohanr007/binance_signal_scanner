from unittest.mock import patch

import pandas as pd
import pytest

import universe_live as live
import signal_bot as bot
from config import SIGNAL_SYMBOLS
from market_intel import OKX_CT_VAL

NOW = 1800000000
BOOK = (100., 2., 500., 5e6)


def frame(tf="1h"):
    step = pd.Timedelta(tf)
    end = pd.Timestamp(NOW, unit="s", tz="UTC").floor(tf)
    return pd.DataFrame(dict(timestamp=pd.date_range(end=end, periods=700, freq=tf),
                             open=100., high=101., low=99., close=100., volume=1000.,
                             quote_volume=100000., trades=1000.))


def test_coverage_and_identity():
    assert set(SIGNAL_SYMBOLS) <= live.POOL
    assert len(live.POOL) == 199
    assert all(OKX_CT_VAL[s[:-4]] > 0 for s in live.POOL)
    q = dict(instId="BTC-USDT-SWAP", bidPx="99", askPx="101", bidSz="100",
             askSz="200", ts=NOW*1000, volCcy24h="100000")
    assert live.books([q], True, NOW)["BTCUSDT"][2] == 99
    for bad in [dict(ts=(NOW-181)*1000), dict(bidPx="nan"), dict(askPx="98"),
                dict(instId="BTC-USD-SWAP"), dict(askSz=0)]:
        assert not live.books([{**q, **bad}], True, NOW)
    assert not live.books([q,q], True, NOW)


def test_only_completed_contiguous_bars_and_cost_controls():
    h = frame()
    before = live.quality(h, BOOK, BOOK, NOW)
    assert before
    h.loc[699,"close"] = 999.
    assert live.quality(h, BOOK, BOOK, NOW) == before
    assert not live.quality(h.drop(221), BOOK, BOOK, NOW)
    assert not live.quality(h, (100, 25, 500, 5e6), BOOK, NOW)
    assert not live.quality(h, BOOK, (150, 2, 500, 5e6), NOW)
    assert not live.quality(h, (100, 2, 500, 1e9), BOOK, NOW)
    h.loc[698,"close"] = 70.
    assert not live.quality(h, BOOK, BOOK, NOW)


def test_rotation_and_hard_gates_override_retention():
    h = frame()
    cache = {(s,"1h"):h for s in live.POOL}
    books = dict.fromkeys(live.POOL, BOOK)
    chosen = live.select(cache, books, books, NOW)["symbols"]
    assert len(set(chosen)) == 50
    outsider = sorted(live.POOL-set(chosen))[-1]
    cache[outsider,"1h"] = h.assign(quote_volume=400000.)
    books.pop(chosen[0])
    rotated = live.select(cache, books, books, NOW, chosen)["symbols"]
    assert outsider in rotated and chosen[0] not in rotated
    with pytest.raises(ValueError):
        live.select(cache, {}, books, NOW)
    cache[outsider,"4h"] = frame("4h")
    assert live.ready(cache, outsider, NOW)
    cache[outsider,"4h"] = frame("4h").tail(210)
    assert not live.ready(cache, outsider, NOW)


@pytest.mark.parametrize("outage", [False, True])
def test_rotation_keeps_open_positions_and_reuses_hours(tmp_path, outage):
    old = dict(sym="ARKMUSDT", sent_at=NOW-100, status="OPEN")
    state = {"__ledger_version__":bot.LEDGER_SCHEMA_VERSION, "__ledger__":[old]}
    report = dict(symbols=["AEROUSDT"], covered=199, eligible=40, at=NOW)
    with (patch.object(bot, "load_state", return_value=state),
          patch.object(bot, "save_state"), patch.object(bot, "_update_live_ledger") as ledger,
          patch.object(bot, "fetch_macro_intel", return_value=None),
          patch.object(bot, "fetch_1m_klines_batch", return_value={}) as minutes,
          patch.object(bot, "fetch_klines_batch", return_value={}) as fetch,
          patch.object(live, "refresh", side_effect=ValueError if outage else None,
                       return_value=(report, {("AEROUSDT","1h"):frame()}))):
        bot.scan_market_once(send_telegram=False, allow_stale_bar=True,
                             state_path=tmp_path/"test.json")
    pairs = set(fetch.call_args.kwargs["pairs"])
    assert bot._monitor_pairs(["ARKMUSDT"]) <= pairs
    assert "ARKMUSDT" in minutes.call_args.args[0] and ledger.called
    assert ("AEROUSDT","1h") not in pairs
    assert (("AEROUSDT","4h") in pairs) != outage


def test_reserve_fills_only_when_complete():
    names = sorted(live.POOL)[:60]
    h, four = frame(), frame("4h")
    report = dict(symbols=names, scores=dict.fromkeys(names, .7))
    cache = {(s,tf):df for s in names for tf,df in [("1h",h),("4h",four)]}
    del cache[names[0],"4h"]
    assert live.finalize(report, cache, NOW)["symbols"] == names[1:51]
    with pytest.raises(ValueError):
        live.finalize(report, {}, NOW)


def test_optional_valuation_batch_is_scoped_to_shortlist():
    import market_context as mc
    with patch.object(mc.requests, "get") as get:
        get.return_value.status_code = 429
        assert mc.fetch_valuations(["AEROUSDT", "BTCUSDT", "FAKEUSDT"]) == {}
        assert get.call_args.kwargs["params"]["ids"] == "aerodrome-finance,bitcoin"
