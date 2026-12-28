from datetime import datetime
from types import SimpleNamespace
from email.utils import formatdate
import pytest
import arena
from market_intel import CoinDerivatives, MacroIntel
from signal_bot import BASE_MODEL_ORDER, ROUND_TRIP_FEE_RATE, _finalize_margin


def stamp(day):
    return datetime.fromisoformat(day+"+00:00").timestamp()


NOW = stamp("2027-01-11T18:00")


def signal():
    return SimpleNamespace(symbol="BTCUSDT", direction="LONG", timeframe="1h", leverage=10,
        ml_active=True, ml_task="regression", grade="A+", score=95, funding_z=.3,
        expected_r=.08, atr_pct=.4, mkt_breadth=.6, btc_bias="BULL", btc_1h_bias="BULL",
        model_gates={k:True for k in BASE_MODEL_ORDER}, entry=100., stop_loss=99.25,
        risk_pct=.5, _context=dict(fed=False, news_seen=True, tags=[]))


def test_calendar_and_headlines():
    assert arena.fed_window(stamp("2027-01-27T20:15"))
    assert not arena.fed_window(stamp("2027-06-09T20:15"))
    assert arena.fed_window(stamp("2027-06-09T18:00"))
    assert not arena.fed_window(stamp("2027-10-27T18:00"))
    assert arena.fed_window(stamp("2029-01-01T00:00")) is None
    news = [dict(pubDate=formatdate(NOW+t, usegmt=True),title=h) for t,h in
            [(1,"war"),(-10,"Fed rate cuts and tariffs"),(-7201,"hack")]]
    ctx = arena.capture(signal(), CoinDerivatives("BTCUSDT"), MacroIntel(headlines=news), NOW)
    assert ctx["tags"] == ["policy","rates"] and ctx["news_seen"]
    assert len(ctx["x"]) == 36 and ctx["x"][11] == 1
    assert arena.topics([{},dict(title="war", pubDate="NaN")],NOW) == ([], False)


def test_no_outcome_leakage_or_duplicate_fills():
    row = dict(sym="ETH", tf="1h", dir="LONG", status="WIN2", resolved_at=NOW-1,
               filled=True, full_minutes_only=True, model_fingerprints={"a":"fp"},
               context_v1={"x":[0]*36, "seen":NOW-500}, grade="A", score=83)
    rows = [dict(row, bar_ts=str(i), r=1 if i%2 else -.5) for i in range(60)]
    bad = [dict(rows[0], bar_ts="x", **kwargs) for kwargs in ({"resolved_at":NOW},
        {"status":"OPEN"},{"filled":False},{"rule_vetoed":True},{"context_v1":{}},
        {"model_fingerprints":{"a":"changed"}})]
    good = list(arena.matured({"__ledger__":rows, "__shadow_ledger__":rows+bad},NOW,"a","fp"))
    assert len(good) == 60
    obs = dict(x=[0]*36,seen=NOW)
    arena.forecast(good[:-1], obs)
    assert "p" not in obs
    arena.forecast(good, obs)
    assert obs["p"] == .5 and obs["edge"] == .25
    assert arena.diagnostics(good) == dict(matured=60, forecasts=0)


@pytest.mark.parametrize("stop,news,spread,want",[(99.25,[],1,10),(99.1,[],1,5),
    (99.25,["rates"],1,5),(99.25,[],None,5),(96.04,[],1,2),(95.,[],1,1)])
def test_final_margin_includes_fees(stop,news,spread,want):
    s = signal()
    s.stop_loss = stop
    s._context["tags"] = news
    _finalize_margin(s, CoinDerivatives(s.symbol, spread_bps=spread))
    assert s.leverage == want
    loss = (100-stop+ROUND_TRIP_FEE_RATE*100)*s.leverage
    assert loss <= 10 and loss*s.suggested_wallet_margin_pct/100 <= .5
