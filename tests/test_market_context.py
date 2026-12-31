from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import market_context as mc
import market_intel as intel
from config import SIGNAL_SYMBOLS
from decision_review import evidence, priority
from ml_ranker import FEATURE_NAMES

NOW = 1798502400
ROW = dict(id="bitcoin", symbol="btc", market_cap=1000000000, fully_diluted_valuation=1100000000,
           total_volume=50000000, last_updated=datetime.fromtimestamp(NOW,timezone.utc).isoformat())


def test_scan_universe_has_complete_market_metadata():
    assert len(SIGNAL_SYMBOLS) == len(set(SIGNAL_SYMBOLS)) == 50
    for symbol in SIGNAL_SYMBOLS:
        assert symbol.endswith("USDT")
        assert intel.OKX_CT_VAL[symbol[:-4]] > 0
        assert intel.COIN_KEYWORDS[symbol]
        assert intel.COIN_NEWS_QUERIES[symbol]
        assert intel.COIN_X_QUERIES[symbol]


def test_valuation_identity_freshness_and_scale():
    from universe_live import POOL
    assert set(mc.IDS) == {k.removesuffix("USDT") for k in POOL}
    assert len(set(mc.IDS.values())) == len(POOL)
    v = mc.valuations([ROW], NOW)["BTCUSDT"]
    assert v["turnover"] == 5 and v["dilution"] == 1.1
    assert "FDV/cap 1.10×" in mc.valuation_line(v)
    assert not mc.valuations([ROW, ROW], NOW)
    for delta in (-1, 1801):
        assert not mc.valuations([ROW], NOW+delta)
    for bad in (dict(id="fake"), dict(market_cap=True), dict(market_cap=float("nan")),
                dict(last_updated="2026-12-29T00:00:00")):
        assert not mc.valuations([{**ROW, **bad}], NOW)
    assert mc.valuations([{**ROW,"fully_diluted_valuation":None}],NOW)["BTCUSDT"]["dilution"] is None


def test_public_data_denial_is_optional(monkeypatch):
    get = Mock(return_value=Mock(status_code=429))
    monkeypatch.setattr(mc.requests, "get", get)
    assert mc.fetch_valuations() == {}
    get.assert_called_once()
    assert get.call_args.kwargs["allow_redirects"] is False


def test_recent_hourly():
    rows = [[NOW*1000-3600000*i, "2", "3"] for i in range(5)]
    assert intel._recent_hourly(rows[::-1], 5, NOW*1000) == rows
    for bad in (rows[:-1], rows[1:]+rows[1:2], rows[:4]+[[rows[-1][0],"NaN",2]], [None]*5):
        assert not intel._recent_hourly(bad, 5, NOW*1000)
    for now in (NOW*1000-1, NOW*1000+7200001):
        assert not intel._recent_hourly(rows, 5, now)
    flags=intel.analyze_derivative_warnings("SHORT",intel.CoinDerivatives("BTCUSDT",oi_4h_pct=-3))
    assert "USD" in flags[0] and "flush" not in flags[0]


@pytest.mark.parametrize("direction,d",[("LONG",1),("SHORT",-1)])
def test_alignment_is_directional(direction,d):
    cd=intel.CoinDerivatives("ETHUSDT",oi_4h_pct=2,taker_buy_pct=50+5*d)
    sig=SimpleNamespace(symbol=cd.symbol,direction=direction,setup_type="Trend Pullback",
                        funding_rate_pct=.02*d, funding_z=2*d,rs_btc_24=1,
                        _raw_eval={"vwap_z":.5,"td1":.2*d,"td5":.3*d})
    text=mc.thesis(sig,cd)
    assert "ATR vs VWAP" in text and "agrees" in text and "supporting" in text and "Elevated" in text
    cd.oi_4h_pct=None
    sig.funding_rate_pct*=-1
    sig._raw_eval.update(td1=-.1*d,td5=-.1*d)
    text=mc.thesis(sig,cd)
    assert "opposes" in text and "OI" not in text and "Elevated" not in text


def test_rank_has_bounded_influence():
    x = dict.fromkeys(FEATURE_NAMES, 0.)
    x.update(htf_aligned=1,ema_spread_atr=1,rs_btc_6=.1,rs_btc_24=2,taker_delta_1=.1,
             taker_delta_5=.2,mkt_breadth=.6,funding_level=-.5,funding_z=-2)
    assert evidence(list(x.values())) == 3
    assert priority(.041,-1) > priority(.039,4)
    assert priority(.041,4) > priority(.042,0)


@pytest.mark.parametrize("d", [1, -1])
def test_caution_requires_real_friction_or_multiple_adverse_signs(d):
    sig=SimpleNamespace(direction="LONG" if d==1 else "SHORT", entry=100, stop_loss=100-d,
                        funding_rate_pct=.02*d, funding_z=2*d)
    cd=intel.CoinDerivatives("ETHUSDT", spread_bps=10)
    assert "spread" in mc.execution_caution(sig,cd)
    cd.spread_bps=1
    cd.taker_buy_pct=50-6*d
    assert not mc.execution_caution(sig,cd)
    cd.oi_4h_pct=2
    assert "Crowded" in mc.execution_caution(sig,cd)
    sig.funding_z=-2*d
    assert not mc.execution_caution(sig,cd)


def test_execution_cap_and_budget():
    import signal_bot as bot
    sig=SimpleNamespace(direction="LONG", symbol="ETHUSDT", entry=100,stop_loss=99,
                        leverage=5,risk_pct=.5,notes=[],_context={},model_gates={})
    bot._finalize_margin(sig,intel.CoinDerivatives("ETHUSDT",spread_bps=11))
    assert sig.leverage==3
    assert sig.notes and sig.suggested_wallet_margin_pct*(1+100*bot.ROUND_TRIP_FEE_RATE)*3/100 <= .5
