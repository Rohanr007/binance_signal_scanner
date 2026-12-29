from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import chart_read as cr
import paper_review
import signal_bot
from signal_core import PortfolioRiskConfig, evaluate_bar_signal


def candles(side=1):
    # Higher highs and lows, then a break through 100 and a defended retest.
    x = np.interp(np.arange(61), [0, 25, 35, 45, 53, 58, 59, 60],
                  [85, 96, 90, 99, 95, 98, 101, 100.9])
    hi, lo = x+1, x-1
    hi[-1], lo[-1] = 101.1, 99.9
    o = x-.4
    o[-1] = 100.1
    vol = np.full(61, 10.)
    vol[-2:] = 16, 12
    return dict(high=hi if side==1 else 200-lo, low=lo if side==1 else 200-hi,
                open=100+side*(o-100), close=100+side*(x-100), volume=vol,
                vol_avg=np.full(61, 10.), e20=np.full(61, 100+side),
                e50=np.full(61, 100.), atr=np.full(61, 1.2))


stamp = pd.Timestamp("2026-10-01T00:00Z")


def idea(ind, side=1, btc=0):
    return cr.retest(ind, 60, cr.read(ind, 60), side, btc, "TEST", "1h", stamp)


@pytest.mark.parametrize("side", [1, -1])
def test_retest(side):
    ind = candles(side)
    chart = cr.read(ind, 60)
    assert chart.trend == side
    r = idea(ind, side)
    assert r["level"] == 100
    assert side*(r["entry"]-r["sl"]) > 0
    assert side*(r["tp2"]-r["entry"]) > 0
    assert idea(ind, side, -side) is None
    future = {k:np.append(v, [1e9, 0, np.nan]) for k,v in ind.items()}
    assert cr.read(future, 60) == chart
    assert idea(future, side) == r
    ind["volume"][-2] = 9
    assert idea(ind, side) is None


def test_no_second_touch_or_broken_line():
    ind = candles()
    assert cr.read(ind, 60).rising_line is not None
    ind["low"][-1] = 94
    assert cr.read(ind, 60).rising_line is None
    assert idea(ind) is None
    ind = candles()
    ind["high"][58], ind["close"][58], ind["volume"][58] = 102, 101, 15
    assert idea(ind) is None
    ind["low"][58] = np.nan
    assert cr.read(ind, 60) is None


def test_paper_isolation():
    row = dict(idea(candles()), funding_rate_8h=.0001, funding_z=.2, score=0)
    now = stamp.timestamp()+3601
    assert not paper_review._eligible([row], now, 600, 1.2, "mae")
    assert not paper_review._eligible([row], now+601, 600, 1.2, cr.BOOK)
    book = paper_review.advance({}, [row], {}, now, "retest-v1", PortfolioRiskConfig(),
                                600, first=1.2, slot=cr.BOOK)
    assert book["stats"]["open"] == 1
    assert book["rows"][0]["edge"] is None
    assert book["rows"][0]["sent_at"] > now
    assert paper_review.pending(book)["TEST"] > now


def test_rank_and_rejections():
    def priority(score, alignment):
        return signal_bot._priority(SimpleNamespace(ml_prob=score, conviction_score=1,
                                                   _structure=alignment, score=80))
    assert priority(.02, -1) > priority(.01, 1) > priority(.01, -1)
    counts = Counter()
    assert evaluate_bar_signal({}, 0, "TEST", "1h", 1, 1, .5, 0, 0, decisions=counts) is None
    assert counts == {"history": 1}


def test_scan_keeps_retest_out_of_delivery(tmp_path, monkeypatch):
    bot = signal_bot
    now = stamp.timestamp()+3615
    state = {"__ledger_version__": bot.LEDGER_SCHEMA_VERSION, "__ledger__": []}
    frames = {}
    ind = candles()
    for tf in ("1h", "4h"):
        frame = pd.DataFrame({k:np.r_[np.linspace(60, 84, 200), ind[k], 101.]
                              for k in ("open", "high", "low", "close", "volume")})
        frame["timestamp"] = pd.date_range(end=(stamp+pd.Timedelta(hours=1)).floor(tf),
                                           periods=len(frame), freq=tf)
        frames["BTCUSDT", tf] = frame
    monkeypatch.setenv("SIGNAL_PRODUCTION", "1")
    monkeypatch.delenv("GITHUB_ENV", raising=False)
    monkeypatch.setattr(bot, "delivery_store", lambda _: object())
    monkeypatch.setattr(bot, "load_state", lambda _: state)
    monkeypatch.setattr(bot, "check_live_drawdown_rollback", lambda **kw: None)
    monkeypatch.setattr(bot, "fetch_klines_batch", lambda **kw: frames)
    monkeypatch.setattr(bot, "fetch_macro_intel", bot.MacroIntel)
    monkeypatch.setattr(bot, "fetch_funding_history_and_z", lambda *a, **kw: (.0001, .2, "test"))
    monkeypatch.setattr(bot, "compute_indicator_frame", lambda df: {
        k:np.r_[np.zeros(200), v] for k,v in ind.items()})
    monkeypatch.setattr(bot, "evaluate_symbol_timeframe", lambda **kw: None)
    monkeypatch.setattr(bot, "send_telegram_alert", lambda *a, **kw: pytest.fail("unexpected alert"))
    monkeypatch.setattr(bot.time, "time", lambda: now)
    assert not bot.scan_market_once(symbols=["BTCUSDT"], state_path=tmp_path/"state.json",
                                    token="", chat_id="", send_telegram=True)
    assert state["__entry_decisions_v1__"][-1]["retests"] == 1
    assert state[cr.BOOK]["stats"]["open"] == 1
    assert state["__ledger__"] == []
