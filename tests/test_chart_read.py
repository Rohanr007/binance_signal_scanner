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


def test_scan_keeps_unscored_retest_out_of_delivery(tmp_path, monkeypatch):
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
    candidates = []
    monkeypatch.setattr(bot, "evaluate_symbol_timeframe", lambda **kw: candidates.append(kw.get("retest")))
    monkeypatch.setattr(bot, "send_telegram_alert", lambda *a, **kw: pytest.fail("unexpected alert"))
    monkeypatch.setattr(bot.time, "time", lambda: now)
    assert not bot.scan_market_once(symbols=["BTCUSDT"], state_path=tmp_path/"state.json",
                                    token="", chat_id="", send_telegram=True)
    assert state["__entry_decisions_v1__"][-1]["retests"] == 1
    assert any(row and row["level"] == 100 for row in candidates)
    assert state[cr.BOOK]["stats"]["open"] == 1
    assert state["__ledger__"] == []


@pytest.mark.parametrize("side", [1, -1])
def test_live_retest_plan_and_model_gate(side):
    bot = signal_bot
    base = candles(side)
    closed = pd.DataFrame({k: np.r_[np.full(200, v[0]), v] for k, v in base.items()})
    closed["timestamp"] = pd.date_range(end=stamp, periods=len(closed), freq="1h")
    ind = bot.compute_indicator_frame(closed)
    ind.update({k: closed[k].to_numpy() for k in base})
    i = len(closed)-1
    for k, v in dict(adx=33, pdi=25+side*10, mdi=25-side*10, rsi=50+side*5,
                     e200=100-side*5, td1=side*.2, vwap=100, mh=side*2).items():
        ind[k][i] = v
    row = cr.retest(ind, i, cr.read(ind, i), side, side, "TEST", "1h", stamp)
    kwargs = dict(symbol="TEST", timeframe="1h", df=closed, htf_bias=side,
                  btc_bias=side, precomputed=(closed, ind), apply_live_filters=True)
    assert bot.evaluate_symbol_timeframe(**kwargs) is None
    sig = bot.evaluate_symbol_timeframe(**kwargs, retest=row)
    assert sig.setup_type == "Breakout Retest"
    assert sig.entry == row["entry"]
    assert sig.stop_loss == pytest.approx(row["sl"])
    assert sig.tp2 == pytest.approx(row["tp2"])
    assert "forward test" in bot.format_signal_card(sig)
    assert bot.evaluate_symbol_timeframe(**kwargs, retest=row, min_breakout_score=101) is None
    sig.model_version = bot.MAE_VERSION
    sig.ml_active, sig.ml_task = True, "regression"
    sig.expected_r = sig.ml_prob = .03
    sig.model_preds = {"mae": .03, "xgb": .03}
    for estimate, expected in ((None,False), (.75,False), (.74,True)):
        sig.mae_r = estimate
        assert bot._passes_stage2_quality_gate(sig, min_ml_prob=.01)[0] is expected


def test_live_context_order():
    def rank(edge, count):
        return signal_bot._priority(SimpleNamespace(ml_prob=edge, expected_r=edge,
                                                     confirmations=count, score=88))
    assert rank(.041, 4) > rank(.042, 0) > rank(.039, 4)


@pytest.mark.parametrize("side", [1, -1])
def test_training_replays_defended_price(monkeypatch, side):
    import train_ml as trainer
    base = candles(side)
    df = pd.DataFrame({k: np.r_[np.full(200, v[0]), v, np.full(12, v[-1])]
                       for k,v in base.items()})
    df["timestamp"] = pd.date_range(start=stamp, periods=len(df), freq="1h")
    ind = trainer.compute_indicator_frame(df)
    ind.update({k: df[k].to_numpy() for k in base})
    i = 260
    for k, v in dict(adx=33, pdi=25+side*10, mdi=25-side*10, rsi=50+side*5,
                     e200=100-side*5, td1=side*.2, vwap=100, mh=side*2).items():
        ind[k][i] = v
    monkeypatch.setattr(trainer, "compute_indicator_frame", lambda _: ind)
    monkeypatch.setattr(trainer, "_align_bias", lambda *a, **kw: np.full(len(df), side))
    prices = []
    replay = trainer.simulate_trade_path
    def capture(*args, **kw):
        if kw["start_idx"] == i+1:
            prices.append(kw["entry"])
        return replay(*args, **kw)
    monkeypatch.setattr(trainer, "simulate_trade_path", capture)
    def dataset():
        return trainer.build_dataset_for_pair("BTCUSDT", "1h", df, None, None, None, None,
                                              include_retests=True, include_funding_features=False,
                                              max_hold=8)
    assert any(r["setup"] == "Breakout Retest" for r in dataset())
    assert prices == pytest.approx([idea(base, side)["entry"]])
    df.loc[:230, "timestamp"] -= pd.Timedelta(hours=1)
    prices.clear()
    dataset()
    assert not prices


@pytest.mark.parametrize("side", [1, -1])
def test_quant_scan_to_mock_delivery(side, tmp_path, monkeypatch):
    bot = signal_bot
    base = candles(side)
    frames, cards = {}, []
    for tf in ("1h","4h"):
        df = pd.DataFrame({k: np.r_[np.full(200,v[0]),v,v[-1]] for k,v in base.items()})
        df["timestamp"] = pd.date_range(end=(stamp+pd.Timedelta(hours=1)).floor(tf),
                                        periods=len(df),freq=tf)
        df.loc[261,["low","high","close"]] = 100+side*.9
        frames["TEST",tf] = frames["BTCUSDT",tf] = df
        frames["OTHER",tf] = df.tail(200).copy()  # Keep the reference breadth vote fresh.
        frames["OTHER",tf].attrs["other"] = True
    original = bot.compute_indicator_frame
    def compute(df):
        ind = original(df)
        ind.update({k:df[k].to_numpy() for k in base})
        for k,v in dict(adx=33,pdi=25+side*10,mdi=25-side*10,rsi=50+side*5,
                        e200=100-side*5,td1=side*.2,vwap=100,mh=side*2).items():
            ind[k][-1] = v
        return ind
    state = {"__ledger_version__":bot.LEDGER_SCHEMA_VERSION,"__ledger__":[]}
    monkeypatch.setenv("SIGNAL_PRODUCTION","1")
    monkeypatch.delenv("GITHUB_ENV",raising=False)
    store = SimpleNamespace(claim=lambda _:True,delivered=lambda _:None)
    monkeypatch.setattr(bot,"delivery_store",lambda _:store)
    monkeypatch.setattr(bot,"check_live_drawdown_rollback",lambda **kw:None)
    monkeypatch.setattr(bot,"fetch_macro_intel",bot.MacroIntel)
    monkeypatch.setattr(bot,"fetch_coin_derivatives",lambda sym,m:bot.CoinDerivatives(symbol=sym,spread_bps=1))
    monkeypatch.setattr(bot.market_context,"fetch_valuations",lambda:{})
    monkeypatch.setattr(bot,"fetch_funding_history_and_z",lambda *a,**kw:(.0001,.2,"test"))
    monkeypatch.setattr(bot.time,"time",lambda:stamp.timestamp()+3615)
    monkeypatch.setattr(bot,"compute_indicator_frame",compute)
    monkeypatch.setattr(bot,"compute_ema_bias",lambda df,*a,**kw:-side if df.attrs.get("other") else side)
    monkeypatch.setattr(bot,"_compute_btc_returns",lambda *a,**kw:(0.,0.))
    monkeypatch.setattr(bot,"fetch_klines_batch",lambda **kw:frames)
    monkeypatch.setattr(bot,"load_state",lambda _:state)
    monkeypatch.setattr(bot,"send_telegram_alert",lambda token,chat,card,**kw:cards.append(card) or True)
    bot.scan_market_once(symbols=["TEST","OTHER"],timeframes=["1h"],state_path=tmp_path/"state.json",
                         token="",chat_id="",send_telegram=True)
    # The real Guard 2 snapshot vetoes this long while the old Guard accepts it.
    if side == 1:
        assert not cards and not state["__ledger__"]
        row = state["__shadow_ledger__"][0]
        assert row["mae_r"] >= .75 > row["guard1_challenger"]["mae"]
        assert row["shadow_reason"] == "ml_gate:adverse_move"
        return
    assert "VECTOR Guard 2.0" in cards[0]
    assert len(cards)==1 and "Spread stress" in cards[0] and "Breakout Retest" in cards[0]
    assert "es95_pct" in state["__ledger__"][0]["quant_v1"]
