from types import SimpleNamespace as Obj
import numpy as np
import pandas as pd
import pytest
import market_intel
import signal_bot as bot
import vector_quant as q


def signal(sym, edge=.033, spread=None, side="LONG"):
    sig = Obj(symbol=sym, expected_r=edge, ml_prob=edge, score=85, direction=side,
              entry=100., stop_loss=99., confirmations=2)
    sig._quant = q.execution(sig, Obj(spread_bps=spread))
    return sig


def test_history_closed_and_contiguous():
    now = 1800000000
    stamps = pd.date_range(end=pd.Timestamp(now, unit="s", tz="UTC"), periods=170, freq="1h")
    df = pd.DataFrame(dict(timestamp=stamps, close=np.arange(170)+100.))
    x = q.history(df, now)
    assert len(x) == 168
    df.loc[169,"close"] = np.nan
    assert np.array_equal(q.history(df, now), x)
    assert q.history(df.drop(77), now) is None
    assert q.history(df, now+3600) is None
    df.loc[168,"close"] = 0.
    assert q.history(df, now) is None


def test_tail_and_filter():
    x = np.tile([-.01,.01],84)
    high = x.copy()
    high[-10:] = -.05
    normal, shock = q.features(x,"LONG"), q.features(high,"LONG")
    assert shock["high_vol"] > normal["high_vol"]
    assert shock["es95_pct"] > q.features(high,"SHORT")["es95_pct"]
    assert normal["lag1"] == -1.
    assert q.features(None,"LONG") == {}


def test_overlap_and_missing_history():
    x = np.random.default_rng(42).normal(size=168)
    hist = {"A":x,"B":np.roll(x,5),"C":-x}
    positions = [("C","SHORT")]
    a,b = signal("A"),signal("B",.032)
    assert q.choose([a,b],positions,hist,bot._priority) is b
    assert a._quant["max_corr"] == 1.
    assert q.choose([a,b],[("C","LONG")],hist,bot._priority) is a
    assert q.choose([a,b],positions,{"A":x,"C":-x},bot._priority) is a
    assert q.choose([a,signal("B",.019)],positions,hist,bot._priority) is a


def test_spread_tiebreak_preserves_edge():
    a,b = signal("A",spread=4), signal("B",.032,1)
    assert q.choose([a,b],[],{},bot._priority) is b
    assert a._quant["stress_r"] == pytest.approx(.013)
    assert a.expected_r == .033
    assert q.choose([a,signal("B",.032)],[],{},bot._priority) is a
    b.confirmations = 1
    assert q.choose([a,b],[],{},bot._priority) is a


def test_microprice(monkeypatch):
    import time
    book = dict(ts=int(time.time()*1000), bids=[[99,3]], asks=[[101,1]])
    response = Obj(status_code=200,json=lambda:dict(data=[book]))
    monkeypatch.setattr(market_intel,"_get_session",lambda:Obj(get=lambda *a,**kw:response))
    assert market_intel._depth_snapshot("BTCUSDT")[1:] == (200.,50.)
    book["ts"] = 0
    assert market_intel._depth_snapshot("BTCUSDT") == (None,None,None)


def test_dsr_uses_completed_days_of_same_release():
    rows = [dict(engine_release="v",watch_enabled=True,filled=True,resolved_at=i*86400,
                 risk_pct=.5,r=1 if i%2 else -.7) for i in range(101)]
    assert q.evidence(rows,100*86400,"old") == {"active_days":0}
    assert q.evidence(rows,20*86400,"v") == {"active_days":20}
    result = q.evidence(rows,100*86400,"v")
    assert result["active_days"] == 100
    assert 0 <= result["dsr_50"] < result["dsr_20"] < result["dsr_5"] <= 1
