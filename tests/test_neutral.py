"""Closed context, symmetric decisions and independent swing risk."""
from types import SimpleNamespace as Obj

import numpy as np
import pandas as pd
import pytest

import signal_bot as bot
import train_ml
from production_policy import MAE_VERSION
from signal_core import check_portfolio_risk_gate, resample_closed_1d_from_4h


@pytest.mark.parametrize("hour", [0, 4, 8, 12, 16, 20])
@pytest.mark.parametrize("side", [1, -1])
def test_daily_context_includes_last_complete_utc_day(hour, side):
    midnight = pd.Timestamp("2026-12-01", tz="UTC")
    now = (midnight + pd.Timedelta(hours=hour, seconds=30)).timestamp()
    stamp = pd.date_range(midnight-pd.Timedelta(days=60), periods=361+hour//4, freq="4h")
    prices = np.full(len(stamp), 100.)
    prices[359] += 10*side
    prices[360:] -= 40*side
    frame = pd.DataFrame(dict(timestamp=stamp, open=prices, high=prices, low=prices,
                              close=prices, volume=1.))
    days = resample_closed_1d_from_4h(frame, now_ts=now)
    assert len(days) == 60
    assert bot._daily_bias(days, now) == side
    assert bot._daily_bias(days.iloc[:-1], now) == 0
    assert bot._daily_bias(days, now-86400) == 0


def test_flat_breadth_and_training_parity():
    assert bot._breadth([]) == bot._breadth([0,0]) == .5
    stamp = pd.date_range("2026-10-01", periods=60, freq="4h", tz="UTC")
    for side in (1, -1):
        frames = {(str(i),"4h"):pd.DataFrame(dict(timestamp=stamp,close=100+i*np.arange(60)))
                  for i in (0,side)}
        panel = train_ml._build_breadth_series(frames, ["0",str(side)])
        assert panel.breadth.iloc[-1] == bot._breadth([0,side]) == .5+side*.25
        assert panel.breadth.iloc[0] == .5


def candidate(side, tf="1h", edge=.04):
    return Obj(symbol="TEST", direction=side, timeframe=tf, bar_ts=tf, ml_prob=edge,
               expected_r=edge, score=88, grade="A", notes=[], confirmations=1,
               setup_type="Volume Breakout", atr_pct=2.66, vol_ratio=1.5, htf_bias="NEUTRAL",
               btc_bias="NEUTRAL", ml_task="regression", ml_active=True, mae_r=.7499,
               model_version=MAE_VERSION, model_preds={"mae":edge})


@pytest.mark.parametrize("side", ["LONG","SHORT"])
def test_swing_stays_independent(side):
    first, second = candidate(side), candidate(side,"4h")
    merged, rejected = bot._resolve_cross_tf_candidates([second, first])
    assert not rejected and merged[0].timeframe == "1h+4h"
    swings = {("TEST",side):second}
    directions, risks = [side]*3, [.005,.005,.0025]
    assert not check_portfolio_risk_gate(side,directions,0,open_pre_tp1_risks=risks)[0]
    assert bot._swing_alternative(first,swings,directions,risks,0,0) is second
    assert second.timeframe == "4h"
    assert bot._swing_alternative(first,swings,[],[],0,12) is None
    assert bot._swing_alternative(first,swings,[],[],-3,0) is None
    assert bot._swing_alternative(first,swings,directions,[.005]*3,0,0) is None
    assert bot._swing_alternative(first,{},directions,risks,0,0) is None
    assert bot._swing_alternative(second,swings,directions,risks,0,0) is None
    second.bar_ts = "older"
    assert bot._swing_alternative(first,swings,directions,risks,0,0) is None


@pytest.mark.parametrize("side", ["LONG","SHORT"])
def test_guard_boundary_and_no_fixed_wait(side):
    sig = candidate(side)
    sig._raw_eval = {"atr_pct":2.659}
    gate = lambda: bot._passes_stage2_quality_gate(sig,min_ml_prob=.01)[0]
    assert gate()
    sig._raw_eval["atr_pct"] = 2.661
    assert not gate()
    sig._raw_eval["atr_pct"] = 2.66
    assert gate()
    sig.mae_r = .75
    assert not gate()
    sig.mae_r = None
    assert not gate()
    state = {"TEST:1h":dict(bar_ts="old",dir=side)}
    assert bot._is_on_cooldown(state,"TEST:1h","old",side,"1h",1)
    assert not bot._is_on_cooldown(state,"TEST:1h","next",side,"1h",1)


def test_deadlock_independent_of_order():
    a,b = candidate("LONG"),candidate("SHORT","4h")
    for group in ([a,b],[b,a]):
        selected, rejected = bot._resolve_cross_tf_candidates(group)
        assert not selected and [r for _,r in rejected] == ["tf_deadlock"]*2
        records = [dict(entry_ts=10,symbol=s.symbol,dir=s.direction,score=s.score,tf=s.timeframe)
                   for s in group]
        assert not train_ml.merge_confluence_records(records,np.array([.04,.04]))[0]
    b.expected_r = b.ml_prob = .05
    assert bot._resolve_cross_tf_candidates([a,b])[0] == [b]


@pytest.mark.parametrize("side", ["LONG","SHORT"])
def test_replay_uses_only_independently_eligible_swing(side):
    def row(sym, tf, start, r):
        return dict(entry_ts=start*3600*10**9, exit_ts=20*3600*10**9, tf=tf, dir=side,
                    symbol=sym, filled=True, r=r, y=int(r>0), score=90)
    rows = [row("A","1h",1,0),row("B","1h",2,0),row("C","4h",3,0),
            row("D","1h",4,-1),row("D","4h",4,.5)]
    def sim(last):
        return train_ml.run_portfolio_simulation(rows,scores=np.array([.04]*4+[last]),
                                                 threshold=.01)["taken"]
    assert len(sim(.0099)) == 3
    chosen = sim(.02)
    assert len(chosen) == 4
    assert (chosen[-1]["tf"], chosen[-1]["eff_risk_pct"], chosen[-1]["r"]) == ("4h",.25,.5)
