import numpy as np
import pytest
from guard2 import TYPES, SCHEMA, forecast, probability
from guard2_review import HOUR, split, fit_model, calibrate, enrich


def test_causal_feature_join():
    import pandas as pd
    from types import SimpleNamespace
    stamp = pd.date_range("2025-01-01",periods=180,freq="1h",tz="UTC")
    prices = np.arange(180.)+100
    frame = pd.DataFrame(dict(timestamp=stamp,open=prices,high=prices,low=prices,close=prices))
    lake = SimpleNamespace(load_klines=lambda *args:frame)
    def sample():
        row=dict(symbol="TEST",tf="4h",dir="LONG",entry_ts=stamp[172].value,
                 setup=TYPES[1],feat=[0.]*36)
        enrich([row],lake)
        return row.get("x2")
    a = sample()
    frame.loc[172:,"close"]=1e6
    np.testing.assert_array_equal(a,sample())
    frame.drop(index=44,inplace=True)
    assert sample() is None


def test_fit_portability_and_embargo():
    xgb=pytest.importorskip("xgboost")
    rng=np.random.default_rng(73)
    rows=[]
    for i in range(1000):
        x=rng.normal(size=len(SCHEMA))
        target=float(1/(1+np.exp(-x[0])))
        rows.append(dict(x2=x,entry_ts=i*4*HOUR,exit_ts=(i+1)*4*HOUR,
                         mae=target,r=.5-target,setup=TYPES[i%2]))
    fit,cal=split(rows)
    assert max(r["exit_ts"] for r in fit) < cal[0]["entry_ts"]-192*HOUR
    snap,model=fit_model(rows)
    actual=[forecast(snap,r["x2"])[0] for r in cal]
    expected=model.predict(xgb.DMatrix(np.stack([r["x2"] for r in cal])))
    np.testing.assert_allclose(expected,actual,rtol=0,atol=2e-6)
    assert probability(.2,snap["calibration"]) < probability(.8,snap["calibration"])
    with pytest.raises(ValueError):
        calibrate(np.ones(200),np.ones(200))
