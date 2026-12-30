"""Tests shared by offline training and live observation."""
import numpy as np
import pytest
from guard2 import SCHEMA, TYPES, vector, probability, forecast
from ml_ranker import FEATURE_NAMES


def test_features_are_directional_and_require_full_history():
    x = np.zeros(len(FEATURE_NAMES))
    h = np.random.default_rng(88).normal(0,.015,168)
    h[-1] = -.12
    a = vector(x,TYPES[0],"1h","LONG",h)
    b = vector(x,TYPES[1],"4h","SHORT",h)
    assert len(a)==len(SCHEMA)==41
    assert list(a[-5:-3])==[0,0] and list(b[-5:-3])==[1,1]
    assert a[-3]==b[-3] and a[-2]>b[-2]
    for invalid in (None,h[:-1],h*float('nan'),np.zeros(168)):
        assert vector(x,TYPES[0],"1h","LONG",invalid) is None
    assert forecast({"features":[]},a) is None
    assert probability(.5,[-2,4])==.5
    with pytest.raises(ValueError):
        probability(.5,[1,-1])


def test_portable_regression_and_calibration():
    x = np.zeros(len(SCHEMA))
    snapshot = dict(features=SCHEMA,base=.5,trees=[[36,.5,-.1,.1]],calibration=[-2,4])
    a = forecast(snapshot,x)
    x[36]=1
    b = forecast(snapshot,x)
    assert a[0]<.5<b[0] and 0<a[1]<.5<b[1]<1


def test_only_exact_resolved_pairs_count():
    import guard2_shadow as g
    obs = dict(seen=100, snapshot=g.SHA, mae=.72, loss_probability=.3)
    row = dict(sym="ETHUSDT", tf="1h", bar_ts="a", dir="LONG",setup=TYPES[1], grade="A",
               full_minutes_only=True, status="WIN2", filled=True, resolved_at=300,
               sent_at=105, model_version=g.MAE_VERSION, model_fingerprints={"mae":g.MAE_FP},
               model_gates={"mae":False}, model_preds={"mae":.04,"xgb":.04}, expected_r=.04,
               tp1_r=1.2, r=1.5, mae_r=.75, guard2_observation=obs)
    rows=[row,dict(row,tf="4h",guard2_observation=dict(obs,snapshot="other")),
          dict(row,bar_ts="b",status="OPEN"),dict(row,bar_ts="c",filled=False),
          dict(row,bar_ts="d",model_gates={"mae":True}),dict(row,bar_ts="e",rule_vetoed=True)]
    state={"__ledger__":rows,"__shadow_ledger__":[row]}
    pair, metrics = g.comparison(state,301)
    assert metrics["paired"]==metrics["changed"]==1
    assert metrics["brier"] == pytest.approx(.09)
    assert pair["live"]["fills"]==0
    assert pair["candidate"]==dict(fills=1,wins=1,mean=1.5)
    assert g.comparison(state,299)[1]["paired"]==0


def test_corrupt_weights_do_not_fall_back(monkeypatch,tmp_path):
    import guard2_shadow as g
    path=tmp_path/"invalid.json"
    path.write_text("{}")
    monkeypatch.setattr(g,"PATH",path)
    assert g.load() is None


def test_observer_never_changes_eligibility(monkeypatch):
    import guard2_shadow as g
    from types import SimpleNamespace
    sig=SimpleNamespace(model_version=g.MAE_VERSION,setup_type=TYPES[0],timeframe="1h",
                        direction="SHORT",mae_r=.8,expected_r=.02,model_preds={"mae":.02},
                        model_gates={"mae":False})
    monkeypatch.setattr(g,"history",lambda *_:np.random.default_rng(3).normal(0,.01,168))
    snap=dict(features=SCHEMA,trees=[.05],base=.1,calibration=[0,1])
    obs=g.observe(snap,sig,np.zeros(36),None,100)
    assert obs["mae"]<.75 and sig.model_gates=={"mae":False} and sig.mae_r==.8
    assert g.observe(None,sig,np.zeros(36),None,100) is None


def test_pinned_snapshot_scores_both_setup_types():
    import guard2_shadow as g
    snapshot = g.load()
    assert snapshot and all(snapshot["fit"][k] > 0 for k in TYPES)
    assert snapshot["calibration_n"] >= 100
    returns = np.random.default_rng(987).normal(0,.015,168)
    for setup in TYPES:
        x = vector(np.zeros(len(FEATURE_NAMES)), setup, "4h", "SHORT", returns)
        estimate, loss = forecast(snapshot, x)
        assert np.isfinite(estimate) and 0 < loss < 1
