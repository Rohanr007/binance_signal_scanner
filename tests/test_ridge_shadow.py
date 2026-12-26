import json
from types import SimpleNamespace

import numpy as np

import ridge_shadow as shadow
from ml_ranker import FEATURE_NAMES


def test_frozen_model_and_gate(tmp_path):
    snap = shadow.load_snapshot()
    assert snap is not None
    params = json.loads(shadow.PATH.read_text())["model"]
    x = np.asarray(params["mean"])
    assert shadow.observe(snap,x)[1] == params["bias"]
    assert shadow.observe(snap,x[:-1]) is None
    assert shadow.observe(snap,x*np.nan) is None
    assert shadow.observe(None,x) is None
    path = tmp_path/"bad.json"
    path.write_text('{"features":[]}')
    assert shadow.load_snapshot(path) is None
    for value, expected in ((.009,False),(.01,True),(-1.,False)):
        fake = SimpleNamespace(predict_raw=lambda v: value)
        assert shadow.observe((fake,"id"),np.ones(len(FEATURE_NAMES))) == ("id",value,expected)


def test_ledger_only():
    from signal_bot import _build_ledger_dict
    row = SimpleNamespace(symbol="TEST",timeframe="1h",direction="LONG",setup_type="x",
          grade="B",score=70,ml_prob=.05,ml_active=True,expected_r=.05,model_version="v",
          model_fingerprints={"ensemble":"e"},model_label="ensemble",model_preds={"ensemble":.05},
          model_gates={"ensemble":True},rule_vetoed=False,bar_ts="t",entry=100,atr_pct=.5,
          stop_loss=95,tp1=110,tp2=115,funding_rate_pct=0,funding_z=0,risk_pct=.5,
          _ridge_observation=("id",-.01,False))
    rec = _build_ledger_dict(row,123)
    assert rec["model_gates"][shadow.NAME] is False
    assert rec["model_fingerprints"][shadow.NAME] == "id"
    assert row.model_fingerprints == {"ensemble":"e"}
    assert row.model_preds == {"ensemble":.05}
    assert rec["expected_r"] == .05 and rec["active_model"] == "ensemble"
