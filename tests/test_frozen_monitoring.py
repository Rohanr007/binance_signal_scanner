import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import ridge_shadow as shadow
from drift_monitor import frozen_reference, observe_candidate
from ml_ranker import FEATURE_NAMES, MLMetaRanker
from paper_review import liquid_candidates


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_baseline_matches_live_weights_and_requires_50_distinct_keys(tf):
    model = MLMetaRanker.load()
    fp = model.model_fingerprints()[model.active_model_name]
    ref = frozen_reference(tf, fp)
    if ref is None:
        # A future promoted model must use its own matching profile.
        ref = model.metadata.get("reference_profiles_by_tf", {}).get(tf)
    assert ref and ref["fingerprint"] == fp
    assert frozen_reference(tf, fp+"x") is None
    state = {}
    x = np.zeros(len(FEATURE_NAMES))
    for n in range(49):
        result = observe_candidate(state, tf, str(n), fp, x, .025, ref)
    assert result == {"status": "warming_up", "samples": 49}
    assert observe_candidate(state, tf, "48", fp, x, .025, ref)["samples"] == 49
    result = observe_candidate(state, tf, "49", fp, x, .025, ref)
    assert result["status"] == "valid" and result["max_feature_psi"] > 0
    assert result["pred_psi"] > 0
    unknown = observe_candidate(state, tf, "50", "new", x, .025, ref)
    assert unknown["status"] == "unavailable" and "pred_psi" not in unknown


def test_corrupt_or_leaking_baseline_is_not_accepted(tmp_path):
    p = tmp_path / "unavailable.json"
    p.write_text("{")
    assert frozen_reference("4h", "bad", p) is None
    bad = dict(fingerprint="x", timeframe="1h", n=500, last_exit=100, cutoff=100,
               profile={"schema_version":2})
    p = tmp_path / "future.json"
    p.write_text(json.dumps({"1h":bad}))
    assert frozen_reference("1h", "x", p) is None


def test_live_ranking_ignores_future_turnover_and_partial_scans():
    boundary = pd.Timestamp("2026-12-20T00:00Z")
    idx = pd.date_range(end=boundary, periods=673, freq="h")
    symbols = list("ABCDEF")
    cache = {(s,"1h"):pd.DataFrame(dict(timestamp=idx, quote_volume=float(i+1)))
             for i,s in enumerate(symbols)}
    cache["A","1h"].iloc[-1,1] = 1e10
    candidates = [dict(sym=s) for s in symbols]
    top = liquid_candidates(candidates, cache, symbols, boundary.timestamp()+10)
    assert [r["sym"] for r in top] == list("BCDEF")
    assert top[-1]["liquidity_rank"] == 1
    assert all("liquidity_rank" not in r for r in candidates)
    del cache["C","1h"]
    assert liquid_candidates(candidates, cache, symbols, boundary.timestamp()+11) == []


@pytest.mark.parametrize("tf", ["1h", "4h"])
def test_xgb_profile_is_independent_and_causal(tf):
    from production_policy import XGB_FP, CONTROL_FP
    from model_registry import load_registry

    xgb = frozen_reference(tf, XGB_FP)
    control = frozen_reference(tf, CONTROL_FP)
    trained = next(item for item in load_registry()["versions"]
                   if item["version"] == "v20261225_0929")
    assert xgb["fingerprint"] == XGB_FP
    assert xgb["last_exit"] < xgb["cutoff"] == int(trained["train_end_ts"])
    assert xgb["profile"]["pred_edges"] != control["profile"]["pred_edges"]
    state = {}
    x = np.zeros(len(FEATURE_NAMES))
    observe_candidate(state, tf, "old", CONTROL_FP, x, 0., control)
    for i in range(50):
        result = observe_candidate(state, tf, str(i), XGB_FP, x, .04, xgb)
    assert result["status"] == "valid" and result["samples"] == 50
    assert result["pred_psi"] > 0 and result["max_feature_psi"] > 0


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
