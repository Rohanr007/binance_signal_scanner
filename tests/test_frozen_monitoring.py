import json

import numpy as np
import pandas as pd
import pytest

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
