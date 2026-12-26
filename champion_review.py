"""Read-only, matched replay of the registered evaluation snapshot. No model writes."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R
from ml_ranker import MLMetaRanker, PureNumpyLinear
from model_registry import MODELS_DIR, load_registry, compute_live_shadow_scoreboard
from signal_bot import PORTFOLIO_RISK_CFG
from train_ml import (compute_sample_weights, _load_champion_eval_model, load_spot_lake_and_build_records,
                      run_portfolio_simulation)


def summarize(records, scores, threshold, risk=PORTFOLIO_RISK_CFG):
    if scores is not None and not np.isfinite(scores).all():
        raise ValueError("Invalid predictions")
    run = run_portfolio_simulation(records, scores, threshold=threshold, risk_cfg=risk)
    m = run["metrics"]
    stats = {k:m.get(k) for k in ("alerts","filled_trades","filled_win_rate_pct","avg_r_per_filled",
                                   "portfolio_return_pct","portfolio_max_dd_pct","profit_factor",
                                   "sharpe","total_r","ci95")}
    stats["gate"] = threshold if scores is not None else None
    stats["by_side"] = {side:round(sum(t["r"] for t in run["taken"] if t["dir"] == side),3)
                        for side in ("LONG","SHORT")}
    return stats


def main():
    reg = load_registry()
    champion, end = _load_champion_eval_model(MODELS_DIR, reg)
    if not champion or not end or not champion.is_regression:
        raise RuntimeError("No registered regression evaluation snapshot")
    version = reg["active_version"]
    meta = next(x for x in reg["versions"] if x["version"] == version)
    cutoff = max(int(meta["holdout_start_ts"]), int(end) + pd.Timedelta("192h").value)
    print("Evaluation snapshot",version,champion.active_model_name, pd.Timestamp(cutoff,unit="ns",tz="UTC"),flush=True)
    records, _, _ = load_spot_lake_and_build_records(years=3, use_rest_tail=False, apply_live_filters=True)
    valid = [t for t in records if t["entry_ts"] >= cutoff]
    if not valid:
        raise RuntimeError("No matched OOS rows")
    print("Coverage",len({t["symbol"] for t in valid}),len(valid),
          pd.Timestamp(valid[-1]["entry_ts"],unit="ns",tz="UTC"),flush=True)
    x = np.array([t["feat"] for t in valid])
    seq = np.array([t["seq"] for t in valid])
    preds = champion.predict_all_models_batch(x, S=seq)
    live = MLMetaRanker.load()
    fingerprints = live.model_fingerprints()
    eligible = champion.model_fingerprints()
    policies = {"rules_only":(None,0.),"incumbent":(champion.predict_expected_r_batch(x,S=seq),
                  max(MIN_ENTRY_R,float(champion.metadata["eval_threshold"])))}
    for k, score in preds.items():
        if k in ("linear","lgbm","xgb","mlp","tcn"):
            policies[k] = score, max(MIN_ENTRY_R, float(champion.model_thresholds.get(k,0)))
    # Fit the same fixed Ridge baseline on the scanner feature schema with a full embargo.
    dev = [t for t in records if t["exit_ts"] < end and t["entry_ts"] < end-pd.Timedelta("192h").value]
    if len(dev) < 200:
        raise RuntimeError("Insufficient matured development data")
    sw = compute_sample_weights(np.array([t["entry_ts"] for t in dev]),
                                np.array([t["exit_ts"] for t in dev]),
                                np.array([t["symbol"] for t in dev]))
    ridge = PureNumpyLinear().fit(np.array([t["feat"] for t in dev]),
                                  np.array([t["r"] for t in dev]), sample_weight=sw)
    policies["ridge_refit"] = ridge.predict_raw_batch(x), MIN_ENTRY_R
    half = replace(PORTFOLIO_RISK_CFG, risk_per_trade_pct=.0025, risk_per_trade_4h_pct=.00125)
    ledger = Path("signal_state.json")
    state = json.loads(ledger.read_text()) if ledger.exists() else {}
    for name, (scores, gate) in policies.items():
        key = champion.active_model_name if name=="incumbent" else name
        stats = summarize(valid, scores, gate)
        reduced = summarize(valid, scores, gate, half)
        stats["half_risk"] = {k:reduced[k] for k in (
            "filled_trades","filled_win_rate_pct","portfolio_return_pct","portfolio_max_dd_pct","profit_factor")}
        stats["same_live_weights"] = bool(fingerprints.get(key) and fingerprints[key]==eligible.get(key))
        if fingerprints.get(key):
            board = compute_live_shadow_scoreboard(state,exact_model=(key,fingerprints[key]))
            stats["shadow"] = {k:v for k,v in board.get(key,{}).items() if isinstance(v,(int,float))}
        print("REVIEW",name,json.dumps(stats,allow_nan=False),flush=True)


if __name__=="__main__":
    main()
