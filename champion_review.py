"""Read-only, matched replay of the registered evaluation snapshot. No model writes."""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R
from config import SIGNAL_SYMBOLS
from data_lake import BinanceVisionDataLake
from universe_review import study
from ml_ranker import (MLMetaRanker, PureNumpyLinear, FEATURE_NAMES, build_reference_profile,
                       compute_psi_against_profile)
from model_registry import MODELS_DIR, load_registry, compute_live_shadow_scoreboard, target_cohort
from signal_bot import PORTFOLIO_RISK_CFG, entry_grade
from win_study import probability_review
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


def check_drift_baseline(model, fingerprint, dev, cutoff):
    """Rebuild monitoring histograms from pre-evaluation candidates only."""
    for tf in ("1h", "4h"):
        rows = [t for t in dev if t["tf"] == tf]
        if not fingerprint or len(rows) < 200 or max(t["exit_ts"] for t in rows) >= cutoff:
            raise ValueError("Insufficient development coverage for the drift baseline")
        features = np.array([t["feat"] for t in rows])
        scores = model.predict_expected_r_batch(features, S=np.array([t["seq"] for t in rows]))
        profile = build_reference_profile(features, scores)
        summary = compute_psi_against_profile(profile, features, scores)
        if not summary["valid"] or max(summary["pred_psi"], summary["max_feature_psi"]) > 1e-10:
            raise ValueError("Drift baseline failed its self-check")
        print("DRIFT_CHECK", tf, len(rows), fingerprint[:12], flush=True)


def export_xgb_reference(model, fingerprint, dev, cutoff):
    """Export only aggregate, pre-holdout distributions for the frozen XGB slot."""
    for tf in ("1h", "4h"):
        rows = [r for r in dev if r["tf"] == tf]
        if len(rows) < 200 or max(r["exit_ts"] for r in rows) >= cutoff:
            raise ValueError("Insufficient development coverage")
        x = np.array([r["feat"] for r in rows])
        scores = model.xgb.predict_raw_batch(x)
        profile = build_reference_profile(x, scores)
        check = compute_psi_against_profile(profile, x, scores)
        if not check["valid"] or max(check["pred_psi"], check["max_feature_psi"]) > 1e-10:
            raise ValueError("Invalid XGB reference")
        data = json.dumps(dict(timeframe=tf, fingerprint=fingerprint, n=len(rows),
                               last_exit=int(max(r["exit_ts"] for r in rows)), cutoff=int(cutoff),
                               profile=profile), separators=(",", ":"), allow_nan=False)
        for i in range(0, len(data), 3000):
            print("XGB_REFERENCE", tf, i, data[i:i+3000], flush=True)


def main():
    reg = load_registry()
    champion, end = _load_champion_eval_model(MODELS_DIR, reg)
    if not champion or not end or not champion.is_regression:
        raise RuntimeError("No registered regression evaluation snapshot")
    version = reg["active_version"]
    meta = next(x for x in reg["versions"] if x["version"] == version)
    cutoff = max(int(meta["holdout_start_ts"]), int(end) + pd.Timedelta("192h").value)
    print("Evaluation snapshot",version,champion.active_model_name, pd.Timestamp(cutoff,unit="ns",tz="UTC"),flush=True)
    targets = (0.9, 1.0, 1.2)
    records, _, _ = load_spot_lake_and_build_records(
        years=10, use_rest_tail=False, apply_live_filters=True, research_targets=targets, research_score_floor=65
    )
    # One archive pass, then independently rerun both portfolios from flat.
    legacy = [t for t in records if t["entry_ts"] >= cutoff]
    records = [t for t in records if entry_grade(t["score"])]
    valid = [t for t in records if t["entry_ts"] >= cutoff]
    if not valid:
        raise RuntimeError("No matched OOS rows")
    print("Coverage",len({t["symbol"] for t in valid}),len(valid),
          pd.Timestamp(valid[-1]["entry_ts"],unit="ns",tz="UTC"),flush=True)
    x = np.array([t["feat"] for t in valid])
    seq = np.array([t["seq"] for t in valid])
    preds = champion.predict_all_models_batch(x, S=seq)
    live = MLMetaRanker.load()
    from decision_review import review
    review(legacy, live, summarize)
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
    if eligible.get("xgb") and eligible["xgb"] == fingerprints.get("xgb"):
        export_xgb_reference(champion, eligible["xgb"], dev, end)
    legacy_scores = champion.predict_expected_r_batch(
        np.array([t["feat"] for t in legacy]), S=np.array([t["seq"] for t in legacy]))
    incumbent, floor = policies["incumbent"]
    filtered, diagnostics = probability_review(dev, valid, incumbent)
    print("WIN_DIAGNOSTICS", json.dumps(diagnostics, allow_nan=False), flush=True)
    for name, cohort, predictions in (("prior", legacy, legacy_scores), ("B_floor", valid, incumbent),
                                       ("B_win_filter", valid, filtered)):
        stressed = [dict(r, r=r["r"] - .05) if r["filled"] else r for r in cohort]
        for cost, rows in (("normal", cohort), ("stress", stressed)):
            print("GRADE_STUDY", name, cost, json.dumps(summarize(rows, predictions, floor),
                  allow_nan=False), flush=True)
    if eligible.get(champion.active_model_name) == fingerprints.get(champion.active_model_name):
        check_drift_baseline(champion, eligible.get(champion.active_model_name), dev, end)
    sw = compute_sample_weights(np.array([t["entry_ts"] for t in dev]),
                                np.array([t["exit_ts"] for t in dev]),
                                np.array([t["symbol"] for t in dev]))
    ridge = PureNumpyLinear().fit(np.array([t["feat"] for t in dev]),
                                  np.array([t["r"] for t in dev]), sample_weight=sw)
    # Full precision, portable model data only. No ledger rows or prices.
    params = dict(family="ridge_linear", l2_reg=ridge.l2_reg, bias=ridge.bias,
                  weights=ridge.weights.tolist(), mean=ridge.mean.tolist(), std=ridge.std.tolist())
    frozen = PureNumpyLinear.from_dict(json.loads(json.dumps(params, allow_nan=False)))
    pred = frozen.predict_raw_batch(x)
    np.testing.assert_allclose(pred, ridge.predict_raw_batch(x), rtol=0, atol=1e-12)
    policies["ridge_refit"] = pred, MIN_ENTRY_R
    features = np.array([t["feat"] for t in dev])
    profile = build_reference_profile(features, frozen.predict_raw_batch(features))
    drift = compute_psi_against_profile(profile, x, pred)
    print("RIDGE_PSI",json.dumps({k:v for k,v in drift.items() if k!="feature_psi"}, allow_nan=False))
    half = replace(PORTFOLIO_RISK_CFG, risk_per_trade_pct=.0025, risk_per_trade_4h_pct=.00125)
    ledger = Path("signal_state.json")
    state = target_cohort(json.loads(ledger.read_text()), 1.5) if ledger.exists() else {}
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


    # Exploratory only. Each model and threshold is fixed before scoring.
    # Both windows were previously observed. Never select or promote here.
    from ridge_shadow import load_snapshot
    snapshot = load_snapshot()
    if snapshot is None:
        raise RuntimeError("Missing frozen comparator")
    fixed = snapshot[0].predict_raw_batch(x)
    light = preds["lgbm"]
    study(records, valid, x, policies["incumbent"][0], fixed, light, half, PORTFOLIO_RISK_CFG,
          run_portfolio_simulation, BinanceVisionDataLake(market="spot", use_rest_tail=False),
          SIGNAL_SYMBOLS, state, fingerprint=fingerprints.get(live.active_model_name),
          slot=live.active_model_name)
    blend = np.minimum(light, fixed)
    dates = np.array([t["entry_ts"] for t in valid])
    split = pd.Timestamp("2026-05-01T00:00Z").value
    embargo = pd.Timedelta("192h").value
    windows = {"all":np.ones(len(valid), dtype=bool), "early":dates < split-embargo, "later":dates >= split}
    def compare(rows, name, values, threshold):
        report = {}
        for label, mask in windows.items():
            subset = [rows[i] for i in np.flatnonzero(mask)]
            metrics = summarize(subset, values[mask], threshold, half)
            report[label] = {k:metrics.get(k) for k in ("filled_trades", "filled_win_rate_pct",
                "portfolio_return_pct", "portfolio_max_dd_pct", "profit_factor", "avg_r_per_filled")}
        print("TARGET", name, threshold, json.dumps(report, allow_nan=False), flush=True)

    for name, values in (("lightgbm", light), ("ridge", fixed), ("agreement", blend)):
        for threshold in (.01, .10, .20, .30):
            compare(valid, name, values, threshold)

    # Observed windows, fixed weights. Secondary studies cannot authorize promotion.
    for name, values in (("lightgbm", light), ("xgboost", preds["xgb"]),
                         ("agreement", blend), ("ensemble", policies["incumbent"][0])):
        for first in (None, 1.2):
            rows = valid if first is None else [{**r, **r["exit_variants"][first]} for r in valid]
            stress = [dict(r, r=r["r"]-.05) if r["filled"] else r for r in rows]
            for mode, cfg in (("base", PORTFOLIO_RISK_CFG), ("half", half)):
                for cost, cohort in (("normal", rows), ("stress", stress)):
                    metrics = summarize(cohort, values, MIN_ENTRY_R, cfg)
                    print("ROBUSTNESS", name, first or "default", mode, cost, json.dumps(
                        {k:metrics[k] for k in ("filled_trades", "filled_win_rate_pct", "avg_r_per_filled",
                         "portfolio_return_pct", "portfolio_max_dd_pct", "profit_factor")}, allow_nan=False),
                         flush=True)

    # Scores still estimate the original payoff. Use as a frozen entry mask
    # only. Changed payoffs require new training and independent forward data.
    for first in targets:
        rows = [{**t, **t["exit_variants"][first]} for t in valid]
        for name, values in (("ensemble", policies["incumbent"][0]), ("ridge", fixed),
                             ("agreement", blend), ("lightgbm", light)):
            compare(rows, f"{name}_tp{first}", values, MIN_ENTRY_R)


if __name__=="__main__":
    main()
