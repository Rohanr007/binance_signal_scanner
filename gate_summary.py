"""Allowlist scalar research evidence. Raw features, weights and ledgers stay local."""
import json
import math
from pathlib import Path


def fields(source, names):
    def scalar(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value if isinstance(value, (int, float, bool, str)) else None
    return {k: scalar((source or {}).get(k)) for k in names.split()}


def summarize(report):
    out = fields(report, "dry_run trained_at promoted passed_promotion_checks selected_candidate "
                 "active_version incumbent_policy incumbent_fingerprint tp1_r guard_missing_history cv_folds wf_positive_frac oos_samples shadow_gate_status")
    out["psi"] = fields(report.get("psi"), "valid pred_psi mean_feature_psi max_feature_psi")
    out["gate_reasons"] = [s for s in report.get("gate_reasons", []) if isinstance(s, str)]
    if report.get("guard_forward"):
        pair = report["guard_forward"]
        out["guard_forward"] = fields(pair, "paired changed brier")
        for side in ("live", "candidate"):
            out["guard_forward"][side] = fields(pair.get(side), "fills wins mean")
    for key in ("champion", "challenger", "guard1"):
        if key == "guard1" and not report.get("guard1_oos_metrics"):
            continue
        m = report.get(key + "_oos_metrics") or {}
        out[key] = fields(m, "alerts filled_trades filled_wins filled_win_rate_pct avg_r_per_filled "
                          "profit_factor portfolio_return_pct portfolio_dd_unrounded_pct sharpe "
                          "stress_alerts stress_fills stress_win_pct stress_avg_r stress_profit_factor "
                          "stress_return_pct stress_dd_pct")
        window = m.get("comparison_window")
        if isinstance(window, list) and len(window) == 3 and all(type(v) is int for v in window):
            out[key]["comparison_window"] = window
    pairs = report.get("exact_candidate_shadow_scoreboard") or {}
    out["paired"] = {k: fields(pairs.get(k), "taken_n unfilled_n avg_r profit_factor filled_wins")
                     for k in ("live", "candidate")}
    out["source"] = "Binance Vision archives, derived research metrics, CC BY-NC-SA 4.0"
    return out


if __name__ == "__main__":
    summary = summarize(json.loads(Path("research_report.json").read_text(encoding="utf-8")))
    Path("gate_summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
