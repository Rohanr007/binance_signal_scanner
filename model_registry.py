"""Anti-strategy-rot MLOps utilities: time decay, purged CV, parameter clamping,
Champion vs. Challenger promotion gate, versioned model registry (last 5),
and live drawdown auto-rollback circuit breaker.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from config import BASE_DIR
from entry_policy import allowed_entry, finite_real
from ml_ranker import WEIGHTS_PATH
from signal_core import atomic_write_json as _atomic_write_json
from signal_core import atomic_write_text as _atomic_write_text

logger = logging.getLogger("binance_futures_bot.model_registry")

MODELS_DIR: Path = BASE_DIR / "models"
REGISTRY_PATH: Path = MODELS_DIR / "registry.json"
MAX_CHAMPION_VERSIONS: int = 5
DEFAULT_HALF_LIFE_DAYS: float = 547.5  # 18-month exponential half-life
MIN_ROLLBACK_SCHEMA_VERSION: int = 5   # Never roll back to pre-audit legacy models

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "l2_reg": (25.0, 2000.0),
    "learning_rate": (0.01, 0.12),
    "max_depth": (2.0, 5.0),
    "n_estimators": (25.0, 400.0),
    "min_samples_leaf": (40.0, 500.0),
    "lr_weight": (0.0, 1.0),
    "gbdt_weight": (0.0, 1.0),
    "xgb_weight": (0.0, 1.0),
    "eval_threshold": (0.40, 0.65),
    "trend_adx_threshold": (18.0, 35.0),
    "range_adx_threshold": (12.0, 26.0),
    "trend_atr_stop_mult": (1.4, 3.8),
    "mr_atr_stop_mult": (1.0, 2.8),
    "high_vol_ratio": (1.6, 3.5),
}
INT_PARAMS: frozenset[str] = frozenset({"max_depth", "n_estimators", "min_samples_leaf"})


def compute_time_decay_weights(
    timestamps_ns: np.ndarray,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> np.ndarray:
    """Compute mean-1.0 exponential decay sample weights preserving tail-risk memory."""
    ts = np.asarray(timestamps_ns, dtype=np.float64)
    if len(ts) == 0:
        return np.array([], dtype=np.float64)
    if len(ts) == 1 or half_life_days <= 0:
        return np.ones(len(ts), dtype=np.float64)
    t_max = float(np.max(ts))
    half_life_ns = float(half_life_days) * 86_400.0 * 1e9
    ages = np.maximum(0.0, t_max - ts)
    raw = np.exp(-np.log(2.0) * ages / half_life_ns)
    mean_w = float(np.mean(raw))
    return raw / mean_w if mean_w > 1e-12 else np.ones(len(ts), dtype=np.float64)


def purged_walk_forward_folds(
    entry_ts_ns: np.ndarray,
    exit_ts_ns: np.ndarray,
    n_folds: int = 4,
    embargo_ns: int = 0,
    min_train_frac: float = 0.36,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding Purged & Embargoed walk-forward CV folds with zero overlap leakage.

    For each validation fold spanning [val_start_ts, val_end_ts], every training row whose
    holding interval [entry_ts, exit_ts] intersects [val_start_ts - embargo, val_end_ts + embargo]
    is strictly purged.
    """
    n = len(entry_ts_ns)
    if n < 20 or n_folds < 1:
        return []
    starts = np.asarray(entry_ts_ns, dtype=np.int64)
    ends = np.asarray(exit_ts_ns, dtype=np.int64)
    # Sort indices chronologically by entry time while returning original indices
    order = np.argsort(starts, kind="mergesort")
    t0_idx = max(1, int(n * min_train_frac))
    val_span = max(1, (n - t0_idx) // n_folds)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    emb = max(0, int(embargo_ns))

    for k in range(n_folds):
        v_lo = t0_idx + k * val_span
        v_hi = n if k == n_folds - 1 else min(n, v_lo + val_span)
        if v_lo >= v_hi:
            continue
        val_idx = order[v_lo:v_hi]
        val_start_ts = int(starts[val_idx].min())
        val_end_ts = int(ends[val_idx].max())

        # Strictly expanding chronological train candidate indices (before v_lo)
        # purged if their holding interval touches [val_start_ts - emb, val_end_ts + emb]
        cand_idx = order[:v_lo]
        overlap = (ends[cand_idx] >= (val_start_ts - emb)) & (starts[cand_idx] <= (val_end_ts + emb))
        train_idx = cand_idx[~overlap]
        if len(train_idx) >= 10 and len(val_idx) >= 5:
            folds.append((train_idx, val_idx))
    return folds


def clamp_parameters(
    candidate: dict[str, Any],
    champion: dict[str, Any] | None,
    max_rel_shift: float = 0.20,
) -> tuple[dict[str, Any], list[str]]:
    """Clamp tunable numeric parameters within ±max_rel_shift of Champion per retrain cycle."""
    clamped = dict(candidate)
    notes: list[str] = []
    if not champion:
        for k, (lo, hi) in PARAM_BOUNDS.items():
            if k in clamped and isinstance(clamped[k], (int, float)):
                v = float(np.clip(float(clamped[k]), lo, hi))
                clamped[k] = int(round(v)) if k in INT_PARAMS else round(v, 4)
        return clamped, notes

    for k, val in list(clamped.items()):
        if k not in PARAM_BOUNDS or not isinstance(val, (int, float)):
            continue
        lo, hi = PARAM_BOUNDS[k]
        if k not in champion or not isinstance(champion[k], (int, float)):
            v = float(np.clip(float(val), lo, hi))
            clamped[k] = int(round(v)) if k in INT_PARAMS else round(v, 4)
            continue
        base = float(champion[k])
        target = float(val)
        if k == "max_depth":
            step_lo = max(lo, base - 1.0)
            step_hi = min(hi, base + 1.0)
            bounded = int(round(np.clip(target, step_lo, step_hi)))
        elif base > 0:
            step_lo = max(lo, base * (1.0 - max_rel_shift))
            step_hi = min(hi, base * (1.0 + max_rel_shift))
            if k in INT_PARAMS:
                # Allow discrete ±1 move if relative band is narrower than 1 unit
                step_lo = min(step_lo, max(lo, base - 1.0))
                step_hi = max(step_hi, min(hi, base + 1.0))
                bounded = int(round(np.clip(target, step_lo, step_hi)))
            else:
                bounded = round(float(np.clip(target, step_lo, step_hi)), 4)
        else:
            bounded = int(round(np.clip(target, lo, hi))) if k in INT_PARAMS else round(float(np.clip(target, lo, hi)), 4)

        if abs(float(bounded) - target) > 1e-9:
            notes.append(f"{k}: {target:g} -> {bounded:g} (clamped vs {base:g})")
        clamped[k] = bounded

    # Keep ensemble weights normalized if all 3 exist
    w_keys = ("lr_weight", "gbdt_weight", "xgb_weight")
    if all(k in clamped for k in w_keys):
        total = float(clamped["lr_weight"]) + float(clamped["gbdt_weight"]) + float(clamped["xgb_weight"])
        if total > 0:
            clamped["lr_weight"] = round(float(clamped["lr_weight"]) / total, 4)
            clamped["gbdt_weight"] = round(float(clamped["gbdt_weight"]) / total, 4)
            clamped["xgb_weight"] = round(max(0.0, 1.0 - clamped["lr_weight"] - clamped["gbdt_weight"]), 4)
    return clamped, notes


def compute_oos_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    returns_r: np.ndarray,
    entry_ts_ns: np.ndarray,
    threshold: float = 0.50,
    risk_per_trade_pct: float = 0.5,
) -> dict[str, Any]:
    """Compute realistic OOS performance metrics (daily-bucketed Sharpe, PF, WR, Max DD)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    r_all = np.asarray(returns_r, dtype=np.float64)
    ts = np.asarray(entry_ts_ns, dtype=np.int64)
    log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))) if len(y) > 0 else 1.0

    mask = p >= threshold
    r = r_all[mask]
    t = ts[mask]
    n_trades = int(len(r))
    if n_trades == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "sharpe": 0.0,
            "max_dd_r": 0.0,
            "max_dd_pct": 0.0,
            "avg_r": 0.0,
            "total_r": 0.0,
            "log_loss": round(log_loss, 4),
            "threshold": round(float(threshold), 3),
        }

    order = np.argsort(t, kind="mergesort")
    r = r[order]
    t = t[order]

    wins = r[r > 0]
    losses = np.abs(r[r < 0])
    win_rate = float(len(wins) / n_trades * 100.0)
    if losses.sum() > 1e-9:
        pf = float(min(9.99, wins.sum() / losses.sum()))
    else:
        pf = 9.99 if wins.sum() > 0 else 0.0

    # Daily-bucketed annualized Sharpe ratio (avoids inflating overlapping simultaneous trades)
    days = t // (86_400 * 1_000_000_000)
    uniq_days, inv = np.unique(days, return_inverse=True)
    if len(uniq_days) >= 5:
        daily_r = np.zeros(len(uniq_days), dtype=np.float64)
        np.add.at(daily_r, inv, r)
        # Span calendar days so quiet days aren't dropped
        span_days = int(uniq_days[-1] - uniq_days[0]) + 1
        if span_days > len(uniq_days) and span_days <= 4000:
            full_daily = np.zeros(span_days, dtype=np.float64)
            full_daily[uniq_days - uniq_days[0]] = daily_r
            daily_r = full_daily
        std_d = float(np.std(daily_r, ddof=1)) if len(daily_r) > 1 else 0.0
        sharpe = float((np.mean(daily_r) / std_d) * np.sqrt(365.0)) if std_d > 1e-9 else 0.0
    elif n_trades >= 2:
        std_r = float(np.std(r, ddof=1))
        sharpe = float((np.mean(r) / std_r) * np.sqrt(min(n_trades, 365))) if std_r > 1e-9 else 0.0
    else:
        sharpe = 0.0

    # Equity curve drawdown in R and % (at configured risk per trade)
    cum_r = np.cumsum(r)
    peak_r = np.maximum.accumulate(np.concatenate(([0.0], cum_r)))[1:]
    dd_r = peak_r - cum_r
    max_dd_r = float(np.max(dd_r)) if len(dd_r) > 0 else 0.0

    # Compounded equity drawdown %
    eq = np.ones(n_trades + 1, dtype=np.float64)
    risk_frac = max(0.001, float(risk_per_trade_pct) / 100.0)
    for idx_i, ret_r in enumerate(r):
        eq[idx_i + 1] = max(0.01, eq[idx_i] * (1.0 + ret_r * risk_frac))
    eq_peak = np.maximum.accumulate(eq)
    max_dd_pct = float(np.max((eq_peak - eq) / np.maximum(eq_peak, 1e-9)) * 100.0)

    return {
        "trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(pf, 3),
        "sharpe": round(sharpe, 3),
        "max_dd_r": round(max_dd_r, 2),
        "max_dd_pct": round(max_dd_pct, 2),
        "avg_r": round(float(np.mean(r)), 4),
        "total_r": round(float(np.sum(r)), 2),
        "log_loss": round(log_loss, 4),
        "threshold": round(float(threshold), 3),
    }


@dataclass
class GateConfig:
    min_gain_pct: float = 5.0
    max_dd_degrade_pct: float = 1.0
    hard_max_dd_pct: float = 12.0
    min_oos_trades: int = 120
    max_pred_psi: float = 0.20
    max_mean_feature_psi: float = 0.25
    max_feature_psi: float = 0.50  # severe single-feature drift guard; review with OOS evidence
    min_wf_positive_frac: float = 0.50
    min_shadow_trades: int = 20
    require_exact_shadow: bool = False
    require_profit_targets: bool = False


@dataclass
class GateDecision:
    promoted: bool
    reasons: list[str] = field(default_factory=list)
    deltas: dict[str, float] = field(default_factory=dict)
    summary: str = ""
    shadow_status: str = "no_data"


def _beats_by_pct(challenger_val: float, champion_val: float, gain_pct: float) -> bool:
    factor = 1.0 + (gain_pct / 100.0)
    if champion_val > 0:
        return challenger_val >= champion_val * factor
    return challenger_val >= champion_val + max(0.05, abs(champion_val) * (gain_pct / 100.0))


def compute_live_shadow_scoreboard(
    state: dict[str, Any] | None,
    *,
    exact_model: tuple[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate resolved live & shadow outcomes separately for every model and baseline.

    Reads both `__ledger__` (alerted live calls) and `__shadow_ledger__` (non-alerted
    shadow candidates, including those filtered by ML gate or rule vetoes). Deduplicates
    by `(sym, bar_ts, dir, tf)` so each timeframe signal is counted once. Keeps `UNFILLED`
    limit opportunities separate from filled-trade `taken_n`, `win_rate_pct`, `avg_r`,
    and `profit_factor` while also reporting `unfilled_n`, `fill_rate_pct`, and `avg_r_per_alert`.
    """
    if not isinstance(state, dict):
        return {}
    closed_statuses = ("WIN1", "WIN2", "LOSS", "EXPIRED", "INVALIDATED")
    valid_statuses = (*closed_statuses, "UNFILLED")
    seen: set[tuple[str, str, str, str]] = set()
    combined: list[tuple[bool, dict[str, Any]]] = []
    unfilled_rows: list[tuple[bool, dict[str, Any]]] = []
    for is_live, key in ((True, "__ledger__"), (False, "__shadow_ledger__")):
        rows = state.get(key)
        if not isinstance(rows, list):
            continue
        for rec in rows:
            if not isinstance(rec, dict):
                continue
            status = str(rec.get("status", "OPEN"))
            if status not in valid_statuses:
                continue
            if exact_model and (rec.get("model_fingerprints") or {}).get(exact_model[0]) != exact_model[1]:
                continue
            dedup = (
                str(rec.get("sym", "")).upper(),
                str(rec.get("bar_ts", "")),
                str(rec.get("dir", "")).upper(),
                str(rec.get("tf", "1h")).lower(),
            )
            if dedup[1] and dedup in seen:
                continue
            if dedup[1]:
                seen.add(dedup)
            if status == "UNFILLED":
                unfilled_rows.append((is_live, rec))
            else:
                combined.append((is_live, rec))

    if not combined and not unfilled_rows:
        return {}

    def _summarize(
        rs: list[float],
        preds: list[float] | None = None,
        scored_n: int = 0,
        unfilled_n: int = 0,
    ) -> dict[str, Any]:
        n = len(rs)
        total_alerts = n + unfilled_n
        fill_rate = round(100.0 * n / total_alerts, 1) if total_alerts > 0 else None
        avg_r_alert = round(float(sum(rs)) / total_alerts, 4) if total_alerts > 0 else 0.0
        if n == 0:
            out: dict[str, Any] = {
                "scored_n": scored_n, "taken_n": 0, "win_rate_pct": 0.0,
                "avg_r": 0.0, "total_r": 0.0, "profit_factor": 0.0, "max_dd_r": 0.0,
                "unfilled_n": unfilled_n, "alerts_total": total_alerts,
                "fill_rate_pct": fill_rate, "avg_r_per_alert": avg_r_alert,
            }
        else:
            arr = np.asarray(rs, dtype=np.float64)
            wins = arr[arr > 0]
            losses = np.abs(arr[arr < 0])
            pf = min(9.99, float(wins.sum() / losses.sum())) if losses.sum() > 1e-9 else (9.99 if wins.sum() > 0 else 0.0)
            cum = np.cumsum(arr)
            peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
            dd_r = float(np.max(peak - cum)) if len(cum) else 0.0
            out = {
                "scored_n": scored_n or n,
                "taken_n": n,
                "filled_wins": len(wins),
                "win_rate_pct": round(float(len(wins) / n * 100.0), 1),
                "avg_r": round(float(np.mean(arr)), 4),
                "total_r": round(float(np.sum(arr)), 2),
                "profit_factor": round(pf, 3),
                "max_dd_r": round(dd_r, 2),
                "unfilled_n": unfilled_n,
                "alerts_total": total_alerts,
                "fill_rate_pct": fill_rate,
                "avg_r_per_alert": avg_r_alert,
            }
        if preds is not None and len(preds) >= 5:
            pa = np.asarray(preds, dtype=np.float64)
            ra = np.asarray(rs, dtype=np.float64)
            out["corr_r"] = round(float(np.corrcoef(pa, ra)[0, 1]), 3) if (np.std(pa) > 1e-12 and np.std(ra) > 1e-12) else 0.0
            out["rmse_r"] = round(float(np.sqrt(np.mean((pa - ra) ** 2))), 3)
        return out

    live_rs = [float(r.get("r", 0.0)) for is_l, r in combined if is_l]
    live_unfilled = sum(1 for is_l, _ in unfilled_rows if is_l)
    pass_items = [(is_l, r) for is_l, r in combined if not r.get("rule_vetoed", False)]
    pass_unfilled = [r for _, r in unfilled_rows if not r.get("rule_vetoed", False)]
    pass_rs = [float(r.get("r", 0.0)) for _, r in pass_items]
    scoreboard: dict[str, dict[str, Any]] = {
        "live": _summarize(live_rs, scored_n=len(live_rs), unfilled_n=live_unfilled),
        "rules_all": _summarize(pass_rs, scored_n=len(pass_rs), unfilled_n=len(pass_unfilled)),
    }

    # Filter-mode tracker: candidates that passed static rule vetoes vs rule-vetoed ones
    rule_veto_rs = [float(r.get("r", 0.0)) for _, r in combined if r.get("rule_vetoed", False)]
    rule_veto_unfilled = sum(1 for _, r in unfilled_rows if r.get("rule_vetoed", False))
    if rule_veto_rs or rule_veto_unfilled:
        scoreboard["rule_pass"] = _summarize(pass_rs, scored_n=len(pass_rs), unfilled_n=len(pass_unfilled))
        scoreboard["rule_vetoed"] = _summarize(rule_veto_rs, scored_n=len(rule_veto_rs), unfilled_n=rule_veto_unfilled)

    model_names: set[str] = set()
    for _, rec in pass_items:
        mp = rec.get("model_preds")
        if isinstance(mp, dict):
            model_names.update(str(k) for k in mp)
    for rec in pass_unfilled:
        mp = rec.get("model_preds")
        if isinstance(mp, dict):
            model_names.update(str(k) for k in mp)

    for mname in sorted(model_names):
        all_p: list[float] = []
        all_r: list[float] = []
        taken_r: list[float] = []
        for _, rec in pass_items:
            mp = rec.get("model_preds")
            if not isinstance(mp, dict) or mname not in mp:
                continue
            pv = float(mp[mname])
            rv = float(rec.get("r", 0.0))
            all_p.append(pv)
            all_r.append(rv)
            mg = rec.get("model_gates")
            took = allowed_entry(pv) and (not isinstance(mg, dict) or mg.get(mname, True) is True)
            if took:
                taken_r.append(rv)
        unfilled_taken = 0
        for rec in pass_unfilled:
            mp = rec.get("model_preds")
            if not isinstance(mp, dict) or mname not in mp:
                continue
            pv = float(mp[mname])
            mg = rec.get("model_gates")
            took = allowed_entry(pv) and (not isinstance(mg, dict) or mg.get(mname, True) is True)
            if took:
                unfilled_taken += 1
        entry = _summarize(taken_r, scored_n=len(all_r), unfilled_n=unfilled_taken)
        if len(all_p) >= 5:
            pa = np.asarray(all_p, dtype=np.float64)
            ra = np.asarray(all_r, dtype=np.float64)
            entry["corr_r"] = round(float(np.corrcoef(pa, ra)[0, 1]), 3) if (np.std(pa) > 1e-12 and np.std(ra) > 1e-12) else 0.0
            entry["rmse_r"] = round(float(np.sqrt(np.mean((pa - ra) ** 2))), 3)
        scoreboard[mname] = entry
    return scoreboard


def compute_live_timeframe_breakdown(state: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Aggregate resolved live ledger performance by timeframe (`1h`, `4h`, `1h+4h`, `combined`)."""
    if not isinstance(state, dict):
        return {}
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return {}
    closed_statuses = ("WIN1", "WIN2", "LOSS", "EXPIRED", "INVALIDATED")
    buckets: dict[str, list[float]] = {}
    all_rs: list[float] = []
    for rec in ledger:
        if not isinstance(rec, dict) or rec.get("status", "OPEN") not in closed_statuses:
            continue
        tf = str(rec.get("tf", "1h")).lower()
        rv = float(rec.get("r", 0.0) or 0.0)
        buckets.setdefault(tf, []).append(rv)
        all_rs.append(rv)
    if not all_rs:
        return {}

    def _stats(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        n = len(arr)
        wins = arr[arr > 0]
        losses = np.abs(arr[arr < 0])
        pf = min(9.99, float(wins.sum() / losses.sum())) if losses.sum() > 1e-9 else (9.99 if wins.sum() > 0 else 0.0)
        return {
            "trades": n,
            "win_rate_pct": round(float(len(wins) / n * 100.0), 1),
            "avg_r": round(float(np.mean(arr)), 4),
            "total_r": round(float(np.sum(arr)), 2),
            "profit_factor": round(pf, 3),
        }

    out: dict[str, dict[str, Any]] = {}
    for tf_k in ("1h", "4h", "1h+4h"):
        if tf_k in buckets:
            out[tf_k] = _stats(buckets[tf_k])
    for tf_k, vals in sorted(buckets.items()):
        if tf_k not in out:
            out[tf_k] = _stats(vals)
    out["combined"] = _stats(all_rs)
    return out


def target_cohort(state, tp1_r):
    """Return a ledger view for one exit policy. Untagged history used 1.5R."""
    return {**state, **{
        key: [row for row in (state.get(key) or [])
              if isinstance(row, dict) and row.get("tp1_r", 1.5) == tp1_r]
        for key in ("__ledger__", "__shadow_ledger__")
    }}


def paired_shadow_scoreboard(state, incumbent, challenger):
    """Score both frozen models on the same recorded forward opportunities.

    Each identity is (model slot, fingerprint, effective threshold). Do not compare
    all scored shadow setups against the smaller set of actual Telegram deliveries.
    """
    if not isinstance(state, dict) or not incumbent or not challenger:
        return {}
    if (not incumbent[1] or not challenger[1] or incumbent[1] == challenger[1]
            or not all(finite_real(spec[2]) for spec in (incumbent, challenger))):
        return {}
    rows = []
    for ledger in ("__ledger__", "__shadow_ledger__"):
        records = state.get(ledger, [])
        if not isinstance(records, list):
            return {}
        for r in records:
            if not isinstance(r, dict) or r.get("rule_vetoed") or r.get("full_minutes_only") is not True:
                continue
            if (r.get("grade") not in ("B", "B+", "A", "A+")
                    or not finite_real(r.get("score")) or not 70 <= r["score"] <= 100):
                continue
            if not all(r.get(k) for k in ("sym", "bar_ts", "tf", "dir")):
                continue
            if not finite_real(r.get("r")) or not finite_real(r.get("resolved_at")):
                continue
            if r.get("filled") is not (r.get("status") != "UNFILLED"):
                continue
            fp, scores, gates = (r.get(k) for k in ("model_fingerprints", "model_preds", "model_gates"))
            if not all(isinstance(m, dict) for m in (fp, scores, gates)):
                continue
            pair = {}
            for label, (slot, expected, threshold) in (("baseline", incumbent), ("candidate", challenger)):
                score = scores.get(slot)
                if fp.get(slot) != expected or not finite_real(score):
                    break
                eligible = bool(allowed_entry(score) and score >= threshold)
                if slot == "mae":
                    from production_policy import mae_pass
                    if score != scores.get("xgb") or (r.get("setup") in ("Volume Breakout", "Breakout Retest")
                                                      and not finite_real(r.get("mae_r"))):
                        break
                    eligible = eligible and mae_pass(r.get("setup"), r.get("mae_r"))
                if gates.get(slot) is not eligible:
                    break
                pair[label] = score
            else:
                rows.append({**r, "model_preds": pair,
                             "model_gates": {"baseline": gates[incumbent[0]], "candidate": gates[challenger[0]]}})
    rows.sort(key=lambda r: r["resolved_at"])
    board = compute_live_shadow_scoreboard({"__shadow_ledger__": rows})
    return {"live": board.get("baseline", {}), "candidate": board.get("candidate", {})}


def _profit_target_failures(metrics, minimum, *, shadow=False):
    """A 51% net win rate is a reporting target. Negative expectancy disqualifies."""
    count = metrics.get("taken_n" if shadow else "filled_trades")
    wins = metrics.get("filled_wins")
    failures = []
    if (type(count) is not int or type(wins) is not int or not 0 <= wins <= count
            or count < minimum):
        failures.append(f"Need at least {minimum} fills and valid win counts")
    pf = metrics.get("profit_factor")
    avg = metrics.get("avg_r" if shadow else "avg_r_per_filled")
    if not (finite_real(pf) and pf > 1 and finite_real(avg) and avg > 0):
        failures.append("Need positive net expectancy and profit factor above one")
    if not shadow:
        ret = metrics.get("portfolio_return_pct")
        dd = metrics.get("portfolio_dd_unrounded_pct")
        if not (finite_real(ret) and ret > 0 and finite_real(dd) and 0 <= dd <= 12):
            failures.append("Need positive portfolio return and at most 12% modeled drawdown")
    return failures


def _paired_comparison(cp, ch, cfg, deltas):
    """Compare material gains on a shared replay, including the adverse-cost scenario."""
    window = ch.get("comparison_window")
    if (not cp or not isinstance(window, list) or len(window) != 3
            or not all(type(v) is int for v in window) or window[1] <= window[0]
            or cp.get("comparison_window") != window):
        return ["Missing matched Champion holdout"]
    minimum = max(120, cfg.min_oos_trades)
    fields = ("portfolio_return_pct", "portfolio_dd_unrounded_pct", "profit_factor",
              "avg_r_per_filled", "sharpe", "stress_return_pct", "stress_dd_pct",
              "stress_profit_factor", "stress_avg_r")
    for label, m in (("Champion", cp), ("Challenger", ch)):
        n, wins = m.get("filled_trades"), m.get("filled_wins")
        trades, stress_n = m.get("trades"), m.get("stress_fills")
        if (type(n) is not int or type(trades) is not int or not minimum <= n <= trades <= window[2]
                or type(stress_n) is not int or not minimum <= stress_n <= window[2]
                or type(wins) is not int or not 0 <= wins <= n
                or not all(finite_real(m.get(k)) for k in fields)
                or m["portfolio_dd_unrounded_pct"] < 0 or m["stress_dd_pct"] < 0):
            return [f"{label} needs {minimum} fills and complete paired metrics"]
    failures = []
    if (ch["stress_return_pct"] <= 0 or ch["stress_avg_r"] <= 0 or ch["stress_profit_factor"] <= 1
            or ch["stress_dd_pct"] > min(12.0, cfg.hard_max_dd_pct)):
        failures.append("Extra 0.05R per fill failed profit or drawdown requirements")
    gain = cfg.min_gain_pct / 100
    # Floors prevent tiny numerical changes around zero from counting as wins.
    floors = {"portfolio_return_pct": .5, "stress_return_pct": .5,
              "portfolio_dd_unrounded_pct": .25, "profit_factor": .02,
              "avg_r_per_filled": .005, "sharpe": .05}
    votes = {}
    for field, floor in floors.items():
        delta = ch[field] - cp[field]
        deltas[field + "_delta"] = round(delta, 6)
        if field == "portfolio_dd_unrounded_pct":
            delta = -delta
        votes[field] = int(np.sign(delta)) if abs(delta) >= max(floor, abs(cp[field]) * gain) else 0
    wr_ch = 100 * ch["filled_wins"] / ch["filled_trades"]
    wr_cp = 100 * cp["filled_wins"] / cp["filled_trades"]
    deltas["filled_win_rate_delta_pp"] = round(wr_ch - wr_cp, 4)
    deltas["win_target_gap_pp"] = round(wr_ch - 51, 4)
    improvements = sum(v > 0 for v in votes.values())
    regressions = sum(v < 0 for v in votes.values())
    deltas.update(material_improvements=improvements, material_regressions=regressions)
    # A better hit rate can settle a tie, never override missing profit or risk evidence.
    economic_gain = any(votes[k] > 0 for k in ("portfolio_return_pct", "stress_return_pct", "portfolio_dd_unrounded_pct"))
    # One material economic win may suffice when the hit rate also rises
    # and every other measured outcome is at least as good in both replays.
    efficient = (economic_gain and improvements == 1 and wr_ch - wr_cp >= 2
                 and all(ch[k] >= cp[k] for k in fields if "dd_" not in k)
                 and all(ch[k] <= cp[k] for k in fields if "dd_" in k))
    deltas["win_rate_path"] = int(efficient)
    if not efficient and (not economic_gain or improvements < 2 or improvements < regressions
            or (improvements == regressions and wr_ch - wr_cp < 1)):
        failures.append("Need broad improvement including portfolio return, stressed return or drawdown")
    if votes["portfolio_return_pct"] < 0 and votes["stress_return_pct"] < 0:
        failures.append("Both base and adverse-cost portfolio returns deteriorated materially")
    if ch["portfolio_dd_unrounded_pct"] > cp["portfolio_dd_unrounded_pct"] + cfg.max_dd_degrade_pct:
        failures.append("Max DD deterioration exceeds the allowed margin")
    return failures


def evaluate_promotion_gate(
    champion_metrics: dict[str, Any] | None,
    challenger_metrics: dict[str, Any],
    psi_stats: dict[str, float] | None = None,
    wf_positive_frac: float | None = None,
    config: GateConfig | None = None,
    *,
    shadow_scoreboard: dict[str, dict[str, Any]] | None = None,
    candidate_model: str | None = None,
) -> GateDecision:
    """Strict anti-strategy-rot gate comparing Challenger vs. current Champion (+ live shadow check)."""
    cfg = config or GateConfig()
    psi = psi_stats or {}
    reasons: list[str] = []
    deltas: dict[str, float] = {}
    shadow_status = "no_data"

    ch_trades = challenger_metrics.get("trades", 0)
    ch_sharpe = challenger_metrics.get("sharpe")
    ch_pf = challenger_metrics.get("profit_factor")
    ch_dd = challenger_metrics.get("portfolio_dd_unrounded_pct", challenger_metrics.get(
        "portfolio_max_dd_pct", challenger_metrics.get("max_dd_pct")))
    if (type(ch_trades) is not int or not all(finite_real(val) for val in (ch_sharpe, ch_pf, ch_dd))
            or ch_dd < 0):
        reasons.append("Invalid or incomplete challenger metrics")
        ch_trades, ch_sharpe, ch_pf, ch_dd = 0, 0., 0., 0.
    def drift_value(key: str) -> float:
        return float(psi[key]) if finite_real(psi.get(key)) else float("nan")
    pred_psi = drift_value("pred_psi")
    feat_psi = drift_value("mean_feature_psi")
    max_feat_psi = drift_value("max_feature_psi")

    if cfg.require_profit_targets:
        reasons.extend(_profit_target_failures(challenger_metrics, max(120, cfg.min_oos_trades)))

    # 1. Sample size guard
    if ch_trades < cfg.min_oos_trades:
        reasons.append(f"OOS trades {ch_trades} < minimum {cfg.min_oos_trades}")

    # 2. Hard drawdown cap
    limit = min(12.0, cfg.hard_max_dd_pct)
    if ch_dd > limit:
        reasons.append(f"OOS Max DD {ch_dd:.4f}% > hard cap {limit:.2f}%")

    # 3. PSI drift guard (unavailable is not evidence of stability)
    if psi.get("valid") is not True or not all(np.isfinite(v) and v >= 0 for v in (pred_psi, feat_psi, max_feat_psi)):
        reasons.append("PSI missing, invalid or incomplete; promotion blocked")
    if max_feat_psi > cfg.max_feature_psi:
        reasons.append(f"Maximum feature PSI {max_feat_psi:.3f} > max {cfg.max_feature_psi:.2f}")
    if pred_psi > cfg.max_pred_psi:
        reasons.append(f"Prediction PSI {pred_psi:.3f} > max {cfg.max_pred_psi:.2f}")
    if feat_psi > cfg.max_mean_feature_psi:
        reasons.append(f"Mean feature PSI {feat_psi:.3f} > max {cfg.max_mean_feature_psi:.2f}")

    # 4. Walk-forward stability across CV folds
    if wf_positive_frac is None and not cfg.require_profit_targets:
        wf_positive_frac = 1.0  # legacy diagnostics without a production promotion request
    if not finite_real(wf_positive_frac) or not 0 <= wf_positive_frac <= 1:
        reasons.append("Invalid walk-forward evidence")
    elif wf_positive_frac < cfg.min_wf_positive_frac:
        reasons.append(
            f"Walk-forward stability {wf_positive_frac * 100:.0f}% < min {cfg.min_wf_positive_frac * 100:.0f}%"
        )

    # 5. Production requires a verified Champion on the same holdout.
    if cfg.require_profit_targets:
        reasons.extend(_paired_comparison(champion_metrics, challenger_metrics, cfg, deltas))
    elif champion_metrics is not None and int(champion_metrics.get("trades", 0)) > 0:
        cp_sharpe = float(champion_metrics.get("sharpe", 0.0))
        cp_pf = float(champion_metrics.get("profit_factor", 0.0))
        cp_dd = float(champion_metrics.get("portfolio_max_dd_pct", champion_metrics.get("max_dd_pct", 0.0)))

        deltas["sharpe_delta"] = round(ch_sharpe - cp_sharpe, 3)
        deltas["pf_delta"] = round(ch_pf - cp_pf, 3)
        deltas["dd_delta_pct"] = round(ch_dd - cp_dd, 2)

        sharpe_beat = _beats_by_pct(ch_sharpe, cp_sharpe, cfg.min_gain_pct)
        pf_beat = _beats_by_pct(ch_pf, cp_pf, cfg.min_gain_pct)
        sharpe_ok = ch_sharpe >= cp_sharpe
        pf_ok = ch_pf >= cp_pf

        # Require >= +5% gain on Sharpe or Profit Factor with zero regression in the other
        if not ((sharpe_beat and pf_ok) or (pf_beat and sharpe_ok)):
            reasons.append(
                f"Did not beat Champion by >= +{cfg.min_gain_pct:.0f}% without regression "
                f"(Sharpe {cp_sharpe:.2f}->{ch_sharpe:.2f}, PF {cp_pf:.2f}->{ch_pf:.2f})"
            )

        if ch_dd > cp_dd + cfg.max_dd_degrade_pct:
            reasons.append(
                f"Max DD degraded {cp_dd:.2f}%->{ch_dd:.2f}% (> +{cfg.max_dd_degrade_pct:.1f}% allowed)"
            )
    else:
        # Bootstrap gate: still require positive expectancy (PF > 1.0, Sharpe > 0)
        if ch_pf <= 1.0 or ch_sharpe <= 0.0:
            reasons.append(
                f"Bootstrap Challenger lacks positive OOS edge (Sharpe {ch_sharpe:.2f}, PF {ch_pf:.2f})"
            )

    # 6. Live shadow-vs-live confirmation (when sufficient resolved live shadow trades exist)
    if shadow_scoreboard and candidate_model:
        live_s = shadow_scoreboard.get("live") or {}
        cand_s = shadow_scoreboard.get(candidate_model) or {}
        live_n = live_s.get("taken_n", 0)
        cand_n = cand_s.get("taken_n", 0)
        minimum = max(20, cfg.min_shadow_trades) if cfg.require_profit_targets else cfg.min_shadow_trades
        if type(live_n) is not int or type(cand_n) is not int:
            shadow_status = "failed (invalid counts)"
            reasons.append("Invalid forward evidence counts")
        elif min(live_n, cand_n) < minimum:
            shadow_status = f"insufficient ({min(live_n, cand_n)}/{minimum})"
        elif not all(finite_real(m.get(k)) for m in (live_s, cand_s) for k in ("avg_r", "profit_factor")):
            shadow_status = "failed (invalid metrics)"
            reasons.append("Missing or invalid forward performance metrics")
        else:
            live_avg = float(live_s.get("avg_r", 0.0))
            cand_avg = float(cand_s.get("avg_r", 0.0))
            live_pf = float(live_s.get("profit_factor", 0.0))
            cand_pf = float(cand_s.get("profit_factor", 0.0))
            deltas["shadow_avg_r_delta"] = round(cand_avg - live_avg, 4)
            forward_failures = []
            if cfg.require_profit_targets:
                forward_failures = _profit_target_failures(cand_s, minimum, shadow=True)
                reasons.extend("Forward: " + reason for reason in forward_failures)
            if cand_avg < live_avg and cand_pf < live_pf:
                shadow_status = f"failed ({cand_n} vs {live_n})"
                reasons.append(
                    f"Shadow {candidate_model} trails live ({cand_avg:+.3f}R/PF {cand_pf:.2f} vs "
                    f"{live_avg:+.3f}R/PF {live_pf:.2f} over {cand_n}/{live_n} trades)"
                )
            else:
                result = "failed" if forward_failures else "passed"
                shadow_status = f"{result} ({cand_n} vs {live_n})"
    if (cfg.require_exact_shadow or cfg.require_profit_targets) and shadow_status.startswith(("no_data", "insufficient")):
        reasons.append("Insufficient resolved shadow outcomes for exact frozen candidate")

    promoted = len(reasons) == 0
    summary = (
        "NEW CHAMPION PROMOTED"
        if promoted
        else f"CHAMPION RETAINED ({'; '.join(reasons[:2])})"
    )
    return GateDecision(promoted=promoted, reasons=reasons, deltas=deltas, summary=summary, shadow_status=shadow_status)


def load_registry(registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    if not registry_path.exists():
        return {"active_version": None, "versions": [], "rollback_events": []}
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        data.setdefault("versions", [])
        data.setdefault("rollback_events", [])
        return data
    except Exception:
        return {"active_version": None, "versions": [], "rollback_events": []}


def promote_champion(
    weights_src: Path,
    best_config_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
    *,
    eval_weights_src: Path | None = None,
    models_dir: Path = MODELS_DIR,
    root_weights_path: Path = WEIGHTS_PATH,
    root_best_config_path: Path | None = None,
    max_versions: int = MAX_CHAMPION_VERSIONS,
    now_utc: datetime | None = None,
) -> str:
    """Persist new Champion under `models/vYYYYMMDD_HHMM/`, never touching private `best_config.json`."""
    ts = now_utc or datetime.now(timezone.utc)
    version = f"v{ts.strftime('%Y%m%d_%H%M')}"
    vdir = models_dir / version
    suffix = 1
    while vdir.exists():
        version = f"v{ts.strftime('%Y%m%d_%H%M')}_{suffix}"
        vdir = models_dir / version
        suffix += 1
    vdir.mkdir(parents=True, exist_ok=True)

    weights_text = weights_src.read_text(encoding="utf-8")
    cfg = dict(best_config_payload)
    cfg["model_version"] = version
    cfg["promoted_at"] = ts.isoformat()
    man = dict(manifest_payload)
    man["version"] = version
    man["promoted_at"] = ts.isoformat()
    schema_v = int(man.get("schema_version", 5))

    _atomic_write_text(vdir / "ml_weights.json", weights_text)
    if eval_weights_src is not None and eval_weights_src.exists():
        _atomic_write_text(vdir / "eval_weights.json", eval_weights_src.read_text(encoding="utf-8"))
    _atomic_write_json(vdir / "ml_config.json", cfg)
    _atomic_write_json(vdir / "manifest.json", man)

    _atomic_write_text(root_weights_path, weights_text)
    # Only touch root_best_config_path if an explicit caller opts in (train_ml.py passes None)
    if root_best_config_path is not None:
        _atomic_write_json(root_best_config_path, cfg)

    reg_path = models_dir / "registry.json"
    reg = load_registry(reg_path)
    reg["active_version"] = version
    reg["updated_at"] = ts.isoformat()
    versions: list[dict[str, Any]] = [v for v in reg.get("versions", []) if v.get("version") != version]
    versions.append(
        {
            "version": version,
            "schema_version": schema_v,
            "legacy": schema_v < MIN_ROLLBACK_SCHEMA_VERSION,
            "promoted_at": ts.isoformat(),
            "train_end_ts": man.get("train_end_ts"),
            "holdout_start_ts": man.get("holdout_start_ts"),
            "oos_metrics": man.get("challenger_oos_metrics", man.get("oos_metrics", {})),
            "regime": man.get("macro_regime", {}),
        }
    )
    while len(versions) > max_versions:
        oldest = versions.pop(0)
        old_ver = oldest.get("version")
        if old_ver:
            old_dir = models_dir / str(old_ver)
            if old_dir.exists():
                shutil.rmtree(old_dir, ignore_errors=True)
    reg["versions"] = versions
    _atomic_write_json(reg_path, reg)
    logger.info("Promoted Champion %s (schema v%d, retained %d/%d versions)", version, schema_v, len(versions), max_versions)
    return version


def record_rejection(
    manifest_payload: dict[str, Any],
    *,
    models_dir: Path = MODELS_DIR,
    now_utc: datetime | None = None,
) -> None:
    ts = now_utc or datetime.now(timezone.utc)
    reg_path = models_dir / "registry.json"
    reg = load_registry(reg_path)
    reg["last_checked_at"] = ts.isoformat()
    reg["last_verdict"] = "RETAINED"
    reg["last_rejection_reasons"] = manifest_payload.get("gate_reasons", [])
    _atomic_write_json(reg_path, reg)


def _flag_ci_rollback_persist() -> None:
    gh_env = os.getenv("GITHUB_ENV", "").strip()
    if gh_env:
        try:
            with open(gh_env, "a", encoding="utf-8") as fh:
                fh.write("AUTO_ROLLBACK_PERSIST=1\n")
        except OSError as exc:
            logger.warning("Could not write AUTO_ROLLBACK_PERSIST to GITHUB_ENV: %s", exc)


def check_live_drawdown_rollback(
    state_path: Path = BASE_DIR / "signal_state.json",
    *,
    models_dir: Path = MODELS_DIR,
    root_weights_path: Path = WEIGHTS_PATH,
    root_best_config_path: Path | None = None,
    min_live_trades: int = 10,
    max_drawdown_r: float = 8.0,
    now_utc: datetime | None = None,
) -> dict[str, Any] | None:
    """Auto-rollback to previous post-fix Champion if live ledger drawdown breaches hard cap."""
    reg_path = models_dir / "registry.json"
    reg = load_registry(reg_path)
    active = reg.get("active_version")
    versions = reg.get("versions", [])
    if not active or len(versions) < 2 or not state_path.exists():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    ledger = state.get("__ledger__")
    if not isinstance(ledger, list):
        return None

    active_entry = next((v for v in versions if v.get("version") == active), None)
    promoted_ts = 0.0
    if active_entry and active_entry.get("promoted_at"):
        try:
            promoted_ts = datetime.fromisoformat(str(active_entry["promoted_at"])).timestamp()
        except Exception:
            promoted_ts = 0.0

    closed_r: list[float] = []
    for rec in ledger:
        if not isinstance(rec, dict):
            continue
        if rec.get("status", "OPEN") in ("WIN1", "WIN2", "LOSS", "EXPIRED", "INVALIDATED"):
            r_at = float(rec.get("resolved_at", rec.get("sent_at", 0.0)) or 0.0)
            if r_at >= promoted_ts:
                closed_r.append(float(rec.get("r", 0.0)))

    if len(closed_r) < min_live_trades:
        return None

    cum_r = np.cumsum(np.array(closed_r, dtype=np.float64))
    peak_r = np.maximum.accumulate(np.concatenate(([0.0], cum_r)))[1:]
    max_dd_r = float(np.max(peak_r - cum_r))
    if max_dd_r < max_drawdown_r:
        return None

    # Never roll back to a pre-fix legacy model!
    prev_entry = next(
        (
            v for v in reversed(versions)
            if v.get("version") != active
            and not v.get("legacy", False)
            and int(v.get("schema_version", 0)) >= MIN_ROLLBACK_SCHEMA_VERSION
        ),
        None,
    )
    if not prev_entry:
        logger.warning("AUTO-ROLLBACK skipped: no eligible post-fix fallback Champion exists (live DD %.2fR).", max_dd_r)
        return None
    prev_ver = str(prev_entry["version"])
    prev_dir = models_dir / prev_ver
    prev_w = prev_dir / "ml_weights.json"
    prev_cfg = prev_dir / "ml_config.json"
    if not prev_w.exists():
        return None

    ts = now_utc or datetime.now(timezone.utc)
    _atomic_write_text(root_weights_path, prev_w.read_text(encoding="utf-8"))
    if root_best_config_path is not None and prev_cfg.exists():
        _atomic_write_text(root_best_config_path, prev_cfg.read_text(encoding="utf-8"))

    event = {
        "at": ts.isoformat(),
        "from_version": active,
        "to_version": prev_ver,
        "live_trades": len(closed_r),
        "live_max_dd_r": round(max_dd_r, 2),
        "threshold_dd_r": max_drawdown_r,
    }
    reg["active_version"] = prev_ver
    reg["updated_at"] = ts.isoformat()
    reg.setdefault("rollback_events", []).append(event)
    _atomic_write_json(reg_path, reg)
    _flag_ci_rollback_persist()
    logger.warning(
        "AUTO-ROLLBACK triggered: %s -> %s (live DD %.2fR >= %.2fR across %d trades)",
        active, prev_ver, max_dd_r, max_drawdown_r, len(closed_r),
    )
    return event
