"""Bounded, per-timeframe live drift telemetry; never confuse unknown drift with zero."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ml_ranker import FEATURE_NAMES, compute_psi_against_profile


@lru_cache(maxsize=12)
def frozen_reference(timeframe, fingerprint, path=None):
    """Use only pre-evaluation histograms tied to these exact calling weights."""
    if path is None:
        for name in ("drift_baselines.json", "xgb_drift_baselines.json", "guard2_drift_baselines.json"):
            ref = frozen_reference(timeframe, fingerprint, Path(__file__).parent / "models" / name)
            if ref is not None:
                return ref
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))[timeframe]
        if (not fingerprint or row["fingerprint"] != fingerprint or row["timeframe"] != timeframe
                or row["n"] < 200 or not 0 < row["last_exit"] < row["cutoff"]
                or row["profile"]["schema_version"] != 2):
            return None
        return row
    except (OSError, KeyError, ValueError, TypeError, IndexError):
        return None


def observe_candidate(
    state: dict[str, Any],
    timeframe: str,
    key: str,
    fingerprint: str,
    features: Any,
    prediction: float,
    reference: dict[str, Any] | None,
    *,
    window: int = 256,
    minimum: int = 50,
    names=FEATURE_NAMES,
    namespace="__drift__",
) -> dict[str, Any]:
    """Append one candidate observation per `(timeframe, key)` and compute rolling PSI."""
    tf = timeframe.lower()
    if tf not in ("1h", "4h") or not fingerprint:
        return {"status": "unavailable", "reason": "invalid identity or timeframe"}
    vector = np.asarray(features, dtype=float)
    if vector.shape != (len(names),) or not np.isfinite(vector).all() or not np.isfinite(prediction):
        return {"status": "unavailable", "reason": "invalid live input"}
    root = state.setdefault(namespace, {})
    if not isinstance(root, dict):
        root = state[namespace] = {}
    slot = root.get(tf)
    if not isinstance(slot, dict) or slot.get("fingerprint") != fingerprint:
        slot = root[tf] = {"fingerprint": fingerprint, "rows": []}
    rows = slot.get("rows")
    if not isinstance(rows, list) or any(not isinstance(r, dict) or
            not isinstance(r.get("x"), list) or len(r["x"]) != len(names)
            or "p" not in r or "key" not in r for r in rows):
        rows = slot["rows"] = []
    fresh = not any(row["key"] == key for row in rows)
    if fresh:
        rows.append({"key": key, "x": vector.tolist(), "p": float(prediction)})
        slot["rows"] = rows = rows[-window:]
    summary: dict[str, Any] = {"status": "warming_up", "samples": len(rows)}
    if not isinstance(reference, dict) or reference.get("fingerprint") != fingerprint:
        summary.update(status="unavailable", reason="no matching reference")
    elif len(rows) >= minimum:
        psi = compute_psi_against_profile(
            reference.get("profile"),
            np.asarray([r["x"] for r in rows]),
            np.asarray([r["p"] for r in rows]), names=names,
        )
        summary.update(psi)
        summary["status"] = "valid" if psi.get("valid") else "unavailable"
        if psi["valid"]:
            from model_registry import GateConfig
            cfg = GateConfig()
            exceeded = (psi["pred_psi"] > cfg.max_pred_psi or psi["max_feature_psi"] > cfg.max_feature_psi
                        or psi["mean_feature_psi"] > cfg.max_mean_feature_psi)
            top = sorted(psi["feature_psi"], key=psi["feature_psi"].get, reverse=True)[:3]
            previous = slot.get("summary", {}).get("consecutive_high", 0)
            summary.update(top_features={k:round(psi["feature_psi"][k], 4) for k in top},
                           consecutive_high=(previous + int(fresh)) if exceeded else 0)
    slot["summary"] = summary
    return summary

def record_drift(state, sig, fingerprint, features, reference, logger):
    """Telemetry cannot veto a trade or stop exit processing."""
    from production_policy import MAE_FP, MAE_VERSION
    from guard2 import SCHEMA
    key = f"{sig.symbol}:{sig.bar_ts}:{sig.direction}"
    streams = [("XGB", fingerprint, features, sig.expected_r, FEATURE_NAMES, "__drift__")]
    if sig.model_version == MAE_VERSION and getattr(sig, "_guard_features", None) is not None:
        streams.append(("Guard2", MAE_FP, sig._guard_features, sig.mae_r, SCHEMA, "__guard2_drift__"))
    for name, fp, vector, pred, schema, namespace in streams:
        try:
            ref = reference if name == "XGB" and reference else frozen_reference(sig.timeframe, fp)
            d = observe_candidate(state, sig.timeframe, key, fp, vector, pred, ref,
                                  namespace=namespace, names=schema)
            logger.info("Live PSI %s | %s n=%s pred=%s max_feature=%s reason=%s model=%s top=%s consecutive_high=%s",
                        sig.timeframe, d["status"], d.get("samples"), d.get("pred_psi"),
                        d.get("max_feature_psi"), d.get("reason", "-"), name,
                        d.get("top_features"), d.get("consecutive_high"))
        except (ValueError, TypeError, AttributeError, IndexError, KeyError, ArithmeticError):
            logger.warning("Live PSI unavailable for %s %s", name, sig.timeframe)
