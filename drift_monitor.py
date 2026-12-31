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
        for name in ("drift_baselines.json", "xgb_drift_baselines.json"):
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
) -> dict[str, Any]:
    """Append one candidate observation per `(timeframe, key)` and compute rolling PSI."""
    tf = timeframe.lower()
    if tf not in ("1h", "4h") or not fingerprint:
        return {"status": "unavailable", "reason": "invalid identity or timeframe"}
    vector = np.asarray(features, dtype=float)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all() or not np.isfinite(prediction):
        return {"status": "unavailable", "reason": "invalid live input"}
    root = state.setdefault("__drift__", {})
    if not isinstance(root, dict):
        root = state["__drift__"] = {}
    slot = root.get(tf)
    if not isinstance(slot, dict) or slot.get("fingerprint") != fingerprint:
        slot = root[tf] = {"fingerprint": fingerprint, "rows": []}
    rows = slot["rows"]
    if not any(row["key"] == key for row in rows):
        rows.append({"key": key, "x": vector.tolist(), "p": float(prediction)})
        slot["rows"] = rows = rows[-window:]
    summary: dict[str, Any] = {"status": "warming_up", "samples": len(rows)}
    if not isinstance(reference, dict) or reference.get("fingerprint") != fingerprint:
        summary.update(status="unavailable", reason="no matching reference")
    elif len(rows) >= minimum:
        psi = compute_psi_against_profile(
            reference.get("profile"),
            np.asarray([r["x"] for r in rows]),
            np.asarray([r["p"] for r in rows]),
        )
        summary.update(psi)
        summary["status"] = "valid" if psi.get("valid") else "unavailable"
    slot["summary"] = summary
    return summary
