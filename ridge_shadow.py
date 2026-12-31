"""Isolated inference for the frozen, matched Ridge challenger. No delivery calls."""
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from entry_policy import MIN_ENTRY_R, allowed_entry
from ml_ranker import FEATURE_NAMES, PureNumpyLinear

NAME = "ridge_refit"
PATH = Path(__file__).parent / "models" / "ridge_shadow.json"


def load_snapshot(path=PATH):
    try:
        raw = path.read_bytes()
        obj = json.loads(raw)
        if obj["features"] != list(FEATURE_NAMES) or obj["floor"] != MIN_ENTRY_R:
            raise ValueError("schema or entry policy mismatch")
        params = obj["model"]
        for k in ("weights", "mean", "std"):
            vector = np.asarray(params[k], float)
            if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
                raise ValueError("invalid parameters")
        if (np.asarray(params["std"]) <= 0).any() or not np.isfinite(params["bias"]):
            raise ValueError("invalid scale or intercept")
        model = PureNumpyLinear.from_dict(params)
        if model is None:
            raise ValueError("missing coefficients")
        return model, hashlib.sha256(raw).hexdigest()
    except (OSError, TypeError, KeyError, ValueError, AttributeError, OverflowError):
        logging.getLogger(__name__).warning("Frozen Ridge observations unavailable")
        return None


def observe(snapshot, features):
    if snapshot is None:
        return None
    vector = np.asarray(features, float)
    if vector.shape != (len(FEATURE_NAMES),) or not np.isfinite(vector).all():
        return None
    score = float(snapshot[0].predict_raw(vector))
    if not np.isfinite(score):
        return None
    return snapshot[1], score, allowed_entry(score)
