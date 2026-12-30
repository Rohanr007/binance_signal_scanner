"""Portable VECTOR Guard 2.0 candidate. Never controls delivery or wallet risk."""
import math
import numpy as np
from excursion_model import score
from ml_ranker import FEATURE_NAMES
from vector_quant import features

TYPES = ("Volume Breakout", "Breakout Retest")
SCHEMA = [*FEATURE_NAMES, "retest", "four_hour", "vol_state", "hourly_es95", "lag1"]


def vector(base, setup, tf, side, returns):
    if setup not in TYPES or tf not in ("1h", "4h") or side not in ("LONG","SHORT"):
        return None
    if returns is None or len(returns) != 168 or not np.isfinite(returns).all():
        return None
    q = features(returns, side)
    if not all(k in q for k in ("high_vol", "es95_pct", "lag1")):
        return None
    x = np.asarray([*base, setup == TYPES[1], tf == "4h", q["high_vol"],
                    q["es95_pct"], q["lag1"]], dtype=float)
    return x if x.shape == (len(SCHEMA),) and np.isfinite(x).all() else None


def probability(mae, calibration):
    intercept, slope = calibration
    if not all(math.isfinite(v) for v in (mae, intercept, slope)) or slope < 0:
        raise ValueError("Invalid loss calibration")
    return 1/(1+math.exp(-max(-35.,min(35.,intercept+slope*mae))))


def forecast(snapshot, x):
    if x is None or snapshot["features"] != SCHEMA:
        return None
    estimate = score(snapshot, x)
    return estimate, probability(estimate, snapshot["calibration"])
