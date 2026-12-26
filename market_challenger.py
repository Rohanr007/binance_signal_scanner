"""Fixed-policy experiment, independent of all live weights and signal transport."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from market_rotation import confirmed, replay
from market_signals import FEATURES, HORIZON, TF_H, fit
from market_validation import drift

SEED = 20261226
WIDTH = 32
PENALTY = 100.0
MAX_HOLD = pd.Timedelta(hours=HORIZON * max(TF_H.values()))
FORWARD_START = pd.Timestamp("2026-12-27T00:00Z")
LOCK_DATE = pd.Timestamp("2026-11-01T00:00Z")


class RandomFeatureNet:
    """Single tanh hidden layer, fixed random projection and regularized readout."""
    def __init__(self, train):
        x = train[list(FEATURES)].to_numpy(float)
        y = train.r.to_numpy(float)
        if len(y) < 200 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Invalid training sample")
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.
        rng = np.random.default_rng(SEED)
        self.projection = rng.normal(size=(x.shape[1], WIDTH)) / np.sqrt(x.shape[1])
        self.bias = rng.uniform(-1, 1, WIDTH)
        z = self.hidden(x)
        self.center = z.mean(axis=0)
        z -= self.center
        self.intercept = float(y.mean())
        self.weights = np.linalg.solve(z.T @ z + PENALTY*np.eye(WIDTH), z.T @ (y-self.intercept))

    def hidden(self, x):
        return np.tanh(((x-self.mean)/self.scale) @ self.projection + self.bias)

    def predict(self, x):
        return (self.hidden(np.asarray(x, float))-self.center) @ self.weights + self.intercept


def split(rows, train_until, start, end):
    if train_until > start:
        raise ValueError("Training overlaps evaluation")
    # A fixed embargo excludes labels near each boundary regardless of stop timing.
    train = rows[(rows.decision + MAX_HOLD < train_until) & (rows.end < train_until)]
    test = rows[(rows.decision >= start) & (rows.decision + MAX_HOLD <= end)].copy()
    return train, test


def experiment(rows, market, train_until, start, end):
    data = rows[rows.market == market]
    train, test = split(data, train_until, start, end)
    required = {(tf, side) for tf in TF_H for side in ((1,) if market == "spot" else (1,-1))}
    result = dict(market=market, train_until=str(train_until), start=str(start), end=str(end),
                  status="insufficient", promotion_allowed=False)
    if train.empty or test.empty:
        return result
    for name, factory in (("ridge",fit), ("neural",RandomFeatureNet)):
        test["edge"] = np.nan
        psi = {}
        identity = hashlib.sha256()
        for tf, side in sorted(required):
            sample = train[(train.tf == tf) & (train.side == side)]
            mask = (test.tf == tf) & (test.side == side)
            if len(sample) < 200 or not mask.any():
                return result
            model = factory(sample)
            identity.update(f"{market}/{tf}/{side}/{name}/{FEATURES}".encode())
            for key, value in sorted(vars(model).items()):
                identity.update(key.encode())
                identity.update(np.asarray(value, dtype="<f8").round(12).tobytes())
            test.loc[mask,"edge"] = model.predict(test.loc[mask,list(FEATURES)])
            report = drift(sample, test.loc[mask], model)
            psi[f"{tf}:{side}"] = {"pass":report["pass"],"pred":report["prediction_psi"],
                                    "n":int(mask.sum())}
        portfolio = replay(confirmed(test))
        result[name] = {"fingerprint":identity.hexdigest(), "psi":psi,
                        "drift_pass":all(v["pass"] for v in psi.values()), **portfolio}
    result["status"] = "diagnostic"
    return result


def studies(rows, market):
    # Historical intervals have been inspected before. Forward rows are separated.
    jan25 = pd.Timestamp("2025-01-01T00:00Z")
    jan26 = pd.Timestamp("2026-01-01T00:00Z")
    return {"2025":experiment(rows, market, jan25, jan25, jan26),
            "2026_to_oct":experiment(rows, market, jan26, jan26, LOCK_DATE),
            "forward":experiment(rows, market, LOCK_DATE, FORWARD_START, rows.decision.max())}
