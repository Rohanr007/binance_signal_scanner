"""Pure research validation helpers; no network, alerts, or orders."""
import numpy as np
import pandas as pd
from market_signals import FEATURES

def drift(train, hold, model):
    # Quantile bins learned on training only. Missing or constant-reference
    # distributions are explicit unavailable unless both are constant/equal.
    def psi(a,b):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if len(a)<200 or len(b)<200 or not np.isfinite(a).all() or not np.isfinite(b).all(): return None
        if np.ptp(a)==0:
            return 0.0 if np.all(b==a[0]) else None
        # Keep the outer reference cuts. With binary or tied inputs, discarding
        # both endpoints can leave a single bin and mask even a full reversal.
        cuts = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        upper = np.nextafter(cuts[-1], np.inf)
        if not np.isfinite(upper):
            return None
        edges = np.r_[-np.inf, cuts, upper, np.inf]
        x=np.histogram(a,bins=edges)[0]+.5
        y=np.histogram(b,bins=edges)[0]+.5
        x=x/x.sum(); y=y/y.sum()
        return float(np.sum((y-x)*np.log(y/x)))
    values={f:psi(train[f],hold[f]) for f in FEATURES}
    pred=psi(model.predict(train[list(FEATURES)]),model.predict(hold[list(FEATURES)]))
    valid=pred is not None and all(v is not None for v in values.values())
    return {"valid":valid,"prediction_psi":pred,"feature_psi":values,
            "pass":bool(valid and pred<=.20 and np.mean(list(values.values()))<=.25 and max(values.values())<=.50)}

def archive_parity(live, archived, tf):
    if archived is None: raise RuntimeError(f"{tf}: missing native archive")
    fields=["open","high","low","close","volume"]
    a=archived[["timestamp",*fields]].copy()
    a.timestamp=pd.to_datetime(a.timestamp,utc=True)
    overlap=live.merge(a,on="timestamp",suffixes=("_live","_archive"),validate="one_to_one")
    if len(overlap)<24: raise RuntimeError(f"{tf}: insufficient archive overlap")
    if not np.allclose(overlap[[f+"_live" for f in fields]],overlap[[f+"_archive" for f in fields]],rtol=1e-8,atol=1e-8):
        raise RuntimeError(f"{tf}: native REST/archive OHLCV mismatch")
    return {"overlap":len(overlap),"status":"ok"}

