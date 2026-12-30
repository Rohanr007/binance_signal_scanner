"""Paired offline study, never an automatic model promotion."""
import base64
import hashlib
import json
import zlib
from collections import Counter

import numpy as np

from breakout_review import HOUR, as_bars, encode, paired, summary
from guard2 import SCHEMA, TYPES, forecast, probability, vector
from production_policy import MAE_LIMIT, estimate_mae, load_excursion


def calibrate(scores, labels):
    """Regularized logistic calibration on a later, disjoint block of filled trades."""
    if len(labels) < 100 or min(sum(labels), len(labels)-sum(labels)) < 20:
        raise ValueError("Insufficient calibration outcomes")
    x = np.column_stack([np.ones(len(scores)), scores])
    beta = np.zeros(2)
    penalty = np.diag([0., .1])
    for _ in range(40):
        p = 1/(1+np.exp(-np.clip(x@beta,-35,35)))
        step = np.linalg.solve(x.T@((p*(1-p))[:,None]*x)+penalty, x.T@(p-labels)+penalty@beta)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    if beta[1] < 0 or not np.isfinite(beta).all():
        raise ValueError("Non-monotone calibration")
    return beta.tolist()


def split(rows):
    boundary = rows[int(len(rows)*.8)]["entry_ts"]
    fit = [r for r in rows if r["exit_ts"] < boundary-192*HOUR]
    cal = [r for r in rows if r["entry_ts"] >= boundary]
    return fit, cal


def fit_model(rows):
    import xgboost as xgb
    fit, cal = split(rows)
    if len(fit)<500 or not any(r["setup"] == TYPES[1] for r in fit):
        raise ValueError("Insufficient training history or missing retests")
    def matrix(block):
        return xgb.DMatrix(np.stack([r["x2"] for r in block]),label=[r["mae"] for r in block])
    booster = xgb.train(dict(objective="reg:squarederror", max_depth=3, eta=.05,
                             min_child_weight=12,nthread=2,seed=31), matrix(fit), num_boost_round=80)
    def compact(node):
        if "leaf" in node:
            return node["leaf"]
        child = {c["nodeid"]: c for c in node["children"]}
        return [int(node["split"][1:]),node["split_condition"],
                compact(child[node["yes"]]),compact(child[node["no"]])]
    base = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    pred = booster.predict(matrix(cal))
    labels = np.asarray([r["r"]<0 for r in cal],float)
    snapshot = dict(features=SCHEMA, base=float(base.strip("[] ")),
                    trees=[compact(json.loads(t)) for t in booster.get_dump(dump_format="json")],
                    calibration=calibrate(pred,labels), prior=float(labels.mean()),
                    fit=dict(Counter(r["setup"] for r in fit)), calibration_n=len(cal),
                    fit_end=max(r["exit_ts"] for r in fit), cal_start=cal[0]["entry_ts"],
                    cal_end=max(r["exit_ts"] for r in cal))
    return snapshot, booster


def enrich(rows, lake):
    for sym in sorted({r["symbol"] for r in rows}):
        frame = lake.load_klines(sym,"1h")
        if frame is None or frame.empty:
            continue
        _,_,_,prices,times = as_bars(frame)
        for r in rows:
            if r["symbol"] != sym or r["setup"] not in TYPES:
                continue
            t = r["entry_ts"]
            j = times.searchsorted(t)
            if j < 169 or times[j-1] != t-HOUR or not np.all(np.diff(times[j-169:j]) == HOUR):
                continue
            close = prices[j-169:j]
            if np.all(np.isfinite(close) & (close>0)):
                x = vector(r["feat"],r["setup"],r["tf"],r["dir"],np.diff(np.log(close)))
                if x is not None:
                    r["x2"] = x


def evaluate(records, spot, futures, end, cutoff):
    import xgboost as xgb
    from entry_policy import MIN_ENTRY_R
    pool = [r for r in records if (r["entry_ts"] < end-192*HOUR and r["setup"] in TYPES)
            or (r["entry_ts"] >= cutoff and r["edge"] >= MIN_ENTRY_R)]
    pairs = paired(pool, futures, spot)
    rows = [p[1] for p in pairs]
    enrich(rows,spot)
    dev = [r for r in rows if r["exit_ts"] < end-192*HOUR and r["filled"] and "x2" in r]
    test = [(s,n) for s,n,_,_ in pairs if n["entry_ts"] >= cutoff]
    snapshot, model = fit_model(dev)
    frozen = load_excursion()
    comparable = [n for _,n in test if "x2" in n]
    native = model.predict(xgb.DMatrix(np.stack([r["x2"] for r in comparable])))
    portable = np.array([forecast(snapshot,r["x2"])[0] for r in comparable])
    np.testing.assert_allclose(native, portable, atol=2e-6,rtol=0)
    np.testing.assert_array_equal(native < MAE_LIMIT, portable < MAE_LIMIT)
    report = {k:v for k,v in snapshot.items() if k not in ("trees","features","base")}
    report.update(paired=len(test), first=test[0][1]["entry_ts"], last=test[-1][1]["entry_ts"],
                  scored=len(comparable), parity_max=float(np.max(abs(native-portable))),
                  eligible=sum(r["entry_ts"]>=cutoff for r in pool),promotion=False)
    forecasts = []
    books = {k:[] for k in ("spot_v1","spot_v2","perp_v1","perp_v2")}
    for s,n in test:
        keep1 = keep2 = True
        if n["setup"] in TYPES:
            old = estimate_mae(frozen,n["feat"])
            keep1 = keep2 = old < MAE_LIMIT
            if "x2" in n:
                new,p = forecast(snapshot,n["x2"])
                keep2 = new < MAE_LIMIT
                if n["filled"]:
                    forecasts.append((n["setup"], n["mae"],old,new,float(n["r"]<0),p))
        for name, keep in (("v1",keep1),("v2",keep2)):
            if keep:
                books["spot_"+name].append(s)
                books["perp_"+name].append(n)
    for kind in (*TYPES,"all"):
        group = [t[1:] for t in forecasts if kind=="all" or t[0]==kind]
        if group:
            y,a,b,loss,p = np.array(group).T
            report[kind]=dict(n=len(y),v1_error=np.mean(abs(y-a)),v2_error=np.mean(abs(y-b)),
                              loss_rate=loss.mean(),predicted=p.mean(),brier=np.mean((p-loss)**2),
                              constant_brier=np.mean((snapshot["prior"]-loss)**2))
    for key, book in books.items():
        report[key]={}
        for stress in (False,True):
            m=summary(book,stress)
            m.pop("monthly")
            report[key]["stress" if stress else "base"]=m
    raw = encode(snapshot,sort_keys=True,separators=(",",":")).encode()
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    blob = base64.b64encode(zlib.compress(raw,9)).decode()
    for i in range(0,len(blob),1800):
        print("GUARD2_MODEL",i,blob[i:i+1800],flush=True)
    print("GUARD2_REPORT",encode(report),flush=True)
    return report
