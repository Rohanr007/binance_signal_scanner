"""Exploratory native-archive benchmarks. No live provider imports or promotion.

Holdouts used in earlier research are already observed. Results are research
diagnostics only, never independent promotion evidence. All policies are
predeclared; no selection on holdout results.
"""
import math
import numpy as np
import pandas as pd
from entry_policy import MIN_ENTRY_R

from market_signals import FEATURES, fit, robust_edge

EXTRA_COST_PER_LEG = .0005
BOOTSTRAP_SEED = 20261226


def positive_portfolio(rows, require_both=False, *, cooldown=False):
    """Filter before portfolio selection, not after selection of another policy."""
    candidates=rows[np.isfinite(rows.edge)&(rows.edge >= MIN_ENTRY_R)].copy()
    if require_both:
        identity=["market","symbol","decision","side"]
        count=candidates.groupby(identity)["tf"].transform("nunique")
        candidates=candidates[count==2]
    return _replay(candidates, cooldown=cooldown)


def _replay(candidates, *, cooldown=False):
    selected=[]
    busy=None
    resume = {}
    for row in candidates.sort_values(["decision","edge","symbol","tf","side"],
                                    ascending=[True,False,True,True,True]).itertuples():
        if busy is not None and row.decision<busy: continue
        if row.end<=row.decision: raise ValueError("invalid evaluation interval")
        key = (row.market, row.symbol)
        if cooldown and key in resume and row.decision < resume[key]:
            continue
        selected.append(row)
        busy = row.end
        if cooldown and row.r < 0:
            # The loss is known only after close. The busy check above excludes overlap.
            resume[key] = row.end + pd.Timedelta(hours=4)
    return selected


def summarize(selected):
    r=np.asarray([row.r for row in selected],dtype=float)
    if not np.isfinite(r).all(): raise ValueError("invalid outcome")
    if not len(r): return {"n":0,"net_r":0.0,"pf":None,"win_rate_pct":None,
                          "max_dd_pct":None,"stressed_net_r":0.0,
                          "monthly_block_ci95_avg_r":None,"ci_status":"insufficient"}
    stress=np.asarray([EXTRA_COST_PER_LEG*(row.entry+row.exit_px)/row.risk for row in selected])
    if not np.isfinite(stress).all() or np.any(stress<0): raise ValueError("invalid cost")
    eq=np.r_[1.,np.cumprod(np.maximum(0.,1+.005*r))]
    neg=-r[r<0].sum()
    # Calendar-month clusters preserve within-month dependence, but assume
    # exchangeability between observed months; diagnostic, not a guarantee.
    frame=pd.DataFrame({"month":[pd.Timestamp(row.decision).strftime("%Y-%m") for row in selected],"r":r})
    grouped=frame.groupby("month").r.agg(["sum","count"])
    ci=None
    if len(grouped)>=12 and len(r)>=100:
        rng=np.random.default_rng(BOOTSTRAP_SEED)
        idx=rng.integers(0,len(grouped),size=(2000,len(grouped)))
        means=grouped["sum"].to_numpy()[idx].sum(axis=1)/grouped["count"].to_numpy()[idx].sum(axis=1)
        ci=np.quantile(means,[.025,.975]).tolist()
    return {"n":len(r),"net_r":float(r.sum()),"pf":float(r[r>0].sum()/neg) if neg else None,
            "win_rate_pct":float(100*(r>0).mean()),"max_dd_pct":float(100*max(1-eq/np.maximum.accumulate(eq))),
            "stressed_net_r":float((r-stress).sum()),"monthly_block_ci95_avg_r":ci,
            "ci_status":"diagnostic" if ci is not None else "insufficient"}


def run_benchmarks(train, hold):
    """Volume-free challenger on the identical historical split and labels.
    Volume is explicitly ablated before fitting and prediction, not imputed
    from the candidate provider or treated as genuine zero volume.
    """
    robust = hold.copy()
    robust["edge"] = np.nan
    challenger=hold.copy(); challenger["edge"]=np.nan
    for (tf,side),group in train.groupby(["tf","side"]):
        if len(group)<200: continue
        reference = fit(group)
        matching = (hold.tf == tf) & (hold.side == side) & (hold.edge >= MIN_ENTRY_R)
        features = hold.loc[matching, list(FEATURES)].to_numpy(float)
        robust.loc[matching, "edge"] = [
            robust_edge(reference, x, side, edge) or np.nan
            for x, edge in zip(features, hold.loc[matching, "edge"], strict=True)
        ]
        g=group.copy(); g["volume_ratio"]=0.0
        model=fit(g)
        mask=(challenger.tf==tf)&(challenger.side==side)
        x=challenger.loc[mask,list(FEATURES)].copy(); x["volume_ratio"]=0.0
        challenger.loc[mask,"edge"]=model.predict(x)
    return {"status":"exploratory_observed_holdouts","promotion_allowed":False,
            "cost_stress_extra_per_leg":EXTRA_COST_PER_LEG,
            "prior_positive_only":summarize(_replay(hold[np.isfinite(hold.edge) & (hold.edge > 0)])),
            "baseline":summarize(positive_portfolio(hold)),
            "trend_stress_cooldown":summarize(positive_portfolio(robust, cooldown=True)),
            "independent_confluence_portfolio":summarize(positive_portfolio(hold,True)),
            "volume_ablated_portfolio":summarize(positive_portfolio(challenger)),
            "volume_ablated_independent_confluence":summarize(positive_portfolio(challenger,True)),
            "no_trade_baseline":{"n":0,"net_r":0.0}}
