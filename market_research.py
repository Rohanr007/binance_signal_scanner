"""Run separate market models and chronological holdout. Never sends or deploys."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from entry_policy import MIN_ENTRY_R
from market_validation import drift
from market_rotation import compare
from market_challenger import studies
from market_benchmark import run_benchmarks
from market_access import research_summary
from data_lake import BinanceVisionDataLake
from market_signals import FEATURES, COSTS, features, outcomes, fit, confluence, entry_action, spot_exit, event_id, telegram_card

def report_metrics(rows):
    if not len(rows): return {"n":0,"net_r":0,"avg_r":None,"pf":None,"win_rate_pct":None,"max_dd_pct":None}
    r=np.asarray([v.r for v in rows],float)
    # One position per market portfolio; 0.5% of equity per R; no leverage claims.
    eq=np.r_[1.,np.cumprod(np.maximum(0.,1.+.005*r))]
    dd=1-eq/np.maximum.accumulate(eq)
    neg=-r[r<0].sum()
    return {"n":len(r),"net_r":float(r.sum()),"avg_r":float(r.mean()),"pf":float(r[r>0].sum()/neg) if neg else None,
            "win_rate_pct":float((r>0).mean()*100),"max_dd_pct":float(dd.max()*100),
            "sharpe_per_trade":float(r.mean()/r.std()) if r.std()>0 else None}

def evaluate(rows, cutoff, *, pools=None):
    train=rows[rows.end<cutoff]; hold=rows[rows.decision>=cutoff].copy()
    models={}; drift_reports={}
    hold["edge"]=np.nan
    for (tf,side),r in train.groupby(["tf","side"]):
        if len(r)<200: continue
        model=fit(r); models[f"{tf}:{side}"]=asdict(model)
        mask=(hold.tf==tf)&(hold.side==side)
        hold.loc[mask,"edge"]=model.predict(hold.loc[mask,list(FEATURES)])
        drift_reports[f"{tf}:{side}"]=drift(r,hold.loc[mask],model)
    if pools is not None:
        pools.append(hold[["market","symbol","tf","decision","side","edge","entry",
                           "stop","end","exit_px","risk","r","reason"]].copy())
    eligible=hold[np.isfinite(hold.edge)&(hold.edge >= MIN_ENTRY_R)]
    # Chronological portfolio: one open position, select strongest causal prediction at same bar.
    aligned=eligible.groupby(["symbol","decision","side"]).tf.nunique()
    picked=[]; busy=None
    for row in eligible.sort_values(["decision","edge","symbol","tf"],ascending=[True,False,True,True]).itertuples():
        if busy is not None and row.decision<busy: continue
        picked.append(row); busy=row.end
    events={}
    for row in picked:
        action=entry_action(row.market,row.side,row.edge)
        key=event_id(row.market,row.symbol,action,row.tf,str(row.decision))
        telegram_card(row.market,row.symbol,action,row.tf,price=row.entry,edge=row.edge,stop=row.stop)
        events[action]=events.get(action,0)+1
        if row.market=="spot":
            action=spot_exit(open_signal=True,stop_hit=row.reason=="protective_stop",expired=row.reason=="time_exit")
            event_id("spot",row.symbol,action,row.tf,str(row.end),position_id=key)
            telegram_card("spot",row.symbol,action,row.tf,price=row.exit_px,position_id=key,reason=row.reason)
            events[action]=events.get(action,0)+1
    return {"min_entry_r":MIN_ENTRY_R,"benchmarks":run_benchmarks(train,hold),"routed_replay_events":events,"training_rows":len(train),"holdout_rows":len(hold),"eligible_rows":len(eligible),"models":models,"drift":drift_reports,
        "portfolio":report_metrics(picked),
        "by_tf":{tf:report_metrics([row for row in picked if row.tf==tf]) for tf in ("1h","4h")},
        "independent_1h_4h_confirmed":report_metrics([row for row in picked if aligned.get((row.symbol,row.decision,row.side),0)==2]),
        "by_side":{str(side):report_metrics([row for row in picked if row.side==side]) for side in (-1,1)},
        "1h_4h_trend_aligned":report_metrics([row for row in picked if confluence(row.tf,row.side,row.htf_gap)=="1H+4H trend"]),
        "first_decision":str(hold.decision.min()),"last_decision":str(hold.decision.max())}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--lake-dir",type=Path,default=Path("data_lake")); p.add_argument("--symbols",nargs="+",default=["BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","BNBUSDT"]); p.add_argument("--output",type=Path,default=Path("market_research.json")); p.add_argument("--freeze-cutoff", default="2026-12-26T00:00:00Z"); args=p.parse_args()
    result={"status":"research_only","cost_assumptions":COSTS,"markets":{}}
    pools = {"spot": [], "futures": []}
    for market in ("spot","futures"):
        lake=BinanceVisionDataLake(lake_dir=args.lake_dir,symbols=args.symbols,market=market)
        records=[]; coverage={}
        for symbol in args.symbols:
            h=lake.load_klines(symbol,"4h"); funding=lake.load_funding(symbol) if market=="futures" else None
            if h is None: continue
            for tf in ("1h","4h"):
                b=lake.load_klines(symbol,tf)
                if b is None: continue
                f=features(b,h,tf,funding,market)
                out=outcomes(f,tf,market,funding,symbol)
                coverage[f"{symbol}:{tf}"]={"bars":len(b),"labels":len(out),"from":str(b.timestamp.min()),"to":str(b.timestamp.max())}
                if not out.empty: records.append(out)
        if not records: raise RuntimeError(f"No usable {market} data")
        rows=pd.concat(records,ignore_index=True)
        rows=rows[rows.decision>=pd.Timestamp("2021-12-01T00:00:00Z")].copy()
        diagnostics = studies(rows, market)
        print("Challengers", market, json.dumps(diagnostics, allow_nan=False), flush=True)
        result.setdefault("challengers", {})[market] = diagnostics
        start,end=rows.decision.min(),rows.decision.max()
        # Fixed chronological partitions; no holdout parameter selection.
        folds=[]
        for frac in (.60,.80):
            cutoff=start+(end-start)*frac
            # Bound first fold to next split, preventing repeated holdout periods.
            upper=start+(end-start)*.80 if frac==.60 else end+pd.Timedelta(seconds=1)
            folds.append({"cutoff":str(cutoff),**evaluate(rows[(rows.decision<upper)&(rows.end<=upper)],cutoff,pools=pools[market])})
        freeze=pd.Timestamp(args.freeze_cutoff)
        frozen=evaluate(rows,freeze)
        frozen["cutoff"]=str(freeze)
        frozen["model_sha256"]=hashlib.sha256(json.dumps(frozen["models"],sort_keys=True,allow_nan=False).encode()).hexdigest()
        required={f"{tf}:{side}" for tf in ("1h","4h") for side in ((1,) if market=="spot" else (1,-1))}
        gate=all(set(f["models"])==required and f["portfolio"]["n"]>=100
                 and f["portfolio"]["net_r"]>0 and (f["portfolio"]["pf"] or 0)>1
                 and all(v["pass"] for v in f["drift"].values())
                 and all(f["by_side"][str(side)]["n"]>=30 and f["by_side"][str(side)]["net_r"]>0
                         for side in ((1,) if market=="spot" else (1,-1)))
                 for f in folds)
        result["markets"][market]={"coverage":coverage,"folds":folds,"frozen":frozen,
                                   "historical_gate_pass":gate,
                                   "promotion_allowed":False}
        for i,fold in enumerate(folds):
            print(market,"fold",i+1,json.dumps({k:v for k,v in fold.items() if k!="models"},allow_nan=False),flush=True)
    result["rotation"] = [compare(s, f) for s, f in zip(pools["spot"], pools["futures"], strict=True)]
    print("Rotation diagnostics", json.dumps(result["rotation"], allow_nan=False), flush=True)
    args.output.with_name("challenger_metrics.json").write_text(
        json.dumps(result["challengers"], indent=2, allow_nan=False)+"\n")
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    args.output.with_name("market_research_summary.json").write_text(json.dumps(research_summary(result),indent=2,allow_nan=False)+"\n")
if __name__=="__main__": main()
