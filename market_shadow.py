"""Read-only independent market feed probe and shadow predictions; never sends Telegram."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np
from setup_watch import update_for
from market_validation import archive_parity
from market_access import guarded_market_scan, public_status, parity_summary
from data_lake import BinanceVisionDataLake
from market_signals import robust_edge, TF_H, FEATURES, Model, features, entry_action, confluence, telegram_card, RISK_ATR, combined_candidates, PaperSpotPosition, paper_spot_exit

BASE={"spot":"https://data-api.binance.vision","futures":"https://fapi.binance.com"}

def get_public(market,path,params):
    if market!="spot": raise RuntimeError("live futures access disabled in cloud research")
    response=requests.get(BASE[market]+path,params=params,timeout=15,allow_redirects=False)
    public_status(market,response.status_code)
    return response.json()

def closed_bars(market,symbol,tf,now):
    path="/api/v3/klines" if market=="spot" else "/fapi/v1/klines"
    raw=get_public(market,path,{"symbol":symbol,"interval":tf,"limit":160})
    now_ms=int(now.timestamp()*1000); step=TF_H[tf]*3600000
    rows=[r for r in raw if int(r[6])<now_ms]
    if not rows or int(rows[-1][6])!=now_ms//step*step-1: raise RuntimeError(f"{market} {tf}: stale candle")
    return pd.DataFrame([{"timestamp":pd.to_datetime(r[0],unit="ms",utc=True),"open":float(r[1]),"high":float(r[2]),"low":float(r[3]),"close":float(r[4]),"volume":float(r[5])} for r in rows])

def scan(market,symbol,models,now,lake):
    h=closed_bars(market,symbol,"4h",now)
    funding=None
    if market=="futures":
        raw=get_public(market,"/fapi/v1/fundingRate",{"symbol":symbol,"limit":100})
        funding=pd.DataFrame([{"calc_time":pd.to_datetime(r["fundingTime"],unit="ms",utc=True),"last_funding_rate":float(r["fundingRate"])} for r in raw])
    report=[]; candidates=[]; stressed=[]
    for tf in ("1h","4h"):
        b=closed_bars(market,symbol,tf,now) if tf=="1h" else h
        parity=archive_parity(b,lake.load_klines(symbol,tf),tf)
        f=features(b,h,tf,funding,market).iloc[-1]
        x=f[list(FEATURES)].to_numpy(float)
        if not np.isfinite(x).all(): raise RuntimeError(f"{market} {tf}: invalid model input")
        row={"market":market,"symbol":symbol,"tf":tf,"close":float(f.close),"decision":str(f.decision),"predictions":[],"archive_parity":parity}
        for key,m in models.items():
            t,side=key.split(":"); side=int(side)
            if t!=tf: continue
            model = Model(**m)
            edge = float(model.predict(x))
            action=entry_action(market,side,edge)
            candidate={"side":side,"net_r":edge,"eligible":bool(action)}
            if action:
                candidate["trend_stress_edge"] = robust_edge(model, x, side, edge)
                if 0 <= (pd.Timestamp(now)-f.decision).total_seconds() < 3600:
                    candidates.append({"market":market,"symbol":symbol,"side":side,"edge":edge,"tf":tf,"decision":str(f.decision)})
                    if candidate["trend_stress_edge"] is not None:
                        stressed.append(dict(candidates[-1], edge=candidate["trend_stress_edge"]))
                # Shadow reference only, not a filled position or an actionable alert.
                price=float(f.close); stop=price-side*RISK_ATR*float(f.atr_pct)*price
                card,_=telegram_card(market,symbol,action,confluence(tf,side,float(f.htf_gap)),price=price,edge=edge,stop=stop)
                candidate["route_rendered"]=bool(card)
            row["predictions"].append(candidate)
        report.append(row)
    return {"bars":report, "shadow_only_selected":combined_candidates(candidates),
            "stress_watchlist_before_cooldown":combined_candidates(stressed),
            "promotion_allowed":False}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--report",type=Path,default=Path("market_research.json"));p.add_argument("--output",type=Path,default=Path("market_shadow.json")); p.add_argument("--paper-positions",type=Path,help="Optional explicit paper-fill JSON array; never actual balances"); p.add_argument("--lake-dir",type=Path,default=Path("data_lake")); p.add_argument("--symbols",nargs="+",default=["BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","BNBUSDT"]); args=p.parse_args()
    research=json.loads(args.report.read_text()); result={}
    for market in BASE:
        if market=="futures":
            result[market]=guarded_market_scan(market,args.symbols,lambda _: None)
            continue
        try:
            frozen=research["markets"][market]["frozen"]
            models=frozen["models"]
            required={f"{tf}:{side}" for tf in ("1h","4h") for side in ((1,) if market=="spot" else (1,-1))}
            if set(models)!=required: raise RuntimeError("incomplete frozen models")
            lake=BinanceVisionDataLake(lake_dir=args.lake_dir,symbols=args.symbols,market=market)
            now=datetime.now(timezone.utc)
            result[market]=guarded_market_scan(market,args.symbols,lambda symbol:scan(market,symbol,models,now,lake))
            result[market]["model_sha256"]=frozen["model_sha256"]
        except Exception as e:
            result[market]={"status":"unavailable","reason":str(e)[:200]}
    if args.paper_positions:
        exits=[]
        for payload in json.loads(args.paper_positions.read_text()):
            try:
                pos=PaperSpotPosition(**payload)
                b=closed_bars("spot",pos.symbol,"1h",datetime.now(timezone.utc))
                event=paper_spot_exit(pos,b)
                if event:
                    telegram_card("spot",pos.symbol,"SELL","1h",price=event["price"],position_id=pos.position_id,reason=event["reason"])
                    exits.append(event)
                else:
                    # Review a paper BUY independently of live model availability.
                    record = dict(market="spot", sym=pos.symbol, dir="BUY", status="OPEN",
                                  entry=pos.entry, sl=pos.stop, filled=True, watch_enabled=True,
                                  filled_at=pd.Timestamp(pos.filled_at).timestamp(),
                                  sent_at=pd.Timestamp(pos.filled_at).timestamp())
                    cache = {(pos.symbol,"1h"):b}
                    review = update_for(record, cache, datetime.now(timezone.utc).timestamp())
                    if review:
                        exits.append({"position_id":pos.position_id,"action":"REVIEW",
                                      "reason":"momentum_weakening","preview":review[2]})
            except Exception as e:
                exits.append({"status":"unavailable","reason":str(e)[:200]})
        # Exit previews run independently of either model or new-entry gates.
        result["paper_exits"]={"status":"ok" if all(x.get("status")!="unavailable" for x in exits) else "unavailable","bars":exits}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    args.output.with_name("market_shadow_summary.json").write_text(json.dumps(parity_summary(result),indent=2)+"\n")
    # Never print candidate prices or signals in CI logs.
    print(json.dumps({m:{k:v for k,v in r.items() if k!="bars"} for m,r in result.items()}))
    if any(r["status"]!="ok" for r in result.values()): raise SystemExit(1)

if __name__=="__main__": main()
