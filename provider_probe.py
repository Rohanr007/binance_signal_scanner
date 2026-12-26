"""One-shot public-data research. No credentials, orders, alerts or production imports."""
import csv
import hashlib
import io
import json
import math
import time
import zipfile
from datetime import datetime, timezone, timedelta
from urllib.parse import urlparse
import requests

DENIED = {401,403,418,429,451}
CM = "https://community-api.coinmetrics.io/v4/timeseries/"
KR = "https://futures.kraken.com"
SYMBOLS = ("BTCUSDT","ETHUSDT","SOLUSDT","XRPUSDT","BNBUSDT")
KRAKEN = ("PF_XBTUSD","PF_ETHUSD","PF_SOLUSD","PF_XRPUSD")
class StopProvider(Exception): pass

def get(url, params=None, raw=False):
    r=requests.get(url,params=params,timeout=15,allow_redirects=False)
    if r.status_code in DENIED: raise StopProvider(f"HTTP {r.status_code}")
    if r.status_code!=200: raise RuntimeError(f"HTTP {r.status_code}")
    return r.content if raw else r.json()

def utc(value):
    if isinstance(value,(int,float)): return datetime.fromtimestamp(value/1000,timezone.utc)
    return datetime.fromisoformat(value.replace("Z","+00:00"))

def num(x,positive=False):
    v=float(x)
    if not math.isfinite(v) or (positive and v<=0): raise ValueError("invalid value")
    return v

def candles(rows,step,now,field,keys):
    closed={}
    for r in rows:
        t=int(utc(r[field]).timestamp())
        if t+step>now.timestamp(): continue
        o,h,l,c,v=[num(r[k],k!=keys[-1]) for k in keys]
        if t%step or not (l<=o<=h and l<=c<=h) or v<0 or t in closed: raise ValueError("invalid candle")
        closed[t]=(o,h,l,c,v)
    ts=sorted(closed)
    expected=int(now.timestamp())//step*step-step
    if len(ts)<3 or ts[-1]!=expected or any(b-a!=step for a,b in zip(ts,ts[1:])): raise ValueError("stale/gapped candles")
    return closed

def parity(rows,symbol,tf,now):
    day=(now-timedelta(days=1)).date().isoformat()
    f=f"{symbol}-{tf}-{day}.zip"
    u=f"https://data.binance.vision/data/futures/um/daily/klines/{symbol}/{tf}/{f}"
    try:
        raw=get(u,raw=True); digest=get(u+".CHECKSUM",raw=True).decode().split()[0]
        if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError("checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            archive={}
            for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))):
                if not r[0].isdigit(): continue
                archive[int(r[0])//1000]=tuple(float(x) for x in r[1:6])
        overlap=rows.keys() & archive.keys()
        equal=sum(all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(rows[t],archive[t])) for t in overlap)
        return {"status":"pass" if len(overlap)>=3 and equal==len(overlap) else "unverified_or_mismatch","overlap":len(overlap),"matching":equal}
    except StopProvider: raise
    except Exception as e: return {"status":"unavailable","error":str(e)[:80]}

def cm(now):
    out={"venue":"binance-usdm","source":"coin_metrics_community","production_allowed":False,"websocket":"not_in_free_tier","checks":{}}
    for s in SYMBOLS:
        market=f"binance-{s}-future"
        for name,endpoint,params in [
            ("1h","market-candles",{"frequency":"1h"}),
            ("4h","market-candles",{"frequency":"4h"}),
            ("funding","market-funding-rates",{}),
            ("open_interest","market-openinterest",{}),
            ("mark","market-contract-prices",{})]:
            k=f"{s}:{name}"
            try:
                rows=get(CM+endpoint,{"markets":market,"start_time":(now-timedelta(hours=23)).isoformat(),"page_size":100,"paging_from":"end","limit_per_market":30,**params})["data"]
                if not rows or any(r.get("market")!=market for r in rows): raise ValueError("empty or wrong market")
                if name in ("1h","4h"):
                    b=candles(rows,3600 if name=="1h" else 14400,now,"time",("price_open","price_high","price_low","price_close","volume"))
                    out["checks"][k]={"status":"pass","rows":len(b),"archive":parity(b,s,name,now)}
                else:
                    field={"funding":"rate","open_interest":"contract_count","mark":"mark_price"}[name]
                    latest=max(rows,key=lambda r:utc(r["time"]))
                    # Provider schemas and unit semantics must be confirmed before integration.
                    num(latest[field],name=="mark")
                    age=(now-utc(latest["time"])).total_seconds()
                    if age < -60 or age > (12*3600 if name=="funding" else 600): raise ValueError("stale observation")
                    out["checks"][k]={"status":"pass","rows":len(rows),"age_seconds":round(age)}
            except StopProvider as e:
                out["checks"][k]={"status":"blocked","error":str(e)}; return out
            except Exception as e: out["checks"][k]={"status":"unverified","error":str(e)[:80]}
            time.sleep(.8)
    return out

def kraken(now):
    out={"venue":"kraken_derivatives","production_allowed":False,"archive_parity":"not_verified","checks":{}}
    for s in KRAKEN:
        try:
            for tf,step in [("1h",3600),("4h",14400)]:
                b=get(f"{KR}/api/charts/v1/trade/{s}/{tf}",{"from":int(now.timestamp())-step*32,"to":int(now.timestamp())})["candles"]
                b=candles(b,step,now,"time",("open","high","low","close","volume"))
                out["checks"][f"{s}:{tf}"]={"status":"pass","rows":len(b)}
            t=get(f"{KR}/derivatives/api/v3/tickers/{s}")
            tick=t["ticker"]
            if tick["symbol"].upper()!=s or tick["tag"]!="perpetual" or tick["suspended"]: raise ValueError("wrong or suspended contract")
            if abs((now-utc(t["serverTime"])).total_seconds())>120: raise ValueError("stale ticker")
            for field in ("markPrice","openInterest","fundingRate"): num(tick[field],field=="markPrice")
            out["checks"][f"{s}:ticker"]={"status":"pass"}
            f=get(f"{KR}/derivatives/api/v3/historicalfundingrates",{"symbol":s})
            rates=f["rates"]
            latest=max(rates,key=lambda r:utc(r["timestamp"]))
            num(latest["relativeFundingRate"])
            if abs((now-utc(latest["timestamp"])).total_seconds())>7200: raise ValueError("stale funding history")
            out["checks"][f"{s}:funding"]={"status":"pass","rows":len(rates)}
        except StopProvider as e:
            out["checks"][s]={"status":"blocked","error":str(e)}; return out
        except Exception as e: out["checks"][s]={"status":"unverified","error":str(e)[:80]}
    # Bounded reconnect test; no trading or account channels.
    import websocket
    sessions=[]
    for _ in range(2):
        ws=None
        try:
            ws=websocket.create_connection("wss://futures.kraken.com/ws/v1",timeout=5)
            ws.send(json.dumps({"event":"subscribe","feed":"ticker","product_ids":list(KRAKEN)}))
            seen={s:0 for s in KRAKEN}; end=time.monotonic()+20
            while time.monotonic()<end:
                msg=json.loads(ws.recv())
                if msg.get("event")=="subscribed_failed": raise StopProvider("subscription denied")
                s=msg.get("product_id")
                if s in seen and abs(time.time()-float(msg["time"])/1000)<30:
                    num(msg["markPrice"],True);num(msg["openInterest"]);seen[s]+=1
                if min(seen.values())>=2: break
            sessions.append({"status":"pass" if min(seen.values())>=2 else "unverified","counts":seen})
        except Exception as e:
            sessions.append({"status":"unverified","error":type(e).__name__})
            break
        finally:
            if ws: ws.close()
    out["websocket_sessions"]=sessions
    return out

if __name__=="__main__":
    now=datetime.now(timezone.utc)
    result={"research_only":True,"checked_at":now.isoformat()}
    for name,fn in [("coin_metrics",cm),("kraken",kraken)]:
        try: result[name]=fn(now)
        except Exception as e: result[name]={"status":"unverified","error":type(e).__name__}
    print(json.dumps(result,indent=2,allow_nan=False))
