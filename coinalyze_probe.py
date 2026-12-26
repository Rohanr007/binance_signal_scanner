"""One-shot read-only connectivity/quality research; no training, storage or alerts.
Source: https://api.coinalyze.net/v1/doc/ (free authenticated market-data API).
Only aggregate validation results are emitted. No credentials in URLs/logs.
"""
import csv, io, json, hashlib, math, os, time, zipfile
from datetime import datetime, timezone, timedelta
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError

API = "https://api.coinalyze.net/v1/"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/klines/"
PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
STOP = {401,403,418,429,451}


class Denied(Exception): pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None


OPENER = build_opener(NoRedirect)
def get(url, params=None, key=None):
    headers = {"Accept":"application/json" if key else "*/*", "User-Agent":"market-data-research/1.0"}
    if key:
        if not url.startswith(API): raise ValueError("invalid destination")
        headers["api_key"] = key
    try:
        with OPENER.open(Request(url + ("?"+urlencode(params) if params else ""),headers=headers),timeout=15) as r:
            payload=r.read(12_000_001)
            if len(payload)>12_000_000: raise ValueError("oversized payload")
            if key: return json.loads(payload)
            return payload
    except HTTPError as e:
        if e.code in STOP: raise Denied(f"HTTP {e.code}") from None
        raise RuntimeError(f"HTTP {e.code}") from None


def finite(v):
    if isinstance(v,bool): raise ValueError("invalid number")
    v=float(v)
    if not math.isfinite(v): raise ValueError("nonfinite")
    return v


def stamp(x):
    if type(x) is not int: raise ValueError("invalid timestamp")
    if 10**12 <= x < 10**13: return x//1000
    if 10**9 <= x < 10**10: return x
    raise ValueError("invalid timestamp")


def select_markets(exchanges, markets):
    codes=[e["code"] for e in exchanges if e["name"].strip().lower()=="binance"]
    if len(codes)!=1: raise ValueError("Binance identity unverified")
    out={}
    for pair in PAIRS:
        matches=[m for m in markets if m["exchange"]==codes[0]
            and m["symbol_on_exchange"]==pair and m["is_perpetual"] is True
            and m["quote_asset"]=="USDT" and m["base_asset"]==pair[:-4]
            and m["margined"]=="STABLE" and m["has_ohlcv_data"] is True]
        if len(matches)==1: out[pair]=matches[0]["symbol"]
    if len(set(out.values()))!=len(out): raise ValueError("duplicate provider symbol")
    return out


def history_by_symbol(payload, expected):
    out={}
    for x in payload:
        s=x["symbol"]
        if s not in expected or s in out: raise ValueError("unexpected or duplicate symbol")
        out[s]=x["history"]
    return out


def bars(rows, step, now, ohlcv=True, positive=False):
    result={}
    for r in rows:
        t=stamp(r["t"])
        if t+step>now: continue
        if t%step or t in result: raise ValueError("misaligned/duplicate")
        vs=tuple(finite(r[k]) for k in ("o","h","l","c","v") if k!="v" or ohlcv)
        o,h,l,c=vs[:4]
        if not(l<=o<=h and l<=c<=h) or (ohlcv and (l<=0 or vs[4]<0)) or (positive and l<0):
            raise ValueError("invalid range")
        result[t]=vs
    zz=sorted(result)
    if len(zz)<24 or zz[-1]!=now//step*step-step or any(b-a!=step for a,b in zip(zz,zz[1:])):
        raise ValueError("stale/gapped/insufficient closed bars")
    return result


def archive_day(pair,tf,day):
    name=f"{pair}-{tf}-{day}.zip"
    url=f"{ARCHIVE}{pair}/{tf}/{name}"
    data=get(url); digest=get(url+".CHECKSUM").decode().split()[0]
    if hashlib.sha256(data).hexdigest()!=digest.lower(): raise ValueError("archive checksum mismatch")
    rows={}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        entries=[x for x in z.namelist() if x.endswith(".csv")]
        if len(entries)!=1: raise ValueError("unexpected archive members")
        for r in csv.reader(io.TextIOWrapper(z.open(entries[0]),encoding="utf-8")):
            if not r[0].isdigit(): continue
            t=stamp(int(r[0]))
            if t in rows: raise ValueError("archive duplicate")
            rows[t]=tuple(finite(x) for x in r[1:6])
    return rows


def compare(live, archive):
    overlap=sorted(live.keys() & archive.keys())
    prices=sum(all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(live[t][:4],archive[t][:4])) for t in overlap)
    volume=sum(math.isclose(live[t][4],archive[t][4],rel_tol=1e-8,abs_tol=1e-9) for t in overlap)
    errors={}
    for i,name in enumerate(("open","high","low","close","base_volume")):
        bps=sorted(10000*abs(live[t][i]-archive[t][i])/abs(archive[t][i])
                   for t in overlap if archive[t][i]!=0)
        errors[name]={"max_bps":round(bps[-1],6) if bps else None,
                     "p95_bps":round(bps[math.ceil(.95*len(bps))-1],6) if bps else None,
                     "over_1bp":sum(v>1 for v in bps),"over_10bps":sum(v>10 for v in bps),
                     "zero_reference":len(overlap)-len(bps)}
    return {"overlap":len(overlap),"price_match":prices,"base_volume_match":volume,
            "errors":errors,
            "status":"pass" if len(overlap)>=24 and prices==volume==len(overlap) else "unverified_or_mismatch"}


def snapshot(payload, expected, now, max_age, nonnegative=False):
    result={}
    for r in payload:
        s=r["symbol"]
        if s not in expected or s in result: raise ValueError("unexpected/duplicate symbol")
        v=finite(r["value"]); age=now-stamp(r["update"])
        result[s]={"status":"pass" if 0<=age<=max_age and (not nonnegative or v>=0) else "stale_or_invalid",
                   "age_seconds":age}
    return result


def main():
    key=os.environ.get("COINALYZE_API_KEY")
    result={"source":"Coinalyze (coinalyze.net)","research_only":True,"production_allowed":False,
            "mark_price":"not_documented","websocket":"not_documented","funding_units":"not_verified",
            "ml_license":"not_verified","checks":{}}
    if not key:
        result["status"]="missing_secret"; return result
    now=int(time.time())
    result["checked_at"]=datetime.fromtimestamp(now,timezone.utc).isoformat()
    try:
        exchanges=get(API+"exchanges",key=key)
        markets=get(API+"future-markets",key=key)
        pairs=select_markets(exchanges,markets)
        result["market_identity"]={"matched":list(pairs),"expected":list(PAIRS)}
        if len(pairs)!=len(PAIRS): return result
        symbols=list(pairs.values())
        params={"symbols":",".join(symbols)}
        for endpoint,limit,nonnegative in [("funding-rate",12*3600,False),("predicted-funding-rate",600,False),("open-interest",600,True)]:
            try:
                result["checks"][endpoint]=snapshot(get(API+endpoint,params,key),symbols,int(time.time()),limit,nonnegative)
            except Denied: raise
            except Exception as e: result["checks"][endpoint]={"status":"unverified","error":type(e).__name__}
        for endpoint,tf,step in [("ohlcv-history","1h",3600),("ohlcv-history","4h",14400),
                                  ("funding-rate-history","1h",3600),("open-interest-history","1h",3600)]:
            name=f"{endpoint}:{tf}"
            try:
                histories=history_by_symbol(get(API+endpoint,params|{"interval":"1hour" if tf=="1h" else "4hour",
                    "from":now-8*86400,"to":now},key),symbols)
            except Denied: raise
            except Exception as e:
                result["checks"][name]={"status":"unverified","error":type(e).__name__}; continue
            out=result["checks"][name]={}
            for pair,s in pairs.items():
                try:
                    live=bars(histories[s],step,now,endpoint=="ohlcv-history",endpoint=="open-interest-history")
                    out[pair]={"status":"pass","closed_rows":len(live),"last_closed_open":max(live)}
                    if endpoint=="ohlcv-history":
                        archive={}
                        for d in range(2,7):
                            day=(datetime.fromtimestamp(now,timezone.utc)-timedelta(days=d)).date().isoformat()
                            archive.update(archive_day(pair,tf,day))
                        out[pair]["archive"]=compare(live,archive)
                except Denied: raise
                except Exception as e:
                    out[pair]={"status":"unverified","error":type(e).__name__}
    except Denied as e: result["status"]="access_denied_stop"; result["http"]=str(e)
    except Exception as e: result["status"]="unverified"; result["error"]=type(e).__name__
    return result


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
