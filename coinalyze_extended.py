"""Bounded independent provider research, no production/model/alerts.
Coinalyze API: https://api.coinalyze.net/v1/doc/
Binance Vision: https://github.com/binance/binance-public-data
CC BY-NC-SA 4.0 subject to Vision terms. Aggregate diagnostics only.
"""
import csv, io, math, hashlib, json, os, zipfile
from datetime import datetime, timezone, timedelta
from coinalyze_probe import API, PAIRS, Denied, get, finite, stamp, select_markets, history_by_symbol, compare

BASE = "https://data.binance.vision/data/futures/um/monthly/"
# Predeclare exact calendar window before fetching; no cherry-picking.
START=int(datetime(2026,11,1,tzinfo=timezone.utc).timestamp())
END=int(datetime(2026,12,1,tzinfo=timezone.utc).timestamp())
MONTH="2026-11"


def read_archive(kind, pair, tf=None):
    folder=f"{kind}/{pair}"+(f"/{tf}" if tf else "")
    name=f"{pair}-"+(f"{tf}-" if tf else f"{kind}-")+f"{MONTH}.zip"
    url=f"{BASE}{folder}/{name}"
    raw=get(url); digest=get(url+".CHECKSUM").decode().split()[0]
    if hashlib.sha256(raw).hexdigest()!=digest.lower(): raise ValueError("checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.endswith(".csv")]
        if len(names)!=1: raise ValueError("unexpected archive members")
        if z.getinfo(names[0]).file_size>20_000_000: raise ValueError("oversized archive")
        with z.open(names[0]) as f:
            return list(csv.reader(io.TextIOWrapper(f,encoding="utf-8")))


def full_bars(rows,step,archive=False,ohlcv=True):
    out={}
    for r in rows:
        if archive:
            if not r[0].isdigit(): continue
            t=stamp(int(r[0])); vals=tuple(finite(v) for v in r[1:6 if ohlcv else 5])
        else:
            t=stamp(r["t"]); vals=tuple(finite(r[k]) for k in ("o","h","l","c","v") if ohlcv or k!="v")
        if not START<=t<END: continue
        if t in out or t%step or len(vals)!=(5 if ohlcv else 4):
            raise ValueError("duplicate or malformed")
        o,h,l,c=vals[:4]
        if not l<=min(o,c)<=max(o,c)<=h or (ohlcv and (l<=0 or vals[4]<0)):
            raise ValueError("invalid OHLCV")
        out[t]=vals
    if set(out)!=set(range(START,END,step)): raise ValueError("incomplete calendar window")
    return out


def funding_native(rows):
    if not rows: raise ValueError("empty funding archive")
    head=[x.strip().lower() for x in rows[0]]
    if not all(k in head for k in ("calc_time","funding_interval_hours","last_funding_rate")):
        raise ValueError("unknown funding schema")
    out={}
    for r in rows[1:]:
        t=stamp(int(r[head.index("calc_time")]))
        interval=finite(r[head.index("funding_interval_hours")])
        rate=finite(r[head.index("last_funding_rate")])
        if START<=t<END:
            if t in out or interval<=0: raise ValueError("invalid funding")
            out[t]=(interval,rate)
    if len(out)<30: raise ValueError("insufficient settlement sample")
    return out


def funding_hypotheses(live, settled):
    # These are exploratory mappings, NOT an assertion of actual API semantics.
    # Compare previous-hour close and settlement-hour open with both common scales.
    result={}
    for name,shift,ix in (("previous_hour_close",-3600,3),("settlement_hour_open",0,0)):
        for scale in (1,0.01):
            pairs=[]
            for t,(interval,rate) in settled.items():
                t0=t//3600*3600+shift
                if t0 in live: pairs.append((live[t0][ix]*scale,rate))
            errors=[abs(a-b)*10000 for a,b in pairs]
            result[f"{name}_scale_{scale}"]={"compared":len(pairs),
                "exact_at_1e-8":sum(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8) for a,b in pairs),
                "median_abs_bps":round(sorted(errors)[len(errors)//2],6) if errors else None,
                "max_abs_bps":round(max(errors),6) if errors else None}
    return {"native_settlements":len(settled),"interval_hours":sorted(set(i for i,_ in settled.values())),
            "hypotheses":result,"semantics_approved":False}


def mark_basis(trade,mark):
    # Official archived mark close is distinct from execution/trade close.
    deviations=sorted(abs(trade[t][3]-mark[t][3])/mark[t][3]*10000
                      for t in trade.keys() & mark.keys() if mark[t][3]>0)
    if len(deviations)!=len(trade): raise ValueError("mark coverage incomplete")
    return {"rows":len(deviations),"max_abs_basis_bps":round(max(deviations),6),
            "p95_abs_basis_bps":round(deviations[math.ceil(.95*len(deviations))-1],6),
            "nonzero_basis":sum(v>1e-8 for v in deviations),"live_mark_available":False}


def main():
    key=os.environ.get("COINALYZE_API_KEY")
    out={"status":"research_only","production_allowed":False,"window":MONTH,
         "source":"Coinalyze; https://coinalyze.net/","archive":"Binance Vision; https://github.com/binance/binance-public-data",
         "license":"CC BY-NC-SA 4.0 subject to Binance Vision terms; Coinalyze ML rights unverified","checks":{}}
    if not key: out["status"]="missing_secret"; return out
    try:
        pairs=select_markets(get(API+"exchanges",key=key),get(API+"future-markets",key=key))
        if set(pairs)!=set(PAIRS): raise ValueError("identity mismatch")
        symbols=list(pairs.values())
        params={"symbols":",".join(symbols),"from":START,"to":END-1}
        for tf,step,interval in (() if os.environ.get("FUNDING_ONLY")=="1" else (("1h",3600,"1hour"),("4h",14400,"4hour"))):
            hist=history_by_symbol(get(API+"ohlcv-history",params|{"interval":interval},key),symbols)
            group=out["checks"][tf]={}
            for pair,s in pairs.items():
                try:
                    live=full_bars(hist[s],step)
                    native=full_bars(read_archive("klines",pair,tf),step,archive=True)
                    group[pair]={"ohlcv":compare(live,native)}
                    if tf=="1h":
                        mark=full_bars(read_archive("markPriceKlines",pair,tf),step,archive=True,ohlcv=False)
                        group[pair]["historical_mark"]=mark_basis(native,mark)
                except Denied: raise
                except Exception as e: group.setdefault(pair,{})["error"]=type(e).__name__
        hist=history_by_symbol(get(API+"funding-rate-history",params|{"interval":"1hour"},key),symbols)
        group=out["checks"]["funding"]={}
        for pair,s in pairs.items():
            try:
                live=full_bars(hist[s],3600,ohlcv=False)
                group[pair]=funding_hypotheses(live,funding_native(read_archive("fundingRate",pair)))
            except Denied: raise
            except Exception as e: group[pair]={"error":type(e).__name__}
    except Denied as e: out["status"]="access_denied_stop"; out["http"]=str(e)
    except Exception as e: out["status"]="unverified"; out["error"]=type(e).__name__
    return out


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
