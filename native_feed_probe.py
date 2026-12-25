"""Diagnostic only. No credentials, orders, proxies, production imports or alerts."""
import csv, datetime as dt, hashlib, io, json, math, time, urllib.request, urllib.parse, urllib.error, zipfile
from decimal import Decimal
from pathlib import Path

BASE = "https://fapi.binance.com"
ARCHIVE = "https://data.binance.vision/data/futures/um"
BLOCKED = {401, 403, 418, 429, 451}
SYMBOL = "BTCUSDT"

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None

opener = urllib.request.build_opener(NoRedirect)
def download(url):
    with opener.open(urllib.request.Request(url, headers={"Accept": "*/*"}), timeout=12) as resp:
        data=resp.read(8_000_001)
        if len(data)>8_000_000: raise ValueError("oversize response")
        return data

def rest(path, **params):
    return json.loads(download(BASE+path+"?"+urllib.parse.urlencode(params)))

def status(fn):
    try: return {"status":"pass", **fn()}
    except urllib.error.HTTPError as e:
        return {"status":"blocked" if e.code in BLOCKED else "unavailable","http_status":e.code}
    except Exception as e:
        return {"status":"unavailable","error":type(e).__name__,"reason":str(e)[:120]}

def verified_archive(relative):
    url=ARCHIVE+"/"+relative
    raw=download(url)
    checksum=download(url+".CHECKSUM").decode().split()[0].lower()
    if hashlib.sha256(raw).hexdigest()!=checksum: raise ValueError("archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        files=z.infolist()
        if len(files)!=1 or files[0].file_size>8_000_000: raise ValueError("unexpected archive members")
        return list(csv.reader(io.StringIO(z.read(files[0]).decode("utf-8-sig"))))

def candle_map(rows):
    out={}
    for row in rows:
        if row[0] in ("open_time","openTime"): continue
        t=int(row[0]); v=tuple(Decimal(str(x)) for x in row[1:6])
        if t in out or len(v)!=5 or not all(x.is_finite() for x in v): raise ValueError("invalid candle")
        o,h,l,c,vol=v
        if min(o,h,l,c)<=0 or h<max(o,l,c) or l>min(o,h,c) or vol<0: raise ValueError("inconsistent candle")
        out[t]=v
    return out

def parity(a,b):
    if not a or set(a)!=set(b): raise ValueError("missing or mismatched timestamps")
    if any(a[t]!=b[t] for t in a): raise ValueError("value mismatch")
    return {"matched_rows":len(a)}

def archive_candles(day,tf):
    rows=verified_archive(f"daily/klines/{SYMBOL}/{tf}/{SYMBOL}-{tf}-{day}.zip")
    candles=candle_map(rows)
    step=3600000*(1 if tf=="1h" else 4)
    start=int(dt.datetime.combine(day,dt.time(),dt.timezone.utc).timestamp()*1000)
    if set(candles)!=set(range(start,start+86400000,step)): raise ValueError("daily archive gaps")
    return candles

def latest_candles(tf,now):
    rows=rest("/fapi/v1/klines",symbol=SYMBOL,interval=tf,limit=32)
    step=3600000*(1 if tf=="1h" else 4)
    closed=candle_map([r for r in rows if int(r[6])<now])
    expected=now//step*step-step
    if not closed or max(closed)!=expected or sorted(closed)!=list(range(min(closed),expected+step,step)): raise ValueError("stale/gapped candles")
    return {"closed_rows":len(closed)}

def funding(now):
    rows=rest("/fapi/v1/fundingRate",symbol=SYMBOL,limit=5)
    times=[int(r["fundingTime"]) for r in rows]
    if not rows or times!=sorted(set(times)) or any(r["symbol"]!=SYMBOL or not math.isfinite(float(r["fundingRate"])) for r in rows): raise ValueError("invalid funding")
    if not 0<=now-times[-1]<=12*3600000: raise ValueError("stale funding")
    return {"rows":len(rows)}

def snapshot(path,key,now,extra=()):
    row=rest(path,symbol=SYMBOL)
    if row["symbol"]!=SYMBOL or abs(now-int(row["time"]))>120000 or any(not math.isfinite(float(row[k])) for k in (key,*extra)) or float(row[key])<=0: raise ValueError("invalid/stale snapshot")
    return {"fresh":True}

def websocket_probe():
    import websocket
    streams={"btcusdt@kline_1h","btcusdt@kline_4h","btcusdt@markPrice@1s"}
    url="wss://fstream.binance.com/market/stream?streams="+"/".join(sorted(streams))
    conn=websocket.create_connection(url,timeout=8)
    found=set(); deadline=time.monotonic()+15
    try:
        while time.monotonic()<deadline and found!=streams:
            row=json.loads(conn.recv())
            stream=row.get("stream"); data=row.get("data",{})
            if stream not in streams or data.get("s")!=SYMBOL: continue
            if abs(int(time.time()*1000)-int(data["E"]))>30000: raise ValueError("stale websocket event")
            if "@kline_" in stream:
                if data["k"]["i"]!=stream.split("_")[-1]: raise ValueError("wrong interval")
                if not math.isfinite(float(data["k"]["c"])) or float(data["k"]["c"])<=0: raise ValueError("invalid candle")
            elif not math.isfinite(float(data["p"])) or float(data["p"])<=0 or not math.isfinite(float(data["r"])): raise ValueError("invalid mark/funding")
            found.add(stream)
    finally: conn.close()
    if found!=streams: raise ValueError("missing streams")
    return {"streams":sorted(found)}

def run():
    now=int(time.time()*1000); day=dt.datetime.now(dt.timezone.utc).date()-dt.timedelta(days=2)
    report={"mode":"research_only","archive_date":str(day),"archive":{},"live":{}}
    cached={}
    for tf in ("1h","4h"):
        def check(tf=tf):
            cached[tf]=archive_candles(day,tf)
            return {"rows":len(cached[tf]),"sha256_verified":True}
        report["archive"][tf]=status(check)
    def ping():
        if rest("/fapi/v1/ping")!={}: raise ValueError("unexpected ping response")
        return {}
    live=report["live"]; live["ping"]=status(ping)
    checks=[
        ("candles_1h",lambda:latest_candles("1h",now)),("candles_4h",lambda:latest_candles("4h",now)),
        ("funding",lambda:funding(now)),("mark_price",lambda:snapshot("/fapi/v1/premiumIndex","markPrice",now,("indexPrice","lastFundingRate"))),
        ("open_interest",lambda:snapshot("/fapi/v1/openInterest","openInterest",now)),
    ]
    for tf in ("1h","4h"):
        def compare(tf=tf):
            if tf not in cached: raise ValueError("archive unavailable")
            begin=min(cached[tf]); end=begin+86400000-1
            return parity(cached[tf],candle_map(rest("/fapi/v1/klines",symbol=SYMBOL,interval=tf,startTime=begin,endTime=end,limit=24)))
        checks.append(("archive_parity_"+tf,compare))
    checks.append(("websocket",websocket_probe))
    for name,fn in checks:
        if live["ping"]["status"]!="pass" or any(r["status"]=="blocked" for r in live.values()):
            live[name]={"status":"not_attempted","reason":"live access gate closed; no alternative route"}
        else: live[name]=status(fn)
    report["native_gate_pass"]=all(r["status"]=="pass" for r in live.values()) and all(r["status"]=="pass" for r in report["archive"].values())
    return report

if __name__=="__main__":
    report=run()
    Path("native_feed_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["native_gate_pass"] else 1)
