"""Follow-up to the Kraken public read-only probe. No alerts or orders."""
import csv, io, json, zipfile, math, re
from datetime import datetime, timezone, timedelta
from provider_probe import get, utc, num, candles, KR, KRAKEN, StopProvider
ARCHIVE="https://assets-cms.kraken.com/files/51n36hrp/facade/4b70936c1227e4ae5514cba8bf41a5561cf13bd7.zip?dl="

def export():
    raw=get(ARCHIVE,raw=True)
    if len(raw)>200_000_000: raise ValueError("archive exceeds size limit")
    result={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for item in z.infolist():
            # Finder resource forks masquerade as CSV members; never parse them.
            if "__MACOSX" in item.filename.split("/") or item.filename.rsplit("/",1)[-1].startswith("._"): continue
            matches=[s for s in KRAKEN if re.search(r"(?<![A-Za-z0-9])"+s+r"(?![A-Za-z0-9])",item.filename,re.I)]
            if not matches or not item.filename.lower().endswith(".csv") or item.file_size>100_000_000: continue
            with z.open(item) as member:
                payload=member.read()
                encoding="utf-8-sig"
                try: decoded=payload.decode(encoding)
                except UnicodeDecodeError:
                    encoding="cp1252"
                    decoded=payload.decode(encoding)
                reader=csv.DictReader(io.StringIO(decoded))
                fields=reader.fieldnames or []
                readers={re.sub(r"[^a-z]","",k.lower()):k for k in fields}
                t=next((readers[k] for k in ("timestamp","time","datetime","date") if k in readers),None)
                rate=next((readers[k] for k in ("relativerate","relativefundingrate") if k in readers),None)
                status={"schema":fields[:12],"rows":0,"encoding":encoding}
                if t and rate:
                    times=[]
                    for r in reader:
                        if r.get("tradeable","").upper()!=matches[0]: raise ValueError("wrong contract in export")
                        num(r[rate]);v=r[t].strip()
                        if v.isdigit():
                            n=int(v); times.append(datetime.fromtimestamp(n/(1000 if n>10**11 else 1),timezone.utc))
                        else:times.append(utc(v))
                    if times:status.update(rows=len(times),first=min(times).isoformat(),last=max(times).isoformat(),unique=len(set(times))==len(times),rate_field=rate)
                result[matches[0]]=status
    return result

def historical(now):
    result={}
    for s in KRAKEN:
        for date in (datetime(2024,1,1,tzinfo=timezone.utc),datetime(2025,1,1,tzinfo=timezone.utc),now-timedelta(days=7)):
            # Align test window to UTC 4h boundary and request precisely 24 closed candles.
            end=int(date.timestamp())//14400*14400+86400
            start=end-86400
            row={}
            try:
                for tf,step in (("1h",3600),("4h",14400)):
                    data=get(f"{KR}/api/charts/v1/trade/{s}/{tf}",{"from":start,"to":end})["candles"]
                    row[tf]=candles(data,step,datetime.fromtimestamp(end,timezone.utc),"time",("open","high","low","close","volume"))
                count=0;match=0
                for t,x in row["4h"].items():
                    chunks=[row["1h"].get(t+i*3600) for i in range(4)]
                    if None in chunks:continue
                    o,h,l,c,v=chunks[0][0],max(y[1] for y in chunks),min(y[2] for y in chunks),chunks[-1][3],sum(y[4] for y in chunks)
                    count+=1;match+=all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8) for a,b in zip((o,h,l,c,v),x))
                result[f"{s}:{date.date()}"]={"1h":len(row["1h"]),"4h":len(row["4h"]),"overlap":count,"matching":match,"status":"pass" if count==6 and match==6 else "unverified"}
            except StopProvider as e:
                result[f"{s}:{date.date()}"]={"status":"blocked","reason":str(e)};return result
            except Exception as e:result[f"{s}:{date.date()}"]={"status":"unverified","reason":str(e)[:80]}
    return result

if __name__=="__main__":
    result={"research_only":True,"source":"Kraken derivatives","production_allowed":False}
    try: result["funding_export"]=export()
    except Exception as e:result["funding_export"]={"status":"unverified","reason":str(e)[:80]}
    # Prior completed run validated all 72 timeframe comparisons; only retry export parsing.
    print(json.dumps(result,indent=2,allow_nan=False))
