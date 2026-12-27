"""Private-use feasibility check. Publish diagnostics only, never route an alert."""
from __future__ import annotations

import json
import math
import time

import pandas as pd
import requests


def timestamp(value):
    if isinstance(value, (int, float)):
        return int(value if value > 1e11 else value*1000)
    return int(pd.Timestamp(value).timestamp()*1000)


def diagnose(payload, asset, archive, now):
    # updatedAt is a provider envelope time, not an exchange event time.
    result = {"usable_for_trading": False, "response_age_s": round((now-timestamp(payload["updatedAt"]))/1000)}
    data = payload["data"]
    current = [x for x in data["current"] if x["exchange"].lower()=="binance" and x["baseAsset"]==asset]
    if len(current) != 1:
        return dict(result, ambiguous=True)
    mark = current[0]
    result["mark_and_oi_positive"] = all(math.isfinite(float(mark[k])) and float(mark[k])>0
                                          for k in ("markPrice","openInterest"))
    result["contract_id_match"] = mark.get("symbol")==asset+"USDT"
    result["event_time_provided"] = any(mark.get(k) for k in ("eventTime","markTime","markPriceTime"))
    rows = data.get("history") or []
    result["history_count"] = len(rows)
    if not rows or not isinstance(rows[0],dict):
        return result
    first = rows[0]
    result["history_schema"] = [k for k in first if k.isidentifier() and len(k)<36]
    time_key = next((k for k in ("fundingTime","timestamp","settledAt","time","fundingAt") if k in first),None)
    rate_key = next((k for k in ("fundingRate","rate") if k in first),None)
    if not time_key or not rate_key or archive is None or archive.empty:
        return result
    # Never round rates. Only match settlement times within one second.
    points = sorted((timestamp(x[time_key]),float(x[rate_key])) for x in rows
                    if x.get("exchange","").lower()=="binance")
    if len(points)<2 or not all(t>0 and t<=now and math.isfinite(v) for t,v in points):
        return result
    result["latest_settlement_age_s"] = round((now-points[-1][0])/1000)
    result["duplicate_settlements"] = len(points)-len({t for t,r in points})
    a = pd.DataFrame(points, columns=["t","rate"])
    b = pd.DataFrame({"t":[timestamp(x) for x in archive.calc_time], "native":archive.last_funding_rate.to_numpy()})
    aligned = pd.merge_asof(a,b,on="t",direction="nearest",tolerance=1000).dropna()
    result["overlap"] = len(aligned)
    result["matched"] = int(((aligned.rate-aligned.native).abs()<=1e-10).sum())
    return result


def main():
    from data_lake import BinanceVisionDataLake
    lake = BinanceVisionDataLake(market="futures", use_rest_tail=False)
    print("Sources: XOOMAR https://xoomar.com/markets/funding-rates and Binance Vision. Diagnostic aggregates only.")
    with requests.Session() as session:
        for asset in ("BTC","ETH","SOL"):
            try:
                reply = session.get("https://xoomar.com/api/markets/funding-rates/"+asset.lower(),
                                    params={"history":"1y","exchange":"binance"}, timeout=12, allow_redirects=False)
                if reply.status_code!=200:
                    print("FEED",asset,"HTTP",reply.status_code)
                    break
                result = diagnose(reply.json(),asset,lake.load_funding(asset+"USDT"),int(time.time()*1000))
                print("FEED",asset,json.dumps(result,allow_nan=False))
            except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                print("FEED",asset,"unavailable",type(exc).__name__)
                break


if __name__=="__main__":
    main()
