"""Supplementary context tests on completed bars. Missing evidence always abstains."""
import asyncio
import io
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

HOUR = 3600 * 10**9
FIVE = HOUR // 12
GROUPS = ("BTC ETH SOL BNB XRP", "UNI AAVE INJ", "OP ARB",
          "AVAX SUI NEAR APT ALGO ADA DOT ICP ATOM HBAR TRX", "FIL RENDER FET")


def relative(symbol, direction, returns):
    peers = next(([x+"USDT" for x in g.split() if x+"USDT" != symbol]
                  for g in GROUPS if symbol in [x+"USDT" for x in g.split()]), [])
    values = [returns[x] for x in peers if x in returns]
    refs = [returns.get(x) for x in ("BTCUSDT", "ETHUSDT", symbol)]
    if not peers or len(values) != len(peers) or any(x is None for x in refs):
        return None
    if not np.isfinite(values+refs).all():
        return None
    return bool(direction*(refs[-1]-np.median([*refs[:2], np.median(values)])) > 0)


def pending(row, candles):
    """A fill in the deterioration candle wins. Cancel only after the close."""
    d = 1 if row["dir"] == "LONG" else -1
    start = row["entry_ts"]
    count = 12 if row["tf"] == "1h" else 48
    for i in range(count):
        bar = candles.get(start+i*FIVE)
        if bar is None or not np.isfinite(bar).all():
            return None
        high, low, close = bar
        if d*((low if d == 1 else high)-row["limit"]) <= 0:
            return False if row["filled"] else None
        if d*(close-row["channel"]) < 0:
            return start+(i+1)*FIVE
    return False if not row["filled"] else None


def liquidations(raw):
    frame = pd.read_csv(io.BytesIO(raw), compression="zip")
    if not {"time", "side", "executed_qty", "average_price"} <= set(frame):
        return None
    if not frame.side.isin(["BUY", "SELL"]).all():
        return None
    times = pd.to_datetime(frame.time, unit="ms", utc=True)
    volume = frame.executed_qty.astype(float)*frame.average_price.astype(float)
    if not np.isfinite(volume).all() or (volume < 0).any():
        return None
    return list(zip(times.astype("int64"), frame.side, volume))


async def download(keys):
    import aiohttp
    from data_lake import (BinanceVisionDataLake, SyncStats, VISION_BASE_URL,
                           parse_vision_metrics_zip, parse_vision_kline_zip)
    lake = BinanceVisionDataLake(market="futures", use_rest_tail=False)
    sem, stats = asyncio.Semaphore(8), SyncStats()
    output = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
        async def one(key):
            sym, day, kind = key
            spec = "5m" if kind == "klines" else kind
            folder = sym+"/5m" if kind == "klines" else sym
            url = f"{VISION_BASE_URL}/daily/{kind}/{folder}/{sym}-{spec}-{day}.zip"
            data = await lake._fetch_bytes(session, sem, url, stats)
            if not data:
                return
            try:
                if kind == "liquidationSnapshot":
                    events = liquidations(data)
                    if events:
                        output[key] = events
                    return
                if kind == "klines":
                    f = parse_vision_kline_zip(data)
                    cols = ["high", "low", "close"]
                else:
                    f = parse_vision_metrics_zip(data)
                    cols = ["sum_open_interest", "count_long_short_ratio"]
                if f.timestamp.is_unique:
                    output[key] = {r[0].value:r[1:] for r in f[["timestamp",*cols]].itertuples(index=False,name=None)}
            except (ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
                return
        await asyncio.gather(*(one(k) for k in keys))
    return output


def day(t):
    return str(pd.Timestamp(t, unit="ns").date())


def context(test, spot):
    from breakout_review import BREAKOUT
    rets = defaultdict(dict)
    needed = {r["entry_ts"] for _,r,_,_ in test if r["setup"] == BREAKOUT}
    for symbol, tf in {(s["symbol"],s["tf"]) for s, *_ in test} | {
            (x, tf) for g in GROUPS for x in [s+"USDT" for s in g.split()] for tf in ("1h","4h")}:
        df = spot.load_klines(symbol, tf)
        if df is None:
            continue
        step = HOUR if tf == "1h" else 4*HOUR
        change = df.close.pct_change(6, fill_method=None)
        valid = df.timestamp.diff(6) == pd.Timedelta(6*step, unit="ns")
        valid &= (df.timestamp.astype("datetime64[ns, UTC]").astype("int64")+step).isin(needed)
        for t, value in zip(df.timestamp[valid],change[valid]):
            rets[(tf,t.value+step)][symbol] = value
    keys = set()
    for _, r, _, _ in test:
        if r["setup"] != BREAKOUT:
            continue
        sym, t = r["symbol"], r["entry_ts"]
        keys.add((sym,day(t),"klines"))
        for dt in (HOUR, 7*HOUR):
            keys.add((sym,day(t-dt),"metrics"))
        keys.add((sym,day(t-HOUR),"liquidationSnapshot"))
    data = asyncio.run(download(keys))
    names = ("relative", "crowding", "liquidations", "cancel")
    rows = {k:[] for k in names}
    counts = {k:dict(observed=0, changed=0) for k in names}
    for _, r, _, _ in test:
        if r["setup"] != BREAKOUT:
            for portfolio in rows.values():
                portfolio.append(r)
            continue
        sym, t = r["symbol"], r["entry_ts"]
        d = 1 if r["dir"] == "LONG" else -1
        strength = relative(sym,d,rets[(r["tf"],t)])
        a,b = [data.get((sym,day(ts),"metrics"),{}).get(ts) for ts in (t-HOUR,t-7*HOUR)]
        crowded = None
        if a and b and np.isfinite([a,b]).all() and min(*a,*b)>0:
            crowded = bool(a[0]/b[0]>1.05 and a[1]**d>1.5)
        events = data.get((sym,day(t-HOUR),"liquidationSnapshot"))
        squeeze = None
        if events:
            same = sum(v for ts,side,v in events if t-HOUR<=ts<t and side==("BUY" if d==1 else "SELL"))
            total = sum(v for ts,_,v in events if t-HOUR<=ts<t)
            if total > 0:
                squeeze = same/total>.8
        cancel = pending(r,data.get((sym,day(t),"klines"),{}))
        flags = (None if strength is None else not strength, crowded, squeeze, cancel)
        for k,flag in zip(names, flags):
            counts[k]["observed"] += int(flag is not None)
            if not flag:
                rows[k].append(r)
                continue
            counts[k]["changed"] += 1
            if k=="cancel":
                rows[k].append(dict(r, filled=False, y=0, r=0., status="UNFILLED",
                                    exit_ts=cancel, hit_tp1=False))
    return counts, {k:v for k,v in rows.items() if counts[k]["changed"]}
