"""Independent, research-only spot/futures signal policy. No exchange order API."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import html
import math
import sqlite3
import json
import numpy as np
import pandas as pd
from entry_policy import allowed_entry

TF_H = {"1h": 1, "4h": 4}
FEATURES = ("r1", "r6", "r24", "ema_gap", "atr_pct", "volume_ratio", "htf_gap", "funding")
# Conservative round-trip inputs; assumptions, not account-specific fee quotes.
COSTS = {"spot": (.001, .0005), "futures": (.0005, .0005)}
HORIZON = 6
RISK_ATR = 2.0

def market_sides(market: str) -> tuple[int, ...]:
    if market == "spot": return (1,)
    if market == "futures": return (1, -1)
    raise ValueError("unknown market")

def _bars(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    b = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    b["timestamp"] = pd.to_datetime(b.timestamp, utc=True)
    b = b.sort_values("timestamp").reset_index(drop=True)
    a = b[["open", "high", "low", "close", "volume"]].to_numpy(float)
    if b.timestamp.duplicated().any() or not np.isfinite(a).all() or (a[:,:4] <= 0).any():
        raise ValueError("invalid or duplicate market candles")
    if ((b.high < b[["open","close","low"]].max(axis=1)) | (b.low > b[["open","close","high"]].min(axis=1)) | (b.volume < 0)).any():
        raise ValueError("inconsistent candles")
    b["decision"] = b.timestamp + pd.Timedelta(hours=TF_H[tf])
    return b

def features(bars: pd.DataFrame, higher: pd.DataFrame, tf: str, funding: pd.DataFrame | None, market: str) -> pd.DataFrame:
    """All features use only closed bars. 4h context is joined by its close."""
    b = _bars(bars, tf)
    h = _bars(higher, "4h")
    c = b.close
    for n in (1,6,24): b[f"r{n}"] = c.pct_change(n)
    b["ema_gap"] = c.ewm(span=12, adjust=False).mean() / c.ewm(span=26, adjust=False).mean() - 1
    tr = pd.concat([b.high-b.low, (b.high-c.shift()).abs(), (b.low-c.shift()).abs()], axis=1).max(axis=1)
    b["atr_pct"] = tr.rolling(14).mean()/c
    b["volume_ratio"] = b.volume / b.volume.rolling(20).mean() - 1
    h["htf_gap"] = h.close.ewm(span=12, adjust=False).mean()/h.close.ewm(span=26, adjust=False).mean()-1
    h.loc[h.index<26,"htf_gap"] = np.nan
    h_gap=h.timestamp.diff().ne(pd.Timedelta(hours=4))
    h.loc[h_gap.rolling(26,min_periods=26).sum().fillna(1)>0,"htf_gap"]=np.nan
    h["htf_decision"] = h.decision
    b = pd.merge_asof(b,h[["htf_decision","htf_gap"]],left_on="decision",right_on="htf_decision",direction="backward",tolerance=pd.Timedelta(hours=4))
    b.loc[b.index<26,list(FEATURES[:-2])] = np.nan
    # Require a fully contiguous rolling feature window; no silently bridging gaps.
    gap = b.timestamp.diff().ne(pd.Timedelta(hours=TF_H[tf]))
    b.loc[gap.rolling(26,min_periods=26).sum().fillna(1)>0,list(FEATURES[:-1])] = np.nan
    if market == "spot":
        b["funding"] = 0.0
    elif market == "futures":
        b["funding"] = np.nan
        if funding is not None and not funding.empty:
            f = funding[["calc_time","last_funding_rate"]].rename(columns={"calc_time":"known_at","last_funding_rate":"funding"}).copy()
            f.known_at = pd.to_datetime(f.known_at,utc=True)
            f = f.sort_values("known_at").drop_duplicates("known_at",keep=False)
            b = pd.merge_asof(b.drop(columns="funding"),f,left_on="decision",right_on="known_at",direction="backward",tolerance=pd.Timedelta(hours=12))
    else: raise ValueError("unknown market")
    return b

class FundingIndex:
    def __init__(self, funding):
        if funding is None or funding.empty:
            self.ts=np.array([],dtype=np.int64); self.rates=np.array([])
            return
        f=funding[["calc_time","last_funding_rate"]].copy()
        f.calc_time=pd.to_datetime(f.calc_time,utc=True)
        f=f.sort_values("calc_time")
        self.ts=f.calc_time.dt.as_unit("ns").astype("int64").to_numpy()
        self.rates=f.last_funding_rate.to_numpy(float)
    def cost(self,start,end,side):
        a,b=pd.Timestamp(start).value,pd.Timestamp(end).value
        left=np.searchsorted(self.ts,a,side="right")-1
        right=np.searchsorted(self.ts,b,side="left")
        if left<0 or right>=len(self.ts): return None
        t=self.ts[left:right+1]; r=self.rates[left:right+1]
        if np.any(np.diff(t)<=0) or np.any(np.diff(t)>43_200_000_000_000) or not np.isfinite(r).all(): return None
        return float(side*r[(t>=a)&(t<=b)].sum())

def outcomes(b: pd.DataFrame, tf: str, market: str, funding: pd.DataFrame | None, symbol: str) -> pd.DataFrame:
    """Label next-open execution, stop-first gap-aware exit, actual funding and costs."""
    fee, slip = COSTS[market]
    rows=[]
    funding_index=FundingIndex(funding)
    x=b[list(FEATURES)].to_numpy(float)
    # Avoid per-label DataFrame slicing and repeated datetime conversion.
    opened = b.timestamp.tolist()
    decisions = b.decision.tolist()
    o, hi, lo, c, atr = b[["open","high","low","close","atr_pct"]].to_numpy(float).T
    step = pd.Timedelta(hours=TF_H[tf])
    gaps = b.timestamp.diff().ne(step).cumsum().to_numpy()
    valid = np.isfinite(x).all(axis=1) & (atr > 0)
    sides = market_sides(market)
    for i in np.flatnonzero(valid[:-HORIZON]):
        last = i + HORIZON
        if gaps[last] != gaps[i]:
            continue
        risk = RISK_ATR * float(atr[i]) * float(c[i])
        for side in sides:
            entry = float(o[i+1]) * (1 + side*slip)
            stop = entry - side*risk
            if stop <= 0:
                continue
            close, end, reason = float(c[last]), decisions[last], "time_exit"
            for j in range(i+1, last+1):
                if (side == 1 and lo[j] <= stop) or (side == -1 and hi[j] >= stop):
                    close = min(float(o[j]), stop) if side == 1 else max(float(o[j]), stop)
                    end, reason = decisions[j], "protective_stop"
                    break
            exit_px=close*(1-side*slip)
            fund=0.0 if market=="spot" else funding_index.cost(opened[i+1],end,side)
            if fund is None: continue
            net=(side*(exit_px-entry)-fee*(entry+exit_px)-fund*entry)/risk
            rows.append(dict(symbol=symbol,market=market,tf=tf,side=side,decision=decisions[i],end=end,
               entry=entry,stop=stop,exit_px=exit_px,reason=reason,r=float(net),risk=risk,
               **dict(zip(FEATURES,x[i]))))
    return pd.DataFrame(rows)

@dataclass
class Model:
    mean: list[float]
    scale: list[float]
    coef: list[float]
    intercept: float

    def predict(self, x) -> np.ndarray:
        x=np.asarray(x,dtype=float)
        return (x-np.array(self.mean))/np.array(self.scale) @ np.array(self.coef)+self.intercept

def fit(rows: pd.DataFrame) -> Model:
    x=rows[list(FEATURES)].to_numpy(float); y=rows.r.to_numpy(float)
    if len(y)<200 or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError("insufficient valid training rows")
    mean=x.mean(axis=0); scale=x.std(axis=0); scale[scale<1e-9]=1
    z=(x-mean)/scale
    # Fixed regularization; no holdout tuning.
    w=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return Model(mean.tolist(),scale.tolist(),w.tolist(),float(y.mean()))

def entry_action(market: str, side: int, edge: float) -> str | None:
    if side not in market_sides(market) or not allowed_entry(edge): return None
    return "BUY" if market=="spot" else ("LONG" if side==1 else "SHORT")

def spot_exit(*, open_signal: bool, stop_hit: bool, expired: bool) -> str | None:
    # An exit reduces a tracked hypothetical holding; never opens a short.
    return "SELL" if open_signal and (stop_hit or expired) else None

def confluence(tf: str, side: int, htf_gap: float) -> str:
    return "1H+4H trend" if tf=="1h" and math.isfinite(htf_gap) and side*htf_gap>0 else tf.upper()

def event_id(market: str, symbol: str, action: str, timeframe: str, bar: str, position_id: str="") -> str:
    if (market,action) not in {("spot","BUY"),("spot","SELL"),("futures","LONG"),("futures","SHORT")}:
        raise ValueError("invalid route")
    if action=="SELL" and not position_id: raise ValueError("spot sell requires tracked position")
    stamp=pd.Timestamp(bar)
    if stamp.tzinfo is None: raise ValueError("event time must be timezone-aware")
    # Canonical identity follows the selection policy: one entry per market,
    # symbol and closed decision regardless of timeframe or revised direction;
    # one protective exit per tracked position regardless of retry timestamp.
    key=([market,symbol.upper(),"exit",position_id] if action=="SELL"
         else [market,symbol.upper(),"entry",stamp.tz_convert("UTC").isoformat()])
    return hashlib.sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()

class DeliveryClaims:
    """Durable at-most-once claim on one shared persistent SQLite disk.
    Ambiguous sends stay claimed for operator reconciliation. No retry on uncertainty.
    GitHub ephemeral runners REQUIRE shared storage before production activation.
    """
    def __init__(self,path: Path):
        self.path=path
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS claims (id TEXT PRIMARY KEY, status TEXT NOT NULL)")
    def claim(self,key: str) -> bool:
        with sqlite3.connect(self.path,timeout=15) as db:
            return db.execute("INSERT OR IGNORE INTO claims VALUES (?, 'claimed')",(key,)).rowcount==1
    def delivered(self,key: str) -> None:
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE claims SET status='delivered' WHERE id=?",(key,))

def telegram_card(market: str, symbol: str, action: str, tf: str, *, price: float, edge: float|None=None,
                  stop: float|None=None, position_id: str="", reason: str="") -> tuple[str,dict]:
    if (market,action) not in {("spot","BUY"),("spot","SELL"),("futures","LONG"),("futures","SHORT")}: raise ValueError("invalid route")
    if not math.isfinite(price) or price<=0: raise ValueError("invalid price")
    if action=="SELL":
        if not position_id or not reason: raise ValueError("SELL must reference tracked position and exit reason")
    elif edge is None or not allowed_entry(edge) or stop is None or not math.isfinite(stop) or stop<=0 or (action=="SHORT" and stop<=price) or (action!="SHORT" and stop>=price):
        raise ValueError("invalid entry")
    name=html.escape(symbol.upper()); label=html.escape(tf)
    msg=f"<b>{market.upper()} {action} · {name} · {label}</b>\nReference: <code>{price:.8g}</code>"
    if action=="SELL":
        msg += f"\nTracked position <code>{html.escape(position_id)}</code>"
        msg += f"\nExit review · {html.escape(reason)}"
    else: msg+=f"\nStop: <code>{stop:.8g}</code>\nPredicted net edge: <code>{edge:+.3f}R</code>"
    if action == "BUY":
        hours = HORIZON * (1 if tf.lower().startswith("1h") else 4)
        msg += (f"\nRisk to stop {(price-stop)/price:.2%} before costs"
                f"\nReview exit at the stop or after {hours}h, whichever comes first.")
    msg += "\nResearch preview · no order placed"
    if not symbol.isalnum() or not symbol.upper().endswith("USDT"): raise ValueError("unsupported pair")
    url=f"https://www.binance.com/en/trade/{symbol.upper()[:-4]}_USDT?type=spot" if market=="spot" else f"https://www.binance.com/en/futures/{symbol.upper()}"
    return msg,{"inline_keyboard":[[{"text":f"Binance {market.title()}","url":url}]]}

def deliver_once(store: DeliveryClaims, key: str, card: tuple[str,dict], send) -> str:
    """Inject a Telegram-only sender. Claim before side effect; never retry ambiguous delivery."""
    if not store.claim(key): return "duplicate"
    try:
        if send(*card) is not True: return "needs_reconciliation"
        store.delivered(key)
    except Exception:
        return "needs_reconciliation"
    return "delivered"

def combined_candidates(candidates: list[dict]) -> list[dict]:
    """Select one market/symbol setup per decision. True confluence requires
    separate positive predictions for both timeframes and the same direction."""
    groups={}
    for c in candidates:
        if not entry_action(c["market"],int(c["side"]),c.get("edge")): continue
        key=(c["market"],c["symbol"],pd.Timestamp(c["decision"]).tz_convert("UTC"))
        groups.setdefault(key,[]).append(c)
    result=[]
    for rows in groups.values():
        top=max(rows,key=lambda r:(r["edge"], r["tf"]=="4h"))
        aligned={r["tf"] for r in rows if r["side"]==top["side"]}
        result.append(dict(top, label="1H+4H" if aligned=={"1h","4h"} else top["tf"].upper()))
    return result

@dataclass(frozen=True)
class PaperSpotPosition:
    """An explicitly acknowledged simulated fill, never a real balance."""
    position_id: str
    symbol: str
    filled_at: str
    expires_at: str
    entry: float
    stop: float

    def __post_init__(self):
        start,end=pd.Timestamp(self.filled_at),pd.Timestamp(self.expires_at)
        if not self.position_id or not self.symbol.isalnum() or start.tzinfo is None or end.tzinfo is None or end<=start:
            raise ValueError("invalid paper position")
        if not all(math.isfinite(v) for v in (self.entry,self.stop)) or not 0<self.stop<self.entry:
            raise ValueError("invalid paper prices")

def paper_spot_exit(position: PaperSpotPosition, bars: pd.DataFrame) -> dict|None:
    """Find earliest observed protective/time exit without accepting any ML input.
    Only fully observed bars at or after simulated fill are used; gap risk is flagged
    by caller, and the price is explicitly a reference rather than a fill."""
    b=_bars(bars,"1h")
    start,end=pd.Timestamp(position.filled_at),pd.Timestamp(position.expires_at)
    observed=b[b.timestamp>=start]
    if observed.empty: return None
    expected=start.ceil("1h")
    if observed.timestamp.iloc[0]!=expected or observed.timestamp.diff().dropna().ne(pd.Timedelta(hours=1)).any():
        raise ValueError("paper position candle coverage gap; exit requires reconciliation")
    for bar in observed.itertuples():
        reason="protective_stop" if bar.low<=position.stop else ("time_exit" if bar.decision>=end else None)
        if reason:
            price=min(float(bar.open),position.stop) if reason=="protective_stop" else float(bar.close)
            key=event_id("spot",position.symbol,"SELL","1h",str(bar.decision),position.position_id)
            return {"id":key,"action":"SELL","market":"spot","symbol":position.symbol,"decision":str(bar.decision),
                    "reason":reason,"price":price,"position_id":position.position_id}
    return None


def robust_edge(model, x, side, base_edge):
    """Research only. Stress both legs by 5 bp and require trend agreement.

    Use the prediction-time reference price and ATR, never the realized exit.
    """
    if side not in (-1, 1) or not allowed_entry(base_edge):
        return None
    x = np.asarray(x, dtype=float)
    if x.shape != (len(FEATURES),) or not np.isfinite(x).all():
        return None
    mean, scale = np.asarray(model.mean), np.asarray(model.scale)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        return None
    z = (x - mean) / scale
    if not np.isfinite(z).all() or np.max(np.abs(z)) > 4:
        return None
    values = dict(zip(FEATURES, x))
    if values["atr_pct"] <= 0 or side*values["htf_gap"] <= 0 or side*values["r6"] <= 0:
        return None
    stressed = base_edge - .001 / (RISK_ATR * values["atr_pct"])
    return float(stressed) if allowed_entry(stressed) else None
