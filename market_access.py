"""Research access policy. No transport, credentials, or alternate routes."""
from __future__ import annotations

DENIAL_STATUSES=frozenset({401,403,418,429,451})
ATTRIBUTION="Binance Vision dataset — https://github.com/binance/binance-public-data"
TERMS="https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md"
LICENSE="CC BY-NC-SA 4.0 (subject to the Binance Vision Dataset Terms)"

class AccessDenied(RuntimeError):
    def __init__(self,market,status):
        super().__init__(f"{market} HTTP {status}: live access halted")
        self.status=status

def public_status(market,status):
    if status in DENIAL_STATUSES: raise AccessDenied(market,status)
    if status!=200: raise RuntimeError(f"{market} HTTP {status}")

def guarded_market_scan(market,symbols,scan):
    """GitHub cloud research: futures is archive-only pending provider consent.
    No environment override or alternate host, and stop on the first denial.
    """
    if market=="futures":
        return {"status":"blocked","reason":"Native futures HTTP 451 confirmed; authorization and independent parity pending",
                "summary":{s:{"status":"not_attempted"} for s in symbols}}
    if market!="spot": raise ValueError("unknown market")
    results={}
    for symbol in symbols:
        try: results[symbol]={"status":"ok","research":scan(symbol)}
        except AccessDenied as e:
            results[symbol]={"status":"blocked","reason":str(e)}
            for pending in symbols:
                if pending not in results: results[pending]={"status":"not_attempted","reason":"access gate closed"}
            break
        except Exception as e:
            results[symbol]={"status":"unavailable","reason":str(e)[:200]}
    return {"status":"ok" if all(r["status"]=="ok" for r in results.values()) else "unavailable",
            "bars":results,"summary":{s:{"status":v["status"],"reason":v.get("reason")} for s,v in results.items()}}

def research_summary(report):
    """Allowlist aggregate evaluation metrics, never datasets, models, previews or positions."""
    keys=("cutoff","benchmarks","portfolio","by_tf","by_side","independent_1h_4h_confirmed","1h_4h_trend_aligned",
          "training_rows","holdout_rows","eligible_rows","drift","first_decision","last_decision","model_sha256")
    def fold_summary(f):
        return {k:f[k] for k in keys if k in f}
    return {"status":"research_only","attribution":ATTRIBUTION,"terms":TERMS,"license":LICENSE,
            "markets":{market:{"historical_gate_pass":m["historical_gate_pass"],"promotion_allowed":False,
                               "folds":[fold_summary(f) for f in m["folds"]],"frozen":fold_summary(m["frozen"])}
                       for market,m in report["markets"].items()}}

def parity_summary(report):
    return {"attribution":ATTRIBUTION,"terms":TERMS,"license":LICENSE,
            **{m:{"status":report[m]["status"]} for m in ("spot","futures")}}
