"""Load the active Guard 2.0 snapshot and evaluate the frozen December challenger."""
import hashlib
import json
import logging
from pathlib import Path

from entry_policy import MIN_ENTRY_R, finite_real
from guard2 import SCHEMA, TYPES, forecast
from production_policy import MAE_FP, MAE_LIMIT, MAE_VERSION
from production_policy import GUARD2_SHA, LEGACY_FP, estimate_mae

LOG = logging.getLogger(__name__)
SHA = GUARD2_SHA
PATH = Path(__file__).parent / "models" / "guard2.json"
KEY = "guard1_challenger"


def load():
    try:
        raw = PATH.read_bytes().strip()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("snapshot mismatch")
        model = json.loads(raw)
        if (model["features"] != SCHEMA or len(model["trees"]) != 80
                or model["fit_end"] + 192*3600*10**9 >= model["cal_start"]):
            raise ValueError("invalid model structure or training window")
        forecast(model, [0.]*len(SCHEMA))
        return model
    except (OSError, TypeError, KeyError, ValueError, ArithmeticError, IndexError):
        LOG.warning("Guard 2.0 unavailable. Blocking new entries.")
        return None


def observe(snapshot, sig, base, now):
    if snapshot is None or sig.model_version != MAE_VERSION or sig.setup_type not in TYPES:
        return None
    if (not finite_real(sig.mae_r) or not finite_real(sig.expected_r)
            or sig.expected_r < MIN_ENTRY_R or sig.expected_r != sig.model_preds.get("mae")):
        return None
    try:
        estimate = estimate_mae(snapshot, base)
        return dict(snapshot=LEGACY_FP, seen=now, mae=estimate, loss_probability=sig._loss_probability)
    except (ArithmeticError, ValueError, TypeError, AttributeError, KeyError, IndexError):
        LOG.warning("December Guard observation skipped")
        return None


def comparison(state, now):
    """Count only identical, verified filled opportunities under the two frozen gates."""
    seen = set()
    decisions = []
    for key in ("__ledger__", "__shadow_ledger__"):
        for r in state.get(key, []):
            if not isinstance(r, dict):
                continue
            obs = r.get(KEY)
            if not isinstance(obs, dict) or obs.get("snapshot") != LEGACY_FP:
                continue
            if (r.get("rule_vetoed") or r.get("setup") not in TYPES
                    or r.get("filled") is not True or r.get("full_minutes_only") is not True
                    or r.get("grade") not in ("A+","A","B+","B")
                    or r.get("status") not in ("LOSS","WIN1","WIN2","EXPIRED","INVALIDATED")
                    or r.get("model_version") != MAE_VERSION or r.get("tp1_r") != 1.2
                    or (r.get("model_fingerprints") or {}).get("mae") != MAE_FP):
                continue
            identity = tuple(r.get(k) for k in ("sym","tf","bar_ts","dir"))
            if not all(identity) or identity in seen:
                continue
            new, old, loss = r.get("mae_r"), obs.get("mae"), obs.get("loss_probability")
            edge, outcome = r.get("expected_r"), r.get("r")
            start, sent, end = obs.get("seen"), r.get("sent_at"), r.get("resolved_at")
            if (not all(map(finite_real,(old,new,loss,edge,outcome,start,sent,end)))
                    or not 0 <= loss <= 1 or not 0 < start <= sent < end <= now
                    or edge < MIN_ENTRY_R or (r.get("model_preds") or {}).get("mae") != edge
                    or (r.get("model_preds") or {}).get("xgb") != edge
                    or (r.get("model_gates") or {}).get("mae") != (new < MAE_LIMIT)):
                continue
            seen.add(identity)
            decisions.append((new < MAE_LIMIT, old < MAE_LIMIT, outcome, (loss-int(outcome<0))**2))

    def stats(i):
        outcomes = [d[2] for d in decisions if d[i]]
        return dict(fills=len(outcomes), wins=sum(r>0 for r in outcomes),
                    mean=sum(outcomes)/len(outcomes) if outcomes else None)

    pair = dict(live=stats(0), candidate=stats(1))
    quality = dict(paired=len(decisions), changed=sum(d[0]!=d[1] for d in decisions),
                   brier=sum(d[3] for d in decisions)/len(decisions) if decisions else None)
    return pair, quality
