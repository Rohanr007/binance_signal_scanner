"""Operator-selected signal policy. The registered research model stays immutable."""
import hashlib
import json
import logging
from copy import copy
from pathlib import Path

from excursion_model import score as estimate_mae
from ml_ranker import FEATURE_NAMES, MLMetaRanker

from entry_policy import MIN_ENTRY_R, finite_real
from signal_core import DEFAULT_TP1_R

# LIVE_POLICY changes only by reviewed commit. Never rewrite open rows.
ENGINE_RELEASE = "VECTOR Confluence 1.3"
MAE_NAME = "VECTOR Guard 2.0"
XGB_NAME = "VECTOR Edge"
MAE_POLICY = "mae-12-v2"
MAE_VERSION = "v20261231-guard2"
MAE_SHA = "68368450a2d048a54c1ed7edb20a545a8c1ec0ea89ea74a8727b0795145c1914"
MAE_LIMIT = 0.75
LEGACY_POLICY = "mae-12-v1"
LEGACY_VERSION = "v20261229-mae12"
LEGACY_NAME = "VECTOR Guard 1.0"
LIVE_POLICY = MAE_POLICY
XGB_VERSION = "v20261225_0929-xgb12"
XGB_FP = "8d5c2059fbd2c0126437822ef77e755e04a51f3db7a0f00c15654e934349d68f"
CONTROL_FP = "a21d871732670739a6918e6b1dac0840dff464543b4ff005e2e3496b45d29430"
GUARD2_SHA = "dfd7b4351039f4b3ef0b2aebe76589bb18af18eb78705b5b496fa3753fcdb2ef"
LEGACY_FP = hashlib.sha256(f"mae-12-v1:{MAE_SHA}:{XGB_FP}:{MAE_LIMIT}".encode()).hexdigest()
MAE_FP = hashlib.sha256(f"{MAE_POLICY}:{GUARD2_SHA}:{XGB_FP}:{MAE_LIMIT}".encode()).hexdigest()
GUARDS = {MAE_POLICY: (MAE_VERSION, MAE_NAME, MAE_FP),
          LEGACY_POLICY: (LEGACY_VERSION, LEGACY_NAME, LEGACY_FP)}
POLICIES = {**GUARDS, "xgb-12-v1": (XGB_VERSION, XGB_NAME, XGB_FP)}
LIVE_TP1_R = 1.2 if LIVE_POLICY in POLICIES else DEFAULT_TP1_R


def disabled_model():
    model = MLMetaRanker()
    model.metadata = {"ml_enabled": False}
    return model


def select_model(registered, policy=LIVE_POLICY):
    """Use the exact tested component. Never substitute the blend on bad input."""
    if policy == "registered":
        return registered
    try:
        return _verified_component(registered, policy)
    except (TypeError, ValueError, KeyError, ArithmeticError, IndexError, AttributeError, RecursionError):
        logging.getLogger(__name__).error("Invalid model metadata or parameters. Blocking new entries.")
        return disabled_model()


def _verified_component(registered, policy):
    if not isinstance(registered.metadata, dict):
        return disabled_model()
    model = copy(registered)
    model.metadata = dict(registered.metadata)
    fingerprints = registered.model_fingerprints()
    if (policy not in POLICIES or not model.loaded or not model.is_regression
            or model.metadata.get("ml_enabled") is not True or model.xgb is None
            or model.metadata.get("model_version") != "v20261225_0929"
            or registered.active_model_name != "ensemble"
            or not finite_real(model.metadata.get("eval_threshold"))
            or model.metadata["eval_threshold"] > MIN_ENTRY_R
            or fingerprints.get("xgb") != XGB_FP or fingerprints.get("ensemble") != CONTROL_FP):
        logging.getLogger(__name__).error("Unverified signal policy. Blocking new entries.")
        return disabled_model()
    model.active_model_name = "xgb"
    # Keep the original per-model thresholds intact for fingerprint checks.
    # The effective ensemble gate was also MIN_ENTRY_R with this snapshot.
    model.metadata.update(active_model="xgb", model_version=XGB_VERSION,
                          reference_profiles_by_tf={})
    if policy == LEGACY_POLICY:
        try:
            model.excursion = load_excursion()
        except (OSError, ValueError, KeyError, TypeError, IndexError, ArithmeticError):
            logging.getLogger(__name__).error("Unverified Guard 1.0 rollback. Blocking new entries.")
            return disabled_model()
        model.metadata["model_version"] = LEGACY_VERSION
    elif policy == MAE_POLICY:
        try:
            import guard2_shadow
            model.excursion = guard2_shadow.load()
            if model.excursion is None:
                raise ValueError("Invalid Guard 2.0 snapshot")
        except (OSError, ValueError, KeyError, TypeError):
            logging.getLogger(__name__).exception("Invalid excursion model. Blocking new entries.")
            return disabled_model()
        try:
            model.challenger = load_excursion()
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            logging.getLogger(__name__).warning("December Guard unavailable for comparison")
            model.challenger = None
        model.metadata["model_version"] = MAE_VERSION
    return model


def load_excursion():
    raw = (Path(__file__).parent / "models" / "mae12.json").read_bytes().strip()
    if hashlib.sha256(raw).hexdigest() != MAE_SHA:
        raise ValueError("Unexpected MAE weights")
    model = json.loads(raw)
    if model["features"] != list(FEATURE_NAMES) or len(model["trees"]) != 80:
        raise ValueError("Unexpected MAE schema")
    estimate_mae(model, [0.] * len(FEATURE_NAMES))
    return model


def mae_pass(setup, estimate):
    if setup in ("Volume Breakout", "Breakout Retest"):
        return finite_real(estimate) and estimate < MAE_LIMIT
    return setup in ("Trend Pullback", "Liquidity Sweep") and estimate is None


def score_policy(sig, model, features, frame=None, now=None):
    """Retain the unmodified XGB score for the challenger and drift reference."""
    if sig.model_version not in (MAE_VERSION, LEGACY_VERSION):
        return
    legacy = sig.model_version == LEGACY_VERSION
    sig.model_label = LEGACY_NAME if legacy else MAE_NAME
    sig.mae_r = None
    sig._guard_features = None
    sig.model_preds.pop("mae", None)
    sig.model_gates.pop("mae", None)
    if legacy and sig.setup_type in ("Volume Breakout", "Breakout Retest"):
        try:
            sig.mae_r = estimate_mae(model.excursion, features)
        except (TypeError, ValueError, IndexError, ArithmeticError, AttributeError, KeyError):
            return
    elif sig.setup_type in ("Volume Breakout", "Breakout Retest"):
        try:
            from guard2 import vector, forecast
            from vector_quant import history
            x = vector(features, sig.setup_type, sig.timeframe, sig.direction, history(frame, now))
            result = forecast(model.excursion, x)
            if result is None:
                return
            sig.mae_r, sig._loss_probability = result
            sig._guard_features = x
        except (TypeError, ValueError, IndexError, ArithmeticError, AttributeError, KeyError):
            logging.getLogger(__name__).exception("No valid MAE estimate for breakout")
            return
    edge = sig.model_preds.get("xgb")
    if not finite_real(edge) or edge != sig.expected_r:
        return
    sig.model_preds["mae"] = edge
    sig.model_gates["xgb"] = edge >= MIN_ENTRY_R
    sig.model_gates["mae"] = sig.model_gates["xgb"] and mae_pass(sig.setup_type, sig.mae_r)


def live_model():
    """One fault boundary for loading and hashing. Disabled models have no delivery identity."""
    try:
        model = select_model(MLMetaRanker.load())
        if not model.loaded or model.metadata.get("ml_enabled") is not True:
            return disabled_model(), {}
        fp = model.model_fingerprints()
        if LIVE_POLICY in GUARDS:
            fp["mae"] = GUARDS[LIVE_POLICY][2]
        return model, fp
    except Exception:
        logging.getLogger(__name__).error("Model verification failed. Monitoring only.")
        return disabled_model(), {}


def verified_entry(sig, policy=LIVE_POLICY):
    """Validate the actual outgoing record against the operator-selected policy."""
    if policy not in POLICIES:
        return False
    version, _, expected = POLICIES[policy]
    fp = getattr(sig, "model_fingerprints", None) or {}
    preds = getattr(sig, "model_preds", None) or {}
    gates = getattr(sig, "model_gates", None) or {}
    slot = "mae" if policy in GUARDS else "xgb"
    return (all(isinstance(m, dict) for m in (fp, preds, gates))
            and getattr(sig, "model_version", None) == version and getattr(sig, "tp1_r", None) == 1.2
            and fp.get(slot) == expected and fp.get("xgb") == XGB_FP
            and fp.get("ensemble") == CONTROL_FP and gates.get(slot) is True
            and preds.get("xgb") == sig.expected_r == preds.get(slot)
            and finite_real(sig.expected_r) and sig.expected_r >= MIN_ENTRY_R
            and (slot == "xgb" or mae_pass(sig.setup_type, getattr(sig, "mae_r", None))))


def policy_cohort(state, policy=LIVE_POLICY):
    """Keep the active exit horizon, version and snapshot together in every scoreboard."""
    from model_registry import target_cohort
    if policy not in POLICIES:
        return target_cohort(state, DEFAULT_TP1_R)
    version, _, identity = POLICIES[policy]
    slot = "mae" if policy in GUARDS else "xgb"
    cohort = target_cohort(state, 1.2)
    for key in ("__ledger__", "__shadow_ledger__"):
        cohort[key] = [row for row in cohort[key] if row.get("model_version") == version
                       and isinstance(row.get("model_fingerprints"), dict)
                       and row["model_fingerprints"].get(slot) == identity]
    return cohort


def drawdown_review(rows, policy=LIVE_POLICY):
    """Review the current frozen policy on newly replayed exits. Never swap weights."""
    version, _, fp = POLICIES[policy]
    slot = "mae" if policy in GUARDS else "xgb"
    exits = sorted((r["resolved_at"], r["r"]) for r in rows
                   if r.get("watch_enabled") is True and r.get("filled") is True
                   and r.get("full_minutes_only") is True and not r.get("shadow_reason")
                   and r.get("status") in {"LOSS", "WIN1", "WIN2", "EXPIRED", "INVALIDATED"}
                   and r.get("tp1_r") == 1.2 and r.get("model_version") == version
                   and isinstance(r.get("model_fingerprints"), dict)
                   and r["model_fingerprints"].get(slot) == fp
                   and finite_real(r.get("resolved_at")) and finite_real(r.get("r")))
    equity = peak = worst = 0.
    for _, outcome in exits:
        equity += outcome
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return dict(policy=policy, fingerprint=fp, fills=len(exits), max_dd_r=worst,
                review=len(exits) >= 10 and worst >= 8.)
