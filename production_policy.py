"""Operator-selected signal policy. The registered research model stays immutable."""
import hashlib
import json
import logging
from copy import copy
from pathlib import Path

from excursion_model import score as estimate_mae
from ml_ranker import FEATURE_NAMES

from entry_policy import MIN_ENTRY_R, finite_real
from signal_core import DEFAULT_TP1_R

# Rollback is one reviewed change to "xgb-12-v1". Never rewrite open rows.
ENGINE_RELEASE = "VECTOR Confluence 1.3"
MAE_NAME = "VECTOR Guard 2.0"
XGB_NAME = "VECTOR Edge"
MAE_POLICY = "mae-12-v2"
MAE_VERSION = "v20261231-guard2"
MAE_SHA = "68368450a2d048a54c1ed7edb20a545a8c1ec0ea89ea74a8727b0795145c1914"
MAE_LIMIT = 0.75
LIVE_POLICY = MAE_POLICY
XGB_VERSION = "v20261225_0929-xgb12"
XGB_FP = "8d5c2059fbd2c0126437822ef77e755e04a51f3db7a0f00c15654e934349d68f"
CONTROL_FP = "a21d871732670739a6918e6b1dac0840dff464543b4ff005e2e3496b45d29430"
GUARD2_SHA = "dfd7b4351039f4b3ef0b2aebe76589bb18af18eb78705b5b496fa3753fcdb2ef"
LEGACY_FP = hashlib.sha256(f"mae-12-v1:{MAE_SHA}:{XGB_FP}:{MAE_LIMIT}".encode()).hexdigest()
MAE_FP = hashlib.sha256(f"{MAE_POLICY}:{GUARD2_SHA}:{XGB_FP}:{MAE_LIMIT}".encode()).hexdigest()
LIVE_TP1_R = 1.2 if LIVE_POLICY in (MAE_POLICY, "xgb-12-v1") else DEFAULT_TP1_R


def select_model(registered, policy=LIVE_POLICY):
    """Use the exact tested component. Never substitute the blend on bad input."""
    if policy == "registered":
        return registered
    model = copy(registered)
    model.metadata = dict(registered.metadata or {})
    fingerprints = registered.model_fingerprints()
    if (policy not in (MAE_POLICY, "xgb-12-v1") or not model.loaded or not model.is_regression
            or model.metadata.get("ml_enabled") is not True or model.xgb is None
            or model.metadata.get("model_version") != "v20261225_0929"
            or registered.active_model_name != "ensemble"
            or not finite_real(model.metadata.get("eval_threshold"))
            or model.metadata["eval_threshold"] > MIN_ENTRY_R
            or fingerprints.get("xgb") != XGB_FP or fingerprints.get("ensemble") != CONTROL_FP):
        logging.getLogger(__name__).error("Unverified signal policy. Blocking new entries.")
        model.metadata["ml_enabled"] = False
        return model
    model.active_model_name = "xgb"
    # Keep the original per-model thresholds intact for fingerprint checks.
    # The effective ensemble gate was also MIN_ENTRY_R with this snapshot.
    model.metadata.update(active_model="xgb", model_version=XGB_VERSION,
                          reference_profiles_by_tf={})
    if policy == MAE_POLICY:
        try:
            import guard2_shadow
            model.excursion = guard2_shadow.load()
            if model.excursion is None:
                raise ValueError("Invalid Guard 2.0 snapshot")
        except (OSError, ValueError, KeyError, TypeError):
            logging.getLogger(__name__).exception("Invalid excursion model. Blocking new entries.")
            model.metadata["ml_enabled"] = False
            return model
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
    if sig.model_version != MAE_VERSION:
        return
    sig.model_label = MAE_NAME
    sig.mae_r = None
    if sig.setup_type in ("Volume Breakout", "Breakout Retest"):
        try:
            from guard2 import vector, forecast
            from vector_quant import history
            x = vector(features, sig.setup_type, sig.timeframe, sig.direction, history(frame, now))
            result = forecast(model.excursion, x)
            if result is None:
                return
            sig.mae_r, sig._loss_probability = result
        except (TypeError, ValueError, IndexError, ArithmeticError, AttributeError, KeyError):
            logging.getLogger(__name__).exception("No valid MAE estimate for breakout")
            return
    edge = sig.model_preds.get("xgb")
    if not finite_real(edge) or edge != sig.expected_r:
        return
    sig.model_preds["mae"] = edge
    sig.model_gates["xgb"] = edge >= MIN_ENTRY_R
    sig.model_gates["mae"] = sig.model_gates["xgb"] and mae_pass(sig.setup_type, sig.mae_r)
