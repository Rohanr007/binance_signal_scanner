"""Operator-selected signal policy. The registered research model stays immutable."""
import logging
from copy import copy

from entry_policy import MIN_ENTRY_R, finite_real
from signal_core import DEFAULT_TP1_R

# Rollback is one reviewed change to "registered". Never rewrite open rows.
LIVE_POLICY = "xgb-12-v1"
XGB_VERSION = "v20261225_0929-xgb12"
XGB_FP = "8d5c2059fbd2c0126437822ef77e755e04a51f3db7a0f00c15654e934349d68f"
CONTROL_FP = "a21d871732670739a6918e6b1dac0840dff464543b4ff005e2e3496b45d29430"
LIVE_TP1_R = 1.2 if LIVE_POLICY == "xgb-12-v1" else DEFAULT_TP1_R


def select_model(registered, policy=LIVE_POLICY):
    """Use the exact tested component. Never substitute the blend on bad input."""
    if policy == "registered":
        return registered
    model = copy(registered)
    model.metadata = dict(registered.metadata or {})
    fingerprints = registered.model_fingerprints()
    if (policy != "xgb-12-v1" or not model.loaded or not model.is_regression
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
    return model
