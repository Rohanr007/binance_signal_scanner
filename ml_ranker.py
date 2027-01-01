"""Lightweight pure-NumPy Multi-Model ML Engine (Linear Ridge, LightGBM, XGBoost, MLP, 1D TCN).

Training uses `pyarrow`, `lightgbm`, `xgboost`, and pure-NumPy AdamW (for MLP & 1D TCN)
inside the weekly MLOps workflow, then exports all active and shadow models into portable
JSON inside `ml_weights.json`. Live inference inside the scanner runs strictly in pure
NumPy (<1 ms per candidate across all 5 model families + ensemble) with zero heavy runtime
dependencies.

Tabular models predict expected Net-R (or P(Win) for legacy classification models) using
36 strictly stationary, direction-neutral features. The 1D dilated causal TCN reads the
last 16 closed bars of 8 stationary sequence channels directly from the already-fetched
live candle buffer (zero extra API calls).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import BASE_DIR

logger = logging.getLogger("binance_futures_bot.ml_ranker")

WEIGHTS_PATH: Path = BASE_DIR / "ml_weights.json"
MODEL_SCHEMA_VERSION: int = 6

SEQ_LEN: int = 16
SEQ_FEATURE_NAMES: tuple[str, ...] = (
    "log_ret_1",
    "body_ratio",
    "adverse_wick",
    "log_vol_ratio",
    "rsi_centered",
    "atr_pct_norm",
    "dist_e20_atr",
    "taker_delta_1",
)
BASE_MODEL_ORDER: tuple[str, ...] = ("linear", "lgbm", "xgb", "mlp", "tcn")
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "linear": "Lin",
    "lgbm": "LGB",
    "xgb": "XGB",
    "mlp": "MLP",
    "tcn": "TCN",
    "ensemble": "ENS",
}

FEATURE_NAMES: tuple[str, ...] = (
    # Core multi-timeframe trend & momentum (20)
    "htf_aligned",
    "btc_aligned",
    "dist_e20_atr",
    "ema_spread_atr",
    "dist_e200_atr",
    "adx_norm",
    "di_spread",
    "rsi_centered",
    "rsi_slope",
    "macd_hist_atr",
    "macd_accel",
    "log_vol_ratio",
    "body_ratio",
    "adverse_wick",
    "bb_squeeze",
    "vol_regime",
    "sweep_flag",
    "stop_atr_ratio",
    "sess_sin",
    "sess_cos",
    # v3 Institutional quant & orderflow features (11, direction-neutral)
    "is_breakout",
    "is_reversal",
    "rs_btc_6",
    "rs_btc_24",
    "mkt_breadth",
    "vwap_z",
    "sr_room_r",
    "taker_delta_1",
    "taker_delta_5",
    "efficiency_ratio",
    "adx_slope",
    # v4 5-year stationary regime, return, RSI z-score & funding features (5)
    "rsi_z",
    "log_ret_6",
    "atr_pct_norm",
    "funding_level",
    "funding_z",
)


def extract_feature_vector(
    direction: str,
    close: float,
    open_: float,
    high: float,
    low: float,
    e20: float,
    e50: float,
    e200: float,
    adx_v: float,
    pdi: float,
    mdi: float,
    rsi_v: float,
    rsi_prev3: float,
    mh: float,
    mh_prev: float,
    atr_v: float,
    atr_med: float,
    bb_width: float,
    bb_width_avg: float,
    vol_ratio: float,
    htf_bias: int,
    btc_bias: int,
    stop_dist: float,
    utc_hour: int,
    sweep_flag: float = 0.0,
    setup_type: str = "Trend Pullback",
    rs_btc_6: float = 0.0,
    rs_btc_24: float = 0.0,
    mkt_breadth: float = 0.5,
    vwap_val: float | None = None,
    sr_room_r: float = 3.0,
    taker_delta_1: float = 0.0,
    taker_delta_5: float = 0.0,
    efficiency_ratio: float = 0.35,
    adx_slope: float = 0.0,
    rsi_z: float = 0.0,
    log_ret_6: float = 0.0,
    funding_rate_8h: float = 0.0,
    funding_z: float = 0.0,
) -> np.ndarray:
    """Build a strictly stationary, direction-neutral 36-element float64 feature vector."""
    d = 1.0 if direction == "LONG" else -1.0
    safe_close = max(close, 1e-12)
    safe_atr = max(atr_v, safe_close * 1e-4, 1e-12)
    rng = max(high - low, 1e-12)

    body_signed = d * (close - open_) / rng
    if direction == "LONG":
        adverse_wick = max(0.0, high - max(open_, close)) / rng
    else:
        adverse_wick = max(0.0, min(open_, close) - low) / rng

    bb_sq = (bb_width / bb_width_avg) if (bb_width_avg and bb_width_avg > 0) else 1.0
    vol_reg = (atr_v / atr_med) if (atr_med and atr_med > 0) else 1.0
    log_vr = float(np.log(max(vol_ratio, 0.1)))
    theta = 2.0 * np.pi * (float(utc_hour) / 24.0)

    is_breakout = 1.0 if setup_type in ("Volume Breakout", "Breakout Retest", "Squeeze Release") else 0.0
    is_reversal = 1.0 if setup_type == "Liquidity Sweep" else 0.0
    breadth_aligned = d * (float(mkt_breadth) - 0.5) * 2.0
    vwap_z = (d * (close - vwap_val) / safe_atr) if (vwap_val is not None and vwap_val > 0) else 0.0
    atr_pct_norm = (atr_v / safe_close) * 100.0 / 2.0  # ~0.5..2.0 typical
    # Positive funding penalizes crowded LONGs and favors SHORTs (hence -d)
    funding_bps_norm = -d * (float(funding_rate_8h) * 10_000.0) / 10.0

    feats = np.array(
        [
            float(np.clip(d * htf_bias, -1.0, 1.0)),
            float(np.clip(d * btc_bias, -1.0, 1.0)),
            float(np.clip(d * (close - e20) / safe_atr, -4.0, 4.0)),
            float(np.clip(d * (e20 - e50) / safe_atr, -4.0, 4.0)),
            float(np.clip(d * (close - e200) / safe_atr, -6.0, 6.0)),
            float(np.clip((adx_v - 20.0) / 15.0, -1.5, 3.0)),
            float(np.clip(d * (pdi - mdi) / 40.0, -2.0, 2.0)),
            float(np.clip(d * (rsi_v - 50.0) / 20.0, -2.0, 2.0)),
            float(np.clip(d * (rsi_v - rsi_prev3) / 15.0, -2.5, 2.5)),
            float(np.clip(d * mh / safe_atr, -2.0, 2.0)),
            float(np.clip(d * (mh - mh_prev) / safe_atr, -1.5, 1.5)),
            float(np.clip(log_vr, -2.0, 2.0)),
            float(np.clip(body_signed, -1.0, 1.0)),
            float(np.clip(adverse_wick, 0.0, 1.0)),
            float(np.clip(bb_sq, 0.2, 3.0)),
            float(np.clip(vol_reg, 0.3, 3.0)),
            float(np.clip(sweep_flag, 0.0, 1.0)),
            float(np.clip(stop_dist / safe_atr, 0.4, 4.0)),
            float(np.sin(theta)),
            float(np.cos(theta)),
            # v3 features
            is_breakout,
            is_reversal,
            float(np.clip(d * rs_btc_6, -8.0, 8.0)),
            float(np.clip(d * rs_btc_24, -12.0, 12.0)),
            float(np.clip(breadth_aligned, -1.0, 1.0)),
            float(np.clip(vwap_z, -4.0, 4.0)),
            float(np.clip(sr_room_r, 0.0, 6.0)),
            float(np.clip(d * taker_delta_1, -1.0, 1.0)),
            float(np.clip(d * taker_delta_5, -1.0, 1.0)),
            float(np.clip(efficiency_ratio, 0.0, 1.0)),
            float(np.clip(adx_slope / 10.0, -2.0, 2.0)),
            # v4 stationary features
            float(np.clip(d * rsi_z, -3.5, 3.5)),
            float(np.clip(d * log_ret_6 / 0.03, -4.0, 4.0)),
            float(np.clip(atr_pct_norm, 0.0, 5.0)),
            float(np.clip(funding_bps_norm, -3.0, 3.0)),
            float(np.clip(-d * funding_z, -3.5, 3.5)),
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def extract_sequence_features(
    ind: dict[str, np.ndarray],
    i: int,
    direction: str,
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """Build a causal (seq_len, 8) stationary, direction-neutral sequence ending at closed bar `i`."""
    n_ch = len(SEQ_FEATURE_NAMES)
    out = np.zeros((seq_len, n_ch), dtype=np.float64)
    if i < 0 or i >= len(ind["close"]):
        return out
    d = 1.0 if direction == "LONG" else -1.0
    closes = ind["close"]
    opens = ind["open"]
    highs = ind["high"]
    lows = ind["low"]
    vols = ind["volume"]
    vol_avg = ind["vol_avg"]
    rsi_a = ind["rsi"]
    atr_a = ind["atr"]
    e20_a = ind["e20"]
    td1_a = ind["td1"]

    start = i - seq_len + 1
    for k in range(seq_len):
        t = start + k
        if t < 0:
            continue
        c = float(closes[t])
        o = float(opens[t])
        h = float(highs[t])
        lo = float(lows[t])
        safe_c = max(c, 1e-12)
        atr_v = float(atr_a[t]) if np.isfinite(atr_a[t]) and atr_a[t] > 0 else safe_c * 0.005
        safe_atr = max(atr_v, safe_c * 1e-4, 1e-12)
        rng = max(h - lo, 1e-12)
        if t > 0 and closes[t - 1] > 0 and c > 0:
            ret1 = d * float(np.log(c / float(closes[t - 1]))) / 0.01
        else:
            ret1 = 0.0
        body = d * (c - o) / rng
        if d > 0:
            adv_wick = max(0.0, h - max(o, c)) / rng
        else:
            adv_wick = max(0.0, min(o, c) - lo) / rng
        va = float(vol_avg[t]) if np.isfinite(vol_avg[t]) and vol_avg[t] > 0 else float(vols[t])
        vr = (float(vols[t]) / va) if va > 0 else 1.0
        rsi_v = float(rsi_a[t]) if np.isfinite(rsi_a[t]) else 50.0
        e20_v = float(e20_a[t]) if np.isfinite(e20_a[t]) else c
        td1_v = float(td1_a[t]) if np.isfinite(td1_a[t]) else 0.0

        out[k, 0] = np.clip(ret1, -5.0, 5.0)
        out[k, 1] = np.clip(body, -1.0, 1.0)
        out[k, 2] = np.clip(adv_wick, 0.0, 1.0)
        out[k, 3] = np.clip(np.log(max(vr, 0.1)), -2.0, 2.0)
        out[k, 4] = np.clip(d * (rsi_v - 50.0) / 20.0, -2.5, 2.5)
        out[k, 5] = np.clip((safe_atr / safe_c) * 100.0 / 2.0, 0.0, 5.0)
        out[k, 6] = np.clip(d * (c - e20_v) / safe_atr, -4.0, 4.0)
        out[k, 7] = np.clip(d * td1_v, -1.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def _logit(p: float) -> float:
    pc = float(np.clip(p, 1e-6, 1.0 - 1e-6))
    return float(np.log(pc / (1.0 - pc)))


def _eval_tree(node: dict[str, Any] | float, x: np.ndarray, default_op: str = "<=") -> float:
    while isinstance(node, dict):
        val = x[node["f"]]
        op = node.get("op", default_op)
        go_left = (np.float32(val) < np.float32(node["t"])) if op == "<" else (val <= node["t"])
        node = node["l"] if go_left else node["r"]
    return float(node)


def _eval_tree_batch(node: dict[str, Any] | float, X: np.ndarray, default_op: str = "<=") -> np.ndarray:
    if not isinstance(node, dict):
        return np.full(X.shape[0], float(node), dtype=np.float64)
    col = X[:, node["f"]]
    op = node.get("op", default_op)
    left_mask = (col.astype(np.float32) < np.float32(node["t"])) if op == "<" else (col <= node["t"])
    out = np.empty(X.shape[0], dtype=np.float64)
    if left_mask.any():
        out[left_mask] = _eval_tree_batch(node["l"], X[left_mask], default_op=default_op)
    right_mask = ~left_mask
    if right_mask.any():
        out[right_mask] = _eval_tree_batch(node["r"], X[right_mask], default_op=default_op)
    return out


class PureNumpyGBDT:
    """Portable pure-NumPy binary log-loss tree ensemble (native, LightGBM, or XGBoost trees)."""

    def __init__(
        self,
        trees: list[dict[str, Any] | float] | None = None,
        base_logit: float = 0.0,
        lr: float = 0.06,
        split_op: str = "<=",
        family: str = "numpy_gbdt",
    ) -> None:
        self.trees = trees or []
        self.base_logit = float(base_logit)
        self.lr = float(lr)
        self.split_op = split_op if split_op in ("<=", "<") else "<="
        self.family = family

    def _build_node(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        idx: np.ndarray,
        feat_subset: np.ndarray,
        depth: int,
        max_depth: int,
        min_samples_leaf: int,
        l2_lambda: float,
        gamma: float,
    ) -> dict[str, Any] | float:
        g_sum = float(g[idx].sum())
        h_sum = float(h[idx].sum())
        leaf_val = -g_sum / (h_sum + l2_lambda)
        if depth >= max_depth or len(idx) < 2 * min_samples_leaf:
            return round(leaf_val, 6)

        base_score = (g_sum * g_sum) / (h_sum + l2_lambda)
        best_gain = gamma
        best_feat = -1
        best_thresh = 0.0

        X_sub = X[idx]
        g_sub = g[idx]
        h_sub = h[idx]

        for f in feat_subset:
            col = X_sub[:, f]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            if len(qs) == 0:
                continue
            for t in qs:
                lm = col <= t
                n_l = int(lm.sum())
                if n_l < min_samples_leaf or (len(idx) - n_l) < min_samples_leaf:
                    continue
                gl = float(g_sub[lm].sum())
                hl = float(h_sub[lm].sum())
                gr = g_sum - gl
                hr = h_sum - hl
                gain = 0.5 * (
                    (gl * gl) / (hl + l2_lambda)
                    + (gr * gr) / (hr + l2_lambda)
                    - base_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(t)

        if best_feat < 0:
            return round(leaf_val, 6)

        left_mask = X_sub[:, best_feat] <= best_thresh
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        return {
            "f": best_feat,
            "t": round(best_thresh, 6),
            "l": self._build_node(
                X, g, h, left_idx, feat_subset, depth + 1, max_depth, min_samples_leaf, l2_lambda, gamma
            ),
            "r": self._build_node(
                X, g, h, right_idx, feat_subset, depth + 1, max_depth, min_samples_leaf, l2_lambda, gamma
            ),
        }

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        n_estimators: int = 90,
        max_depth: int = 2,
        lr: float = 0.06,
        min_samples_leaf: int = 60,
        l2_lambda: float = 18.0,
        gamma: float = 0.15,
        subsample: float = 0.75,
        colsample: float = 0.65,
        early_stop_rounds: int = 15,
        sample_weight: np.ndarray | None = None,
        seed: int = 42,
    ) -> "PureNumpyGBDT":
        rng = np.random.default_rng(seed)
        X_tr = np.asarray(X_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        n_samples, n_features = X_tr.shape
        if sample_weight is None:
            sw = np.ones(n_samples, dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64)
            sw = sw / max(float(sw.mean()), 1e-12)

        p0 = float(np.clip(np.average(y_tr, weights=sw), 0.05, 0.95))
        self.base_logit = _logit(p0)
        self.lr = float(lr)
        self.split_op = "<="
        self.family = "numpy_gbdt"
        self.trees = []

        logits_tr = np.full(n_samples, self.base_logit, dtype=np.float64)
        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        logits_val = np.full(len(X_val), self.base_logit, dtype=np.float64) if has_val else np.array([])

        best_val_ll = 999.0
        best_n = 0
        stale = 0
        sub_n = max(100, int(n_samples * subsample))
        col_n = max(4, int(n_features * colsample))

        for _ in range(n_estimators):
            p = _sigmoid(logits_tr)
            g = sw * (p - y_tr)
            h = sw * np.maximum(p * (1.0 - p), 1e-4)

            idx = rng.choice(n_samples, size=min(sub_n, n_samples), replace=False)
            feats = rng.choice(n_features, size=min(col_n, n_features), replace=False)
            tree = self._build_node(
                X_tr, g, h, idx, feats, 0, max_depth, min_samples_leaf, l2_lambda, gamma
            )
            self.trees.append(tree)
            logits_tr += self.lr * _eval_tree_batch(tree, X_tr, default_op=self.split_op)

            if has_val:
                logits_val += self.lr * _eval_tree_batch(tree, X_val, default_op=self.split_op)  # type: ignore[arg-type]
                pv = np.clip(_sigmoid(logits_val), 1e-6, 1.0 - 1e-6)
                ll = -float(np.mean(y_val * np.log(pv) + (1.0 - y_val) * np.log(1.0 - pv)))
                if ll < best_val_ll - 1e-5:
                    best_val_ll = ll
                    best_n = len(self.trees)
                    stale = 0
                else:
                    stale += 1
                    if stale >= early_stop_rounds:
                        break

        if has_val and best_n > 0:
            self.trees = self.trees[:best_n]
        return self

    def predict_raw(self, x: np.ndarray) -> float:
        z = self.base_logit
        op = self.split_op
        for tree in self.trees:
            z += self.lr * _eval_tree(tree, x, default_op=op)
        return float(z)

    def predict_raw_batch(self, X: np.ndarray) -> np.ndarray:
        z = np.full(X.shape[0], self.base_logit, dtype=np.float64)
        op = self.split_op
        for tree in self.trees:
            z += self.lr * _eval_tree_batch(tree, X, default_op=op)
        return z

    def predict_proba(self, x: np.ndarray) -> float:
        return float(np.clip(_sigmoid(self.predict_raw(x)), 0.05, 0.95))

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        return np.clip(_sigmoid(self.predict_raw_batch(X)), 0.05, 0.95)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "split_op": self.split_op,
            "base_logit": round(self.base_logit, 8),
            "lr": round(self.lr, 6),
            "trees": self.trees,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PureNumpyGBDT | None":
        if not data or not isinstance(data.get("trees"), list) or len(data["trees"]) == 0:
            return None
        return cls(
            trees=data["trees"],
            base_logit=float(data.get("base_logit", 0.0)),
            lr=float(data.get("lr", 0.06)),
            split_op=str(data.get("split_op", "<=")),
            family=str(data.get("family", "numpy_gbdt")),
        )


def _convert_lgbm_node(node: dict[str, Any]) -> dict[str, Any] | float:
    if "leaf_value" in node:
        return round(float(node["leaf_value"]), 8)
    return {
        "f": int(node["split_feature"]),
        "t": float(node["threshold"]),
        "l": _convert_lgbm_node(node["left_child"]),
        "r": _convert_lgbm_node(node["right_child"]),
    }


def export_lightgbm_booster(booster: Any) -> PureNumpyGBDT:
    """Export a fitted LightGBM Booster (binary or regression) into a portable pure-NumPy tree ensemble."""
    dumped = booster.dump_model()
    trees = [_convert_lgbm_node(t["tree_structure"]) for t in dumped["tree_info"]]
    # LightGBM embeds init score directly in tree 0 leaves when boost_from_average=True,
    # and leaf values already include learning_rate shrinkage -> lr=1.0, base_logit=0.0.
    return PureNumpyGBDT(trees=trees, base_logit=0.0, lr=1.0, split_op="<=", family="lightgbm")


def _convert_xgb_node(node: dict[str, Any], feat_map: dict[str, int]) -> dict[str, Any] | float:
    if "leaf" in node:
        return round(float(node["leaf"]), 8)
    fname = str(node["split"])
    fidx = feat_map[fname] if fname in feat_map else int(fname.lstrip("f"))
    yes_id = int(node["yes"])
    no_id = int(node["no"])
    children = {int(c["nodeid"]): c for c in node["children"]}
    return {
        "f": fidx,
        "t": float(node["split_condition"]),
        "l": _convert_xgb_node(children[yes_id], feat_map),
        "r": _convert_xgb_node(children[no_id], feat_map),
    }


def export_xgboost_booster(
    booster: Any,
    feature_names: list[str] | tuple[str, ...] = FEATURE_NAMES,
    *,
    is_regression: bool = False,
) -> PureNumpyGBDT:
    """Export a fitted XGBoost Booster (binary:logistic or reg:squarederror) into pure NumPy."""
    cfg = json.loads(booster.save_config())
    raw_base = str(cfg["learner"]["learner_model_param"].get("base_score", "0.0" if is_regression else "0.5")).strip("[] ")
    # Handle multi-value bracket strings if ever emitted
    first_val = raw_base.split(",")[0].strip()
    base_val = float(first_val)
    base_logit = base_val if is_regression else (_logit(base_val) if 0.0 < base_val < 1.0 else base_val)
    feat_map = {name: idx for idx, name in enumerate(feature_names)}
    raw_trees = booster.get_dump(dump_format="json")
    trees = [_convert_xgb_node(json.loads(rt), feat_map) for rt in raw_trees]
    # XGBoost leaf values already include eta shrinkage -> lr=1.0, split_op="<".
    return PureNumpyGBDT(trees=trees, base_logit=base_logit, lr=1.0, split_op="<", family="xgboost")


class PureNumpyLinear:
    """Weighted L2 Ridge regression baseline for Net-R prediction (portable JSON export)."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        l2_reg: float = 200.0,
    ) -> None:
        n = len(FEATURE_NAMES)
        self.weights = np.zeros(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.mean = np.zeros(n, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = (
            np.ones(n, dtype=np.float64)
            if std is None
            else np.where(np.asarray(std, dtype=np.float64) < 1e-8, 1.0, np.asarray(std, dtype=np.float64))
        )
        self.l2_reg = float(l2_reg)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        l2_reg: float = 200.0,
    ) -> "PureNumpyLinear":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = X.shape[0]
        sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(float(sw.mean()), 1e-12)
        self.mean = np.average(X, axis=0, weights=sw)
        var = np.average((X - self.mean) ** 2, axis=0, weights=sw)
        std = np.sqrt(np.maximum(var, 0.0))
        self.std = np.where(std < 1e-8, 1.0, std)
        Xn = (X - self.mean) / self.std
        y_mean = float(np.average(y, weights=sw))
        yc = y - y_mean
        sw_X = Xn * sw[:, None]
        gram = sw_X.T @ Xn + float(l2_reg) * np.eye(Xn.shape[1], dtype=np.float64)
        rhs = sw_X.T @ yc
        self.weights = np.linalg.solve(gram, rhs)
        self.bias = y_mean
        self.l2_reg = float(l2_reg)
        return self

    def predict_raw(self, x: np.ndarray) -> float:
        xn = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return float(xn @ self.weights + self.bias)

    def predict_raw_batch(self, X: np.ndarray) -> np.ndarray:
        Xn = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return Xn @ self.weights + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": "ridge_linear",
            "l2_reg": round(self.l2_reg, 4),
            "weights": [round(float(v), 6) for v in self.weights],
            "bias": round(self.bias, 6),
            "mean": [round(float(v), 6) for v in self.mean],
            "std": [round(float(v), 6) for v in self.std],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PureNumpyLinear | None":
        if not data or not isinstance(data.get("weights"), list):
            return None
        return cls(
            weights=np.array(data["weights"], dtype=np.float64),
            bias=float(data.get("bias", 0.0)),
            mean=np.array(data["mean"], dtype=np.float64),
            std=np.array(data["std"], dtype=np.float64),
            l2_reg=float(data.get("l2_reg", 200.0)),
        )


class PureNumpyMLP:
    """Compact regularized pure-NumPy MLP (36 -> 24 -> 12 -> 1, tanh) for Net-R prediction."""

    def __init__(
        self,
        params: dict[str, np.ndarray] | None = None,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        hidden: tuple[int, int] = (24, 12),
    ) -> None:
        self.hidden = hidden
        self.params = params or {}
        n = len(FEATURE_NAMES)
        self.mean = np.zeros(n, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = (
            np.ones(n, dtype=np.float64)
            if std is None
            else np.where(np.asarray(std, dtype=np.float64) < 1e-8, 1.0, np.asarray(std, dtype=np.float64))
        )

    def _forward(self, Xn: np.ndarray, params: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h1 = np.tanh(Xn @ params["W1"] + params["b1"])
        h2 = np.tanh(h1 @ params["W2"] + params["b2"])
        out = (h2 @ params["W3"] + params["b3"]).ravel()
        return h1, h2, out

    def fit(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        epochs: int = 80,
        batch_size: int = 256,
        lr: float = 2e-3,
        weight_decay: float = 0.08,
        patience: int = 12,
        seed: int = 42,
    ) -> "PureNumpyMLP":
        rng = np.random.default_rng(seed)
        X_tr = np.asarray(X_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        n, d = X_tr.shape
        sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(float(sw.mean()), 1e-12)

        self.mean = np.average(X_tr, axis=0, weights=sw)
        var = np.average((X_tr - self.mean) ** 2, axis=0, weights=sw)
        std = np.sqrt(np.maximum(var, 0.0))
        self.std = np.where(std < 1e-8, 1.0, std)
        Xn = np.clip((X_tr - self.mean) / self.std, -5.0, 5.0)
        Xn_val = np.clip((np.asarray(X_val, dtype=np.float64) - self.mean) / self.std, -5.0, 5.0) if (X_val is not None and len(X_val) > 0) else None
        yv = np.asarray(y_val, dtype=np.float64) if y_val is not None else None

        h1_dim, h2_dim = self.hidden
        params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / d), (d, h1_dim)),
            "b1": np.zeros(h1_dim, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(1.0 / h1_dim), (h1_dim, h2_dim)),
            "b2": np.zeros(h2_dim, dtype=np.float64),
            "W3": rng.normal(0.0, np.sqrt(1.0 / h2_dim), (h2_dim, 1)),
            "b3": np.array([float(np.average(y_tr, weights=sw))], dtype=np.float64),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        best_loss = float("inf")
        best_params = {k: v.copy() for k, v in params.items()}
        stale = 0

        for _epoch in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                xb, yb, wb = Xn[idx], y_tr[idx], sw[idx]
                w_sum = max(float(wb.sum()), 1e-12)
                h1, h2, pred = self._forward(xb, params)
                d_out = (2.0 * wb * (pred - yb) / w_sum)[:, None]

                grads = {
                    "W3": h2.T @ d_out + weight_decay * params["W3"],
                    "b3": d_out.sum(axis=0),
                }
                d_h2 = (d_out @ params["W3"].T) * (1.0 - h2 * h2)
                grads["W2"] = h1.T @ d_h2 + weight_decay * params["W2"]
                grads["b2"] = d_h2.sum(axis=0)
                d_h1 = (d_h2 @ params["W2"].T) * (1.0 - h1 * h1)
                grads["W1"] = xb.T @ d_h1 + weight_decay * params["W1"]
                grads["b1"] = d_h1.sum(axis=0)

                step += 1
                for k in params:
                    g = np.clip(grads[k], -5.0, 5.0)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    mh = m_adam[k] / (1.0 - 0.9 ** step)
                    vh = v_adam[k] / (1.0 - 0.999 ** step)
                    params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

            if Xn_val is not None and yv is not None:
                _, _, pv = self._forward(Xn_val, params)
                loss = float(np.mean((pv - yv) ** 2))
            else:
                _, _, pt = self._forward(Xn, params)
                loss = float(np.average((pt - y_tr) ** 2, weights=sw))
            if loss < best_loss - 1e-6:
                best_loss = loss
                best_params = {k: v.copy() for k, v in params.items()}
                stale = 0
            else:
                stale += 1
                if Xn_val is not None and stale >= patience:
                    break

        self.params = best_params
        return self

    def predict_raw_batch(self, X: np.ndarray) -> np.ndarray:
        if not self.params:
            return np.zeros(len(X), dtype=np.float64)
        Xn = np.clip((np.asarray(X, dtype=np.float64) - self.mean) / self.std, -5.0, 5.0)
        _, _, out = self._forward(Xn, self.params)
        return out

    def predict_raw(self, x: np.ndarray) -> float:
        return float(self.predict_raw_batch(np.asarray(x, dtype=np.float64)[None, :])[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": "numpy_mlp",
            "hidden": list(self.hidden),
            "mean": [round(float(v), 5) for v in self.mean],
            "std": [round(float(v), 5) for v in self.std],
            "params": {k: np.round(v, 5).tolist() for k, v in self.params.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PureNumpyMLP | None":
        if not data or not isinstance(data.get("params"), dict) or "W1" not in data["params"]:
            return None
        params = {k: np.array(v, dtype=np.float64) for k, v in data["params"].items()}
        h = tuple(int(v) for v in (data.get("hidden") or [24, 12]))
        return cls(
            params=params,
            mean=np.array(data["mean"], dtype=np.float64),
            std=np.array(data["std"], dtype=np.float64),
            hidden=(h[0], h[1]),
        )


class PureNumpyTCN:
    """Compact Dilated Causal 1D TCN (seq 16x8 -> Conv(k=3,d=1) -> ResConv(k=3,d=2) -> Linear).

    Zero PyTorch dependency; pure-NumPy forward inference runs in <0.1 ms per candidate.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray] | None = None,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        seq_len: int = SEQ_LEN,
        in_ch: int = len(SEQ_FEATURE_NAMES),
        hid_ch: int = 8,
    ) -> None:
        self.seq_len = int(seq_len)
        self.in_ch = int(in_ch)
        self.hid_ch = int(hid_ch)
        self.params = params or {}
        self.mean = np.zeros(self.in_ch, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = (
            np.ones(self.in_ch, dtype=np.float64)
            if std is None
            else np.where(np.asarray(std, dtype=np.float64) < 1e-8, 1.0, np.asarray(std, dtype=np.float64))
        )

    @staticmethod
    def _causal_conv_forward(
        X: np.ndarray,
        W: np.ndarray,
        b: np.ndarray,
        dilation: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causal Conv1D: X (B, T, Cin), W (3, Cin, Cout) -> pre-act Z (B, T, Cout), cols (B, T, 3*Cin)."""
        B, T, Cin = X.shape
        k = W.shape[0]
        pad = (k - 1) * dilation
        Xp = np.pad(X, ((0, 0), (pad, 0), (0, 0)), mode="constant")
        slices = [Xp[:, pad - (k - 1 - m) * dilation:pad - (k - 1 - m) * dilation + T, :] for m in range(k)]
        cols = np.concatenate(slices, axis=2)  # (B, T, k*Cin)
        Z = cols @ W.reshape(k * Cin, -1) + b
        return Z, cols

    @staticmethod
    def _causal_conv_backward(
        dZ: np.ndarray,
        cols: np.ndarray,
        W: np.ndarray,
        dilation: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact gradient of _causal_conv_forward wrt X, W, b."""
        B, T, _ = dZ.shape
        k, Cin, Cout = W.shape
        dZ_flat = dZ.reshape(B * T, Cout)
        cols_flat = cols.reshape(B * T, k * Cin)
        dW = (cols_flat.T @ dZ_flat).reshape(k, Cin, Cout)
        db = dZ_flat.sum(axis=0)
        dcols = (dZ_flat @ W.reshape(k * Cin, Cout).T).reshape(B, T, k, Cin)
        dX = np.zeros((B, T, Cin), dtype=np.float64)
        for m in range(k):
            shift = (k - 1 - m) * dilation
            if shift == 0:
                dX += dcols[:, :, m, :]
            elif shift < T:
                dX[:, :T - shift, :] += dcols[:, shift:, m, :]
        return dX, dW, db

    def _forward(
        self,
        Xn: np.ndarray,
        params: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        Z1, c1 = self._causal_conv_forward(Xn, params["W1"], params["b1"], dilation=1)
        H1 = np.tanh(Z1)
        Z2, c2 = self._causal_conv_forward(H1, params["W2"], params["b2"], dilation=2)
        H2 = np.tanh(Z2 + H1)  # residual temporal block
        pool_mean = H2.mean(axis=1)
        pool_last = H2[:, -1, :]
        feat = np.concatenate([pool_mean, pool_last], axis=1)  # (B, 2*hid_ch)
        out = (feat @ params["W_out"] + params["b_out"]).ravel()
        cache = {"Xn": Xn, "c1": c1, "H1": H1, "c2": c2, "H2": H2, "feat": feat}
        return out, cache

    def fit(
        self,
        S_tr: np.ndarray,
        y_tr: np.ndarray,
        *,
        S_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        epochs: int = 55,
        batch_size: int = 256,
        lr: float = 2.5e-3,
        weight_decay: float = 0.08,
        patience: int = 10,
        seed: int = 101,
    ) -> "PureNumpyTCN":
        rng = np.random.default_rng(seed)
        S_tr = np.asarray(S_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        n, T, Cin = S_tr.shape
        self.seq_len = int(T)
        self.in_ch = int(Cin)
        sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / max(float(sw.mean()), 1e-12)

        flat_w = np.repeat(sw, T)
        flat_S = S_tr.reshape(n * T, Cin)
        self.mean = np.average(flat_S, axis=0, weights=flat_w)
        var = np.average((flat_S - self.mean) ** 2, axis=0, weights=flat_w)
        std = np.sqrt(np.maximum(var, 0.0))
        self.std = np.where(std < 1e-8, 1.0, std)
        Sn = np.clip((S_tr - self.mean) / self.std, -5.0, 5.0)
        Sn_val = (
            np.clip((np.asarray(S_val, dtype=np.float64) - self.mean) / self.std, -5.0, 5.0)
            if (S_val is not None and len(S_val) > 0)
            else None
        )
        yv = np.asarray(y_val, dtype=np.float64) if y_val is not None else None

        C = self.hid_ch
        params: dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / (3 * Cin)), (3, Cin, C)),
            "b1": np.zeros(C, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(1.0 / (3 * C)), (3, C, C)),
            "b2": np.zeros(C, dtype=np.float64),
            "W_out": rng.normal(0.0, np.sqrt(1.0 / (2 * C)), (2 * C, 1)),
            "b_out": np.array([float(np.average(y_tr, weights=sw))], dtype=np.float64),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}
        step = 0
        best_loss = float("inf")
        best_params = {k: v.copy() for k, v in params.items()}
        stale = 0

        for _epoch in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                sb, yb, wb = Sn[idx], y_tr[idx], sw[idx]
                w_sum = max(float(wb.sum()), 1e-12)
                pred, cache = self._forward(sb, params)
                d_out = (2.0 * wb * (pred - yb) / w_sum)[:, None]

                grads: dict[str, np.ndarray] = {
                    "W_out": cache["feat"].T @ d_out + weight_decay * params["W_out"],
                    "b_out": d_out.sum(axis=0),
                }
                d_feat = d_out @ params["W_out"].T
                d_mean = d_feat[:, :C]
                d_last = d_feat[:, C:]
                d_H2 = np.broadcast_to(d_mean[:, None, :] / T, cache["H2"].shape).copy()
                d_H2[:, -1, :] += d_last
                d_act2 = d_H2 * (1.0 - cache["H2"] * cache["H2"])

                d_H1_conv, dW2, db2 = self._causal_conv_backward(d_act2, cache["c2"], params["W2"], dilation=2)
                grads["W2"] = dW2 + weight_decay * params["W2"]
                grads["b2"] = db2
                d_H1 = d_H1_conv + d_act2  # residual gradient
                d_Z1 = d_H1 * (1.0 - cache["H1"] * cache["H1"])
                _, dW1, db1 = self._causal_conv_backward(d_Z1, cache["c1"], params["W1"], dilation=1)
                grads["W1"] = dW1 + weight_decay * params["W1"]
                grads["b1"] = db1

                step += 1
                for k in params:
                    g = np.clip(grads[k], -5.0, 5.0)
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    mh = m_adam[k] / (1.0 - 0.9 ** step)
                    vh = v_adam[k] / (1.0 - 0.999 ** step)
                    params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

            if Sn_val is not None and yv is not None:
                pv, _ = self._forward(Sn_val, params)
                loss = float(np.mean((pv - yv) ** 2))
            else:
                pt, _ = self._forward(Sn, params)
                loss = float(np.average((pt - y_tr) ** 2, weights=sw))
            if loss < best_loss - 1e-6:
                best_loss = loss
                best_params = {k: v.copy() for k, v in params.items()}
                stale = 0
            else:
                stale += 1
                if Sn_val is not None and stale >= patience:
                    break

        self.params = best_params
        return self

    def predict_raw_batch(self, S: np.ndarray) -> np.ndarray:
        if not self.params:
            return np.zeros(len(S), dtype=np.float64)
        Sn = np.clip((np.asarray(S, dtype=np.float64) - self.mean) / self.std, -5.0, 5.0)
        out, _ = self._forward(Sn, self.params)
        return out

    def predict_raw(self, seq: np.ndarray) -> float:
        return float(self.predict_raw_batch(np.asarray(seq, dtype=np.float64)[None, :, :])[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": "numpy_tcn",
            "seq_len": self.seq_len,
            "in_ch": self.in_ch,
            "hid_ch": self.hid_ch,
            "mean": [round(float(v), 5) for v in self.mean],
            "std": [round(float(v), 5) for v in self.std],
            "params": {k: np.round(v, 5).tolist() for k, v in self.params.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PureNumpyTCN | None":
        if not data or not isinstance(data.get("params"), dict) or "W1" not in data["params"]:
            return None
        params = {k: np.array(v, dtype=np.float64) for k, v in data["params"].items()}
        return cls(
            params=params,
            mean=np.array(data["mean"], dtype=np.float64),
            std=np.array(data["std"], dtype=np.float64),
            seq_len=int(data.get("seq_len", SEQ_LEN)),
            in_ch=int(data.get("in_ch", len(SEQ_FEATURE_NAMES))),
            hid_ch=int(data.get("hid_ch", 8)),
        )


def compute_model_agreement(
    preds: dict[str, float],
    *,
    is_regression: bool = True,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Summarize directional agreement across independent base models (excludes 'ensemble')."""
    base_keys = [k for k in BASE_MODEL_ORDER if k in preds]
    if not base_keys:
        base_keys = [k for k in preds if k not in ("ensemble", "active")]
    if not base_keys:
        return {"label": "Single", "pos_count": 0, "neg_count": 0, "total": 0, "aligned_count": 0}
    pos = 0
    neg = 0
    for k in base_keys:
        v = float(preds[k])
        if is_regression:
            if v > 0.0:
                pos += 1
            elif v < 0.0:
                neg += 1
        else:
            cut = float((thresholds or {}).get(k, 0.50))
            if v >= cut:
                pos += 1
            else:
                neg += 1
    tot = len(base_keys)
    maj = max(pos, neg)
    sign_tag = "+" if pos >= neg else "-"
    if pos == tot:
        label = f"Agree {tot}/{tot} (+)"
    elif neg == tot:
        label = f"Agree {tot}/{tot} (-)"
    elif maj >= max(2, tot - 1):
        label = f"Mostly Agree {maj}/{tot} ({sign_tag})"
    else:
        label = f"Split {maj}/{tot} ({sign_tag})"
    return {
        "label": label,
        "pos_count": pos,
        "neg_count": neg,
        "total": tot,
        "aligned_count": maj,
    }


def _psi_histogram(values: np.ndarray, inner: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=np.r_[-np.inf, inner, np.inf])
    p = np.maximum(counts / counts.sum(), 1e-4)
    return p / p.sum()


def _psi_sample(values: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(values, dtype=np.float64)
    return arr if arr.ndim == 1 and len(arr) >= 20 and np.isfinite(arr).all() else None


def _psi_edges(values: np.ndarray, bins: int) -> np.ndarray:
    # Keep endpoints as cuts, so movement away from a constant or tied
    # reference has a separate bucket. Never round edges before inference.
    q = np.unique(np.quantile(values, np.linspace(0., 1., bins + 1)))
    upper = np.nextafter(q[-1], np.inf)
    return np.unique(np.r_[q, upper]) if np.isfinite(upper) else q


def _psi_divergence(exp: np.ndarray, act: np.ndarray) -> float:
    return float(np.sum((act - exp) * np.log(act / exp)))


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10,
                edges: np.ndarray | None = None) -> float:
    """Return NaN for unavailable/invalid drift, never a false zero."""
    exp, act = _psi_sample(expected), _psi_sample(actual)
    if exp is None or act is None or bins < 2:
        return float("nan")
    if edges is None:
        inner = _psi_edges(exp, bins)
    else:
        full = np.asarray(edges, dtype=np.float64)
        if full.ndim != 1 or len(full) < 3 or not np.isneginf(full[0]) or not np.isposinf(full[-1]):
            return float("nan")
        inner = full[1:-1]
    if not len(inner) or not np.isfinite(inner).all() or not np.all(np.diff(inner) > 0):
        return float("nan")
    return _psi_divergence(_psi_histogram(exp, inner), _psi_histogram(act, inner))


def build_reference_profile(X: np.ndarray, probs: np.ndarray, bins: int = 10, *, names=FEATURE_NAMES) -> dict[str, Any]:
    """Versioned, full-coverage reference from one model and development data."""
    X = np.asarray(X, dtype=np.float64)
    pred = _psi_sample(probs)
    if X.ndim != 2 or X.shape[1] != len(names) or pred is None or len(pred) != len(X):
        return {}
    feat_edges, feat_pcts = {}, {}
    for idx, name in enumerate(names):
        col = _psi_sample(X[:, idx])
        if col is None:
            return {}
        inner = _psi_edges(col, bins)
        feat_edges[name] = inner.tolist()
        feat_pcts[name] = _psi_histogram(col, inner).tolist()
    inner = _psi_edges(pred, bins)
    return {"schema_version": 2, "feature_edges": feat_edges, "feature_pcts": feat_pcts,
            "pred_edges": inner.tolist(), "pred_pcts": _psi_histogram(pred, inner).tolist()}


def compute_psi_against_profile(ref_profile: dict[str, Any] | None,
                                X_cur: np.ndarray, probs_cur: np.ndarray, *, names=FEATURE_NAMES) -> dict[str, Any]:
    """Return JSON-safe null metrics when coverage, samples or profile are invalid."""
    invalid = {"pred_psi": None, "mean_feature_psi": None, "max_feature_psi": None,
               "valid": False, "feature_psi": {}}
    X_cur = np.asarray(X_cur, dtype=np.float64)
    pred = _psi_sample(probs_cur)
    if (not isinstance(ref_profile, dict) or ref_profile.get("schema_version") != 2
            or X_cur.ndim != 2 or X_cur.shape[1] != len(names)
            or pred is None or len(pred) != len(X_cur)):
        return invalid
    def hist_psi(edges, pcts, vals):
        clean = _psi_sample(vals)
        inner = np.asarray(edges, dtype=np.float64)
        exp = np.asarray(pcts, dtype=np.float64)
        if (clean is None or inner.ndim != 1 or not len(inner) or not np.isfinite(inner).all()
                or not np.all(np.diff(inner) > 0) or exp.shape != (len(inner) + 1,)
                or not np.isfinite(exp).all() or np.any(exp <= 0)
                or not np.isclose(exp.sum(), 1.0, atol=1e-5)):
            raise ValueError("invalid PSI histogram")
        return _psi_divergence(exp / exp.sum(), _psi_histogram(clean, inner))
    try:
        fe, fp = ref_profile["feature_edges"], ref_profile["feature_pcts"]
        values = {name: hist_psi(fe[name], fp[name], X_cur[:, idx])
                  for idx, name in enumerate(names)}
        p = hist_psi(ref_profile["pred_edges"], ref_profile["pred_pcts"], pred)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return invalid
    return {"pred_psi": p, "mean_feature_psi": float(np.mean(list(values.values()))),
            "max_feature_psi": max(values.values()), "valid": True, "feature_psi": values}


class MLMetaRanker:
    """Multi-model pure-NumPy engine: Linear Ridge, LightGBM, XGBoost, MLP, and 1D TCN.

    One model (or weighted ensemble) makes the live call; all other loaded models run in
    shadow on every setup for agreement display and separate weekly outcome scoring.
    """

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        gbdt: PureNumpyGBDT | None = None,
        gbdt_weight: float = 0.0,
        xgb: PureNumpyGBDT | None = None,
        xgb_weight: float = 0.0,
        metadata: dict[str, Any] | None = None,
        *,
        linear_model: PureNumpyLinear | None = None,
        mlp: PureNumpyMLP | None = None,
        tcn: PureNumpyTCN | None = None,
        ensemble_weights: dict[str, float] | None = None,
        active_model_name: str | None = None,
        model_thresholds: dict[str, float] | None = None,
    ) -> None:
        n = len(FEATURE_NAMES)
        self.weights = np.zeros(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.mean = np.zeros(n, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = (
            np.ones(n, dtype=np.float64)
            if std is None
            else np.where(np.asarray(std, dtype=np.float64) < 1e-8, 1.0, np.asarray(std, dtype=np.float64))
        )
        self.gbdt = gbdt if (gbdt is not None and gbdt.trees) else None
        self.xgb = xgb if (xgb is not None and xgb.trees) else None
        self.linear_model = linear_model
        self.mlp = mlp if (mlp is not None and mlp.params) else None
        self.tcn = tcn if (tcn is not None and tcn.params) else None

        raw_gw = float(np.clip(gbdt_weight, 0.0, 1.0)) if self.gbdt is not None else 0.0
        raw_xw = float(np.clip(xgb_weight, 0.0, 1.0)) if self.xgb is not None else 0.0
        if raw_gw + raw_xw > 1.0:
            s = raw_gw + raw_xw
            raw_gw, raw_xw = raw_gw / s, raw_xw / s
        self.gbdt_weight = raw_gw
        self.xgb_weight = raw_xw
        self.lr_weight = max(0.0, 1.0 - self.gbdt_weight - self.xgb_weight)
        self.metadata = metadata or {}

        # Canonical active weights across all available base models
        ew: dict[str, float] = {}
        if ensemble_weights:
            for k, v in ensemble_weights.items():
                # Keep required components even if an artifact is incomplete; inference fails closed.
                if float(v) > 0.0:
                    ew[k] = float(v)
        elif self.is_regression:
            if self.gbdt is not None and self.gbdt_weight > 0.0:
                ew["lgbm"] = self.gbdt_weight
            if self.xgb is not None and self.xgb_weight > 0.0:
                ew["xgb"] = self.xgb_weight
            if not ew and self.linear_model is not None:
                ew["linear"] = 1.0
        if ew:
            tot_ew = sum(ew.values())
            ew = {k: round(v / tot_ew, 6) for k, v in ew.items()}
        self.ensemble_weights = ew
        self.active_model_name = (
            str(active_model_name or self.metadata.get("active_model") or "").strip().lower()
            or ("ensemble" if len(ew) > 1 else (next(iter(ew.keys()), "ensemble")))
        )
        self.model_thresholds: dict[str, float] = {
            str(k): float(v)
            for k, v in (model_thresholds or self.metadata.get("model_thresholds") or {}).items()
            if isinstance(v, (int, float))
        }
        self.loaded = (
            weights is not None
            or self.gbdt is not None
            or self.xgb is not None
            or self.linear_model is not None
            or self.mlp is not None
            or self.tcn is not None
        )

    def model_fingerprints(self) -> dict[str, str]:
        """Identity of exported inference parameters, schema and decision threshold."""
        if not self.loaded or not self.is_regression:
            return {}

        def digest(payload: Any) -> str:
            return hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()

        out: dict[str, str] = {}
        for key, obj in (
            ("linear", self.linear_model),
            ("lgbm", self.gbdt),
            ("xgb", self.xgb),
            ("mlp", self.mlp),
            ("tcn", self.tcn),
        ):
            if obj is not None:
                out[key] = digest({
                    "schema": MODEL_SCHEMA_VERSION,
                    "features": FEATURE_NAMES,
                    "sequence": SEQ_FEATURE_NAMES,
                    "model": obj.to_dict(),
                    "threshold": max(0.0, float(self.model_thresholds.get(key, 0.0))),
                })
        if self.ensemble_weights and set(self.ensemble_weights).issubset(out):
            out["ensemble"] = digest({
                "members": {k: out[k] for k in self.ensemble_weights},
                "weights": self.ensemble_weights,
                "threshold": max(0.0, float(self.model_thresholds.get("ensemble", self.metadata.get("eval_threshold", 0.0)))),
            })
        return out

    def available_base_models(self) -> list[str]:
        out: list[str] = []
        if self.linear_model is not None:
            out.append("linear")
        if self.gbdt is not None:
            out.append("lgbm")
        if self.xgb is not None:
            out.append("xgb")
        if self.mlp is not None:
            out.append("mlp")
        if self.tcn is not None:
            out.append("tcn")
        return out

    def active_components_label(self) -> str:
        """Dynamic short label of the model or ensemble making live calls."""
        if not self.loaded:
            return "OFF"
        if not self.is_regression:
            parts = []
            if self.lr_weight > 0.0:
                parts.append("LR")
            if self.gbdt is not None and self.gbdt_weight > 0.0:
                parts.append("LGB")
            if self.xgb is not None and self.xgb_weight > 0.0:
                parts.append("XGB")
            return "+".join(parts) or "LR"
        if self.active_model_name in self.available_base_models():
            return MODEL_DISPLAY_NAMES.get(self.active_model_name, self.active_model_name.upper())
        parts = [MODEL_DISPLAY_NAMES.get(k, k.upper()) for k in BASE_MODEL_ORDER if self.ensemble_weights.get(k, 0.0) > 0.0]
        return "+".join(parts) or "LGB+XGB"

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        l2_reg: float = 20.0,
        lr: float = 0.05,
        epochs: int = 800,
        sample_weight: np.ndarray | None = None,
    ) -> "MLMetaRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape
        if sample_weight is None:
            sw = np.ones(n_samples, dtype=np.float64)
        else:
            sw = np.asarray(sample_weight, dtype=np.float64)
            sw = sw / max(float(sw.mean()), 1e-12)

        self.mean = np.average(X, axis=0, weights=sw)
        var = np.average((X - self.mean) ** 2, axis=0, weights=sw)
        std = np.sqrt(np.maximum(var, 0.0))
        self.std = np.where(std < 1e-8, 1.0, std)
        Xn = (X - self.mean) / self.std

        w = np.zeros(n_features, dtype=np.float64)
        p_base = float(np.clip(np.average(y, weights=sw), 0.05, 0.95))
        b = _logit(p_base)

        m_w, v_w = np.zeros_like(w), np.zeros_like(w)
        m_b, v_b = 0.0, 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, epochs + 1):
            p = _sigmoid(Xn @ w + b)
            err = sw * (p - y)
            grad_w = (Xn.T @ err) / n_samples + (l2_reg / n_samples) * w
            grad_b = float(np.mean(err))

            m_w = b1 * m_w + (1.0 - b1) * grad_w
            v_w = b2 * v_w + (1.0 - b2) * (grad_w ** 2)
            m_b = b1 * m_b + (1.0 - b1) * grad_b
            v_b = b2 * v_b + (1.0 - b2) * (grad_b ** 2)

            m_w_hat = m_w / (1.0 - b1 ** t)
            v_w_hat = v_w / (1.0 - b2 ** t)
            m_b_hat = m_b / (1.0 - b1 ** t)
            v_b_hat = v_b / (1.0 - b2 ** t)

            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)

        self.weights = w
        self.bias = b
        self.loaded = True
        return self

    def predict_lr(self, x: np.ndarray) -> float:
        xn = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return float(np.clip(_sigmoid(float(xn @ self.weights + self.bias)), 0.05, 0.95))

    def predict_components(self, x: np.ndarray) -> tuple[float, float, float | None]:
        """Return (ensemble_prob, logreg_prob, tree_blend_prob_or_None)."""
        if not self.loaded:
            return 0.50, 0.50, None
        x_arr = np.asarray(x, dtype=np.float64)
        p_lr = self.predict_lr(x_arr)
        p_gb = self.gbdt.predict_proba(x_arr) if (self.gbdt is not None and self.gbdt_weight > 0.0) else None
        p_xgb = self.xgb.predict_proba(x_arr) if (self.xgb is not None and self.xgb_weight > 0.0) else None
        if p_gb is None and p_xgb is None:
            return p_lr, p_lr, None
        tree_w = (self.gbdt_weight if p_gb is not None else 0.0) + (self.xgb_weight if p_xgb is not None else 0.0)
        tree_sum = ((p_gb * self.gbdt_weight) if p_gb is not None else 0.0) + (
            (p_xgb * self.xgb_weight) if p_xgb is not None else 0.0
        )
        p_tree = tree_sum / tree_w if tree_w > 0 else p_lr
        p_ens = self.lr_weight * p_lr + tree_sum
        return float(np.clip(p_ens, 0.05, 0.95)), p_lr, float(np.clip(p_tree, 0.05, 0.95))

    def predict_proba(self, x: np.ndarray) -> float:
        """Predict calibrated win probability P(Win) in [0.05, 0.95] for one feature vector."""
        p_ens, _, _ = self.predict_components(x)
        return p_ens

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self.mean) / self.std
        p_lr = np.clip(_sigmoid(Xn @ self.weights + self.bias), 0.05, 0.95)
        p_ens = self.lr_weight * p_lr
        has_tree = False
        if self.gbdt is not None and self.gbdt_weight > 0.0:
            p_ens = p_ens + self.gbdt_weight * self.gbdt.predict_proba_batch(X)
            has_tree = True
        if self.xgb is not None and self.xgb_weight > 0.0:
            p_ens = p_ens + self.xgb_weight * self.xgb.predict_proba_batch(X)
            has_tree = True
        return np.clip(p_ens if has_tree else p_lr, 0.05, 0.95)

    @property
    def is_regression(self) -> bool:
        return str((self.metadata or {}).get("task", "classification")).lower() == "regression"

    def predict_all_models(
        self,
        x: np.ndarray,
        seq: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Run every loaded live + shadow model on one candidate setup."""
        if not self.loaded:
            return {}
        x_arr = np.asarray(x, dtype=np.float64)
        preds: dict[str, float] = {}
        if self.is_regression:
            if self.linear_model is not None:
                preds["linear"] = float(self.linear_model.predict_raw(x_arr))
            if self.gbdt is not None:
                preds["lgbm"] = float(self.gbdt.predict_raw(x_arr))
            if self.xgb is not None:
                preds["xgb"] = float(self.xgb.predict_raw(x_arr))
            if self.mlp is not None:
                preds["mlp"] = float(self.mlp.predict_raw(x_arr))
            if self.tcn is not None and seq is not None:
                preds["tcn"] = float(self.tcn.predict_raw(seq))
            if self.ensemble_weights:
                num = 0.0
                den = 0.0
                for k, w in self.ensemble_weights.items():
                    if k in preds and w > 0.0:
                        num += w * preds[k]
                        den += w
                required = {k for k, w in self.ensemble_weights.items() if w > 0.0}
                if den > 0.0 and required.issubset(preds) and all(np.isfinite(preds[k]) for k in required):
                    preds["ensemble"] = float(num / den)
            # Never substitute shadow models for a missing calling component.
            return {k: float(v) for k, v in preds.items()}

        p_ens, p_lr, _ = self.predict_components(x_arr)
        preds["linear"] = round(p_lr, 5)
        if self.gbdt is not None:
            preds["lgbm"] = round(self.gbdt.predict_proba(x_arr), 5)
        if self.xgb is not None:
            preds["xgb"] = round(self.xgb.predict_proba(x_arr), 5)
        preds["ensemble"] = round(p_ens, 5)
        return preds

    def predict_all_models_batch(
        self,
        X: np.ndarray,
        S: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        out: dict[str, np.ndarray] = {}
        if self.linear_model is not None:
            out["linear"] = self.linear_model.predict_raw_batch(X_arr)
        if self.gbdt is not None:
            out["lgbm"] = self.gbdt.predict_raw_batch(X_arr) if self.is_regression else self.gbdt.predict_proba_batch(X_arr)
        if self.xgb is not None:
            out["xgb"] = self.xgb.predict_raw_batch(X_arr) if self.is_regression else self.xgb.predict_proba_batch(X_arr)
        if self.mlp is not None:
            out["mlp"] = self.mlp.predict_raw_batch(X_arr)
        if self.tcn is not None and S is not None:
            out["tcn"] = self.tcn.predict_raw_batch(S)
        if self.is_regression and self.ensemble_weights:
            num = np.zeros(X_arr.shape[0], dtype=np.float64)
            den = 0.0
            for k, w in self.ensemble_weights.items():
                if k in out and w > 0.0:
                    num = num + w * out[k]
                    den += w
            required = {k for k, w in self.ensemble_weights.items() if w > 0.0}
            if den > 0.0 and required.issubset(out):
                out["ensemble"] = num / den
        return out

    def predict_expected_r(self, x: np.ndarray, seq: np.ndarray | None = None) -> float:
        """Predict Net-R expectancy using the active Champion model or weighted ensemble."""
        if not self.loaded or not self.is_regression:
            return float("nan")
        preds = self.predict_all_models(x, seq=seq)
        return float(preds.get(self.active_model_name, float("nan")))

    def predict_expected_r_batch(self, X: np.ndarray, S: np.ndarray | None = None) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        out = self.predict_all_models_batch(X_arr, S=S)
        if self.active_model_name in out:
            return out[self.active_model_name]
        return np.full(X_arr.shape[0], np.nan, dtype=np.float64)

    def expected_value_r(self, p_win: float, tp1_r: float = 1.5, tp2_r: float = 2.5, fee_r: float = 0.12) -> float:
        """Conservative E[R]: assumes 50% closed at TP1 and runner hits TP2 half the time (else BE)."""
        avg_win_r = 0.5 * tp1_r + 0.5 * (tp2_r * 0.5)
        return (p_win * avg_win_r) - ((1.0 - p_win) * 1.0) - fee_r

    def save(self, path: Path = WEIGHTS_PATH, metadata: dict[str, Any] | None = None) -> None:
        meta = dict(metadata or self.metadata)
        if self.active_model_name:
            meta.setdefault("active_model", self.active_model_name)
        if self.model_thresholds:
            meta.setdefault("model_thresholds", {k: round(float(v), 5) for k, v in self.model_thresholds.items()})
        if self.ensemble_weights:
            meta.setdefault("ensemble_weights", {k: round(float(v), 4) for k, v in self.ensemble_weights.items()})
        payload: dict[str, Any] = {
            "version": MODEL_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "weights": [round(float(x), 6) for x in self.weights],
            "bias": round(float(self.bias), 6),
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
            "lr_weight": round(float(self.lr_weight), 4),
            "gbdt_weight": round(float(self.gbdt_weight), 4),
            "xgb_weight": round(float(self.xgb_weight), 4),
            "active_model": self.active_model_name,
            "ensemble_weights": {k: round(float(v), 4) for k, v in self.ensemble_weights.items()},
            "model_thresholds": {k: round(float(v), 5) for k, v in self.model_thresholds.items()},
            "gbdt": self.gbdt.to_dict() if self.gbdt is not None else None,
            "xgb": self.xgb.to_dict() if self.xgb is not None else None,
            "linear_model": self.linear_model.to_dict() if self.linear_model is not None else None,
            "mlp": self.mlp.to_dict() if self.mlp is not None else None,
            "tcn": self.tcn.to_dict() if self.tcn is not None else None,
            "metadata": meta,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
        logger.info(
            "Saved multi-model weights (v%d, active=%s, models=%s) to %s",
            MODEL_SCHEMA_VERSION,
            self.active_model_name,
            ",".join(self.available_base_models()),
            path,
        )

    @classmethod
    def load(cls, path: Path = WEIGHTS_PATH) -> "MLMetaRanker":
        if not path.exists():
            logger.info("ML weights %s not found; using neutral fallback.", path)
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("feature_names") != list(FEATURE_NAMES):
                logger.warning(
                    "ML weights feature mismatch (got %d, expected %d); using neutral fallback.",
                    len(data.get("feature_names") or []),
                    len(FEATURE_NAMES),
                )
                return cls()
            gbdt = PureNumpyGBDT.from_dict(data.get("gbdt"))
            xgb = PureNumpyGBDT.from_dict(data.get("xgb"))
            linear_model = PureNumpyLinear.from_dict(data.get("linear_model"))
            mlp = PureNumpyMLP.from_dict(data.get("mlp"))
            tcn = PureNumpyTCN.from_dict(data.get("tcn"))
            meta = data.get("metadata") or {}
            ens_w = data.get("ensemble_weights") or meta.get("ensemble_weights") or None
            m_th = data.get("model_thresholds") or meta.get("model_thresholds") or None
            active_name = data.get("active_model") or meta.get("active_model") or None
            return cls(
                weights=np.array(data["weights"], dtype=np.float64),
                bias=float(data["bias"]),
                mean=np.array(data["mean"], dtype=np.float64),
                std=np.array(data["std"], dtype=np.float64),
                gbdt=gbdt,
                gbdt_weight=float(data.get("gbdt_weight", 0.0)),
                xgb=xgb,
                xgb_weight=float(data.get("xgb_weight", 0.0)),
                metadata=meta,
                linear_model=linear_model,
                mlp=mlp,
                tcn=tcn,
                ensemble_weights=ens_w,
                active_model_name=active_name,
                model_thresholds=m_th,
            )
        except Exception as exc:
            logger.warning("Failed to load ML weights (%s): %s", path, exc)
            return cls()
