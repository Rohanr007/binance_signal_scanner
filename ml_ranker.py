"""Lightweight pure-NumPy ML Meta-Labeler Ensemble (Logistic Regression + XGBoost-style GBDT).

Zero heavy dependencies (no PyTorch / scikit-learn / xgboost required) so GitHub Actions
stays fast (~20s total) and inference runs in <0.3 ms per candidate setup.

Meta-labeling predicts calibrated P(Win) for candidate Trend-Pullback, Breakout,
and Liquidity Sweep setups using 31 stationary, direction-neutral market,
orderflow (CVD/taker delta), relative-strength vs BTC, market-breadth,
S/R room-to-run, VWAP, Kaufman efficiency, and session-time features.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from config import BASE_DIR

logger = logging.getLogger("binance_futures_bot.ml_ranker")

WEIGHTS_PATH: Path = BASE_DIR / "ml_weights.json"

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
    # v3 Institutional quant & orderflow features (11, direction-neutral!)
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
) -> np.ndarray:
    """Build a stationary, direction-neutral 31-element float64 feature vector."""
    d = 1.0 if direction == "LONG" else -1.0
    safe_atr = max(atr_v, close * 1e-4, 1e-12)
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

    is_breakout = 1.0 if setup_type in ("Volume Breakout", "Squeeze Release") else 0.0
    is_reversal = 1.0 if setup_type == "Liquidity Sweep" else 0.0
    breadth_aligned = d * (float(mkt_breadth) - 0.5) * 2.0
    vwap_z = (d * (close - vwap_val) / safe_atr) if (vwap_val is not None and vwap_val > 0) else 0.0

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
            # v3 features (direction-neutral)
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
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def _eval_tree(node: dict[str, Any] | float, x: np.ndarray) -> float:
    while isinstance(node, dict):
        node = node["l"] if x[node["f"]] <= node["t"] else node["r"]
    return float(node)


def _eval_tree_batch(node: dict[str, Any] | float, X: np.ndarray) -> np.ndarray:
    if not isinstance(node, dict):
        return np.full(X.shape[0], float(node), dtype=np.float64)
    left_mask = X[:, node["f"]] <= node["t"]
    out = np.empty(X.shape[0], dtype=np.float64)
    if left_mask.any():
        out[left_mask] = _eval_tree_batch(node["l"], X[left_mask])
    right_mask = ~left_mask
    if right_mask.any():
        out[right_mask] = _eval_tree_batch(node["r"], X[right_mask])
    return out


class PureNumpyGBDT:
    """Shallow, heavily regularized XGBoost-style binary log-loss tree ensemble in pure NumPy."""

    def __init__(
        self,
        trees: list[dict[str, Any] | float] | None = None,
        base_logit: float = 0.0,
        lr: float = 0.06,
    ) -> None:
        self.trees = trees or []
        self.base_logit = float(base_logit)
        self.lr = float(lr)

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
            return round(leaf_val, 5)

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
            return round(leaf_val, 5)

        left_mask = X_sub[:, best_feat] <= best_thresh
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]
        return {
            "f": best_feat,
            "t": round(best_thresh, 5),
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
        seed: int = 42,
    ) -> "PureNumpyGBDT":
        rng = np.random.default_rng(seed)
        X_tr = np.asarray(X_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        n_samples, n_features = X_tr.shape

        p0 = float(np.clip(y_tr.mean(), 0.05, 0.95))
        self.base_logit = float(np.log(p0 / (1.0 - p0)))
        self.lr = float(lr)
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
            g = p - y_tr
            h = np.maximum(p * (1.0 - p), 1e-4)

            idx = rng.choice(n_samples, size=min(sub_n, n_samples), replace=False)
            feats = rng.choice(n_features, size=min(col_n, n_features), replace=False)
            tree = self._build_node(
                X_tr, g, h, idx, feats, 0, max_depth, min_samples_leaf, l2_lambda, gamma
            )
            self.trees.append(tree)
            logits_tr += self.lr * _eval_tree_batch(tree, X_tr)

            if has_val:
                logits_val += self.lr * _eval_tree_batch(tree, X_val)  # type: ignore[arg-type]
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

    def predict_proba(self, x: np.ndarray) -> float:
        z = self.base_logit
        for tree in self.trees:
            z += self.lr * _eval_tree(tree, x)
        return float(np.clip(_sigmoid(z), 0.05, 0.95))

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        z = np.full(X.shape[0], self.base_logit, dtype=np.float64)
        for tree in self.trees:
            z += self.lr * _eval_tree_batch(tree, X)
        return np.clip(_sigmoid(z), 0.05, 0.95)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_logit": round(self.base_logit, 6),
            "lr": round(self.lr, 5),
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
        )


class MLMetaRanker:
    """Calibrated ensemble combining L2 Logistic Regression + PureNumpyGBDT."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        gbdt: PureNumpyGBDT | None = None,
        gbdt_weight: float = 0.0,
        metadata: dict[str, Any] | None = None,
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
        self.gbdt = gbdt
        self.gbdt_weight = float(np.clip(gbdt_weight, 0.0, 1.0)) if (gbdt is not None and gbdt.trees) else 0.0
        self.metadata = metadata or {}
        self.loaded = weights is not None or (gbdt is not None and len(gbdt.trees) > 0)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        l2_reg: float = 20.0,
        lr: float = 0.05,
        epochs: int = 800,
    ) -> "MLMetaRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X.shape

        self.mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        self.std = np.where(std < 1e-8, 1.0, std)
        Xn = (X - self.mean) / self.std

        w = np.zeros(n_features, dtype=np.float64)
        p_base = float(np.clip(y.mean(), 0.05, 0.95))
        b = float(np.log(p_base / (1.0 - p_base)))

        # Adam optimizer for smooth L2-regularized convergence
        m_w, v_w = np.zeros_like(w), np.zeros_like(w)
        m_b, v_b = 0.0, 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, epochs + 1):
            p = _sigmoid(Xn @ w + b)
            err = p - y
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
        """Return (ensemble_prob, logreg_prob, gbdt_prob_or_None)."""
        if not self.loaded:
            return 0.50, 0.50, None
        x_arr = np.asarray(x, dtype=np.float64)
        p_lr = self.predict_lr(x_arr)
        if self.gbdt is not None and self.gbdt_weight > 0.0:
            p_gb = self.gbdt.predict_proba(x_arr)
            p_ens = (1.0 - self.gbdt_weight) * p_lr + self.gbdt_weight * p_gb
            return float(np.clip(p_ens, 0.05, 0.95)), p_lr, p_gb
        return p_lr, p_lr, None

    def predict_proba(self, x: np.ndarray) -> float:
        """Predict calibrated win probability P(Win) in [0.05, 0.95] for one feature vector."""
        p_ens, _, _ = self.predict_components(x)
        return p_ens

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xn = (X - self.mean) / self.std
        p_lr = np.clip(_sigmoid(Xn @ self.weights + self.bias), 0.05, 0.95)
        if self.gbdt is not None and self.gbdt_weight > 0.0:
            p_gb = self.gbdt.predict_proba_batch(X)
            return np.clip((1.0 - self.gbdt_weight) * p_lr + self.gbdt_weight * p_gb, 0.05, 0.95)
        return p_lr

    def expected_value_r(self, p_win: float, tp1_r: float = 1.5, tp2_r: float = 2.5, fee_r: float = 0.08) -> float:
        """Conservative E[R]: assumes 50% closed at TP1 and runner hits TP2 half the time (else BE)."""
        avg_win_r = 0.5 * tp1_r + 0.5 * (tp2_r * 0.5)
        return (p_win * avg_win_r) - ((1.0 - p_win) * 1.0) - fee_r

    def save(self, path: Path = WEIGHTS_PATH, metadata: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "version": 3,
            "feature_names": list(FEATURE_NAMES),
            "weights": [round(float(x), 6) for x in self.weights],
            "bias": round(float(self.bias), 6),
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
            "gbdt_weight": round(float(self.gbdt_weight), 4),
            "gbdt": self.gbdt.to_dict() if self.gbdt is not None else None,
            "metadata": metadata or self.metadata,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved ML ensemble weights (v3, gbdt_w=%.2f) to %s", self.gbdt_weight, path)

    @classmethod
    def load(cls, path: Path = WEIGHTS_PATH) -> "MLMetaRanker":
        if not path.exists():
            logger.info("ML weights %s not found; using neutral fallback.", path)
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("feature_names") != list(FEATURE_NAMES):
                logger.warning("ML weights feature mismatch; using neutral fallback.")
                return cls()
            gbdt = PureNumpyGBDT.from_dict(data.get("gbdt"))
            return cls(
                weights=np.array(data["weights"], dtype=np.float64),
                bias=float(data["bias"]),
                mean=np.array(data["mean"], dtype=np.float64),
                std=np.array(data["std"], dtype=np.float64),
                gbdt=gbdt,
                gbdt_weight=float(data.get("gbdt_weight", 0.0)),
                metadata=data.get("metadata") or {},
            )
        except Exception as exc:
            logger.warning("Failed to load ML weights (%s): %s", path, exc)
            return cls()
