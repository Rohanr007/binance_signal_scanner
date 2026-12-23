"""Lightweight pure-NumPy ML Meta-Labeler (Logistic Regression + Feature Extractor).

Zero heavy dependencies (no PyTorch / scikit-learn required) so GitHub Actions stays
fast (~18s total) and inference runs in <0.1 ms per candidate setup.

Meta-labeling predicts calibrated P(Win) for candidate Trend-Pullback & Breakout
signals using 20 stationary market, structure, liquidity-sweep, volatility-squeeze,
and session-time features.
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
) -> np.ndarray:
    """Build a stationary, direction-aligned 20-element float64 feature vector."""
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
        ],
        dtype=np.float64,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


class MLMetaRanker:
    """Standardized L2-regularized Logistic Regression meta-model."""

    def __init__(
        self,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        n = len(FEATURE_NAMES)
        self.weights = np.zeros(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.mean = np.zeros(n, dtype=np.float64) if mean is None else np.asarray(mean, dtype=np.float64)
        self.std = np.ones(n, dtype=np.float64) if std is None else np.where(np.asarray(std, dtype=np.float64) < 1e-8, 1.0, np.asarray(std, dtype=np.float64))
        self.metadata = metadata or {}
        self.loaded = weights is not None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        l2_reg: float = 5.0,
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
        b = float(np.log(np.clip(y.mean(), 0.05, 0.95) / (1.0 - np.clip(y.mean(), 0.05, 0.95))))

        # Adam optimizer for fast, smooth convergence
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

    def predict_proba(self, x: np.ndarray) -> float:
        """Predict calibrated win probability P(Win) in [0.05, 0.95] for one feature vector."""
        if not self.loaded:
            return 0.50
        xn = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        z = float(xn @ self.weights + self.bias)
        return float(np.clip(_sigmoid(z), 0.05, 0.95))

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        Xn = (np.asarray(X, dtype=np.float64) - self.mean) / self.std
        return np.clip(_sigmoid(Xn @ self.weights + self.bias), 0.05, 0.95)

    def expected_value_r(self, p_win: float, tp1_r: float = 1.5, tp2_r: float = 2.5, fee_r: float = 0.08) -> float:
        """Conservative Expected Value in R-multiples assuming 50% booked at TP1, BE stop."""
        avg_win_r = 0.5 * tp1_r + 0.5 * (tp2_r * 0.5)  # blend BE & TP2
        return (p_win * avg_win_r) - ((1.0 - p_win) * 1.0) - fee_r

    def save(self, path: Path = WEIGHTS_PATH, metadata: dict[str, Any] | None = None) -> None:
        payload = {
            "feature_names": list(FEATURE_NAMES),
            "weights": [round(float(x), 6) for x in self.weights],
            "bias": round(float(self.bias), 6),
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
            "metadata": metadata or self.metadata,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("Saved ML meta-labeler weights to %s", path)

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
            return cls(
                weights=np.array(data["weights"], dtype=np.float64),
                bias=float(data["bias"]),
                mean=np.array(data["mean"], dtype=np.float64),
                std=np.array(data["std"], dtype=np.float64),
                metadata=data.get("metadata") or {},
            )
        except Exception as exc:
            logger.warning("Failed to load ML weights (%s): %s", path, exc)
            return cls()
