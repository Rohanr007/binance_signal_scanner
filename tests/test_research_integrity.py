"""Research-integrity, uniqueness-weighting, and hybrid UX regression tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drift_monitor import observe_candidate
from ml_ranker import FEATURE_NAMES, build_reference_profile
from model_registry import GateConfig, compute_live_shadow_scoreboard, evaluate_promotion_gate
from signal_bot import TradeSignal, format_signal_card
from signal_core import simulate_trade_path
from train_ml import (
    _outcome_coverage,
    _prepare_funding_features,
    compute_sample_weights,
    compute_uniqueness_weights,
    format_retrain_digest,
    run_portfolio_simulation,
)


def test_strict_historical_funding_missing_and_stale() -> None:
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-10", periods=48, freq="1h", tz="UTC")})
    r, z, _, _ = _prepare_funding_features(df, None, strict=True)
    assert np.isnan(r).all() and np.isnan(z).all()
    fd = pd.DataFrame({
        "calc_time": pd.date_range("2026-01-01", periods=28, freq="8h", tz="UTC"),
        "last_funding_rate": np.linspace(0.0001, 0.0002, 28),
    })
    r, z, _, _ = _prepare_funding_features(df, fd, strict=True)
    assert np.isfinite(r[0]) and np.isfinite(z[0])
    assert np.isnan(r[-1]) and np.isnan(z[-1])


def test_unfilled_opportunity_has_zero_r_and_distinct_fill_statistics() -> None:
    day = 86_400_000_000_000
    recs = [
        {"symbol": "BTCUSDT", "tf": "1h", "dir": "LONG", "score": 80, "entry_ts": day, "exit_ts": day + 1, "r": 0.0, "y": 0, "status": "UNFILLED", "filled": False},
        {"symbol": "BTCUSDT", "tf": "1h", "dir": "LONG", "score": 80, "entry_ts": day * 2, "exit_ts": day * 2 + 1, "r": 1.0, "y": 1, "status": "WIN2", "filled": True},
    ]
    m = run_portfolio_simulation(recs, scores=np.array([0.1, 0.1]), threshold=0.0)["metrics"]
    assert m["alerts"] == 2 and m["filled_trades"] == 1
    assert m["fill_rate_pct"] == 50.0 and m["filled_win_rate_pct"] == 100.0
    assert m["avg_r"] == 0.5 and m["avg_r_per_filled"] == 1.0


def test_drift_requires_matching_reference_and_resets_on_model_change() -> None:
    x = np.zeros((50, len(FEATURE_NAMES)))
    p = np.zeros(50)
    ref = {"fingerprint": "model-a", "profile": build_reference_profile(x, p)}
    state: dict = {}
    assert observe_candidate(state, "1h", "a", "model-b", x[0], 0.0, ref)["status"] == "unavailable"
    for i in range(50):
        result = observe_candidate(state, "1h", str(i), "model-a", x[i], 0.0, ref)
    assert result["status"] == "valid" and result["max_feature_psi"] == 0.0
    assert observe_candidate(state, "1h", "next", "model-c", x[0], 0.0, ref)["samples"] == 1


def test_exact_shadow_and_unfilled_separation() -> None:
    base = {
        "sym": "BTCUSDT", "tf": "1h", "dir": "LONG", "status": "WIN2", "r": 1.0,
        "model_preds": {"tcn": 0.1}, "model_gates": {"tcn": True},
    }
    rows = [
        dict(base, bar_ts="1", model_fingerprints={"tcn": "exact"}),
        dict(base, bar_ts="2", status="UNFILLED", r=0.0, model_fingerprints={"tcn": "exact"}),
        dict(base, bar_ts="3", model_fingerprints={"tcn": "other"}),
        dict(base, bar_ts="4"),
    ]
    board = compute_live_shadow_scoreboard({"__ledger__": rows}, exact_model=("tcn", "exact"))
    # UNFILLED must NOT dilute filled-trade stats (taken_n, win_rate_pct, avg_r)
    assert board["tcn"]["taken_n"] == 1
    assert board["tcn"]["win_rate_pct"] == 100.0
    assert board["tcn"]["avg_r"] == 1.0
    assert board["tcn"]["unfilled_n"] == 1
    assert board["tcn"]["fill_rate_pct"] == 50.0
    assert board["tcn"]["avg_r_per_alert"] == 0.5
    assert board["live"]["taken_n"] == 1
    assert board["live"]["unfilled_n"] == 1


def test_require_exact_shadow_blocks_insufficient_without_masking_failure() -> None:
    metrics = {"trades": 100, "sharpe": 1.2, "profit_factor": 1.3, "portfolio_max_dd_pct": 8.0, "avg_r": 0.1}
    psi_ok = {"valid": True, "pred_psi": 0.05, "mean_feature_psi": 0.05, "max_feature_psi": 0.10}
    cfg = GateConfig(min_oos_trades=30, hard_max_dd_pct=12.0, min_shadow_trades=20, require_exact_shadow=True)
    dec_insuff = evaluate_promotion_gate(None, metrics, psi_stats=psi_ok, wf_positive_frac=0.75, config=cfg, shadow_scoreboard={}, candidate_model="lgbm")
    assert not dec_insuff.promoted
    assert any("Insufficient resolved shadow" in r for r in dec_insuff.reasons)

    failed_board = {
        "live": {"taken_n": 25, "avg_r": 0.2, "profit_factor": 1.4},
        "lgbm": {"taken_n": 25, "avg_r": -0.1, "profit_factor": 0.8},
    }
    dec_fail = evaluate_promotion_gate(None, metrics, psi_stats=psi_ok, wf_positive_frac=0.75, config=cfg, shadow_scoreboard=failed_board, candidate_model="lgbm")
    assert not dec_fail.promoted
    assert any("trails live" in r for r in dec_fail.reasons)
    assert not any("Insufficient resolved shadow" in r for r in dec_fail.reasons)


def test_uniqueness_weights_downweight_same_symbol_overlap_and_preserve_gaps() -> None:
    hour = 3_600 * 1_000_000_000
    # 3 fully overlapping BTCUSDT intervals + 1 isolated BTCUSDT interval after a gap + 1 overlapping ETHUSDT interval
    starts = np.array([0, 0, 0, 10 * hour, 0], dtype=np.int64)
    ends = np.array([4 * hour, 4 * hour, 4 * hour, 14 * hour, 4 * hour], dtype=np.int64)
    syms = np.array(["BTCUSDT", "BTCUSDT", "BTCUSDT", "BTCUSDT", "ETHUSDT"])
    w = compute_uniqueness_weights(starts, ends, symbols=syms)
    assert np.isclose(np.mean(w), 1.0)
    # Isolated BTCUSDT and single ETHUSDT must get 3x weight of the 3-way overlapping BTCUSDT bars
    assert np.isclose(w[3] / w[0], 3.0, atol=1e-6)
    assert np.isclose(w[4] / w[0], 3.0, atol=1e-6)
    sw = compute_sample_weights(starts, ends, symbols=syms, half_life_days=547.5)
    assert np.isclose(np.mean(sw), 1.0) and np.all(sw > 0.0)


def test_card_ux_and_dry_run_digest_labels() -> None:
    sig = TradeSignal(
        symbol="BTCUSDT", timeframe="1h+4h", direction="LONG", setup_type="Breakout",
        grade="A", score=88, regime_label="TRENDING", adx=28.0, rsi=58.0, vol_ratio=1.8,
        atr_pct=1.2, htf_bias="BULL", btc_bias="BULL", mkt_breadth=0.72, bar_ts=1_766_700_000_000,
        leverage=5, risk_pct=0.50, entry=100.0, entry_low=99.5, entry_high=100.5,
        stop_loss=98.0, stop_pct=2.0, margin_risk_pct=10.0, tp1=102.0, tp2=104.0, tp3=106.0,
        tp1_price_pct=2.0, tp2_price_pct=4.0, tp3_price_pct=6.0,
        tp1_net_margin_pct=9.6, tp2_net_margin_pct=19.6, tp3_net_margin_pct=29.6,
        suggested_wallet_margin_pct=5.0, approx_liq_price=81.0, validity_mins=60,
        notes=["4H confluence (Pullback B 78)", "Tight S/R room (1.2R to 60-bar level)"],
        funding_rate_pct=0.01,
        ml_active=True, ml_task="regression", expected_r=0.05, model_version="v_test",
    )
    card = format_signal_card(sig)
    assert "(-0.50 ATR pullback)" in card
    assert "🔗 4H confluence" in card
    assert "⚠️ Tight S/R room" in card

    dig = format_retrain_digest({"dry_run": True, "promoted": False, "dataset": {}, "psi": {}})
    assert "DRY-RUN RESEARCH — LIVE CHAMPION UNCHANGED" in dig


def test_exact_model_cannot_count_subfloor_predictions():
    def row(i, pred, gate, status="WIN2", fp="weights"):
        return dict(sym="BTCUSDT", tf="1h", dir="LONG", bar_ts=str(i), r=1., status=status,
                    model_preds={"lgbm":pred}, model_gates={"lgbm":gate}, model_fingerprints={"lgbm":fp})
    rows = [row(0,.009,True), row(1,.01,True), row(2,.4,False), row(3,.001,True,"UNFILLED"),
            row(4,.1,True,"UNFILLED"), row(5,.2,True,fp="older")]
    check = compute_live_shadow_scoreboard({"__shadow_ledger__":rows},exact_model=("lgbm","weights"))
    assert check["lgbm"]["taken_n"] == 1
    assert check["lgbm"]["unfilled_n"] == 1
    assert check["live"]["taken_n"] == 0


def test_bar_after_expiry_cannot_stop_trade():
    price = np.full(49, 100.)
    low = price.copy()
    low[48] = 90.
    fill, _, last, outcome, _ = simulate_trade_path(price, price, low, price, 0, 48, 100., 2., 1)
    assert fill and last == 47 and outcome == "EXPIRED"


def test_coverage_requires_full_horizon_without_candle_or_funding_gaps():
    h = 3600 * 10**9
    ts = np.arange(40) * h
    f = np.arange(0, 33, 8) * h
    ok = _outcome_coverage(ts, h, 8, f)
    assert ok[23] and not ok[24]
    assert not _outcome_coverage(ts, h, 8, np.delete(f, 2))[8]
    assert not _outcome_coverage(np.delete(ts, 5), h, 8, None)[0]


def test_max_five_per_decision_regardless_of_risk():
    rows = [dict(entry_ts=1, exit_ts=2, symbol=str(i), dir="LONG" if i%2 else "SHORT",
                 tf="4h", score=90, y=1, r=1., filled=True) for i in range(8)]
    result = run_portfolio_simulation(rows, np.ones(8), .01)
    assert len(result["taken"]) == 5
