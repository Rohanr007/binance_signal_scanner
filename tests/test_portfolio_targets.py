import math

import pytest

import signal_bot as bot
from model_registry import GateConfig, _profit_target_failures, evaluate_promotion_gate
from signal_core import check_portfolio_risk_gate


def test_projected_stop_accounts_for_open_risk_and_current_equity():
    assert check_portfolio_risk_gate("LONG", [], 0, 11.8)[0]
    assert not check_portfolio_risk_gate("LONG", [], 0, 11.9)[0]
    assert not check_portfolio_risk_gate("LONG", ["SHORT"], 0, 11.8, open_pre_tp1_risks=[.005])[0]
    assert not check_portfolio_risk_gate("LONG", [], 0, 12.0)[0]
    assert not check_portfolio_risk_gate("LONG", [], -3, 0)[0]
    assert check_portfolio_risk_gate("SHORT", [], 0, 8)[2] == pytest.approx(.00125)
    assert check_portfolio_risk_gate("LONG", [], 0, 8, timeframe="4h")[2] == pytest.approx(.000625)
    # At 11.88%, one plain stop would fit. Fees and slippage reserve must veto.
    assert not check_portfolio_risk_gate("LONG", [], 0, 11.88)[0]


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -1])
def test_invalid_risk_is_never_a_free_slot(invalid):
    assert not check_portfolio_risk_gate("LONG", [], 0, invalid)[0]
    assert not check_portfolio_risk_gate("LONG", ["SHORT"], 0, 0, open_pre_tp1_risks=[invalid])[0]


def test_compaction_preserves_peak_and_daily_loss_stop():
    day = 86400
    rows = [dict(status="WIN2" if r > 0 else "LOSS", risk_pct=.5, r=r, resolved_at=t)
            for t, r in [(2, -1), (1, 2), (3, -1), (day, -1), (day+1, -1), (day+2, -1)]]
    rows.append({"status": "OPEN"})
    state = {"__ledger__": rows}
    for now in (day+3, 2*day, 3*day):
        before = bot._daily_and_dd_stats(state, now)
        state["__ledger__"] = bot._prune_ledger(state["__ledger__"], 2, state=state, now_ts=now)
        assert bot._daily_and_dd_stats(state, now) == pytest.approx(before)
        assert before[0] == (-3 if now < 2*day else 0)
        assert before[1] == pytest.approx(100 * (1 - .995**5))
        assert state["__ledger__"][-1]["status"] == "OPEN"
    assert len(state["__ledger__"]) == 3


def test_corrupt_peak_blocks_entries():
    day, dd = bot._daily_and_dd_stats({"__ledger__": [], "__equity_checkpoint__": {}}, 1)
    assert not check_portfolio_risk_gate("SHORT", [], day, dd)[0]


def test_monitor_fetch_budget_and_sizing():
    assert len(bot._monitor_pairs({})) == 2
    assert bot._monitor_pairs({"ETHUSDT": 1}) == {
        (s, tf) for s in ("ETHUSDT", "BTCUSDT") for tf in ("1h", "4h")
    }
    assert bot._margin_budget(.125, 10.2) == 1.22
    assert bot._margin_budget(.5, .1) == 35


def test_soft_win_target_and_strict_profit_controls():
    stats = dict(filled_trades=200, filled_wins=102, avg_r_per_filled=.05, profit_factor=1.1,
                 portfolio_return_pct=12, portfolio_dd_unrounded_pct=12)
    assert not _profit_target_failures(stats, 120)
    assert not _profit_target_failures(dict(stats, filled_wins=101), 120)
    assert not _profit_target_failures(
        dict(stats, filled_trades=100000, filled_wins=50999, filled_win_rate_pct=51.0), 120)
    for changes in (dict(filled_wins=None), dict(filled_wins=True), dict(filled_trades=110),
                    dict(portfolio_dd_unrounded_pct=12.0001), dict(avg_r_per_filled=math.nan),
                    dict(portfolio_return_pct=-1), dict(profit_factor=1),
                    dict(filled_wins=201)):
        assert _profit_target_failures({**stats, **changes}, 120)
    assert not _profit_target_failures(dict(taken_n=20, filled_wins=11, avg_r=.01, profit_factor=1.1),
                                       20, shadow=True)
    cfg = GateConfig(require_profit_targets=True)
    decision = evaluate_promotion_gate(None, dict(stats, trades=200, sharpe=2),
        dict(pred_psi=.1, mean_feature_psi=.1, max_feature_psi=.1), config=cfg)
    assert not decision.promoted and "insufficient" in str(decision.reasons).lower()


def test_risk_card_keeps_fractional_budget_visible():
    card, _ = bot.build_verification_test_card()
    assert "(0.50% risk)" in card
    assert bot._risk_label(.25) == "0.25"
    assert bot._risk_label(.125) == "0.125"


def test_monitor_scan_skips_inactive_symbols_but_keeps_replay(tmp_path, monkeypatch):
    from unittest.mock import Mock

    now = 1800000000 // 3600 * 3600 + 1800
    state = {"__ledger_version__": bot.LEDGER_SCHEMA_VERSION,
             "__ledger__": [dict(sym="ETHUSDT", status="OPEN", sent_at=now-240,
                                 dir="LONG", tf="1h", entry=100., sl=99., tp1=101.2, tp2=102.5, risk_pct=.5)],
             "__shadow_ledger__": [dict(sym="SOLUSDT", status="OPEN", sent_at=now-60)]}
    candles = Mock(return_value={})
    minutes = Mock(return_value={})
    replay = Mock(return_value="")
    macro = Mock()
    monkeypatch.setattr(bot, "load_state", lambda _: state)
    monkeypatch.setattr(bot, "fetch_klines_batch", candles)
    monkeypatch.setattr(bot, "fetch_1m_klines_batch", minutes)
    monkeypatch.setattr(bot, "fetch_macro_intel", macro)
    monkeypatch.setattr(bot, "_update_live_ledger", replay)
    monkeypatch.setattr(bot.time, "time", lambda: now)
    result = bot.scan_market_once(symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"],
                                  state_path=tmp_path/"state.json", send_telegram=False)
    assert result == []
    assert set(candles.call_args.kwargs["pairs"]) == bot._monitor_pairs(["ETHUSDT", "SOLUSDT"])
    assert set(minutes.call_args.args[0]) == {"ETHUSDT", "SOLUSDT"}
    replay.assert_called_once()
    macro.assert_not_called()
