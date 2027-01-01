"""End-to-end safety checks with local ledgers, no network or external messages."""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import guard2
import guard2_shadow
import production_policy as policy
import signal_bot as bot
from drift_monitor import observe_candidate
from ml_ranker import MLMetaRanker, build_reference_profile
from signal_core import check_portfolio_risk_gate
from train_ml import _policy_holdout

NOW = 1800001800


def monitored():
    return dict(sym="BTCUSDT", status="OPEN", tf="1h", dir="LONG", watch_enabled=True,
                sent_at=NOW-600, entry=100., sl=99., tp1=101.2, tp2=102.5, tp1_r=1.2,
                risk_pct=.5, filled=True, filled_at=NOW-540, full_minutes_only=True,
                market="futures", hit_tp1=True, hit_tp1_at=NOW-120, last_checked_ts=NOW-60)


class GuardSafety(unittest.TestCase):
    def scan(self, state, model):
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            path = Path(folder) / "state.json"
            raw = json.dumps(state)
            path.write_text(raw)
            stack.enter_context(patch.dict(os.environ, SIGNAL_PRODUCTION="1"))
            stack.enter_context(patch.object(bot.time, "time", return_value=NOW))
            stack.enter_context(patch.object(MLMetaRanker, "load", return_value=model))
            stack.enter_context(patch("requests.sessions.Session.request", side_effect=AssertionError))
            for key in ("fetch_klines_batch", "fetch_1m_klines_batch"):
                stack.enter_context(patch.object(bot, key, return_value={}))
            stack.enter_context(patch.object(bot, "delivery_store"))
            stack.enter_context(patch.object(bot, "_send_data_degraded_alert"))
            send = stack.enter_context(patch.object(bot, "send_telegram_alert", return_value=True))
            upload = stack.enter_context(patch.object(bot, "_flag_ledger_upload_if_needed"))
            self.assertEqual(bot.scan_market_once(symbols=[], state_path=path,
                             token="mock", chat_id="mock"), [])
            send.assert_called_once()
            self.assertIn("First target reached", send.call_args.args[2])
            return path.read_text(), upload.called

    def test_never_auto_migrate_or_reset_risk(self):
        for version in (None, 1, 3, "2", 2.0, True):
            state = {"__ledger__": [monitored(), dict(status="LOSS", resolved_at=NOW-1, r=-3., risk_pct=.5)]}
            if version is not None:
                state["__ledger_version__"] = version
            self.assertEqual(self.scan(state, MLMetaRanker.load()), (json.dumps(state), False))
            self.assertEqual(bot._daily_and_dd_stats(state, NOW)[0], -3.)
            self.assertEqual(bot._open_exposure(state)[2], [.005])

    def test_corruption_keeps_exit_updates_and_persistence(self):
        for failure in ("metadata", "tree", "guard"):
            base = MLMetaRanker.load()
            if failure == "metadata":
                base.metadata = [1]
            elif failure == "tree":
                base.xgb.trees[0]["t"] = float("inf")
            with (patch.object(guard2_shadow, "load", return_value=None) if failure == "guard" else nullcontext()):
                disabled = policy.select_model(base)
                self.assertFalse(disabled.metadata["ml_enabled"])
                self.assertFalse(disabled.model_fingerprints())
                raw, saved = self.scan({"__ledger__":[monitored()], "__ledger_version__":2}, base)
            self.assertTrue(saved)
            self.assertTrue(json.loads(raw)["__ledger__"][0]["target_notified"])

    def test_verified_rollback_and_final_identity(self):
        base = MLMetaRanker.load()
        for key, (version, _, fp) in policy.POLICIES.items():
            model = policy.select_model(base, key)
            self.assertEqual(model.metadata["model_version"], version)
            sig = SimpleNamespace(model_version=version, setup_type="Trend Pullback", tp1_r=1.2,
                                  expected_r=.01, model_preds={"xgb":.01}, model_gates={"xgb":True},
                                  model_fingerprints=base.model_fingerprints(), mae_r=None)
            if key in policy.GUARDS:
                sig.model_fingerprints["mae"] = fp
            policy.score_policy(sig, model, np.zeros(36))
            self.assertTrue(policy.verified_entry(sig, key))
            sig.model_version = ""
            self.assertFalse(policy.verified_entry(sig, key))
            sig.model_version = version
            sig.model_fingerprints["xgb"] = "wrong"
            self.assertFalse(policy.verified_entry(sig, key))
        with patch.object(policy, "load_excursion", side_effect=ValueError):
            self.assertFalse(policy.select_model(base, policy.LEGACY_POLICY).metadata["ml_enabled"])
            self.assertTrue(policy.select_model(base, policy.MAE_POLICY).metadata["ml_enabled"])
        self.assertEqual(base.active_model_name, "ensemble")

    def test_policy_review_never_combines_versions_or_unfilled_rows(self):
        row = dict(monitored(), status="LOSS", r=-1., model_version=policy.MAE_VERSION,
                   model_fingerprints={"mae":policy.MAE_FP}, resolved_at=NOW)
        rows = [dict(row, resolved_at=NOW-i, sent_at=NOW-i-600) for i in range(9)]
        rows += [dict(row, filled=False), dict(row, tp1_r=1.5), dict(row, shadow_reason="veto"),
                 dict(row, model_fingerprints={"mae":policy.LEGACY_FP})]
        self.assertFalse(policy.drawdown_review(rows)["review"])
        result = policy.drawdown_review(rows+[dict(row, resolved_at=NOW-10)])
        self.assertTrue(result["review"])
        self.assertEqual(result["max_dd_r"], 10.)

    def test_weekly_missing_features_match_live_veto(self):
        model, _ = policy.live_model()
        records = [dict(tf="1h", symbol="BTCUSDT", dir="LONG", score=90, setup=setup,
                        feat=np.zeros(36)) for setup in (*guard2.TYPES,"Trend Pullback")]
        lake = SimpleNamespace(load_klines=lambda *a: None)
        with patch.object(model.xgb, "predict_raw_batch", return_value=np.full(3, .01)):
            identity, live, legacy, missing = _policy_holdout(model, records, np.zeros((3,36)), lake)
        self.assertEqual(identity, ("mae", policy.MAE_FP, .01))
        self.assertEqual(missing, 2)
        np.testing.assert_array_equal(live, [0., 0., .01])
        np.testing.assert_array_equal(legacy, [.01, .01, .01])

    def test_guard_drift_is_separate_and_counts_unique_observations(self):
        fp = policy.MAE_FP
        ref = dict(fingerprint=fp, profile=build_reference_profile(
            np.zeros((200,41)), np.zeros(200), names=guard2.SCHEMA))
        state = {"__drift__":{"1h":"untouched"}}
        x = np.zeros(41)
        x[-1] = .9
        for i in [*range(51), 50]:
            result = observe_candidate(state,"1h",str(i),fp,x,.1,ref,names=guard2.SCHEMA,
                                       namespace="__guard2_drift__")
        self.assertEqual(result["consecutive_high"], 2)
        self.assertEqual(next(iter(result["top_features"])), "lag1")
        self.assertEqual(state["__drift__"]["1h"], "untouched")

    def test_projection_uses_unrounded_reservations(self):
        fraction = .00125*1.25
        boundary = (12-100*fraction)/(1-fraction)
        for dd, allowed in ((boundary-1e-7, True), (boundary+1e-7, False), (12, False)):
            self.assertEqual(check_portfolio_risk_gate("LONG", [], 0., dd)[0], allowed)
        self.assertFalse(check_portfolio_risk_gate("LONG", ["SHORT"], 0., 11.6,
                                                open_pre_tp1_risks=[.005])[0])

    def test_matching_policy_is_required_for_scoring_outcomes(self):
        row = dict(monitored(), model_version=policy.MAE_VERSION, model_fingerprints={"mae":policy.MAE_FP})
        rows = [row, dict(row, tp1_r=1.5), dict(row, model_version=policy.LEGACY_VERSION),
                dict(row, model_fingerprints={"mae":policy.LEGACY_FP}), dict(row, model_fingerprints=[])]
        state = {"__ledger__":rows, "__shadow_ledger__":rows}
        cohort = policy.policy_cohort(state, policy.MAE_POLICY)
        self.assertEqual(cohort["__ledger__"], [row])
        self.assertEqual(cohort["__shadow_ledger__"], [row])
        self.assertEqual(len(state["__ledger__"]), 5)

    def test_invalid_checkpoint_preserves_live_snapshot(self):
        for bad in (dict(equity=.9, peak=.7), dict(equity=0., peak=1.)):
            state = {"__ledger_version__":2, "__ledger__":[monitored()], "__equity_checkpoint__":bad}
            self.assertEqual(self.scan(state, MLMetaRanker.load()), (json.dumps(state), False))

    def test_guard1_rollback_uses_legacy_weights_and_cutoff(self):
        model = policy.select_model(MLMetaRanker.load(), policy.LEGACY_POLICY)
        sig = SimpleNamespace(setup_type="Volume Breakout", model_version=policy.LEGACY_VERSION,
                              expected_r=.02, model_preds={"xgb":.02}, model_gates={}, tp1_r=1.2,
                              model_fingerprints=dict(model.model_fingerprints(), mae=policy.LEGACY_FP))
        policy.score_policy(sig, model, np.zeros(36))
        self.assertEqual(sig.mae_r, policy.estimate_mae(policy.load_excursion(), np.zeros(36)))
        self.assertTrue(policy.verified_entry(sig, policy.LEGACY_POLICY))
        self.assertFalse(policy.verified_entry(sig, policy.MAE_POLICY))
        sig.mae_r = .75
        self.assertFalse(policy.verified_entry(sig, policy.LEGACY_POLICY))

    def test_private_writer_rejects_unversioned_data_before_authentication(self):
        import runpy
        path = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "private_ledger.py"
        write = runpy.run_path(str(path))["write_private"]
        with patch.dict(write.__globals__, authorized=lambda: self.fail("unexpected authentication")):
            for v in (None, 1, 3, "2", 2.0):
                raw = json.dumps({"__ledger__":[], "__ledger_version__":v}).encode()
                with self.assertRaisesRegex(RuntimeError, "schema"):
                    write(raw, "unused", {})

    def test_frozen_reference_and_replay_match_the_deployed_filter(self):
        from drift_monitor import frozen_reference
        from ml_ranker import compute_psi_against_profile
        from model_registry import load_registry
        cutoff = next(v["train_end_ts"] for v in load_registry()["versions"]
                      if v["version"] == "v20261225_0929")
        for tf in ("1h", "4h"):
            row = frozen_reference(tf, policy.MAE_FP)
            self.assertEqual(row["cutoff"], cutoff)
            self.assertLess(row["last_exit"], cutoff)
            result = compute_psi_against_profile(row["profile"], np.zeros((50,41)),
                                                 np.zeros(50), names=guard2.SCHEMA)
            self.assertTrue(result["valid"])
            self.assertEqual(set(result["feature_psi"]), set(guard2.SCHEMA))
        report = json.loads(guard2_shadow.PATH.with_name("guard2_report.json").read_text())
        self.assertEqual(report["policy"], policy.MAE_FP)
        self.assertEqual(report["sha256"], policy.GUARD2_SHA)
        self.assertEqual(report["xgb"], policy.XGB_FP)
        self.assertFalse(report["promotion"])
        for name in ("spot_v1", "spot_v2", "perp_v1", "perp_v2"):
            for stats in report[name].values():
                self.assertEqual(stats["within_cap"], stats["portfolio_dd_unrounded_pct"] <= 12)
