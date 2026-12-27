"""Offline checks. All provider calls are mocked."""
import asyncio
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

import data_fetcher as fetcher
from data_lake import BinanceVisionDataLake
import market_intel as intel
from config import PUBLIC_FAPI_URL
from market_access import DENIAL_STATUSES


def rows():
    now_ms = int(time.time() * 1000)
    return [dict(instId="BTC-USDT-SWAP", fundingTime=str(now_ms - i * 28_800_000),
                 fundingRate="0.0004", realizedRate="-0.0001") for i in range(16)]


def response(status, body=None):
    reply = Mock(status_code=status, headers={})
    reply.json.return_value = body
    return reply


class FundingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, GITHUB_ACTIONS="true"))
        self.enterContext(patch.object(intel, "_OKX_FUNDING_BLOCKED", False))
        self.enterContext(patch.object(intel, "_FAPI_BLOCKED", False))
        self.get = self.enterContext(patch.object(intel, "_get_session")).return_value.get

    def test_ci_never_falls_back_to_native_on_error_or_redirect(self):
        for status in (302, 502):
            self.get.return_value = response(status)
            self.assertIsNone(intel.fetch_funding_rate_pct("BTCUSDT"))
            self.assertEqual(intel.fetch_funding_history_and_z("BTCUSDT"), (None, None, "none"))
        self.assertEqual(self.get.call_count, 4)
        for call in self.get.call_args_list:
            self.assertTrue(call.args[0].startswith("https://www.okx.com/"))
            self.assertIs(call.kwargs["allow_redirects"], False)

    def test_preview_and_settled_values_are_distinct(self):
        self.get.side_effect = [response(200, {"code": "0", "data": rows()[:1]}),
                                response(200, {"code": "0", "data": rows()})]
        self.assertEqual(intel.fetch_funding_rate_pct("BTCUSDT"), .04)
        self.assertEqual(intel.fetch_funding_history_and_z("BTCUSDT"), (-.0001, 0., "okx_swap_ref"))

    def test_bad_history_is_missing_even_when_prediction_is_finite(self):
        for changes in (dict(instId="ETH-USDT-SWAP"), dict(realizedRate="NaN"),
                        dict(realizedRate=None), dict(realizedRate=True), dict(realizedRate="")):
            history = rows()
            history[0].update(changes)
            self.get.return_value = response(200, {"code": "0", "data": history})
            self.assertEqual(intel.fetch_funding_history_and_z("BTCUSDT"), (None, None, "none"))

    def test_native_history_keeps_its_own_schema(self):
        os.environ["GITHUB_ACTIONS"] = "false"
        history = [dict(symbol="BTCUSDT", fundingTime=r["fundingTime"], fundingRate="0.0002") for r in rows()]
        self.get.return_value = response(200, history)
        self.assertEqual(intel.fetch_funding_history_and_z("BTCUSDT"), (.0002, 0., "binance_fapi"))
        self.get.assert_called_once()

    def test_denied_venue_is_not_retried_across_funding_methods(self):
        os.environ["GITHUB_ACTIONS"] = "false"
        for status in DENIAL_STATUSES:
            intel._FAPI_BLOCKED = intel._OKX_FUNDING_BLOCKED = False
            self.get.reset_mock()
            self.get.return_value = response(status)
            self.assertIsNone(intel.fetch_funding_rate_pct("BTCUSDT"))
            self.assertEqual(intel.fetch_funding_history_and_z("ETHUSDT"), (None, None, "none"))
            self.assertEqual(self.get.call_count, 2)
            self.assertTrue(self.get.call_args_list[0].args[0].startswith(PUBLIC_FAPI_URL))
            self.assertTrue(self.get.call_args_list[1].args[0].startswith("https://www.okx.com/"))


class VenueTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, GITHUB_ACTIONS="true"))
        self.enterContext(patch.object(fetcher, "_BLOCKED_HOSTS", set()))
        self.session = self.enterContext(patch.object(fetcher, "_get_pooled_session")).return_value

    def test_ci_futures_rest_is_disabled_for_all_paths(self):
        self.assertEqual(fetcher._resolve_endpoints(PUBLIC_FAPI_URL, "spot"), [fetcher.VISION_KLINES_URL])
        with self.assertRaises(RuntimeError):
            fetcher.fetch_futures_klines("BTCUSDT", "1h")
        self.session.get.assert_not_called()

        async def check():
            session = MagicMock()
            sem = asyncio.Semaphore(1)
            _, result = await fetcher._fetch_single_kline_async(
                session, sem, "BTCUSDT", "1h", None, PUBLIC_FAPI_URL, 3, 4, market="futures")
            self.assertIsNone(result)
            lake = BinanceVisionDataLake(market="futures", use_rest_tail=True)
            self.assertTrue((await lake._fetch_rest_klines_tail(session, sem, "BTCUSDT", "1h", 0, 7_200_000)).empty)
            self.assertTrue((await lake._fetch_rest_funding_tail(session, sem, "BTCUSDT", 0)).empty)
            session.get.assert_not_called()
        asyncio.run(check())

    def test_native_denial_never_switches_to_spot_or_retries(self):
        os.environ["GITHUB_ACTIONS"] = "false"
        self.session.get.return_value = response(451)
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                fetcher.fetch_futures_klines("BTCUSDT", "1h", use_cache=False)
        self.session.get.assert_called_once()
        self.assertEqual(self.session.get.call_args.args[0], PUBLIC_FAPI_URL + "/fapi/v1/klines")
        self.assertEqual(fetcher._resolve_endpoints(PUBLIC_FAPI_URL, "spot"), [fetcher.VISION_KLINES_URL])

    def test_native_cache_never_reuses_spot_or_unidentified_data(self):
        os.environ["GITHUB_ACTIONS"] = "false"
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "BTCUSDT_1h_90d.csv").write_text("bad legacy file")
            self.session.get.side_effect = [response(200, [[10, 1, 2, 0, close, 1, 15, 0, 1, 1, 1, 0]])
                                            for close in (1.2, 1.1)]
            for market, close in (("spot", 1.2), ("futures", 1.1), ("spot", 1.2)):
                frame = fetcher.fetch_futures_klines("BTCUSDT", "1h", cache_dir=folder, market=market)
                self.assertEqual(frame.close.iloc[0], close)
            self.assertEqual(self.session.get.call_count, 2)
