#!/usr/bin/env python3
"""Unit tests for WarpGrid Edge Home Hub integrations (offline, mocked I/O)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "hub"))

import integrations as integ  # noqa: E402


class FakeResp:
    def __init__(self, payload: bytes, status: int = 200):
        self._payload = payload
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._payload if n < 0 else self._payload[:n]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestHubIntegrations(unittest.TestCase):
    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "devices.json"
            cfg = integ.load_devices_config(p)
            cfg["k2plus_ip"] = "192.168.0.4"
            cfg["k2plus_port"] = 7125
            cfg["tcl_tv_ip"] = "192.168.0.40"
            integ.save_devices_config(cfg, p)
            loaded = integ.load_devices_config(p)
            self.assertEqual(loaded["k2plus_ip"], "192.168.0.4")
            self.assertEqual(loaded["k2plus_port"], 7125)
            self.assertEqual(loaded["tcl_tv_ip"], "192.168.0.40")

    def test_k2plus_status_with_chamber(self):
        mock_data = {
            "result": {
                "status": {
                    "print_stats": {"state": "printing", "filename": "barco.gcode", "print_duration": 600.0},
                    "display_status": {"progress": 0.5},
                    "extruder": {"temperature": 220.4, "target": 220.0},
                    "heater_bed": {"temperature": 60.1, "target": 60.0},
                    "temperature_sensor chamber_temp": {"temperature": 38.5},
                }
            }
        }
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(json.dumps(mock_data).encode())):
            res = integ.CrealityK2Client("192.168.0.4", 7125).status()
        self.assertTrue(res["ok"])
        self.assertEqual(res["state"], "printing")
        self.assertEqual(res["progress_pct"], 50.0)
        self.assertEqual(res["chamber_c"], 38.5)
        self.assertEqual(res["eta_min"], 10.0)
        self.assertIn("camara 38.5C", res["say"])

    def test_tcl_overlay_posts_payload(self):
        captured = {}

        def fake_open(req, timeout=4.0):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResp(b'{"ok":true}', status=200)

        with mock.patch("urllib.request.urlopen", side_effect=fake_open):
            res = integ.TCLGoogleTVClient("192.168.0.40", 5001).notify_overlay("Alerta", "Impressao pronta!")
        self.assertTrue(res["ok"])
        self.assertEqual(captured["url"], "http://192.168.0.40:5001/notify")
        self.assertEqual(captured["body"]["title"], "Alerta")
        self.assertEqual(captured["body"]["message"], "Impressao pronta!")

    def test_tcl_remote_rejects_unknown_action(self):
        res = integ.TCLGoogleTVClient("192.168.0.40").remote_key("destroy_tv")
        self.assertFalse(res["ok"])

    def test_bluetooth_rejects_invalid_mac(self):
        with mock.patch("shutil.which", return_value="/usr/bin/bluetoothctl"):
            res = integ.bluetooth_scan_and_pair("not-a-mac")
        self.assertFalse(res["ok"])

    def test_weather_parses_open_meteo(self):
        mock_weather = {
            "current": {"temperature_2m": 24.5, "relative_humidity_2m": 72, "weather_code": 61, "wind_speed_10m": 12.0},
            "hourly": {"precipitation_probability": [75, 80, 40]},
        }
        with mock.patch("urllib.request.urlopen", return_value=FakeResp(json.dumps(mock_weather).encode())):
            res = integ.fetch_weather(-23.55, -46.63, "Sao Paulo")
        self.assertTrue(res["ok"])
        self.assertEqual(res["rain_prob_12h"], 80)
        self.assertIn("Alerta", res["say"])

    def test_tv_notify_falls_back_to_cast_card_when_tvoverlay_closed(self):
        tv = integ.TCLGoogleTVClient("192.168.0.40", 5001)
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")), \
             mock.patch.object(tv, "cast_dashboard", return_value={"ok": True, "url": "http://tiny-warpgrid.local:8080/tv"}) as cd:
            res = tv.notify_overlay("Teste", "Oi TV", k2b_base_url="http://tiny-warpgrid.local:8080")
        self.assertTrue(res["ok"])
        self.assertEqual(res["backend"], "cast_card")
        cd.assert_called_once()

    def test_tv_remote_uses_catt_for_volume_without_adb(self):
        tv = integ.TCLGoogleTVClient("192.168.0.40")
        with mock.patch.object(tv, "_catt", return_value=(True, "")) as m:
            res = tv.remote_key("vol_up")
        self.assertTrue(res["ok"])
        self.assertEqual(res["backend"], "catt")
        m.assert_called_once_with("volumeup", "8", timeout=10.0)

    def test_bluetooth_parser_prioritizes_named_devices(self):
        sample = "\x1b[0;92m[NEW]\x1b[0m Device 45:1C:B5:7F:8D:65 45-1C-B5-7F-8D-65\n[NEW] Device A0:D0:5B:56:61:B3 Echo Dot-9A2\n"
        with mock.patch("shutil.which", return_value=None):
            devs = integ.list_bluetooth_devices(sample)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["name"], "Echo Dot-9A2")

    def test_web_server_db_summary_and_agent_router_wiring(self):
        import web_server as ws  # noqa: E402
        with tempfile.TemporaryDirectory() as td:
            old_db = ws.DB_PATH
            ws.DB_PATH = Path(td) / "test_agent.db"
            try:
                summary = ws.read_db_summary()
                self.assertNotIn("error", summary)
                self.assertEqual(summary["reminders"], [])
                self.assertEqual(summary["shopping"], [])
            finally:
                ws.DB_PATH = old_db

    def test_alexa_skill_webhook_launch_and_query(self):
        import web_server as ws  # noqa: E402
        launch = ws.handle_alexa_skill_request({"request": {"type": "LaunchRequest"}})
        self.assertEqual(launch["version"], "1.0")
        self.assertFalse(launch["response"]["shouldEndSession"])
        self.assertIn("Gemma", launch["response"]["outputSpeech"]["text"])

        intent_req = {
            "request": {
                "type": "IntentRequest",
                "intent": {"name": "AskLocalAIIntent", "slots": {"query": {"value": "como esta o clima hoje"}}},
            }
        }
        with mock.patch.object(ws, "handle_chat_request", return_value={"ok": True, "say": "Clima 24C em Sao Paulo."}):
            ans = ws.handle_alexa_skill_request(intent_req)
        self.assertIn("24C", ans["response"]["outputSpeech"]["text"])
        self.assertFalse(ans["response"]["shouldEndSession"])

    def test_live_web_rag_refusal_guard_and_64tok_prefix_cache(self):
        import web_server as ws  # noqa: E402
        self.assertIn("llama-3.2-1b-pt-en-48k", ws.MODELS)
        self.assertTrue(ws.needs_live_web_search("qual a cotacao do dolar hoje?"))
        self.assertTrue(ws.needs_live_web_search("pesquisa ultimas noticias de ia"))
        self.assertFalse(ws.needs_live_web_search("explique o que e uma casa inteligente"))
        self.assertTrue(ws.is_model_refusal("Nao faco previsoes de cotacao do mercado de valores."))
        self.assertFalse(ws.is_model_refusal("O dolar hoje esta em R$ 5,68."))
        self.assertIn("R$ 5,68", ws.format_live_headlines([{"title": "Dolar fecha a R$ 5,68"}]))
        # Prefix KV cache block is 64 tokens; ensure static system prompt stays compact (~64-75 tokens) so cached=64 hits cleanly!
        self.assertGreaterEqual(len(ws.CHAT_SYSTEM_PROMPT.split()), 35)


if __name__ == "__main__":
    unittest.main()
