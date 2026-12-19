#!/usr/bin/env python3
"""Unit tests for the OpenBot + Rakazo Autonomous Agent OS (hub/agent_os.py)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hub"))

import agent_os  # noqa: E402


class TestAgentOSStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "agent_os.db"
        self.store = agent_os.AgentOSStore(self.db)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_defaults_seeded(self) -> None:
        personas = self.store.list_personas()
        self.assertGreaterEqual(len(personas), 4)
        ids = {p["id"] for p in personas}
        self.assertTrue({"casa", "mercado", "vigia", "pessoal"}.issubset(ids))
        routines = self.store.list_routines()
        self.assertGreaterEqual(len(routines), 3)
        policies = self.store.list_policies()
        self.assertEqual(policies["k2plus_pause"], "require_approval")
        self.assertEqual(policies["system_reboot"], "deny")

    def test_fts5_memory_add_search_delete(self) -> None:
        r = self.store.add_memory("Filamento favorito na K2 Plus e PLA branco a 210 graus", persona_id="casa", tags="3d,pla")
        self.assertTrue(r["ok"])
        self.store.add_memory("Senha do Wi-Fi de visitantes e CasaSegura42", persona_id="pessoal", tags="wifi")
        hits = self.store.search_memories("filamento branco", limit=3)
        self.assertTrue(any("210 graus" in h["content"] for h in hits))
        del_r = self.store.delete_memory(r["id"])
        self.assertTrue(del_r["ok"])
        after = self.store.search_memories("filamento", limit=3)
        self.assertFalse(any("210 graus" in h["content"] for h in after))

    def test_fail_closed_policy_and_approval_flow(self) -> None:
        # Allowed action
        g1 = self.store.check_policy("web_fetch", "chat", {"url": "https://example.com"})
        self.assertTrue(g1["allowed"])
        # Require approval action
        g2 = self.store.check_policy("k2plus_pause", "telegram", {"reason": "test"})
        self.assertFalse(g2["allowed"])
        self.assertEqual(g2["decision"], "require_approval")
        aid = g2["approval_id"]
        # Unknown action defaults to fail-closed require_approval
        g_unk = self.store.check_policy("unknown_dangerous_tool", "agent", {})
        self.assertFalse(g_unk["allowed"])
        self.assertEqual(g_unk["decision"], "require_approval")
        # Deny action
        g3 = self.store.check_policy("system_reboot", "agent", {})
        self.assertFalse(g3["allowed"])
        self.assertEqual(g3["decision"], "deny")
        # Resolve approval
        res = self.store.resolve_approval(aid, True, "ok")
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "approved")
        self.assertGreaterEqual(len(self.store.list_audit()), 4)

    def test_routine_upsert_and_toggle(self) -> None:
        bad = self.store.upsert_routine("x", "Bad", "casa", "weekly", "mon", "briefing", {})
        self.assertFalse(bad["ok"])
        ok = self.store.upsert_routine("btc", "Radar BTC", "mercado", "interval_min", "60", "web_watch", {"query": "bitcoin"}, True)
        self.assertTrue(ok["ok"])
        self.store.toggle_routine("btc", False)
        found = [r for r in self.store.list_routines() if r["id"] == "btc"][0]
        self.assertEqual(found["enabled"], 0)

    def test_channels_secret_redaction(self) -> None:
        self.store.set_setting("telegram_bot_token", "123456789:ABCDEFghijklmnopQRST")
        red = self.store.get_channels_config(redact_secrets=True)
        self.assertTrue(red["telegram_configured"])
        self.assertNotIn("ABCDEFghijklmnop", red["telegram_token_masked"])
        raw = self.store.get_channels_config(redact_secrets=False)
        self.assertEqual(raw["telegram_token_masked"], "123456789:ABCDEFghijklmnopQRST")


class TestAgentOSTools(unittest.TestCase):
    def test_ssrf_blocks_loopback_and_metadata(self) -> None:
        for url in ("http://127.0.0.1:8080/api/status", "http://localhost/secret", "http://169.254.169.254/latest", "file:///etc/passwd"):
            res = agent_os.web_fetch_readable(url)
            self.assertFalse(res["ok"], f"Expected SSRF block for {url}")

    def test_wol_validation_and_packet(self) -> None:
        bad = agent_os.send_wake_on_lan("not-a-mac")
        self.assertFalse(bad["ok"])
        with mock.patch("socket.socket") as msock:
            inst = msock.return_value.__enter__.return_value
            ok = agent_os.send_wake_on_lan("AA:BB:CC:DD:EE:FF")
            self.assertTrue(ok["ok"])
            sent_pkt = inst.sendto.call_args[0][0]
            self.assertEqual(len(sent_pkt), 102)
            self.assertEqual(sent_pkt[:6], b"\xff" * 6)

    def test_sandbox_cmd_fail_closed(self) -> None:
        # Disallowed binary
        self.assertFalse(agent_os.run_sandbox_command(["rm", "-rf", "/"])["ok"])
        self.assertFalse(agent_os.run_sandbox_command(["bash", "-c", "id"])["ok"])
        # Path traversal blocked
        self.assertFalse(agent_os.run_sandbox_command(["cat", "../../etc/passwd"])["ok"])
        # Allowed binary works cleanly
        res = agent_os.run_sandbox_command(["uname", "-s"])
        self.assertTrue(res["ok"])
        self.assertIn("Linux", res["output"])

    def test_daemon_execute_routine_lan_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = agent_os.AgentOSStore(Path(tmp) / "os.db")
            daemon = agent_os.AgentOSDaemon(
                store,
                on_chat=lambda txt, mode, spk: {"ok": True, "say": f"echo:{txt}"},
                on_lan_watch=lambda: {"ok": True, "say": "LAN ok: 3/3 online"},
            )
            r = daemon.execute_routine("lan_watchdog", actor="test")
            self.assertTrue(r["ok"])
            self.assertIn("3/3 online", r["say"])


if __name__ == "__main__":
    unittest.main()
