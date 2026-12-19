"""Tiny-WarpGrid unit test suite (Python stdlib only)."""
import contextlib
import datetime as dt
import http.server
import io
import json
import os
import re
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
for sub in ("agent", "scripts", "training/kaggle"):
    sys.path.insert(0, str(REPO / sub))

import prune_qwen4_pt_en as prune  # noqa: E402
import router  # noqa: E402

NOW = dt.datetime(2026, 12, 18, 7, 30)


def call(tool, **args):
    return {"tool": tool, "args": args}


def closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def dead_url() -> str:
    return f"http://127.0.0.1:{closed_port()}/v1"


@contextlib.contextmanager
def fake_llm(replies):
    """Servidor OpenAI-compativel minimo; devolve as respostas em ordem e guarda os payloads."""
    seen, queue = [], list(replies)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": queue.pop(0)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class SchemaTest(unittest.TestCase):
    def setUp(self):
        self.schema = router.load_schema()

    def test_schema_fits_grammar_subset(self):
        self.assertGreater(router.check_grammar_subset(self.schema), 14)
        self.assertEqual(len(router.tool_names(self.schema)), 14)

    def test_every_tool_has_a_handler(self):
        db = router.MemoryDB()
        self.addCleanup(db.close)
        self.assertEqual(set(router.tool_names(self.schema)), set(router.Dispatcher(db).handlers))

    def test_rejects_unsupported_keyword(self):
        with self.assertRaises(router.SchemaError):
            router.check_grammar_subset({"type": "string", "pattern": "a+"})

    def test_instance_validation(self):
        router.validate(call("reminder_list", window="today"), self.schema)
        for bad in (call("reminder_list", window="never"), call("reminder_list", window="today", x=1),
                    call("rm_rf"), call("memory_search", query="a", limit=True), {"tool": "reply"}):
            with self.subTest(bad=bad), self.assertRaises(router.SchemaError):
                router.validate(bad, self.schema)

    def test_seed_dataset_targets_match_schema(self):
        rows = 0
        for path in sorted((REPO / "training/kaggle/data").glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                router.validate(json.loads(json.loads(line)["messages"][-1]["content"]), self.schema)
                rows += 1
        self.assertGreaterEqual(rows, 178)


class DispatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sub" / "agent.db"
        self.db = router.MemoryDB(self.path)
        self.addCleanup(lambda: self.db.close())
        self.d = router.Dispatcher(self.db, clock=lambda: NOW)

    def run_tool(self, tool, **args):
        c = call(tool, **args)
        router.validate(c, router.load_schema())
        return self.d.dispatch(c)

    def test_sqlite_persists_across_reopen(self):
        self.run_tool("memory_save", text="filtro da K2 na gaveta", tags=["K2", "k2"])
        self.db.close()
        self.db = router.MemoryDB(self.path)
        d = router.Dispatcher(self.db, clock=lambda: NOW)
        res = d.dispatch(call("memory_search", query="filtro", limit=99))
        self.assertIn("gaveta", res.say)
        self.assertEqual(res.data["hits"][0]["kind"], "note")
        self.assertEqual(self.db.q("SELECT count(*) AS n FROM tool_log")[0]["n"], 2)

    def test_reminder_lifecycle_and_recurrence(self):
        res = self.run_tool("reminder_set", text="remedio", due="2026-12-18T20:00", recurrence="daily")
        self.assertTrue(res.ok)
        self.assertEqual(len(self.run_tool("reminder_list", window="today").data["reminders"]), 1)
        done = self.run_tool("reminder_done", reminder_id=res.data["reminder_id"])
        self.assertEqual(done.data["next_due"], "2026-12-19T20:00")
        self.assertFalse(self.run_tool("reminder_done", reminder_id=res.data["reminder_id"]).ok)

    def test_reminder_in_past_or_invalid_is_refused(self):
        for due in ("2020-01-01T10:00", "2026-13-01T10:00"):
            self.assertFalse(self.run_tool("reminder_set", text="x", due=due, recurrence="none").ok)

    def test_low_stock_goes_to_shopping_list(self):
        self.run_tool("inventory_update", op="set", item="Leite", quantity=2, location="geladeira")
        res = self.run_tool("inventory_update", op="consume", item="leite", quantity=1, location=None)
        self.assertTrue(res.data["auto_shopping"])
        listed = self.run_tool("shopping_list", op="list", item=None, quantity=None, unit=None)
        self.assertEqual(listed.data["items"][0]["source"], "auto_low_stock")
        bought = self.run_tool("shopping_list", op="mark_bought", item="leite", quantity=None, unit=None)
        self.assertEqual(bought.data["updated"], 1)

    def test_sensitive_unlock_needs_confirmation(self):
        res = self.run_tool("home_control", device="fechadura", room="porta da frente", action="unlock", value=None)
        self.assertTrue(res.needs_confirmation)
        self.assertIsNone(self.d.home.status("fechadura", "porta da frente"))
        self.assertTrue(self.run_tool("home_control", device="fechadura", room="porta da frente",
                                      action="lock", value=None).ok)

    def test_home_level_bounds(self):
        self.assertFalse(self.run_tool("home_control", device="luz", room="sala", action="set_level", value=140).ok)
        self.assertTrue(self.run_tool("home_control", device="luz", room="sala", action="set_level", value=40).ok)

    def test_vision_offline_and_motion_cooldown(self):
        args = {"camera": "garage", "question": "ha alguem?", "trigger": "motion"}
        self.assertEqual(self.run_tool("camera_inspect", **args).data["vision"], "offline")
        self.assertEqual(self.run_tool("camera_inspect", **args).data["skipped"], "motion_cooldown")

    def test_printer_and_lan_without_config(self):
        self.assertFalse(self.run_tool("printer_k2plus", action="status", reason=None).ok)
        self.assertFalse(self.run_tool("lan_check", target="router", host=None).ok)
        self.assertFalse(self.run_tool("lan_check", target="host", host="a b;rm").ok)

    def test_morning_briefing(self):
        res = self.run_tool("morning_briefing", sections=["reminders", "shopping", "weather"], language="pt-BR")
        self.assertTrue(res.say.startswith("Bom dia."))
        self.assertIsNone(res.data["weather"])


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.db = router.MemoryDB()
        self.addCleanup(self.db.close)
        self.d = router.Dispatcher(self.db, clock=lambda: NOW)
        self.escalate = call("escalate", reason="complex_reasoning", question="explique MoE")

    def make(self, edge, burst_url=""):
        return router.Router(self.d, router.RouterConfig(edge_url=dead_url(), burst_url=burst_url,
                                                         edge_timeout=2.0, burst_timeout=2.0), edge=edge)

    def pending(self):
        return self.db.q("SELECT count(*) AS n FROM notes WHERE tags LIKE '%pendente-laptop%'")[0]["n"]

    def test_edge_sends_json_schema_response_format(self):
        with fake_llm([json.dumps(call("reminder_list", window="today"))]) as (url, seen):
            out = router.Router(self.d, router.RouterConfig(edge_url=url)).handle("meus lembretes")
        self.assertEqual((out["source"], out["result"]["tool"]), ("edge", "reminder_list"))
        self.assertEqual(seen[0]["response_format"]["type"], "json_schema")
        self.assertEqual(seen[0]["response_format"]["json_schema"]["schema"], router.load_schema())

    def test_invalid_json_is_retried_once(self):
        with fake_llm(["nao e json", json.dumps(call("reply", text="oi", language="pt-BR"))]) as (url, seen):
            out = router.Router(self.d, router.RouterConfig(edge_url=url)).handle("oi")
        self.assertEqual(out["result"]["say"], "oi")
        self.assertEqual(len(seen), 2)

    def test_burst_unreachable_keeps_question_offline(self):
        out = self.make(router.ScriptedLLM([self.escalate]), burst_url=dead_url()).handle("explique MoE")
        self.assertEqual(out["source"], "offline")
        self.assertFalse(out["result"]["ok"])
        self.assertEqual(self.pending(), 1)

    def test_long_text_without_burst_goes_offline(self):
        out = self.make(router.ScriptedLLM([])).handle("a" * 7000)
        self.assertEqual((out["route"], out["source"]), ("too_long_for_edge", "offline"))

    def test_burst_answers_escalation_when_online(self):
        with fake_llm(["Resposta do laptop."]) as (url, _):
            out = self.make(router.ScriptedLLM([self.escalate]), burst_url=url).handle("explique MoE")
        self.assertEqual((out["source"], out["result"]["say"]), ("burst", "Resposta do laptop."))
        self.assertEqual(self.pending(), 0)

    def test_edge_and_burst_down_uses_offline_intents(self):
        r = router.Router(self.d, router.RouterConfig(edge_url=dead_url(), burst_url=dead_url(), edge_timeout=2.0))
        out = r.handle("adiciona cafe na lista")
        self.assertEqual((out["source"], out["result"]["tool"]), ("offline", "shopping_list"))
        self.assertIn("cafe", out["result"]["say"])

    def test_demo_runs(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(router.demo(), 0)
        self.assertIn("confirmacao", buf.getvalue())


class NotebookTest(unittest.TestCase):
    def test_valid_nbformat_v4_and_python_cells(self):
        nb = json.loads((REPO / "training/kaggle/train_edge_slm_kaggle.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        for i, cell in enumerate(code):
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            compile("".join(cell["source"]), f"cell{i}", "exec")
        src = "".join("".join(c["source"]) for c in code)
        for needle in ("unsloth", "trl", "train_edge_slm.py", "seed_pt_en.jsonl", 'stage("train"', 'stage("gguf")'):
            self.assertIn(needle, src)


def qwen4_config() -> dict:
    return {"model_type": "qwen4_moe", "text_config": {
        "model_type": "qwen4_moe_text", "hidden_size": 2048, "moe_intermediate_size": 512, "num_experts": 256,
        "num_experts_per_tok": 8, "num_hidden_layers": 40, "vocab_size": 248320, "ple_layer_ids": [2],
        "ple_embed_dim": 2048, "ngram_vocab_size_base": 10_000_000}}


class PruneMathTest(unittest.TestCase):
    def setUp(self):
        self.tc = qwen4_config()["text_config"]
        self.plan = prune.plan(self.tc)

    def test_expert_and_baseline_bytes(self):
        self.assertEqual(prune.expert_bytes_q3(self.tc), 1_277_964)
        self.assertEqual(self.plan["baseline"]["experts_bytes"], 13_086_351_360)
        self.assertEqual(prune.vocab_bytes(self.tc, 248320), 2_034_237_440)
        self.assertEqual(self.plan["baseline"]["ple_bytes"], 20_480_458_752)

    def test_variant_table(self):
        got = [(r["experts_per_layer"], r["top_k"], round(r["target_q3_gib"], 2), round(r["target_q2_gib"], 2))
               for r in self.plan["variants"]]
        self.assertEqual(got, [(64, 8, 3.50, 2.45), (48, 8, 2.74, 1.95), (32, 4, 1.98, 1.45)])

    def test_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps(qwen4_config()))
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(prune.main(["--dry-run", "--config", str(cfg)]), 0)
            self.assertEqual(os.listdir(tmp), ["config.json"])
        self.assertIn("Qwen4-5B-A1.7B-PT-EN", buf.getvalue())

    def test_refuses_other_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps(dict(qwen4_config()["text_config"], model_type="llama")))
            with self.assertRaises(prune.PruneError):
                prune.load_config(cfg)


def write_safetensors(path: Path, tensors: dict):
    header, blob = {}, b""
    for name, (shape, data) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + blob)


class PruneExecutorTest(unittest.TestCase):
    """Executor sobre um checkpoint de brinquedo: 1 camada, 4 experts, vocab 6."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.out = Path(tmp.name) / "src", Path(tmp.name) / "out"
        self.src.mkdir()
        cfg = {"model_type": "qwen4_moe", "text_config": {
            "hidden_size": 2, "moe_intermediate_size": 2, "num_experts": 4, "num_experts_per_tok": 2,
            "num_hidden_layers": 1, "vocab_size": 6, "bos_token_id": 5, "eos_token_id": 5, "ple_layer_ids": [0]}}
        (self.src / "config.json").write_text(json.dumps(cfg))
        layer = "model.language_model.layers.0."
        tensors = {"lm_head.weight": ([6, 2], b"".join(bytes([i]) * 4 for i in range(6))),
                   layer + "mlp.gate.weight": ([4, 2], b"".join(bytes([10 + i]) * 4 for i in range(4))),
                   layer + "ple.key_proj.weight": ([1, 2], b"\xff" * 4)}
        for e in range(4):
            tensors[f"{layer}mlp.experts.{e}.up_proj.weight"] = ([1, 2], bytes([20 + e]) * 4)
        write_safetensors(self.src / "model.safetensors", tensors)
        self.scores = {"0": [0.1, 0.9, 0.2, 0.8]}
        self.layer = layer

    def read(self, name):
        t = prune.index_tensors(self.out)[name]
        with open(t["path"], "rb") as fh:
            fh.seek(t["offset"])
            return t["shape"], fh.read(t["length"])

    def test_prunes_ple_vocab_experts_and_gate(self):
        before = (self.src / "model.safetensors").read_bytes()
        prune.execute(self.src, self.out, [1, 3, 5], 2, self.scores)
        names = set(prune.index_tensors(self.out))
        self.assertFalse(any(".ple." in n for n in names))
        self.assertEqual(self.read("lm_head.weight"), ([3, 2], b"\x01" * 4 + b"\x03" * 4 + b"\x05" * 4))
        self.assertEqual(self.read(self.layer + "mlp.gate.weight"), ([2, 2], b"\x0b" * 4 + b"\x0d" * 4))
        self.assertEqual(self.read(self.layer + "mlp.experts.0.up_proj.weight")[1], b"\x15" * 4)
        self.assertEqual(self.read(self.layer + "mlp.experts.1.up_proj.weight")[1], b"\x17" * 4)
        tc = json.loads((self.out / "config.json").read_text())["text_config"]
        self.assertEqual((tc["vocab_size"], tc["num_experts"], tc["bos_token_id"], tc["ple_layer_ids"]), (3, 2, 2, []))
        self.assertEqual((self.src / "model.safetensors").read_bytes(), before)

    def test_fails_closed(self):
        cases = [(self.src / "sub", [5], self.scores), (self.out, [1], self.scores), (self.out, [5], {})]
        for out, keep, scores in cases:
            with self.subTest(out=out.name, keep=keep), self.assertRaises(prune.PruneError):
                prune.execute(self.src, out, keep, 2, scores)
            self.assertFalse(out.exists())


class DeployTest(unittest.TestCase):
    def test_compose_memory_budget(self):
        text = (REPO / "deploy/docker-compose.yml").read_text()
        limits = [int(m) for m in re.findall(r"^\s+mem_limit:\s*(\d+)m\s*$", text, re.M)]
        self.assertEqual(len(limits), 4)
        self.assertLessEqual(sum(limits), 2.6 * 1024)

    def test_no_dotprod_or_i8mm_in_build_flags(self):
        for name in ("Makefile", "deploy/Dockerfile.arm64"):
            text = (REPO / name).read_text()
            flags = [line for line in text.splitlines() if "-march=" in line and not line.startswith("#")]
            self.assertTrue(flags, name)
            for line in flags:
                self.assertIn("-march=armv8-a -mtune=cortex-a53", line)
                self.assertNotRegex(line, r"dotprod|i8mm|armv8\.2")


if __name__ == "__main__":
    unittest.main()
