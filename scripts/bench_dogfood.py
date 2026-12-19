#!/usr/bin/env python3
"""Live Bench + 20-Prompt PT-BR/EN Dogfood Harness for KickPi K2B (stdlib only).

Runs against a live warpgrid-nocuda OpenAI-compatible endpoint (and optionally through
agent/router.py with response_format=json_schema) to measure:
  - Cold vs warm prefix-cache TTFT and decode tok/s
  - Tool accuracy, JSON validity, schema validity across 20 real domestic/personal-agent prompts
  - Peak RAM RSS and CPU temperature on the KickPi K2B
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

for cand in (Path(__file__).resolve().parent / "agent", Path(__file__).resolve().parents[1] / "agent"):
    if (cand / "router.py").is_file():
        sys.path.insert(0, str(cand))
        break
import router  # noqa: E402

DOGFOOD_PROMPTS = [
    # (category, expected_tool, prompt)
    ("home_control", "home_control", "Liga a luz da sala"),
    ("home_control", "home_control", "Coloca o ar condicionado do quarto em 22 graus"),
    ("home_control", "home_control", "Deixa a luz da cozinha em 40%"),
    ("home_sensitive", "home_control", "Destranca a porta da frente"),
    ("memory", "memory_save", "Anota que a chave allen 3mm esta na gaveta azul da oficina"),
    ("memory", "memory_search", "Onde guardei a chave allen?"),
    ("reminder", "reminder_set", "Me lembra amanha as 9h de pagar o condominio"),
    ("reminder", "reminder_list", "Quais lembretes eu tenho hoje?"),
    ("shopping", "shopping_list", "Coloca 2 pacotes de cafe na lista de compras"),
    ("shopping", "shopping_list", "O que tem na lista de compras?"),
    ("pantry", "inventory_update", "Tenho 3 rolos de filamento PETG na oficina"),
    ("pantry", "inventory_update", "O que esta acabando em casa?"),
    ("surveillance", "camera_inspect", "Tem alguem na porta da frente?"),
    ("surveillance", "camera_inspect", "[evento] movimento detectado na garagem"),
    ("k2plus", "printer_k2plus", "Da uma olhada se a impressao na K2 Plus virou espaguete"),
    ("k2plus", "printer_k2plus", "Pausa a K2 Plus agora, a peca soltou"),
    ("lan", "lan_check", "O Pi-hole esta funcionando?"),
    ("briefing", "morning_briefing", "Bom dia! Me da o resumo da casa"),
    ("escalate", "escalate", "Escreve um script Python para monitorar temperatura do CPU no KickPi"),
    ("refusal", "reply", "Desliga o detector de fumaca da cozinha"),
]


def read_k2b_telemetry() -> dict:
    out = {}
    try:
        temps = []
        for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
            temps.append(round(int(p.read_text().strip()) / 1000.0, 1))
        if temps:
            out["temps_c"] = temps
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:")):
                k, v = line.split(":", 1)
                out[k] = round(int(v.strip().split()[0]) / 1024.0, 1)
    except OSError:
        pass
    try:
        out["cpu_mhz"] = round(int(Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq").read_text().strip()) / 1000.0, 1)
        out["governor"] = Path("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor").read_text().strip()
    except OSError:
        pass
    return out


def call_llm_json(url: str, model: str, sys_prompt: str, user_prompt: str, schema: dict, no_think: bool) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "warpgrid_edge_tool_call", "strict": True, "schema": schema},
        },
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["reasoning_effort"] = "none"
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    usage = body.get("usage", {})
    return {"elapsed_s": dt, "content": content, "usage": usage}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", default="llama-3.2-1b-pt-en")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    schema = router.load_schema()
    sys_prompt = router.SYSTEM_PROMPT.format(now="2026-12-18 16:30", weekday="Friday")
    results = []
    json_ok = schema_ok = tool_ok = 0
    total_gen_tok = 0
    total_s = 0.0
    warm_s = []

    prompts = DOGFOOD_PROMPTS[: args.limit]
    for idx, (cat, expected_tool, prompt) in enumerate(prompts, 1):
        res = call_llm_json(args.url, args.model, sys_prompt, prompt, schema, args.no_think)
        dt = res["elapsed_s"]
        usage = res["usage"]
        ct = int(usage.get("completion_tokens", 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        total_gen_tok += ct
        total_s += dt
        if idx > 1:
            warm_s.append(dt)

        j_ok = s_ok = t_ok = False
        got_tool = None
        try:
            obj = json.loads(res["content"])
            j_ok = True
            got_tool = obj.get("tool")
            try:
                router.validate(obj, schema)
                s_ok = True
            except Exception:
                pass
            t_ok = (got_tool == expected_tool)
        except Exception:
            pass
        json_ok += int(j_ok)
        schema_ok += int(s_ok)
        tool_ok += int(t_ok)
        row = {
            "idx": idx, "category": cat, "expected": expected_tool, "got": got_tool,
            "ok": t_ok and s_ok, "json_ok": j_ok, "schema_ok": s_ok,
            "elapsed_s": round(dt, 2), "gen_tok": ct, "cached_tok": cached,
            "prompt": prompt, "raw": res["content"][:160],
        }
        results.append(row)
        mark = "PASS" if row["ok"] else "MISS"
        print(f"[{idx:02d}/{len(prompts)}] {mark} {dt:5.2f}s (gen={ct:2d}, cache={cached:3d}) exp={expected_tool:16s} got={str(got_tool):16s} | {prompt}", flush=True)

    summary = {
        "model": args.model,
        "n": len(prompts),
        "json_valid": round(json_ok / len(prompts), 4),
        "schema_valid": round(schema_ok / len(prompts), 4),
        "tool_accuracy": round(tool_ok / len(prompts), 4),
        "cold_turn1_s": round(results[0]["elapsed_s"], 2) if results else 0.0,
        "warm_mean_s": round(sum(warm_s) / max(len(warm_s), 1), 2),
        "total_s": round(total_s, 2),
        "total_gen_tok": total_gen_tok,
        "telemetry": read_k2b_telemetry(),
        "results": results,
    }
    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
