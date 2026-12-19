#!/usr/bin/env python3
"""WarpGrid Edge Home Hub V2 — Living Room TV App (/tv) + Control PWA (/) + YouTube/Streaming + K2 Plus Guardian.

Serves http://0.0.0.0:8080 on KickPi K2B:
  - `/`    : Responsive Control Hub PWA for Phone & Desktop
  - `/tv`  : 10-Foot Living Room 4K TV App (castable directly onto TCL Google TV via 1 click!)
  - Voice Push-to-Talk + Chat -> local warpgrid-nocuda (Llama-3.2-1B-PT-EN / Gemma-4-E2B) + SQLite
  - TCL Google TV real Cast controls (volume, mute, play/pause/stop, Cast Dashboard, YouTube Search & Play)
    + Android TV Remote v2 PIN pairing (Netflix, Prime Video, Disney+, Max, Globoplay, Spotify, Twitch)
  - Proactive Creality K2 Plus Guardian (background watcher announces print completion/error on TV!)
  - Creative House Scenes (Bom Dia na TV, Oficina 3D, Lo-Fi YouTube, Modo Cinema)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for cand in (REPO / "agent", HERE / "agent"):
    if (cand / "router.py").is_file():
        sys.path.insert(0, str(cand))
        break
sys.path.insert(0, str(HERE))

import integrations as integ  # noqa: E402
import agent_os  # noqa: E402
import router  # noqa: E402

STATIC_DIR = HERE / "static"
DB_PATH = Path(os.environ.get("WG_DB", "/var/lib/warpgrid-edge/agent.db"))
EDGE_URL = os.environ.get("WG_EDGE_URL", "http://127.0.0.1:8888/v1")
SERVICE_FILE = Path("/etc/systemd/system/warpgrid-edge.service")
MODELS_DIR = Path(os.environ.get("WG_MODELS_DIR", "/opt/warpgrid-edge/models"))

MODELS = {
    "llama-3.2-1b-pt-en-48k-q4km": {
        "label": "Llama-3.2-1B-PT-EN 51K Q4_K_M (643 MB · Alta Precisao PT/EN)",
        "file": "Llama-3.2-1B-PT-EN-48K-Q4_K_M.gguf",
        "max_seq": 4096,
    },
    "llama-3.2-1b-pt-en-48k": {
        "label": "Llama-3.2-1B-PT-EN 51K Q4_0 (582 MB · Max Velocidade)",
        "file": "Llama-3.2-1B-PT-EN-48K-Q4_0.gguf",
        "max_seq": 4096,
    },
    "llama-3.2-1b-pt-en": {
        "label": "Llama-3.2-1B-PT-EN Q4_0 Turbo (671 MB · Voz & Automacao)",
        "file": "Llama-3.2-1B-PT-EN-edge-Q4_0.gguf",
        "max_seq": 4096,
    },
    "gemma-4-e2b-pt-en": {
        "label": "Gemma-4-E2B-PT-EN v4 Q4_0 (1.51 GB · Q6_K PLE · Melhor Inteligencia)",
        "file": "gemma-4-E2B-PT-EN-v4-Q4_0.gguf",
        "max_seq": 2048,
    },
    "gemma-4-e2b-pt-en-q4km": {
        "label": "Gemma-4-E2B-PT-EN v4 Q4_K_M (1.58 GB · Max Precisao)",
        "file": "gemma-4-E2B-PT-EN-v4-Q4_K_M.gguf",
        "max_seq": 2048,
    },
    "gemma-4-e2b": {
        "label": "Gemma-4-E2B Original (2.7 GB · Completo)",
        "file": "gemma-4-E2B-it-Q4_0.gguf",
        "max_seq": 2048,
    },
}

TTS = integ.VoiceTTS()
GUARDIAN_STATE: dict[str, Any] = {"last_printer_state": "", "last_filename": "", "last_alert": "", "checks": 0}
AGENT_OS = agent_os.AgentOSStore()
AGENT_DAEMON: agent_os.AgentOSDaemon | None = None


def run_lan_watch() -> dict[str, Any]:
    cfg = integ.load_devices_config()
    ch = AGENT_OS.get_channels_config(redact_secrets=True)
    targets: list[dict[str, Any]] = []
    if cfg.get("k2plus_ip"):
        targets.append({"name": "Creality K2 Plus", "ip": cfg["k2plus_ip"], "port": int(cfg.get("k2plus_port", 7125))})
    if cfg.get("tcl_tv_ip"):
        targets.append({"name": cfg.get("tcl_tv_name") or "TCL Google TV", "ip": cfg["tcl_tv_ip"], "port": 8009})
    targets.append({"name": "Alexa Echo Dot", "ip": "192.168.0.11", "port": 0})
    targets.append({"name": "Roteador Gateway", "ip": "192.168.0.1", "port": 0})
    for hname, hinfo in (ch.get("wol_hosts") or {}).items():
        if isinstance(hinfo, dict) and hinfo.get("ip"):
            targets.append({"name": hname, "ip": hinfo["ip"], "port": int(hinfo.get("port") or 0)})
    return agent_os.check_lan_targets(targets)


def read_k2b_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {"active_model": detect_active_model(), "ip": integ.get_local_ip()}
    try:
        temps = [round(int(p.read_text().strip()) / 1000.0, 1) for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))]
        stats["temp_c"] = max(temps) if temps else None
    except Exception:
        stats["temp_c"] = None
    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                mi[k] = int(v.strip().split()[0]) / 1024.0
        stats["ram_total_mib"] = round(mi.get("MemTotal", 0.0), 0)
        stats["ram_avail_mib"] = round(mi.get("MemAvailable", 0.0), 0)
        stats["ram_used_mib"] = round(mi.get("MemTotal", 0.0) - mi.get("MemAvailable", 0.0), 0)
    except Exception:
        pass
    return stats


def detect_active_model() -> str:
    try:
        with urllib.request.urlopen(EDGE_URL.rstrip("/") + "/models", timeout=1.5) as r:
            d = json.loads(r.read().decode("utf-8"))
        arr = d.get("data") or []
        if arr:
            return str(arr[0].get("id") or "unknown")
    except Exception:
        pass
    return "offline"


def switch_active_model(model_key: str) -> dict[str, Any]:
    spec = MODELS.get(model_key)
    if not spec:
        return {"ok": False, "say": f"Modelo desconhecido: {model_key}"}
    model_path = MODELS_DIR / spec["file"]
    if not model_path.is_file():
        return {"ok": False, "say": f"Arquivo de modelo nao encontrado em {model_path}"}
    unit = f"""[Unit]
Description=WarpGrid Edge Brain ({model_key} on KickPi K2B)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/warpgrid-edge
Environment="WG_LM_HEAD_LATIN_ONLY=1"
ExecStart=/opt/warpgrid-edge/warpgrid-nocuda \\
  --model {model_path} \\
  --served-model-name {model_key} \\
  --host 127.0.0.1 \\
  --port 8888 \\
  --max-seq-len {spec['max_seq']} \\
  --max-slots 1 \\
  --spec-ngram \\
  --draft-k 4
Restart=on-failure
RestartSec=5
MemoryMax=3400M
Nice=-5

[Install]
WantedBy=multi-user.target
"""
    try:
        SERVICE_FILE.write_text(unit, encoding="utf-8")
        subprocess.run(["systemctl", "daemon-reload"], check=True, timeout=10)
        subprocess.run(["systemctl", "restart", "warpgrid-edge.service"], check=True, timeout=20)
        for _ in range(25):
            if detect_active_model() == model_key:
                return {"ok": True, "active_model": model_key, "say": f"Modelo trocado para {spec['label']}!"}
            time.sleep(1)
        return {"ok": True, "active_model": detect_active_model(), "say": f"Servico reiniciado com {model_key}."}
    except Exception as exc:
        return {"ok": False, "say": f"Erro ao trocar modelo: {exc}"}


def read_db_summary() -> dict[str, Any]:
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        store = router.MemoryDB(DB_PATH)
        try:
            rems = store.conn.execute("SELECT id, text, due, done FROM reminders WHERE done=0 ORDER BY due LIMIT 8").fetchall()
            shop = store.conn.execute("SELECT id, item, quantity, unit, bought FROM shopping WHERE bought=0 ORDER BY id DESC LIMIT 12").fetchall()
            notes = store.conn.execute("SELECT id, text, tags FROM notes ORDER BY id DESC LIMIT 8").fetchall()
            return {
                "reminders": [dict(r) for r in rems],
                "shopping": [dict(s) for s in shop],
                "notes": [dict(n) for n in notes],
            }
        finally:
            store.close()
    except Exception as exc:
        return {"reminders": [], "shopping": [], "notes": [], "error": str(exc)}


def run_scene(scene_id: str, port: int = 8080) -> dict[str, Any]:
    """Execute creative multi-device Living Room scenes on TCL Google TV + K2 Plus + Weather + Voice."""
    cfg = integ.load_devices_config()
    k2b_ip = cfg.get("k2b_ip") or integ.get_local_ip()
    base_url = f"http://{k2b_ip}:{port}"
    tv = integ.TCLGoogleTVClient(cfg.get("tcl_tv_ip", ""), int(cfg.get("tcl_overlay_port", 5001)))

    if scene_id == "oficina_3d":
        res = tv.cast_dashboard(f"{base_url}/tv?focus=k2plus")
        return {"ok": res["ok"], "scene": scene_id, "say": "Modo Oficina 3D ativado! Painel ao vivo da Creality K2 Plus aberto na TV TCL." if res["ok"] else res["say"]}

    if scene_id == "bom_dia":
        w = integ.fetch_weather(float(cfg["lat"]), float(cfg["lon"]), str(cfg["city"]))
        k2 = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125))).status()
        db = read_db_summary()
        rems_n = len(db.get("reminders") or [])
        shop_n = len(db.get("shopping") or [])
        speech = f"Bom dia! {w.get('say', '')} "
        if k2.get("ok"):
            speech += f"Impressora 3D: {k2['say']}. "
        speech += f"Voce tem {rems_n} lembretes e {shop_n} itens na lista de compras."
        wav, eng = TTS.synthesize(speech)
        tv.cast_dashboard(f"{base_url}/tv")
        cast_res = tv.cast_media(f"{base_url}/tts/{wav.name}", title="Bom Dia WarpGrid") if wav else {"ok": False}
        return {"ok": True, "scene": scene_id, "tts_engine": eng, "tv_cast": cast_res, "say": speech}

    if scene_id == "lofi_youtube":
        res = tv.cast_youtube("lofi hip hop radio beats to relax study to")
        return {"ok": res["ok"], "scene": scene_id, **res}

    if scene_id == "modo_cinema":
        tv.set_volume(28)
        r = tv.launch_app("netflix")
        if r["ok"]:
            return {"ok": True, "scene": scene_id, "say": "Modo Cinema: volume em 28% e Netflix aberta na TV TCL!"}
        tv.cast_dashboard(f"{base_url}/tv?alert_title=Modo+Cinema&alert_msg=Volume+em+28%25.+Bom+filme!")
        return {"ok": True, "scene": scene_id, "say": "Modo Cinema: volume ajustado para 28% na TV TCL! (Pareie o PIN para abrir Netflix direto)."}

    if scene_id == "noticiario":
        res = tv.cast_youtube("noticias brasil ao vivo hoje")
        return {"ok": res["ok"], "scene": scene_id, **res}

    return {"ok": False, "say": f"Cena desconhecida: {scene_id}"}


def start_k2_guardian_thread(port: int) -> None:
    """Proactively watches Creality K2 Plus and announces print completion/error on TCL TV!"""
    def _loop() -> None:
        while True:
            time.sleep(30)
            try:
                cfg = integ.load_devices_config()
                if not cfg.get("k2_guardian_enabled", True) or not cfg.get("k2plus_ip"):
                    continue
                k2 = integ.CrealityK2Client(cfg["k2plus_ip"], int(cfg.get("k2plus_port", 7125))).status()
                GUARDIAN_STATE["checks"] += 1
                if not k2.get("ok"):
                    continue
                prev = GUARDIAN_STATE["last_printer_state"]
                cur = str(k2.get("state") or "")
                fname = str(k2.get("filename") or GUARDIAN_STATE["last_filename"] or "sua peca")
                GUARDIAN_STATE["last_printer_state"] = cur
                if k2.get("filename"):
                    GUARDIAN_STATE["last_filename"] = k2["filename"]
                if prev == "printing" and cur in ("complete", "error"):
                    msg = (
                        f"Atencao! A impressao {fname} na sua Creality K2 Plus terminou com sucesso!"
                        if cur == "complete"
                        else f"Alerta! A Creality K2 Plus entrou em estado de erro durante {fname}. Confira a impressora!"
                    )
                    GUARDIAN_STATE["last_alert"] = msg
                    k2b_ip = cfg.get("k2b_ip") or integ.get_local_ip()
                    tv = integ.TCLGoogleTVClient(cfg.get("tcl_tv_ip", ""), int(cfg.get("tcl_overlay_port", 5001)))
                    wav, _ = TTS.synthesize(msg)
                    if wav and cfg.get("tcl_tv_ip"):
                        tv.cast_media(f"http://{k2b_ip}:{port}/tts/{wav.name}", title="Alerta K2 Plus")
                    elif cfg.get("tcl_tv_ip"):
                        tv.notify_overlay("Creality K2 Plus", msg, k2b_base_url=f"http://{k2b_ip}:{port}")
            except Exception:
                pass

    t = threading.Thread(target=_loop, daemon=True, name="k2plus-guardian")
    t.start()


# Static ~68-token system prompt (right above WarpGrid's 64-token Radix Prefix KV Cache block!) so EVERY
# subsequent Chat/Alexa/WebRAG turn hits cached=64 with minimal tail tokens (TTFT ~2.5-3.5s instead of ~10-18s!).
CHAT_SYSTEM_PROMPT = (
    "Voce e o assistente local Tiny-WarpGrid no KickPi K2B. "
    "Responda em portugues do Brasil em 1 ou 2 frases curtas, diretas e corretas, prontas para voz. "
    "Use fatos das manchetes quando fornecidas, sem inventar ou recusar."
)

_REFUSAL_MARKERS = (
    "nao tenho acesso", "não tenho acesso", "nao faco", "não faço",
    "nao consigo", "não consigo", "nao posso", "não posso",
    "redes sociais", "previsoes de cot", "previsões de cot",
    "mercado de valores", "tempo real", "informacoes em tempo real",
)


def is_model_refusal(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _REFUSAL_MARKERS)


def format_live_headlines(results: list[dict[str, str]], max_items: int = 2) -> str:
    parts = [r["title"].strip() for r in results[:max_items] if r.get("title")]
    return "Segundo a busca ao vivo: " + "; ".join(parts) + "." if parts else ""


def needs_live_web_search(low: str) -> bool:
    """Detect queries that need live internet search (explicit search or real-time facts/news/prices)."""
    if low.startswith(("pesquisa ", "pesquise ", "busca na internet ", "busque na internet ", "procura na web ", "google ")):
        return True
    if any(k in low for k in ("na internet", "na web", "no google")):
        return True
    realtime_hits = (
        "cotacao", "cotação", "dolar", "dólar", "euro hoje", "bitcoin", "btc hoje",
        "noticias", "notícias", "ultimas noticias", "últimas notícias",
        "placar", "quem ganhou", "resultado do jogo", "jogo ontem", "jogo hoje",
        "preco do", "preço do", "quanto custa", "quanto ta o", "quanto tá o",
        "hoje no brasil", "aconteceu hoje", "aconteceu ontem", "em 2026", "atualmente",
    )
    return any(k in low for k in realtime_hits)


def handle_chat_request(text: str, mode: str, speak_target: str, port: int) -> dict[str, Any]:
    cfg = integ.load_devices_config()
    k2b_ip = cfg.get("k2b_ip") or integ.get_local_ip()
    base_url = f"http://{k2b_ip}:{port}"
    text = (text or "").strip()
    if not text:
        return {"ok": False, "say": "Digite ou fale algo primeiro."}
    low = text.lower()
    tv = integ.TCLGoogleTVClient(cfg.get("tcl_tv_ip", ""), int(cfg.get("tcl_overlay_port", 5001)))

    # Fast, direct smart-integration & OpenBot/Rakazo Agent OS triggers (instant latency + real live control!)
    result: dict[str, Any] | None = None
    if text.startswith("__SPEAK__:"):
        result = {"ok": True, "route": "announce", "say": text.split(":", 1)[1].strip()}
    elif re.match(r"^(lembra que|guarda na memoria|salva na memoria|anota que)\s+", low):
        fact = re.sub(r"^(lembra que|guarda na memoria|salva na memoria|anota que)\s+", "", text, flags=re.I).strip()
        result = {"route": "agent_memory_save", **AGENT_OS.add_memory(fact, persona_id="pessoal", tags="voz")}
    elif any(k in low for k in ("o que voce lembra", "o que você lembra", "o que tem na memoria", "minhas memorias", "guardei na memoria", "salvei na memoria", "na memoria")):
        q = re.sub(r".*(sobre|de)\s+", "", text, flags=re.I).strip() if ("sobre" in low or " de " in low) else re.sub(r"\b(qual|que|eu|guardei|salvei|na|memoria|minhas|memorias|o|tem|voce|lembra)\b", " ", low).strip()
        mems = AGENT_OS.search_memories(q, limit=5)
        say = "Na sua memoria: " + "; ".join(m["content"] for m in mems) if mems else "Ainda nao tenho nada salvo na memoria sobre isso."
        result = {"ok": True, "route": "agent_memory_recall", "memories": mems, "say": say}
    elif re.search(r"https?://\S+", text):
        m_url = re.search(r"(https?://\S+)", text)
        url = m_url.group(1) if m_url else ""
        gate = AGENT_OS.check_policy("web_fetch", "chat", {"url": url})
        if not gate["allowed"]:
            result = {"ok": False, "route": "policy_blocked", **gate}
        else:
            fetched = agent_os.web_fetch_readable(url, max_chars=1600)
            result = {"route": "web_fetch", **fetched}
    elif any(k in low for k in ("acorda o pc", "acordar o pc", "liga o computador", "ligar o pc", "wake on lan")):
        ch = AGENT_OS.get_channels_config(redact_secrets=True)
        wol_hosts = ch.get("wol_hosts") or {}
        target_mac = ""
        target_name = ""
        for hname, hinfo in wol_hosts.items():
            if hname.lower() in low or not target_mac:
                target_name = hname
                target_mac = hinfo.get("mac", "") if isinstance(hinfo, dict) else str(hinfo)
        if not target_mac:
            result = {"ok": False, "route": "wol", "say": "Nenhum PC configurado para Wake-on-LAN ainda (adicione o MAC no painel Agent OS)."}
        else:
            gate = AGENT_OS.check_policy("wol_wake", "chat", {"host": target_name, "mac": target_mac})
            result = {"ok": False, "route": "policy_blocked", **gate} if not gate["allowed"] else {"route": "wol", **agent_os.send_wake_on_lan(target_mac)}
    elif any(k in low for k in ("quem esta na rede", "status da rede", "vigia de rede", "dispositivos online")):
        result = {"route": "lan_sentinel", **run_lan_watch()}
    elif any(k in low for k in ("toca ", "coloca ", "poe ", "bota ")) and any(k in low for k in ("youtube", "na tv", "video", "musica", "lofi", "jazz")):
        q = re.sub(r"\b(toca|coloca|poe|bota|no youtube|na tv|um video de|uma musica de)\b", "", low).strip()
        result = {"route": "youtube_cast", **tv.cast_youtube(q or text)}
    elif any(k in low for k in ("abrir painel na tv", "mostra a k2 plus na tv", "modo oficina")):
        result = {"route": "scene", **run_scene("oficina_3d", port)}
    elif "modo cinema" in low:
        result = {"route": "scene", **run_scene("modo_cinema", port)}
    elif "bom dia na tv" in low:
        result = {"route": "scene", **run_scene("bom_dia", port)}
    elif any(k in low for k in ("abre a netflix", "abrir netflix", "abre o prime", "abre disney", "abre spotify", "abre globoplay", "abre o youtube")):
        for app_k in integ.STREAMING_APPS:
            if app_k in low:
                result = {"route": "tv_app", **tv.launch_app(app_k)}
                break
    elif any(k in low for k in ("postar na tv", "avisa na tv", "mostra na tv", "manda pra tv", "notifica na tv")):
        msg = text.split(":", 1)[-1].strip() if ":" in text else text
        result = {"route": "tcl_tv_notify", **tv.notify_overlay("WarpGrid Edge", msg, k2b_base_url=base_url)}
    elif re.search(r"volume.*(\d+)", low):
        m = re.search(r"(\d+)", low)
        result = {"route": "tcl_tv_volume", **tv.set_volume(int(m.group(1)) if m else 20)}
    elif any(k in low for k in ("pausa a tv", "pausar a tv", "para a tv", "abaixa o volume", "aumenta o volume", "muta a tv", "silencia a tv")):
        act = "stop" if "para" in low else ("pause" if "paus" in low else ("vol_down" if "abaix" in low else ("vol_up" if "aument" in low else "mute")))
        result = {"route": "tcl_tv_remote", **tv.remote_key(act)}
    elif any(k in low for k in ("clima", "previsao do tempo", "vai chover", "temperatura la fora", "tempo hoje")):
        result = {"route": "weather", **integ.fetch_weather(float(cfg["lat"]), float(cfg["lon"]), str(cfg["city"]))}
    elif needs_live_web_search(low):
        q = re.sub(r"^(pesquisa|pesquise|busca na internet|busque na internet|procura na web|google)\s+", "", text, flags=re.I).strip() or text
        ws = integ.web_search(q, max_results=3)
        if ws.get("ok") and ws.get("results"):
            snippets = "\n".join(f"- {r['title']}" for r in ws["results"][:2])
            fallback_say = format_live_headlines(ws["results"], max_items=2) or ws["say"]
            active = detect_active_model()
            rag_payload: dict[str, Any] = {
                "model": active if active != "offline" else "llama-3.2-1b-pt-en-48k",
                "messages": [
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Resuma em 1 frase curta em portugues o fato principal das manchetes atuais para '{text}':\n{snippets}"},
                ],
                "max_tokens": 64,
                "temperature": 0.2,
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }
            t0 = time.perf_counter()
            try:
                req = urllib.request.Request(
                    EDGE_URL.rstrip("/") + "/chat/completions",
                    data=json.dumps(rag_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=45) as r:
                    body = json.loads(r.read().decode("utf-8"))
                say = (body["choices"][0]["message"].get("content") or "").strip()
                used_guard = False
                if not say or is_model_refusal(say):
                    say = fallback_say
                    used_guard = True
                result = {
                    "route": "web_rag_fallback" if used_guard else "web_rag",
                    "ok": True,
                    "query": q,
                    "web_source": ws.get("source"),
                    "results": ws["results"],
                    "model": active,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                    "say": say,
                }
            except Exception:
                result = {"route": "web_search", **ws, "say": fallback_say}
        else:
            result = {"route": "web_search", **ws}
    elif any(k in low for k in ("k2 plus", "impressora 3d", "impressora", "impressao")) and any(k in low for k in ("status", "como ta", "como esta", "quanto falta", "temperatura", "pausa")):
        k2 = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125)))
        result = {"route": "k2plus_pause", **k2.pause("voz/hub")} if "paus" in low else {"route": "k2plus_status", **k2.status()}

    if result is None:
        if mode == "chat":
            active = detect_active_model()
            recalled = AGENT_OS.search_memories(text, limit=2)
            user_content = text
            if recalled and any(len(w) >= 4 and w.lower() in " ".join(m["content"].lower() for m in recalled) for w in text.split()):
                mem_ctx = "; ".join(m["content"] for m in recalled)
                user_content = f"Memoria pessoal relevante: {mem_ctx}\nPergunta: {text}"
            payload: dict[str, Any] = {
                "model": active if active != "offline" else "llama-3.2-1b-pt-en-48k",
                "messages": [
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": 96,
                "temperature": 0.25,
                "chat_template_kwargs": {"enable_thinking": False},
                "reasoning_effort": "none",
            }
            t0 = time.perf_counter()
            req = urllib.request.Request(EDGE_URL.rstrip("/") + "/chat/completions",
                                         data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    body = json.loads(r.read().decode("utf-8"))
                say = (body["choices"][0]["message"].get("content") or "").strip()
                result = {"ok": True, "route": "direct_chat", "model": active, "elapsed_s": round(time.perf_counter() - t0, 2), "say": say}
            except Exception as exc:
                result = {"ok": False, "route": "direct_chat", "say": f"Modelo local indisponivel: {exc}"}
        else:
            DB_PATH.parent.mkdir(parents=True, exist_ok=True)
            store = router.MemoryDB(DB_PATH)
            try:
                moon_url = f"http://{cfg['k2plus_ip']}:{cfg.get('k2plus_port', 7125)}" if cfg.get("k2plus_ip") else None
                disp = router.Dispatcher(store, printer=router.PrinterAdapter(moon_url))
                active_m = detect_active_model()
                rcfg = router.RouterConfig(
                    edge_url=EDGE_URL,
                    edge_model=active_m if active_m != "offline" else "llama-3.2-1b-pt-en",
                    burst_url=str(cfg.get("burst_url") or ""),
                    edge_timeout=120.0,
                )
                rt = router.Router(disp, config=rcfg)
                t0 = time.perf_counter()
                out = rt.handle(text)
                elapsed_s = round(time.perf_counter() - t0, 2)
                say = ((out.get("result") or {}).get("say")) or out.get("say") or json.dumps(out, ensure_ascii=False)
                result = {"ok": True, "route": out.get("route", "agent"), "source": out.get("source"),
                          "model": rcfg.edge_model, "elapsed_s": elapsed_s, "say": say, "raw": out}
            except Exception as exc:
                result = {"ok": False, "route": "agent", "say": f"Erro no agente: {exc}"}
            finally:
                store.close()

    say_text = str(result.get("say") or "")
    if say_text and speak_target != "none" and result.get("route") not in ("youtube_cast", "scene"):
        wav, engine = TTS.synthesize(say_text)
        if wav is not None:
            audio_url = f"{base_url}/tts/{wav.name}"
            result["tts_url"] = f"/tts/{wav.name}"
            result["tts_engine"] = engine
            if speak_target == "alexa_bt":
                result["bt_playback"] = TTS.play_local_bt(wav, bt_mac=str(cfg.get("alexa_bt_mac") or ""))
            elif speak_target == "tcl_tv" and cfg.get("tcl_tv_ip"):
                result["tv_cast"] = tv.cast_media(audio_url, title="WarpGrid Edge")
    return result


def handle_alexa_skill_request(payload: dict[str, Any], port: int = 8080) -> dict[str, Any]:
    """Alexa Skills Kit v1.0 webhook so 'Alexa, abra Gemma / pergunta pro Gemma...' queries local K2B AI!

    Respects Alexa's strict 8-second HTTP timeout:
      - Fast tools (K2 Plus, TV, Weather, YouTube, SQLite) & quick LLM replies answer inline inside Alexa's voice!
      - If a heavy Gemma/Llama reply exceeds 6.5s, returns an instant acknowledgement to Alexa and finishes
        in background, speaking the full Piper PT-BR answer straight to the paired Echo Dot over BlueALSA!
    """
    req = payload.get("request") or {}
    rtype = req.get("type", "")

    def _resp(text: str, end_session: bool = False, reprompt: str = "Mais alguma coisa?") -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": "1.0",
            "response": {
                "outputSpeech": {"type": "PlainText", "text": text[:600]},
                "shouldEndSession": end_session,
            },
        }
        if not end_session:
            out["response"]["reprompt"] = {"outputSpeech": {"type": "PlainText", "text": reprompt}}
        return out

    if rtype == "LaunchRequest":
        return _resp("Ola! Aqui e o Gemma rodando local no seu KickPi K2B. O que voce quer saber ou fazer em casa?", end_session=False)
    if rtype == "SessionEndedRequest":
        return _resp("", end_session=True)

    intent = (req.get("intent") or {})
    iname = intent.get("name", "")
    if iname in ("AMAZON.StopIntent", "AMAZON.CancelIntent"):
        return _resp("Ate logo!", end_session=True)
    if iname == "AMAZON.HelpIntent":
        return _resp("Voce pode perguntar como esta a impressora K2 Plus, o clima, colocar videos no YouTube na TV, ou conversar com o Gemma local.", end_session=False)

    # Extract free-form query slot (AMAZON.SearchQuery / query / text)
    slots = intent.get("slots") or {}
    utterance = ""
    for k in ("query", "text", "command", "pergunta"):
        v = (slots.get(k) or {}).get("value")
        if v:
            utterance = str(v).strip()
            break
    if not utterance:
        for sv in slots.values():
            if isinstance(sv, dict) and sv.get("value"):
                utterance = str(sv["value"]).strip()
                break
    if not utterance:
        return _resp("Nao entendi o pedido. Pode repetir?", end_session=False)

    # Run with a 6.4s inline budget so Alexa NEVER times out; overflow finishes via Bluetooth Echo speaker!
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        res = handle_chat_request(utterance, mode="chat" if utterance.lower().startswith(("explica", "o que e", "quem ", "por que", "como funciona")) else "agent",
                                  speak_target="none", port=port)
        box["res"] = res
        if box.get("timed_out"):
            say = str(res.get("say") or "")
            if say:
                cfg = integ.load_devices_config()
                wav, _ = TTS.synthesize(say, prefer_mp3=False)
                if wav:
                    TTS.play_local_bt(wav, bt_mac=str(cfg.get("alexa_bt_mac") or ""))
        done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if done.wait(timeout=6.4):
        say = str((box.get("res") or {}).get("say") or "Feito.")
        return _resp(say, end_session=False)
    box["timed_out"] = True
    return _resp("Estou consultando o modelo local no KickPi. Em alguns segundos eu falo a resposta aqui na sua caixa de som.", end_session=True)


class HubHandler(BaseHTTPRequestHandler):
    server_port = 8080

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[hub] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _base_url(self, cfg: dict[str, Any]) -> str:
        k2b_ip = cfg.get("k2b_ip") or integ.get_local_ip()
        return f"http://{k2b_ip}:{self.server_port}"

    def _serve_tts(self, head_only: bool = False) -> None:
        fname = Path(self.path.split("?", 1)[0]).name
        f = integ.TTS_DIR / fname
        if not f.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = f.read_bytes()
        total = len(data)
        ctype = "audio/mpeg" if fname.endswith(".mp3") else "audio/wav"
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            try:
                part = rng.split("=", 1)[1].split(",", 1)[0].strip()
                s_str, e_str = part.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else total - 1
                end = min(end, total - 1)
                chunk = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                if not head_only:
                    self.wfile.write(chunk)
                return
            except Exception:
                pass
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(total))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self) -> None:
        path = self.path.split("?", 1)[0]
        if path.startswith("/tts/"):
            return self._serve_tts(head_only=True)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            cfg = integ.load_devices_config()
            k2 = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125)))
            return self._send_json({
                "k2b": read_k2b_stats(),
                "devices": cfg,
                "models": MODELS,
                "streaming_apps": integ.STREAMING_APPS,
                "atv_paired": integ.ATV_BRIDGE.is_paired(),
                "guardian": {**GUARDIAN_STATE, "enabled": bool(cfg.get("k2_guardian_enabled", True))},
                "k2plus": k2.status() if cfg.get("k2plus_ip") else {"ok": False, "configured": False, "say": "Nao configurada"},
                "db": read_db_summary(),
            })
        if path == "/api/tv/status":
            cfg = integ.load_devices_config()
            return self._send_json(integ.TCLGoogleTVClient(cfg.get("tcl_tv_ip", "")).tv_status())
        if path == "/api/weather":
            cfg = integ.load_devices_config()
            return self._send_json(integ.fetch_weather(float(cfg["lat"]), float(cfg["lon"]), str(cfg["city"])))
        if path == "/api/k2plus/status":
            cfg = integ.load_devices_config()
            return self._send_json(integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125))).status())
        if path == "/api/os/overview":
            return self._send_json({
                "ok": True,
                "personas": AGENT_OS.list_personas(),
                "memories": AGENT_OS.search_memories("", limit=20),
                "routines": AGENT_OS.list_routines(),
                "policies": AGENT_OS.list_policies(),
                "approvals": AGENT_OS.list_approvals(limit=15),
                "audit": AGENT_OS.list_audit(limit=25),
                "channels": AGENT_OS.get_channels_config(redact_secrets=True),
            })
        if path == "/api/os/tools/lan":
            return self._send_json(run_lan_watch())
        if path == "/api/k2plus/snapshot":
            cfg = integ.load_devices_config()
            jpg, info = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125))).snapshot()
            if jpg is None:
                return self._send_json({"ok": False, "say": info}, status=503)
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return
        if path.startswith("/tts/"):
            return self._serve_tts(head_only=False)

        # Static PWA & Living Room TV App (/tv)
        if path in ("/tv", "/tv/"):
            rel = "tv.html"
        elif path in ("/", ""):
            rel = "index.html"
        else:
            rel = path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_json()
        except Exception as exc:
            return self._send_json({"ok": False, "say": f"JSON invalido: {exc}"}, status=400)

        cfg = integ.load_devices_config()
        tv = integ.TCLGoogleTVClient(body.get("ip") or cfg.get("tcl_tv_ip", ""), int(cfg.get("tcl_overlay_port", 5001)))

        if path == "/api/alexa":
            return self._send_json(handle_alexa_skill_request(body, self.server_port))
        if path == "/api/chat":
            return self._send_json(handle_chat_request(
                body.get("text", ""), body.get("mode", "agent"), body.get("speak_target", "browser"), self.server_port
            ))
        if path == "/api/discover":
            disc = integ.discover_lan_devices()
            for d in disc["devices"]:
                if d["kind"] == "tcl_google_tv" and not cfg.get("tcl_tv_ip"):
                    cfg["tcl_tv_ip"] = d["ip"]
                    cfg["tcl_tv_name"] = d.get("name", "TCL Google TV")
                elif d["kind"] == "creality_k2plus" and not cfg.get("k2plus_ip"):
                    cfg["k2plus_ip"] = d["ip"]
                    cfg["k2plus_port"] = d.get("moonraker_port", 7125)
                elif d["kind"] == "chromecast" and not cfg.get("google_cast_ip"):
                    cfg["google_cast_ip"] = d["ip"]
            integ.save_devices_config(cfg)
            return self._send_json({"ok": True, **disc, "config": cfg})
        if path == "/api/devices":
            for k in ("tcl_tv_ip", "tcl_tv_name", "tcl_overlay_port", "k2plus_ip", "k2plus_port",
                      "alexa_bt_mac", "alexa_bt_name", "google_cast_ip", "city", "lat", "lon", "burst_url", "k2_guardian_enabled"):
                if k in body:
                    cfg[k] = body[k]
            integ.save_devices_config(cfg)
            return self._send_json({"ok": True, "config": cfg, "say": "Configuracao salva!"})
        if path == "/api/tv/notify":
            return self._send_json(tv.notify_overlay(
                body.get("title", "WarpGrid Edge"), body.get("message", ""),
                body.get("image_url"), k2b_base_url=self._base_url(cfg)
            ))
        if path == "/api/tv/speak":
            wav, eng = TTS.synthesize(body.get("text", ""))
            if wav is None:
                return self._send_json({"ok": False, "say": "Nenhum sintetizador TTS instalado no K2B."})
            return self._send_json({"tts_engine": eng, **tv.cast_media(f"{self._base_url(cfg)}/tts/{wav.name}")})
        if path == "/api/tv/key":
            return self._send_json(tv.remote_key(body.get("action", "")))
        if path == "/api/tv/volume":
            return self._send_json(tv.set_volume(int(body.get("volume", 20))))
        if path == "/api/tv/cast_app":
            focus = body.get("focus", "")
            url = f"{self._base_url(cfg)}/tv" + (f"?focus={focus}" if focus else "")
            return self._send_json(tv.cast_dashboard(url))
        if path == "/api/tv/youtube/search":
            return self._send_json(integ.youtube_search(body.get("query", ""), int(body.get("limit", 5))))
        if path == "/api/tv/youtube/play":
            return self._send_json(tv.cast_youtube(body.get("url") or body.get("query", "")))
        if path == "/api/tv/launch":
            return self._send_json(tv.launch_app(body.get("app", "")))
        if path == "/api/tv/atv/pair_start":
            return self._send_json(integ.ATV_BRIDGE.start_pairing(body.get("ip") or cfg.get("tcl_tv_ip", "")))
        if path == "/api/tv/atv/pair_finish":
            return self._send_json(integ.ATV_BRIDGE.finish_pairing(body.get("pin", "")))
        if path == "/api/scene":
            return self._send_json(run_scene(body.get("scene", ""), self.server_port))
        if path == "/api/guardian":
            cfg["k2_guardian_enabled"] = bool(body.get("enabled", True))
            integ.save_devices_config(cfg)
            return self._send_json({"ok": True, "enabled": cfg["k2_guardian_enabled"],
                                    "say": "Guardiao K2 Plus ATIVADO (avisa na TV quando terminar)!" if cfg["k2_guardian_enabled"] else "Guardiao K2 Plus pausado."})
        if path == "/api/speaker/speak":
            wav, eng = TTS.synthesize(body.get("text", ""))
            if wav is None:
                return self._send_json({"ok": False, "say": "Instale piper ou espeak-ng no K2B."})
            return self._send_json({"tts_engine": eng, "tts_url": f"/tts/{wav.name}", **TTS.play_local_bt(wav, bt_mac=str(cfg.get("alexa_bt_mac") or ""))})
        if path == "/api/bluetooth/pair":
            return self._send_json(integ.bluetooth_scan_and_pair(body.get("mac", "")))
        if path == "/api/k2plus/pause":
            k2 = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125)))
            return self._send_json(k2.pause(body.get("reason", "hub web")))
        if path == "/api/model/switch":
            return self._send_json(switch_active_model(body.get("model", "")))
        if path == "/api/search":
            return self._send_json(integ.web_search(body.get("query", "")))
        # --- OpenBot + Rakazo Agent OS APIs ---
        if path == "/api/os/personas":
            return self._send_json(AGENT_OS.upsert_persona(
                body.get("id", ""), body.get("name", ""), body.get("role", ""),
                body.get("system_prompt", ""), body.get("channels", "hub,alexa,telegram"),
            ))
        if path == "/api/os/memory":
            if body.get("delete_id"):
                return self._send_json(AGENT_OS.delete_memory(int(body["delete_id"])))
            return self._send_json(AGENT_OS.add_memory(body.get("content", ""), body.get("persona_id", "pessoal"), body.get("tags", "")))
        if path == "/api/os/routines":
            return self._send_json(AGENT_OS.upsert_routine(
                body.get("id", ""), body.get("name", ""), body.get("persona_id", "casa"),
                body.get("schedule_type", "interval_min"), str(body.get("schedule_value", "60")),
                body.get("action_type", "custom_prompt"), body.get("payload") or {}, bool(body.get("enabled", True)),
            ))
        if path == "/api/os/routines/toggle":
            return self._send_json(AGENT_OS.toggle_routine(body.get("id", ""), bool(body.get("enabled", False))))
        if path == "/api/os/routines/run":
            if AGENT_DAEMON is None:
                return self._send_json({"ok": False, "say": "Agent daemon nao iniciado."})
            return self._send_json(AGENT_DAEMON.execute_routine(body.get("id", ""), actor="owner_ui"))
        if path == "/api/os/policy":
            return self._send_json(AGENT_OS.set_policy(body.get("action", ""), body.get("decision", "")))
        if path == "/api/os/approvals/resolve":
            res = AGENT_OS.resolve_approval(int(body.get("id", 0)), bool(body.get("approve", False)))
            if res.get("ok") and res.get("status") == "approved" and res.get("action") == "k2plus_pause":
                k2 = integ.CrealityK2Client(cfg.get("k2plus_ip", ""), int(cfg.get("k2plus_port", 7125)))
                res["executed"] = k2.pause("aprovado no Policy Gateway")
            return self._send_json(res)
        if path == "/api/os/channels":
            if "telegram_bot_token" in body and body["telegram_bot_token"]:
                AGENT_OS.set_setting("telegram_bot_token", str(body["telegram_bot_token"]).strip())
            if "telegram_allowed_chat_ids" in body:
                AGENT_OS.set_setting("telegram_allowed_chat_ids", str(body["telegram_allowed_chat_ids"]).strip())
            if "webhook_url" in body:
                AGENT_OS.set_setting("webhook_url", str(body["webhook_url"]).strip())
            if "wol_hosts" in body and isinstance(body["wol_hosts"], dict):
                AGENT_OS.set_setting("wol_hosts_json", json.dumps(body["wol_hosts"], ensure_ascii=False))
            AGENT_OS.audit("owner", "channels_update", "allow", "updated Telegram/Webhook/WOL config")
            return self._send_json({"ok": True, "channels": AGENT_OS.get_channels_config(redact_secrets=True), "say": "Canais Agent OS salvos!"})
        if path == "/api/os/tools/fetch":
            gate = AGENT_OS.check_policy("web_fetch", "owner_ui", {"url": body.get("url", "")})
            return self._send_json(gate if not gate["allowed"] else agent_os.web_fetch_readable(body.get("url", "")))
        if path == "/api/os/tools/wol":
            gate = AGENT_OS.check_policy("wol_wake", "owner_ui", {"mac": body.get("mac", "")})
            return self._send_json(gate if not gate["allowed"] else agent_os.send_wake_on_lan(body.get("mac", "")))
        if path == "/api/os/tools/sandbox":
            argv = body.get("argv") if isinstance(body.get("argv"), list) else str(body.get("cmd", "")).split()
            gate = AGENT_OS.check_policy("sandbox_cmd", "owner_ui", {"argv": argv})
            return self._send_json(gate if not gate["allowed"] else agent_os.run_sandbox_command(argv))
        return self._send_json({"ok": False, "say": f"Rota desconhecida: {path}"}, status=404)


def main() -> None:
    global AGENT_DAEMON
    ap = argparse.ArgumentParser(description="Tiny-WarpGrid Home Hub & Agent OS (KickPi K2B)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    HubHandler.server_port = args.port
    start_k2_guardian_thread(args.port)
    AGENT_DAEMON = agent_os.AgentOSDaemon(
        AGENT_OS,
        on_chat=lambda txt, mode, spk: handle_chat_request(txt, mode, spk, args.port),
        on_lan_watch=run_lan_watch,
    )
    AGENT_DAEMON.start()
    srv = ThreadingHTTPServer((args.host, args.port), HubHandler)
    sys.stderr.write(f"[warpgrid-hub] Listening on http://{args.host}:{args.port} (Control: / | TV App: /tv | Edge: {EDGE_URL})\n")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
