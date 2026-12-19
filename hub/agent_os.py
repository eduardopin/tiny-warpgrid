#!/usr/bin/env python3
"""Tiny-WarpGrid Agent OS — OpenBot & Rakazo-inspired Autonomous Edge Platform for KickPi K2B.

Turns a 3W ARM64 SBC into an always-on, private personal AI computer with:
  1. Persistent Multi-Agent Personas (Casa, Mercado, Vigia, Pessoal + custom agents)
  2. Long-Term SQLite FTS5 Memory (per-agent + global recall across reboots/days)
  3. Always-On Autonomous Routines / Cron Scheduler (daily HH:MM or interval minutes)
  4. Fail-Closed Policy & Audit Gateway (OpenBot-style ALLOW / REQUIRE_APPROVAL / DENY + approval queue)
  5. Sandboxed Agent Computer Tools (URL reader, Wake-on-LAN, LAN Sentinel, allowlisted sandbox runner)
  6. Zero-Port-Forward Telegram Bot Bridge (long-polling, chat_id whitelist) + Push Webhook (ntfy/Discord)

Zero external pip dependencies — 100% Python stdlib + SQLite3.
"""
from __future__ import annotations

import html
import json
import os
import re
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

def _writable_state_dir(env_key: str, default_path: str) -> Path:
    p = Path(os.environ.get(env_key, default_path))
    try:
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        fb = Path.home() / ".local/share/warpgrid-edge" / p.name
        fb.mkdir(parents=True, exist_ok=True)
        return fb


DEFAULT_OS_DB = Path(os.environ.get("WG_AGENT_OS_DB", "/var/lib/warpgrid-edge/agent_os.db"))
SANDBOX_DIR = Path(os.environ.get("WG_SANDBOX_DIR", "/var/lib/warpgrid-edge/sandbox"))

DEFAULT_PERSONAS: list[dict[str, str]] = [
    {
        "id": "casa",
        "name": "Agente Casa & Oficina",
        "role": "Controla TCL Google TV, Creality K2 Plus 3D, Alexa Bluetooth, clima, lembretes e lista de compras.",
        "system_prompt": "Voce e o Agente Casa & Oficina do Tiny-WarpGrid. Seja pratico, curto e objetivo em portugues do Brasil.",
        "channels": "hub,alexa,tv,telegram",
    },
    {
        "id": "mercado",
        "name": "Agente Noticias & Mercado",
        "role": "Monitora dolar, cripto, noticias de IA, clima e resume paginas web e manchetes ao vivo.",
        "system_prompt": "Voce e o Agente Noticias & Mercado do Tiny-WarpGrid. Resuma fatos atuais em 2 frases diretas em portugues.",
        "channels": "hub,alexa,telegram",
    },
    {
        "id": "vigia",
        "name": "Agente Vigia & Rede",
        "role": "Monitora dispositivos na rede local (LAN), temperatura/RAM do K2B, acorda PCs via Wake-on-LAN e gera alertas.",
        "system_prompt": "Voce e o Agente Vigia & Rede do Tiny-WarpGrid. Reporte status tecnico, alertas e conectividade com precisao.",
        "channels": "hub,telegram,webhook",
    },
    {
        "id": "pessoal",
        "name": "Agente Pessoal & Memoria",
        "role": "Guarda fatos, preferencias, projetos e notas na memoria de longo prazo (FTS5) e lembra quando perguntado.",
        "system_prompt": "Voce e o Agente Pessoal do Tiny-WarpGrid. Use a memoria de longo prazo fornecida para responder de forma personalizada.",
        "channels": "hub,alexa,telegram",
    },
]

DEFAULT_POLICIES: dict[str, str] = {
    "web_fetch": "allow",
    "lan_watch": "allow",
    "memory_write": "allow",
    "routine_run": "allow",
    "telegram_reply": "allow",
    "webhook_push": "allow",
    "wol_wake": "allow",
    "sandbox_cmd": "allow",
    "k2plus_pause": "require_approval",
    "system_reboot": "deny",
}

DEFAULT_ROUTINES: list[dict[str, Any]] = [
    {
        "id": "morning_briefing",
        "name": "Bom Dia Inteligente (Clima + Dolar + K2 Plus)",
        "persona_id": "mercado",
        "schedule_type": "daily",
        "schedule_value": "07:30",
        "action_type": "briefing",
        "action_payload": json.dumps({"query": "cotacao dolar hoje", "speak": "alexa_bt", "notify_telegram": True}),
        "enabled": 0,
    },
    {
        "id": "ai_news_radar",
        "name": "Radar de Noticias de IA (a cada 6h)",
        "persona_id": "mercado",
        "schedule_type": "interval_min",
        "schedule_value": "360",
        "action_type": "web_watch",
        "action_payload": json.dumps({"query": "ultimas noticias inteligencia artificial", "speak": "none", "notify_telegram": True}),
        "enabled": 0,
    },
    {
        "id": "lan_watchdog",
        "name": "Vigia de Rede & Saude do K2B (a cada 30 min)",
        "persona_id": "vigia",
        "schedule_type": "interval_min",
        "schedule_value": "30",
        "action_type": "lan_sentinel",
        "action_payload": json.dumps({"alert_temp_c": 82.0, "notify_telegram": True}),
        "enabled": 0,
    },
]

# Strict allowlist for sandbox_cmd (fail-closed: zero shell=True, zero arbitrary binaries!)
SAFE_SANDBOX_BINS = {"uptime", "free", "df", "date", "uname", "ls", "wc", "cat", "head", "tail", "ping"}


class AgentOSStore:
    """SQLite3 + FTS5 persistent state for Personas, Memory, Routines, Policy, Approvals & Audit."""

    def __init__(self, db_path: Path = DEFAULT_OS_DB):
        self.db_path = Path(db_path)
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            fb_dir = Path.home() / ".local/share/warpgrid-edge"
            fb_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = fb_dir / self.db_path.name
        self._lock = threading.Lock()
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=10.0)
        c.row_factory = sqlite3.Row
        return c

    def _init_schema(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS personas (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    channels TEXT DEFAULT 'hub',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona_id TEXT NOT NULL DEFAULT 'pessoal',
                    tags TEXT DEFAULT '',
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content, tags, persona_id, content='memories', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, content, tags, persona_id) VALUES (new.id, new.content, new.tags, new.persona_id);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, tags, persona_id) VALUES('delete', old.id, old.content, old.tags, old.persona_id);
                END;
                CREATE TABLE IF NOT EXISTS routines (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    persona_id TEXT NOT NULL,
                    schedule_type TEXT NOT NULL,
                    schedule_value TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    action_payload TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 0,
                    last_run_at REAL DEFAULT 0,
                    last_status TEXT DEFAULT '',
                    last_output TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS policies (
                    action TEXT PRIMARY KEY,
                    decision TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    resolved_at REAL DEFAULT 0,
                    result_text TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    summary TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS kv_config (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                """
            )
            now = time.time()
            for p in DEFAULT_PERSONAS:
                c.execute(
                    "INSERT OR IGNORE INTO personas(id,name,role,system_prompt,channels,created_at) VALUES(?,?,?,?,?,?)",
                    (p["id"], p["name"], p["role"], p["system_prompt"], p["channels"], now),
                )
            for act, dec in DEFAULT_POLICIES.items():
                c.execute("INSERT OR IGNORE INTO policies(action,decision) VALUES(?,?)", (act, dec))
            for r in DEFAULT_ROUTINES:
                c.execute(
                    """INSERT OR IGNORE INTO routines
                       (id,name,persona_id,schedule_type,schedule_value,action_type,action_payload,enabled)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (r["id"], r["name"], r["persona_id"], r["schedule_type"], r["schedule_value"],
                     r["action_type"], r["action_payload"], r["enabled"]),
                )

    # --- KV settings (Telegram token/whitelist, webhook URL, WOL hosts) ---
    def get_setting(self, key: str, default: str = "") -> str:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT v FROM kv_config WHERE k=?", (key,)).fetchone()
            return str(row["v"]) if row else default

    def set_setting(self, key: str, val: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO kv_config(k,v) VALUES(?,?)", (key, str(val)))

    def get_channels_config(self, redact_secrets: bool = True) -> dict[str, Any]:
        tok = self.get_setting("telegram_bot_token", "")
        return {
            "telegram_configured": bool(tok),
            "telegram_token_masked": (tok[:6] + "..." + tok[-4:]) if (tok and redact_secrets and len(tok) > 12) else ("" if redact_secrets else tok),
            "telegram_allowed_chat_ids": self.get_setting("telegram_allowed_chat_ids", ""),
            "webhook_url": self.get_setting("webhook_url", ""),
            "wol_hosts": json.loads(self.get_setting("wol_hosts_json", "{}") or "{}"),
        }

    # --- Personas ---
    def list_personas(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM personas ORDER BY created_at ASC").fetchall()]

    def upsert_persona(self, pid: str, name: str, role: str, system_prompt: str, channels: str = "hub,alexa,telegram") -> dict[str, Any]:
        clean_id = re.sub(r"[^a-z0-9_-]", "", (pid or "").lower())[:32] or f"agent_{int(time.time())}"
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO personas(id,name,role,system_prompt,channels,created_at) VALUES(?,?,?,?,?,?)",
                (clean_id, name.strip()[:80], role.strip()[:300], system_prompt.strip()[:800], channels, time.time()),
            )
        return {"ok": True, "id": clean_id, "name": name}

    # --- Long-Term FTS5 Memory ---
    def add_memory(self, content: str, persona_id: str = "pessoal", tags: str = "") -> dict[str, Any]:
        txt = (content or "").strip()
        if not txt:
            return {"ok": False, "say": "Memoria vazia."}
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO memories(persona_id,tags,content,created_at) VALUES(?,?,?,?)",
                (persona_id or "pessoal", tags.strip()[:120], txt[:1000], time.time()),
            )
            mid = cur.lastrowid
        self.audit("user/agent", "memory_write", "allow", f"[{persona_id}] {txt[:90]}")
        return {"ok": True, "id": mid, "persona_id": persona_id, "content": txt, "say": f"Guardado na memoria ({persona_id}): {txt}"}

    def search_memories(self, query: str, persona_id: str = "", limit: int = 5) -> list[dict[str, Any]]:
        tokens = [re.sub(r"[^a-zA-Z0-9áàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ]", "", w) for w in (query or "").split()]
        tokens = [t for t in tokens if len(t) >= 3][:6]
        with self._lock, self._conn() as c:
            if tokens:
                fts_q = " OR ".join(f'"{t}"*' for t in tokens)
                try:
                    if persona_id:
                        rows = c.execute(
                            """SELECT m.id, m.persona_id, m.tags, m.content, m.created_at
                               FROM memories_fts f JOIN memories m ON m.id = f.rowid
                               WHERE memories_fts MATCH ? AND m.persona_id = ?
                               ORDER BY rank LIMIT ?""",
                            (fts_q, persona_id, limit),
                        ).fetchall()
                    else:
                        rows = c.execute(
                            """SELECT m.id, m.persona_id, m.tags, m.content, m.created_at
                               FROM memories_fts f JOIN memories m ON m.id = f.rowid
                               WHERE memories_fts MATCH ?
                               ORDER BY rank LIMIT ?""",
                            (fts_q, limit),
                        ).fetchall()
                    if rows:
                        return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            if persona_id:
                rows = c.execute(
                    "SELECT id,persona_id,tags,content,created_at FROM memories WHERE persona_id=? ORDER BY id DESC LIMIT ?",
                    (persona_id, limit),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT id,persona_id,tags,content,created_at FROM memories ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def delete_memory(self, mid: int) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM memories WHERE id=?", (int(mid),))
        return {"ok": True, "deleted": int(mid)}

    # --- Routines / Cron ---
    def list_routines(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            out = []
            for r in c.execute("SELECT * FROM routines ORDER BY id ASC").fetchall():
                d = dict(r)
                try:
                    d["payload"] = json.loads(d.get("action_payload") or "{}")
                except Exception:
                    d["payload"] = {}
                out.append(d)
            return out

    def upsert_routine(
        self,
        rid: str,
        name: str,
        persona_id: str,
        schedule_type: str,
        schedule_value: str,
        action_type: str,
        action_payload: dict[str, Any],
        enabled: bool = True,
    ) -> dict[str, Any]:
        clean_id = re.sub(r"[^a-z0-9_-]", "", (rid or "").lower())[:40] or f"routine_{int(time.time())}"
        if schedule_type not in ("daily", "interval_min"):
            return {"ok": False, "say": "schedule_type deve ser daily ou interval_min."}
        with self._lock, self._conn() as c:
            c.execute(
                """INSERT OR REPLACE INTO routines
                   (id,name,persona_id,schedule_type,schedule_value,action_type,action_payload,enabled,last_run_at,last_status,last_output)
                   VALUES(?,?,?,?,?,?,?,?,
                          COALESCE((SELECT last_run_at FROM routines WHERE id=?), 0),
                          COALESCE((SELECT last_status FROM routines WHERE id=?), ''),
                          COALESCE((SELECT last_output FROM routines WHERE id=?), ''))""",
                (clean_id, name.strip()[:100], persona_id or "casa", schedule_type, str(schedule_value).strip(),
                 action_type, json.dumps(action_payload, ensure_ascii=False), 1 if enabled else 0, clean_id, clean_id, clean_id),
            )
        return {"ok": True, "id": clean_id, "enabled": enabled}

    def toggle_routine(self, rid: str, enabled: bool) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            c.execute("UPDATE routines SET enabled=? WHERE id=?", (1 if enabled else 0, rid))
        return {"ok": True, "id": rid, "enabled": enabled}

    def record_routine_run(self, rid: str, status: str, output: str) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "UPDATE routines SET last_run_at=?, last_status=?, last_output=? WHERE id=?",
                (time.time(), status[:40], (output or "")[:600], rid),
            )

    # --- Fail-Closed Policy Gateway, Approvals & Audit Trail (OpenBot style!) ---
    def list_policies(self) -> dict[str, str]:
        with self._lock, self._conn() as c:
            return {r["action"]: r["decision"] for r in c.execute("SELECT action,decision FROM policies ORDER BY action").fetchall()}

    def set_policy(self, action: str, decision: str) -> dict[str, Any]:
        if decision not in ("allow", "require_approval", "deny"):
            return {"ok": False, "say": "Decisao invalida (use allow, require_approval ou deny)."}
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO policies(action,decision) VALUES(?,?)", (action.strip(), decision))
        self.audit("owner", "policy_update", "allow", f"{action} -> {decision}")
        return {"ok": True, "action": action, "decision": decision}

    def check_policy(self, action: str, actor: str, args: dict[str, Any]) -> dict[str, Any]:
        """Fail-closed policy gate: unknown actions default to 'require_approval'."""
        pols = self.list_policies()
        decision = pols.get(action, "require_approval")
        self.audit(actor, action, decision, json.dumps(args, ensure_ascii=False)[:180])
        if decision == "allow":
            return {"allowed": True, "decision": "allow"}
        if decision == "require_approval":
            with self._lock, self._conn() as c:
                cur = c.execute(
                    "INSERT INTO approvals(created_at,actor,action,args_json,status) VALUES(?,?,?,?,'pending')",
                    (time.time(), actor, action, json.dumps(args, ensure_ascii=False)),
                )
                aid = cur.lastrowid
            return {
                "allowed": False,
                "decision": "require_approval",
                "approval_id": aid,
                "say": f"Acao '{action}' bloqueada pelo Policy Gateway (aprovacao #{aid} pendente no Hub).",
            }
        return {"allowed": False, "decision": "deny", "say": f"Acao '{action}' negada pela politica de seguranca."}

    def list_approvals(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM approvals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]

    def resolve_approval(self, aid: int, approve: bool, result_text: str = "") -> dict[str, Any]:
        st = "approved" if approve else "rejected"
        with self._lock, self._conn() as c:
            row = c.execute("SELECT * FROM approvals WHERE id=?", (int(aid),)).fetchone()
            if not row:
                return {"ok": False, "say": f"Aprovacao #{aid} nao encontrada."}
            c.execute(
                "UPDATE approvals SET status=?, resolved_at=?, result_text=? WHERE id=?",
                (st, time.time(), result_text[:400], int(aid)),
            )
        self.audit("owner", f"approval_{st}", "allow", f"#{aid} {row['action']}")
        return {"ok": True, "id": int(aid), "status": st, "action": row["action"], "args": json.loads(row["args_json"])}

    def audit(self, actor: str, action: str, decision: str, summary: str) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO audit_log(ts,actor,action,decision,summary) VALUES(?,?,?,?,?)",
                (time.time(), actor[:40], action[:40], decision[:24], summary[:300]),
            )

    def list_audit(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]


# ---------------------------------------------------------------------------
# Sandboxed "Agent Computer" Tools (URL Reader, Wake-on-LAN, LAN Watch, Safe Cmd)
# ---------------------------------------------------------------------------
def web_fetch_readable(url: str, max_chars: int = 2500) -> dict[str, Any]:
    u = (url or "").strip()
    if not (u.startswith("http://") or u.startswith("https://")):
        return {"ok": False, "say": "URL invalida (precisa comecar com http:// ou https://)."}
    # Block SSRF to link-local / cloud metadata / loopback
    host = (urllib.parse.urlparse(u).hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "169.254.169.254", "::1"):
        return {"ok": False, "say": "Host bloqueado por seguranca (loopback/metadata)."}
    try:
        req = urllib.request.Request(
            u,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux aarch64) TinyWarpGrid/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8.0) as r:
            raw = r.read(250_000).decode("utf-8", "replace")
        raw = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
        tm = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
        title = html.unescape(re.sub(r"\s+", " ", tm.group(1))).strip() if tm else host
        text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
        text = re.sub(r"\s+", " ", text).strip()[:max_chars]
        return {"ok": True, "url": u, "title": title, "text": text, "say": f"{title}: {text[:240]}"}
    except Exception as exc:
        return {"ok": False, "url": u, "say": f"Erro ao ler URL: {exc}"}


def send_wake_on_lan(mac: str, broadcast: str = "255.255.255.255") -> dict[str, Any]:
    clean = re.sub(r"[^0-9A-Fa-f]", "", mac or "")
    if len(clean) != 12:
        return {"ok": False, "say": f"MAC invalido para Wake-on-LAN: {mac}"}
    try:
        mac_bytes = bytes.fromhex(clean)
        packet = b"\xff" * 6 + mac_bytes * 16
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            s.sendto(packet, (broadcast, 9))
        fmt_mac = ":".join(clean[i:i + 2].upper() for i in range(0, 12, 2))
        return {"ok": True, "mac": fmt_mac, "say": f"Pacote Wake-on-LAN enviado para {fmt_mac}!"}
    except Exception as exc:
        return {"ok": False, "say": f"Falha ao enviar Wake-on-LAN: {exc}"}


def check_lan_targets(targets: list[dict[str, Any]]) -> dict[str, Any]:
    results = []
    online_n = 0
    for t in targets:
        name = str(t.get("name") or t.get("ip") or "host")
        ip = str(t.get("ip") or "").strip()
        port = int(t.get("port") or 0)
        if not ip:
            continue
        t0 = time.perf_counter()
        ok = False
        if port > 0:
            try:
                with socket.create_connection((ip, port), timeout=1.0):
                    ok = True
            except Exception:
                ok = False
        else:
            try:
                r = subprocess.run(["ping", "-c", "1", "-W", "1", ip], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0)
                ok = (r.returncode == 0)
            except Exception:
                ok = False
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if ok:
            online_n += 1
        results.append({"name": name, "ip": ip, "port": port, "online": ok, "latency_ms": ms})
    summary = ", ".join(f"{r['name']}={'ON' if r['online'] else 'OFF'}" for r in results)
    return {"ok": True, "online": online_n, "total": len(results), "hosts": results, "say": f"Rede local ({online_n}/{len(results)} online): {summary}"}


def run_sandbox_command(argv: list[str]) -> dict[str, Any]:
    """Fail-closed allowlisted diagnostics runner (never invokes a shell)."""
    if not argv or not isinstance(argv, list):
        return {"ok": False, "say": "Comando vazio."}
    cmd = str(argv[0]).strip()
    if cmd not in SAFE_SANDBOX_BINS:
        return {"ok": False, "say": f"Comando '{cmd}' bloqueado (permitidos: {', '.join(sorted(SAFE_SANDBOX_BINS))})."}
    # Block path traversal outside sandbox for file inspection commands BEFORE touching filesystem
    safe_args = [cmd]
    for a in argv[1:8]:
        sa = str(a)
        if cmd in ("cat", "head", "tail", "ls", "wc") and (".." in sa or sa.startswith("/")):
            return {"ok": False, "say": "Acesso restrito ao diretorio sandbox."}
        safe_args.append(sa)
    sdir = _writable_state_dir("WG_SANDBOX_DIR", str(SANDBOX_DIR))
    try:
        r = subprocess.run(safe_args, cwd=str(sdir), capture_output=True, text=True, timeout=5.0)
        out = (r.stdout or r.stderr or "").strip()[:1200]
        return {"ok": r.returncode == 0, "rc": r.returncode, "output": out, "say": out or "Comando executado sem saida."}
    except Exception as exc:
        return {"ok": False, "say": f"Erro no sandbox: {exc}"}


def push_webhook_alert(webhook_url: str, title: str, message: str) -> dict[str, Any]:
    u = (webhook_url or "").strip()
    if not (u.startswith("http://") or u.startswith("https://")):
        return {"ok": False, "say": "Webhook nao configurado."}
    try:
        if "ntfy.sh" in u:
            req = urllib.request.Request(
                u, data=message.encode("utf-8"),
                headers={"Title": title[:80], "Content-Type": "text/plain; charset=utf-8"},
                method="POST",
            )
        else:
            payload = {"content": f"**{title}**\n{message}", "text": f"{title}: {message}", "title": title, "message": message}
            req = urllib.request.Request(
                u, data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        with urllib.request.urlopen(req, timeout=6.0) as r:
            return {"ok": 200 <= r.status < 300, "status": r.status}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


# ---------------------------------------------------------------------------
# Always-On Background Daemons: Routine Scheduler + Zero-Port-Forward Telegram Bot
# ---------------------------------------------------------------------------
class AgentOSDaemon:
    """Runs autonomous scheduled routines + optional Telegram long-polling bot."""

    def __init__(self, store: AgentOSStore, on_chat: Callable[[str, str, str], dict[str, Any]], on_lan_watch: Callable[[], dict[str, Any]]):
        self.store = store
        self.on_chat = on_chat
        self.on_lan_watch = on_lan_watch
        self._stop = threading.Event()
        self._tg_offset = 0

    def start(self) -> None:
        threading.Thread(target=self._routine_loop, daemon=True, name="agent-os-routines").start()
        threading.Thread(target=self._telegram_loop, daemon=True, name="agent-os-telegram").start()

    def _is_due(self, r: dict[str, Any], now_dt: datetime, now_ts: float) -> bool:
        if not int(r.get("enabled") or 0):
            return False
        last = float(r.get("last_run_at") or 0.0)
        stype = r.get("schedule_type")
        sval = str(r.get("schedule_value") or "").strip()
        if stype == "interval_min":
            try:
                mins = max(1.0, float(sval))
            except Exception:
                return False
            return (now_ts - last) >= mins * 60.0
        if stype == "daily":
            hhmm = now_dt.strftime("%H:%M")
            if hhmm != sval:
                return False
            # Ensure it only fires once per day
            if last > 0 and datetime.fromtimestamp(last).strftime("%Y-%m-%d") == now_dt.strftime("%Y-%m-%d"):
                return False
            return True
        return False

    def execute_routine(self, rid: str, actor: str = "scheduler") -> dict[str, Any]:
        routines = {r["id"]: r for r in self.store.list_routines()}
        r = routines.get(rid)
        if not r:
            return {"ok": False, "say": f"Rotina '{rid}' nao encontrada."}
        gate = self.store.check_policy("routine_run", actor, {"routine_id": rid, "action": r["action_type"]})
        if not gate["allowed"]:
            return {"ok": False, **gate}
        payload = r.get("payload") or {}
        atype = r.get("action_type")
        speak = str(payload.get("speak") or "none")
        say = ""
        try:
            if atype == "briefing":
                w = self.on_chat("Como esta o clima hoje?", "chat", "none")
                q = str(payload.get("query") or "cotacao dolar hoje")
                n = self.on_chat(q, "chat", "none")
                say = f"Bom dia! {w.get('say', '')} {n.get('say', '')}".strip()
                if speak != "none":
                    self.on_chat(f"__SPEAK__:{say}", "chat", speak)
            elif atype == "web_watch":
                q = str(payload.get("query") or "ultimas noticias de tecnologia hoje")
                res = self.on_chat(q, "chat", speak)
                say = str(res.get("say") or "")
            elif atype == "lan_sentinel":
                res = self.on_lan_watch()
                say = str(res.get("say") or "")
            else:
                prompt = str(payload.get("prompt") or r["name"])
                res = self.on_chat(prompt, "chat", speak)
                say = str(res.get("say") or "")
            self.store.record_routine_run(rid, "ok", say)
            if payload.get("notify_telegram"):
                self.send_telegram_broadcast(f"🤖 [{r['name']}]\n{say}")
            wh = self.store.get_setting("webhook_url", "")
            if wh and payload.get("notify_webhook", True):
                push_webhook_alert(wh, f"Tiny-WarpGrid: {r['name']}", say)
            return {"ok": True, "routine_id": rid, "say": say}
        except Exception as exc:
            self.store.record_routine_run(rid, "error", str(exc))
            return {"ok": False, "routine_id": rid, "say": f"Erro na rotina {rid}: {exc}"}

    def _routine_loop(self) -> None:
        time.sleep(10)
        while not self._stop.is_set():
            try:
                now_dt = datetime.now()
                now_ts = time.time()
                for r in self.store.list_routines():
                    if self._is_due(r, now_dt, now_ts):
                        self.execute_routine(r["id"], actor="cron")
            except Exception:
                pass
            self._stop.wait(15.0)

    def send_telegram_broadcast(self, text: str) -> None:
        tok = self.store.get_setting("telegram_bot_token", "").strip()
        allowed = [x.strip() for x in self.store.get_setting("telegram_allowed_chat_ids", "").split(",") if x.strip()]
        if not tok or not allowed or not text:
            return
        for cid in allowed:
            self._tg_send(tok, cid, text)

    def _tg_send(self, token: str, chat_id: str, text: str) -> None:
        try:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            data = json.dumps({"chat_id": chat_id, "text": text[:3900]}).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=8.0):
                pass
        except Exception:
            pass

    def _telegram_loop(self) -> None:
        time.sleep(5)
        while not self._stop.is_set():
            tok = self.store.get_setting("telegram_bot_token", "").strip()
            if not tok:
                self._stop.wait(10.0)
                continue
            allowed = {x.strip() for x in self.store.get_setting("telegram_allowed_chat_ids", "").split(",") if x.strip()}
            try:
                url = f"https://api.telegram.org/bot{tok}/getUpdates?timeout=20&offset={self._tg_offset}"
                with urllib.request.urlopen(url, timeout=28.0) as r:
                    data = json.loads(r.read().decode("utf-8", "replace"))
                for upd in data.get("result") or []:
                    self._tg_offset = max(self._tg_offset, int(upd.get("update_id", 0)) + 1)
                    msg = upd.get("message") or {}
                    cid = str((msg.get("chat") or {}).get("id") or "")
                    txt = str(msg.get("text") or "").strip()
                    if not cid or not txt:
                        continue
                    # Fail-closed whitelist: if whitelist is configured, block unknown senders!
                    if allowed and cid not in allowed:
                        self.store.audit(f"tg:{cid}", "telegram_inbound", "deny", f"blocked unauthorized chat {cid}")
                        continue
                    if not allowed:
                        # Auto-bind first owner chat_id if not yet set!
                        self.store.set_setting("telegram_allowed_chat_ids", cid)
                        allowed.add(cid)
                        self._tg_send(tok, cid, f"✅ Chat {cid} vinculado como dono do Tiny-WarpGrid K2B!")
                    self.store.audit(f"tg:{cid}", "telegram_inbound", "allow", txt[:120])
                    mode = "agent" if txt.startswith("/a ") else "chat"
                    clean_txt = txt[3:].strip() if txt.startswith("/a ") else txt
                    res = self.on_chat(clean_txt, mode, "none")
                    reply = str(res.get("say") or "Feito.")
                    self._tg_send(tok, cid, reply)
            except Exception:
                self._stop.wait(5.0)
