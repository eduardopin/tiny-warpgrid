#!/usr/bin/env python3
"""WarpGrid Edge Pi — roteador do agente pessoal (stdlib only, Python 3.10+).

Fluxo de um turno:
  fala/texto -> warpgrid-nocuda (Llama-3.2-1B-PT-EN, response_format=json_schema)
             -> 1 chamada de ferramenta validada contra agent/tools_schema.json
             -> despachante deterministico (SQLite, Home Assistant, go2rtc+SmolVLM2, Moonraker/K2 Plus, LAN)
             -> resposta curta para o TTS (Piper via Wyoming).

Escalonamento (LAN Burst): se o modelo pedir `escalate`, se o texto passar do orcamento de contexto do
K2B ou se o edge cair, o roteador tenta o laptop (warpgrid-cuda, Qwen4-35B-A3B 256K). Se o laptop estiver
fora da rede, o agente continua autonomo: responde com o que tem local e guarda a pergunta pendente.

Config por ambiente (nenhum segredo e impresso):
  WG_EDGE_URL       http://127.0.0.1:8888/v1      (warpgrid-nocuda no K2B; porta padrao do warpgrid = 8888)
  WG_EDGE_MODEL     llama-3.2-1b-pt-en
  WG_BURST_URL      ""  (ex.: http://laptop.lan:8888/v1; vazio = burst desligado)
  WG_BURST_MODEL    qwen4-35b-a3b
  WG_API_KEY_FILE   arquivo com a chave Bearer (opcional; lido, nunca logado)
  WG_DB             ~/.local/share/warpgrid-edge/agent.db
  WG_VISION_URL     http://127.0.0.1:8082/v1      (llama-server do SmolVLM2 sob demanda)
  WG_GO2RTC_URL     http://127.0.0.1:1984
  WG_MOONRAKER_URL  "" (ex.: http://k2plus.lan:7125)
  WG_HA_URL / WG_HA_TOKEN_FILE   Home Assistant (opcional; sem isso o estado fica so no SQLite)
  WG_ALLOW_SENSITIVE=1  libera destrancar/abrir portas e portoes por voz (padrao: exige confirmacao)
  WG_K2_AUTOPAUSE=1     pausa a K2 Plus sozinho quando a visao confirma espaguete (padrao: so alerta)
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import socket
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
SCHEMA_PATH = HERE / "tools_schema.json"

# --------------------------------------------------------------------------------------------------
# JSON Schema: subconjunto exato da gramatica do warpgrid-nocuda (src/json_schema_grammar.hpp)
# --------------------------------------------------------------------------------------------------
GRAMMAR_STRUCTURAL = (
    "$ref", "const", "enum", "anyOf", "oneOf", "type", "properties", "required",
    "additionalProperties", "items", "minItems", "maxItems", "minLength", "maxLength",
)
GRAMMAR_ANNOTATIONS = ("$schema", "$id", "$comment", "title", "description", "$defs", "definitions", "default", "examples")
GRAMMAR_REJECTED = (
    "allOf", "not", "if", "then", "else", "pattern", "patternProperties", "propertyNames",
    "minProperties", "maxProperties", "contains", "dependentRequired", "dependentSchemas",
    "unevaluatedProperties", "unevaluatedItems", "prefixItems",
)
GRAMMAR_MAX_DEPTH = 32
GRAMMAR_MAX_NODES = 4096
GRAMMAR_MAX_PROPS = 128


class SchemaError(ValueError):
    """Instancia nao confere com o schema (ou schema fora do subconjunto da gramatica)."""


def load_schema(path: Path | str = SCHEMA_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_ref(ref: str, root: dict) -> dict:
    if ref == "#":
        return root
    for prefix, key in (("#/$defs/", "$defs"), ("#/definitions/", "definitions")):
        if ref.startswith(prefix):
            name = ref[len(prefix):]
            defs = root.get(key) or {}
            if name in defs:
                return defs[name]
            raise SchemaError(f"unresolved $ref: {ref}")
    raise SchemaError(f"unsupported $ref: {ref}")


def check_grammar_subset(schema: dict) -> int:
    """Garante que o schema compila na gramatica do warpgrid-nocuda. Retorna o numero de nos."""
    count = 0

    def walk(s: Any, depth: int, where: str) -> None:
        nonlocal count
        if not isinstance(s, dict):
            raise SchemaError(f"{where}: schema must be an object")
        if depth > GRAMMAR_MAX_DEPTH:
            raise SchemaError(f"{where}: depth > {GRAMMAR_MAX_DEPTH}")
        count += 1
        if count > GRAMMAR_MAX_NODES:
            raise SchemaError("schema node limit exceeded")
        for kw in s:
            if kw in GRAMMAR_REJECTED:
                raise SchemaError(f"{where}: unsupported JSON Schema validation keyword: '{kw}'")
            if kw not in GRAMMAR_STRUCTURAL and kw not in GRAMMAR_ANNOTATIONS:
                raise SchemaError(f"{where}: keyword '{kw}' is outside the warpgrid json_schema subset")
        for primary, allow_type in (("$ref", False), ("const", True), ("enum", True), ("anyOf", False), ("oneOf", False)):
            if primary in s:
                others = [k for k in GRAMMAR_STRUCTURAL if k != primary and k in s and not (allow_type and k == "type")]
                if others:
                    raise SchemaError(f"{where}: '{primary}' cannot be combined with {others}")
        if "$ref" in s:
            _resolve_ref(s["$ref"], schema)
            return
        for key in ("$defs", "definitions"):
            for name, sub in (s.get(key) or {}).items():
                walk(sub, depth + 1, f"{where}/{key}/{name}")
        for key in ("anyOf", "oneOf"):
            if key in s:
                if not isinstance(s[key], list) or not s[key]:
                    raise SchemaError(f"{where}: {key} must be a non-empty array")
                for i, sub in enumerate(s[key]):
                    walk(sub, depth + 1, f"{where}/{key}/{i}")
        if "enum" in s and (not isinstance(s["enum"], list) or not s["enum"]):
            raise SchemaError(f"{where}: enum must be a non-empty array")
        props = s.get("properties") or {}
        if len(props) > GRAMMAR_MAX_PROPS:
            raise SchemaError(f"{where}: object has more than {GRAMMAR_MAX_PROPS} properties")
        for name, sub in props.items():
            walk(sub, depth + 1, f"{where}/properties/{name}")
        for req in s.get("required", []):
            if req not in props:
                raise SchemaError(f"{where}: required '{req}' not declared in properties")
        if isinstance(s.get("additionalProperties"), dict):
            walk(s["additionalProperties"], depth + 1, f"{where}/additionalProperties")
        if "items" in s:
            walk(s["items"], depth + 1, f"{where}/items")

    walk(schema, 0, "#")
    return count


def _strict_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    return a == b


def _type_ok(value: Any, t: str) -> bool:
    if t == "null":
        return value is None
    if t == "boolean":
        return isinstance(value, bool)
    if t == "string":
        return isinstance(value, str)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    if t == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float) and value.is_integer())
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise SchemaError(f"unsupported schema type: '{t}'")


def validate(instance: Any, schema: dict, root: dict | None = None, path: str = "$") -> None:
    """Validador do mesmo subconjunto que a gramatica aplica na geracao. Levanta SchemaError."""
    root = schema if root is None else root
    if "$ref" in schema:
        return validate(instance, _resolve_ref(schema["$ref"], root), root, path)
    if "const" in schema:
        if not _strict_equal(instance, schema["const"]):
            raise SchemaError(f"{path}: expected const {schema['const']!r}")
        return
    if "enum" in schema:
        if not any(_strict_equal(instance, v) for v in schema["enum"]):
            raise SchemaError(f"{path}: {instance!r} not in enum {schema['enum']}")
        return
    for key in ("oneOf", "anyOf"):
        if key in schema:
            errors: list[SchemaError] = []
            matches = 0
            for sub in schema[key]:
                try:
                    validate(instance, sub, root, path)
                    matches += 1
                except SchemaError as exc:
                    errors.append(exc)
            if key == "oneOf" and matches == 1 or key == "anyOf" and matches >= 1:
                return
            if matches > 1:
                raise SchemaError(f"{path}: matches {matches} oneOf branches")
            # a mensagem mais util e a do ramo que chegou mais fundo (ex.: o 'tool' bateu, um arg falhou)
            best = max(errors, key=lambda e: (str(e).count(".") + str(e).count("["), "const" not in str(e)))
            raise SchemaError(str(best))
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(instance, t) for t in types):
            raise SchemaError(f"{path}: expected type {schema['type']}, got {type(instance).__name__}")
    if isinstance(instance, dict) and ("properties" in schema or "required" in schema or "additionalProperties" in schema):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in instance:
                raise SchemaError(f"{path}: missing required property '{req}'")
        for k, v in instance.items():
            if k in props:
                validate(v, props[k], root, f"{path}.{k}")
            else:
                ap = schema.get("additionalProperties", True)
                if ap is False:
                    raise SchemaError(f"{path}: additional property '{k}' not allowed")
                if isinstance(ap, dict):
                    validate(v, ap, root, f"{path}.{k}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise SchemaError(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise SchemaError(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(instance):
                validate(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise SchemaError(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise SchemaError(f"{path}: longer than {schema['maxLength']}")
    return None


def tool_names(schema: dict) -> list[str]:
    names = []
    for branch in schema["oneOf"]:
        target = _resolve_ref(branch["$ref"], schema)
        names.append(target["properties"]["tool"]["const"])
    return names


# --------------------------------------------------------------------------------------------------
# Memoria pessoal (SQLite, um arquivo; WAL desligado de proposito para poupar escrita no eMMC)
# --------------------------------------------------------------------------------------------------
DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reminders (
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, due TEXT NOT NULL, recurrence TEXT NOT NULL DEFAULT 'none',
  done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS inventory (
  item TEXT PRIMARY KEY, quantity REAL NOT NULL, location TEXT, low_threshold REAL NOT NULL DEFAULT 1,
  updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shopping (
  id INTEGER PRIMARY KEY, item TEXT NOT NULL, quantity REAL, unit TEXT, bought INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL DEFAULT 'user', created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS camera_events (
  id INTEGER PRIMARY KEY, camera TEXT NOT NULL, trigger TEXT NOT NULL, question TEXT NOT NULL,
  summary TEXT, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS device_state (
  device TEXT NOT NULL, room TEXT NOT NULL, action TEXT NOT NULL, value REAL, updated_at TEXT NOT NULL,
  PRIMARY KEY (device, room));
CREATE TABLE IF NOT EXISTS tool_log (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, source TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL,
  ok INTEGER NOT NULL, say TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(done, due);
CREATE INDEX IF NOT EXISTS idx_camera_events ON camera_events(camera, created_at);
"""

TS_FMT = "%Y-%m-%dT%H:%M:%S"
DUE_FMT = "%Y-%m-%dT%H:%M"


class MemoryDB:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=DELETE")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(DB_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def q(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def x(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur

    def log(self, source: str, tool: str, args: dict, ok: bool, say: str, now: dt.datetime) -> None:
        self.x("INSERT INTO tool_log(ts, source, tool, args, ok, say) VALUES (?,?,?,?,?,?)",
               (now.strftime(TS_FMT), source, tool, json.dumps(args, ensure_ascii=False), int(ok), say))


# --------------------------------------------------------------------------------------------------
# HTTP (OpenAI-compatible) e adaptadores de integracao
# --------------------------------------------------------------------------------------------------
class EndpointError(RuntimeError):
    """Endpoint fora do ar, timeout ou resposta invalida."""


def _read_secret(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return Path(path).expanduser().read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def http_json(url: str, payload: dict | None = None, timeout: float = 30.0, headers: dict | None = None,
              method: str | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"))
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise EndpointError(f"{urllib.parse.urlsplit(url).netloc}: {exc.__class__.__name__}") from None
    try:
        return json.loads(body.decode("utf-8")) if body else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise EndpointError(f"{urllib.parse.urlsplit(url).netloc}: non-JSON response") from None


def tcp_probe(host: str, port: int, timeout: float = 0.5) -> tuple[bool, float]:
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, (time.monotonic() - t0) * 1000.0
    except OSError:
        return False, (time.monotonic() - t0) * 1000.0


def host_port_from_url(url: str) -> tuple[str, int]:
    parts = urllib.parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.hostname or "127.0.0.1", port


class LLMClient:
    """Cliente /v1/chat/completions (warpgrid-nocuda no K2B, warpgrid-cuda no laptop)."""

    def __init__(self, base_url: str, model: str, api_key_file: str | None = None, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._api_key_file = api_key_file

    def _headers(self) -> dict:
        key = _read_secret(self._api_key_file)
        return {"Authorization": f"Bearer {key}"} if key else {}

    def reachable(self, timeout: float = 0.4) -> bool:
        host, port = host_port_from_url(self.base_url)
        return tcp_probe(host, port, timeout)[0]

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 256,
             temperature: float = 0.0) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                                   "temperature": temperature, "stream": False}
        if schema is not None:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "warpgrid_edge_tool_call", "strict": True, "schema": schema}}
        out = http_json(f"{self.base_url}/chat/completions", payload, timeout=self.timeout, headers=self._headers())
        try:
            return out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise EndpointError("chat/completions: unexpected response shape") from None


class HomeAdapter:
    """Sem Home Assistant configurado: o estado desejado fica no SQLite (modo offline/demo)."""

    def __init__(self, db: MemoryDB, ha_url: str | None = None, ha_token_file: str | None = None):
        self.db, self.ha_url, self.ha_token_file = db, (ha_url or "").rstrip("/"), ha_token_file

    def apply(self, device: str, room: str, action: str, value: float | None, now: dt.datetime) -> str:
        backend = "sqlite"
        if self.ha_url and "." in device and action != "status":
            domain = device.split(".", 1)[0]
            service = {"on": "turn_on", "off": "turn_off", "toggle": "toggle", "open": "open_cover",
                       "close": "close_cover", "lock": "lock", "unlock": "unlock",
                       "set_level": "turn_on", "set_temperature": "set_temperature"}[action]
            body: dict[str, Any] = {"entity_id": device}
            if action == "set_level" and value is not None:
                body["brightness_pct"] = value
            if action == "set_temperature" and value is not None:
                body["temperature"] = value
            token = _read_secret(self.ha_token_file)
            http_json(f"{self.ha_url}/api/services/{domain}/{service}", body, timeout=5.0,
                      headers={"Authorization": f"Bearer {token}"} if token else {})
            backend = "home_assistant"
        if action != "status":
            self.db.x("INSERT INTO device_state(device, room, action, value, updated_at) VALUES (?,?,?,?,?) "
                      "ON CONFLICT(device, room) DO UPDATE SET action=excluded.action, value=excluded.value, "
                      "updated_at=excluded.updated_at", (device, room, action, value, now.strftime(TS_FMT)))
        return backend

    def status(self, device: str, room: str) -> dict | None:
        rows = self.db.q("SELECT action, value, updated_at FROM device_state WHERE device=? AND room=?", (device, room))
        return dict(rows[0]) if rows else None


class VisionAdapter:
    """Quadro do go2rtc -> SmolVLM2-500M (llama-server com mmproj) sob demanda. None = visao offline."""

    def __init__(self, vision_url: str | None, go2rtc_url: str | None, timeout: float = 45.0):
        self.vision_url = (vision_url or "").rstrip("/")
        self.go2rtc_url = (go2rtc_url or "").rstrip("/")
        self.timeout = timeout

    def describe(self, camera: str, question: str) -> str | None:
        if not (self.vision_url and self.go2rtc_url):
            return None
        try:
            with urllib.request.urlopen(f"{self.go2rtc_url}/api/frame.jpeg?src={urllib.parse.quote(camera)}",
                                        timeout=5.0) as resp:
                jpeg = resp.read()
        except (urllib.error.URLError, OSError, TimeoutError):
            return None
        img = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                             {"type": "text", "text": question}]}]
        try:
            out = http_json(f"{self.vision_url}/chat/completions",
                            {"messages": msgs, "max_tokens": 96, "temperature": 0.0}, timeout=self.timeout)
            return (out["choices"][0]["message"]["content"] or "").strip() or None
        except (EndpointError, KeyError, IndexError, TypeError):
            return None


class PrinterAdapter:
    """Creality K2 Plus via Moonraker (API Klipper). Sem URL = status desconhecido."""

    def __init__(self, moonraker_url: str | None):
        self.url = (moonraker_url or "").rstrip("/")

    def status(self) -> dict | None:
        if not self.url:
            return None
        try:
            out = http_json(f"{self.url}/printer/objects/query?print_stats&display_status", timeout=3.0)
            st = out["result"]["status"]
            return {"state": st["print_stats"].get("state", "unknown"),
                    "filename": st["print_stats"].get("filename", ""),
                    "progress": round(float(st.get("display_status", {}).get("progress", 0.0)) * 100, 1),
                    "print_duration_s": float(st["print_stats"].get("print_duration", 0.0))}
        except (EndpointError, KeyError, TypeError, ValueError):
            return None

    def pause(self) -> bool:
        if not self.url:
            return False
        try:
            http_json(f"{self.url}/printer/print/pause", {}, timeout=3.0)
            return True
        except EndpointError:
            return False


# --------------------------------------------------------------------------------------------------
# Despachante deterministico
# --------------------------------------------------------------------------------------------------
@dataclass
class ToolResult:
    tool: str
    ok: bool
    say: str
    data: dict = field(default_factory=dict)
    needs_confirmation: bool = False

    def as_dict(self) -> dict:
        return {"tool": self.tool, "ok": self.ok, "say": self.say, "data": self.data,
                "needs_confirmation": self.needs_confirmation}


SENSITIVE_DEVICE_WORDS = ("door", "porta", "gate", "portao", "portão", "garage", "garagem", "fechadura", "lock")
LEVEL_RANGE = (0.0, 100.0)
TEMP_RANGE = (16.0, 30.0)
HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,62}[A-Za-z0-9])?$")
MOTION_COOLDOWN_S = 60


def _t(lang: str, pt: str, en: str) -> str:
    return en if lang == "en" else pt


class Dispatcher:
    def __init__(self, db: MemoryDB, *, home: HomeAdapter | None = None, vision: VisionAdapter | None = None,
                 printer: PrinterAdapter | None = None, lan_targets: dict[str, tuple[str, int]] | None = None,
                 allow_sensitive: bool = False, k2_autopause: bool = False,
                 clock: Callable[[], dt.datetime] | None = None, lang: str = "pt-BR"):
        self.db = db
        self.home = home or HomeAdapter(db)
        self.vision = vision or VisionAdapter(None, None)
        self.printer = printer or PrinterAdapter(None)
        self.lan_targets = lan_targets or {}
        self.allow_sensitive = allow_sensitive
        self.k2_autopause = k2_autopause
        self.clock = clock or (lambda: dt.datetime.now().replace(microsecond=0))
        self.lang = lang
        self.handlers: dict[str, Callable[[dict], ToolResult]] = {
            "reply": self.reply, "home_control": self.home_control, "memory_save": self.memory_save,
            "memory_search": self.memory_search, "reminder_set": self.reminder_set,
            "reminder_list": self.reminder_list, "reminder_done": self.reminder_done,
            "shopping_list": self.shopping_list, "inventory_update": self.inventory_update,
            "camera_inspect": self.camera_inspect, "printer_k2plus": self.printer_k2plus,
            "lan_check": self.lan_check, "morning_briefing": self.morning_briefing, "escalate": self.escalate,
        }

    def now(self) -> dt.datetime:
        return self.clock()

    def dispatch(self, call: dict, source: str = "edge") -> ToolResult:
        tool, args = call["tool"], call["args"]
        handler = self.handlers.get(tool)
        if handler is None:
            res = ToolResult(tool, False, _t(self.lang, "Ferramenta desconhecida.", "Unknown tool."))
        else:
            try:
                res = handler(args)
            except ValueError as exc:
                res = ToolResult(tool, False, str(exc))
        self.db.log(source, tool, args, res.ok, res.say, self.now())
        return res

    # ---- conversa -------------------------------------------------------------------------------
    def reply(self, a: dict) -> ToolResult:
        return ToolResult("reply", True, a["text"], {"language": a["language"]})

    def escalate(self, a: dict) -> ToolResult:
        # O Router intercepta 'escalate' antes; aqui so chega se o burst nao estiver disponivel.
        self._save_pending(a["question"], a["reason"])
        return ToolResult("escalate", False, _t(self.lang,
                          "O laptop esta fora da rede. Guardei a pergunta e respondo quando ele voltar.",
                          "The laptop is offline. I saved the question and will answer when it is back."),
                          {"pending": True, "reason": a["reason"]})

    def _save_pending(self, question: str, reason: str) -> None:
        self.db.x("INSERT INTO notes(text, tags, created_at) VALUES (?,?,?)",
                  (question, json.dumps(["pendente-laptop", reason]), self.now().strftime(TS_FMT)))

    # ---- casa -----------------------------------------------------------------------------------
    def home_control(self, a: dict) -> ToolResult:
        device, room, action, value = a["device"].strip(), a["room"].strip(), a["action"], a["value"]
        if action == "set_level":
            if value is None or not LEVEL_RANGE[0] <= value <= LEVEL_RANGE[1]:
                raise ValueError(_t(self.lang, "Nivel precisa ficar entre 0 e 100.", "Level must be 0-100."))
        elif action == "set_temperature":
            if value is None or not TEMP_RANGE[0] <= value <= TEMP_RANGE[1]:
                raise ValueError(_t(self.lang, "Temperatura precisa ficar entre 16 e 30 graus.",
                                    "Temperature must be between 16 and 30 degrees."))
        else:
            value = None
        if action == "status":
            st = self.home.status(device, room)
            say = (_t(self.lang, f"{device} ({room}): {st['action']}", f"{device} ({room}): {st['action']}")
                   if st else _t(self.lang, f"Sem registro de {device} em {room}.", f"No record of {device} in {room}."))
            return ToolResult("home_control", True, say, {"state": st})
        sensitive = action in ("unlock", "open") and any(w in f"{device} {room}".lower() for w in SENSITIVE_DEVICE_WORDS)
        if sensitive and not self.allow_sensitive:
            return ToolResult("home_control", False, _t(self.lang,
                              f"Por seguranca, {action} de {device} precisa de confirmacao no app.",
                              f"For safety, {action} on {device} needs confirmation in the app."),
                              {"device": device, "action": action}, needs_confirmation=True)
        try:
            backend = self.home.apply(device, room, action, value, self.now())
        except EndpointError as exc:
            return ToolResult("home_control", False, _t(self.lang, "Home Assistant nao respondeu.",
                                                        "Home Assistant did not answer."), {"error": str(exc)})
        verb = {"on": "ligado", "off": "desligado", "toggle": "alternado", "set_level": f"em {value:g}%" if value is not None else "",
                "set_temperature": f"em {value:g} graus" if value is not None else "", "open": "aberto",
                "close": "fechado", "lock": "trancado", "unlock": "destrancado"}[action]
        return ToolResult("home_control", True, _t(self.lang, f"{device} {verb}.", f"{device}: {action} done."),
                          {"device": device, "room": room, "action": action, "value": value, "backend": backend})

    # ---- memoria --------------------------------------------------------------------------------
    def memory_save(self, a: dict) -> ToolResult:
        tags = sorted({t.strip().lower() for t in a["tags"] if t.strip()})
        cur = self.db.x("INSERT INTO notes(text, tags, created_at) VALUES (?,?,?)",
                        (a["text"].strip(), json.dumps(tags, ensure_ascii=False), self.now().strftime(TS_FMT)))
        return ToolResult("memory_save", True, _t(self.lang, "Anotado.", "Noted."), {"note_id": cur.lastrowid, "tags": tags})

    def memory_search(self, a: dict) -> ToolResult:
        limit = int(a["limit"])
        if not 1 <= limit <= 20:
            limit = max(1, min(20, limit))
        like = f"%{a['query'].strip().lower()}%"
        hits: list[dict] = []
        for r in self.db.q("SELECT id, text, tags, created_at FROM notes WHERE lower(text) LIKE ? OR lower(tags) LIKE ? "
                           "ORDER BY id DESC LIMIT ?", (like, like, limit)):
            hits.append({"kind": "note", "id": r["id"], "text": r["text"], "at": r["created_at"]})
        for r in self.db.q("SELECT id, camera, summary, created_at FROM camera_events WHERE lower(coalesce(summary,'')) "
                           "LIKE ? OR lower(camera) LIKE ? ORDER BY id DESC LIMIT ?", (like, like, limit)):
            hits.append({"kind": "camera", "id": r["id"], "text": f"{r['camera']}: {r['summary']}", "at": r["created_at"]})
        for r in self.db.q("SELECT item, quantity, location FROM inventory WHERE lower(item) LIKE ? LIMIT ?", (like, limit)):
            hits.append({"kind": "inventory", "text": f"{r['item']}: {r['quantity']:g} ({r['location'] or '-'})"})
        hits = hits[:limit]
        if not hits:
            return ToolResult("memory_search", True, _t(self.lang, "Nao achei nada sobre isso.", "Nothing found."), {"hits": []})
        say = "; ".join(h["text"] for h in hits[:3])
        return ToolResult("memory_search", True, say, {"hits": hits})

    # ---- lembretes ------------------------------------------------------------------------------
    def reminder_set(self, a: dict) -> ToolResult:
        try:
            due = dt.datetime.strptime(a["due"], DUE_FMT)
        except ValueError:
            raise ValueError(_t(self.lang, "Data invalida; use AAAA-MM-DDTHH:MM.", "Invalid date; use YYYY-MM-DDTHH:MM.")) from None
        if due < self.now() - dt.timedelta(minutes=1):
            raise ValueError(_t(self.lang, "Esse horario ja passou.", "That time is in the past."))
        cur = self.db.x("INSERT INTO reminders(text, due, recurrence, created_at) VALUES (?,?,?,?)",
                        (a["text"].strip(), a["due"], a["recurrence"], self.now().strftime(TS_FMT)))
        when = due.strftime("%d/%m %H:%M")
        return ToolResult("reminder_set", True, _t(self.lang, f"Lembrete para {when}: {a['text']}.",
                                                   f"Reminder set for {when}: {a['text']}."),
                          {"reminder_id": cur.lastrowid, "due": a["due"]})

    def _reminders_in(self, window: str) -> list[sqlite3.Row]:
        now = self.now()
        start_today = now.replace(hour=0, minute=0, second=0)
        bounds = {
            "overdue": (None, now),
            "today": (start_today, start_today + dt.timedelta(days=1)),
            "tomorrow": (start_today + dt.timedelta(days=1), start_today + dt.timedelta(days=2)),
            "week": (start_today, start_today + dt.timedelta(days=7)),
            "all": (None, None),
        }[window]
        sql, params = "SELECT id, text, due, recurrence FROM reminders WHERE done=0", []
        if bounds[0] is not None:
            sql += " AND due >= ?"
            params.append(bounds[0].strftime(DUE_FMT))
        if bounds[1] is not None:
            sql += " AND due < ?"
            params.append(bounds[1].strftime(DUE_FMT))
        return self.db.q(sql + " ORDER BY due", tuple(params))

    def reminder_list(self, a: dict) -> ToolResult:
        rows = self._reminders_in(a["window"])
        items = [{"id": r["id"], "text": r["text"], "due": r["due"], "recurrence": r["recurrence"]} for r in rows]
        if not items:
            return ToolResult("reminder_list", True, _t(self.lang, "Nenhum lembrete.", "No reminders."), {"reminders": []})
        say = "; ".join(f"{dt.datetime.strptime(i['due'], DUE_FMT):%H:%M} {i['text']}" for i in items[:5])
        return ToolResult("reminder_list", True, say, {"reminders": items})

    def reminder_done(self, a: dict) -> ToolResult:
        rid = int(a["reminder_id"])
        rows = self.db.q("SELECT text, due, recurrence FROM reminders WHERE id=? AND done=0", (rid,))
        if not rows:
            raise ValueError(_t(self.lang, f"Lembrete {rid} nao existe ou ja foi feito.", f"Reminder {rid} not found."))
        r = rows[0]
        self.db.x("UPDATE reminders SET done=1 WHERE id=?", (rid,))
        data: dict[str, Any] = {"reminder_id": rid}
        if r["recurrence"] != "none":
            due = dt.datetime.strptime(r["due"], DUE_FMT)
            nxt = {"daily": due + dt.timedelta(days=1), "weekly": due + dt.timedelta(days=7),
                   "monthly": _add_month(due)}[r["recurrence"]]
            cur = self.db.x("INSERT INTO reminders(text, due, recurrence, created_at) VALUES (?,?,?,?)",
                            (r["text"], nxt.strftime(DUE_FMT), r["recurrence"], self.now().strftime(TS_FMT)))
            data["next_id"], data["next_due"] = cur.lastrowid, nxt.strftime(DUE_FMT)
        return ToolResult("reminder_done", True, _t(self.lang, "Feito.", "Done."), data)

    # ---- compras e despensa ---------------------------------------------------------------------
    def _shopping_add(self, item: str, quantity: float | None, unit: str | None, source: str = "user") -> int:
        rows = self.db.q("SELECT id, quantity FROM shopping WHERE lower(item)=lower(?) AND bought=0", (item,))
        if rows:
            q = rows[0]["quantity"]
            newq = (q or 0) + quantity if quantity is not None else q
            self.db.x("UPDATE shopping SET quantity=? WHERE id=?", (newq, rows[0]["id"]))
            return rows[0]["id"]
        cur = self.db.x("INSERT INTO shopping(item, quantity, unit, source, created_at) VALUES (?,?,?,?,?)",
                        (item, quantity, unit, source, self.now().strftime(TS_FMT)))
        return cur.lastrowid

    def shopping_list(self, a: dict) -> ToolResult:
        op, item, qty, unit = a["op"], (a["item"] or "").strip() or None, a["quantity"], a["unit"]
        if op in ("add", "remove", "mark_bought") and not item:
            raise ValueError(_t(self.lang, "Qual item?", "Which item?"))
        if qty is not None and qty <= 0:
            raise ValueError(_t(self.lang, "Quantidade precisa ser positiva.", "Quantity must be positive."))
        if op == "add":
            sid = self._shopping_add(item, qty, unit)
            return ToolResult("shopping_list", True, _t(self.lang, f"{item} na lista.", f"{item} added."), {"id": sid})
        if op == "remove":
            n = self.db.x("DELETE FROM shopping WHERE lower(item)=lower(?) AND bought=0", (item,)).rowcount
            return ToolResult("shopping_list", n > 0, _t(self.lang, f"{item} removido." if n else f"{item} nao estava na lista.",
                                                         f"{item} removed." if n else f"{item} was not on the list."), {"removed": n})
        if op == "mark_bought":
            n = self.db.x("UPDATE shopping SET bought=1 WHERE lower(item)=lower(?) AND bought=0", (item,)).rowcount
            return ToolResult("shopping_list", n > 0, _t(self.lang, f"{item} comprado." if n else f"{item} nao estava na lista.",
                                                         f"{item} bought." if n else f"{item} was not on the list."), {"updated": n})
        if op == "clear_bought":
            n = self.db.x("DELETE FROM shopping WHERE bought=1").rowcount
            return ToolResult("shopping_list", True, _t(self.lang, f"{n} itens limpos.", f"{n} items cleared."), {"cleared": n})
        rows = self.db.q("SELECT item, quantity, unit, source FROM shopping WHERE bought=0 ORDER BY id")
        items = [{"item": r["item"], "quantity": r["quantity"], "unit": r["unit"], "source": r["source"]} for r in rows]
        if not items:
            return ToolResult("shopping_list", True, _t(self.lang, "A lista esta vazia.", "The list is empty."), {"items": []})
        return ToolResult("shopping_list", True, ", ".join(i["item"] for i in items), {"items": items})

    def inventory_update(self, a: dict) -> ToolResult:
        op, item, qty, loc = a["op"], (a["item"] or "").strip().lower() or None, a["quantity"], a["location"]
        now = self.now().strftime(TS_FMT)
        if op == "set":
            if not item or qty is None or qty < 0:
                raise ValueError(_t(self.lang, "Preciso do item e de uma quantidade >= 0.", "Need item and quantity >= 0."))
            self.db.x("INSERT INTO inventory(item, quantity, location, updated_at) VALUES (?,?,?,?) ON CONFLICT(item) "
                      "DO UPDATE SET quantity=excluded.quantity, location=coalesce(excluded.location, inventory.location), "
                      "updated_at=excluded.updated_at", (item, qty, loc, now))
            return ToolResult("inventory_update", True, _t(self.lang, f"{item}: {qty:g}.", f"{item}: {qty:g}."), {"item": item, "quantity": qty})
        if op == "consume":
            if not item or qty is None or qty <= 0:
                raise ValueError(_t(self.lang, "Preciso do item e de uma quantidade > 0.", "Need item and quantity > 0."))
            rows = self.db.q("SELECT quantity, low_threshold FROM inventory WHERE item=?", (item,))
            if not rows:
                raise ValueError(_t(self.lang, f"{item} nao esta no estoque.", f"{item} is not in stock."))
            left = max(0.0, rows[0]["quantity"] - qty)
            self.db.x("UPDATE inventory SET quantity=?, updated_at=? WHERE item=?", (left, now, item))
            data: dict[str, Any] = {"item": item, "quantity": left, "auto_shopping": False}
            say = _t(self.lang, f"Restam {left:g} de {item}.", f"{left:g} {item} left.")
            if left <= rows[0]["low_threshold"]:
                self._shopping_add(item, None, None, source="auto_low_stock")
                data["auto_shopping"] = True
                say += _t(self.lang, " Coloquei na lista de compras.", " Added to the shopping list.")
            return ToolResult("inventory_update", True, say, data)
        if op == "low_stock":
            rows = self.db.q("SELECT item, quantity FROM inventory WHERE quantity <= low_threshold ORDER BY item")
        else:
            rows = self.db.q("SELECT item, quantity FROM inventory ORDER BY item")
        items = [{"item": r["item"], "quantity": r["quantity"]} for r in rows]
        say = ", ".join(f"{i['item']} {i['quantity']:g}" for i in items) or _t(self.lang, "Nada a mostrar.", "Nothing to show.")
        return ToolResult("inventory_update", True, say, {"items": items})

    # ---- visao ----------------------------------------------------------------------------------
    def camera_inspect(self, a: dict) -> ToolResult:
        cam, question, trigger = a["camera"], a["question"], a["trigger"]
        now = self.now()
        if trigger == "motion":
            last = self.db.q("SELECT created_at FROM camera_events WHERE camera=? AND trigger='motion' ORDER BY id DESC LIMIT 1", (cam,))
            if last and (now - dt.datetime.strptime(last[0]["created_at"], TS_FMT)).total_seconds() < MOTION_COOLDOWN_S:
                return ToolResult("camera_inspect", True, "", {"skipped": "motion_cooldown", "camera": cam})
        summary = self.vision.describe(cam, question)
        cur = self.db.x("INSERT INTO camera_events(camera, trigger, question, summary, created_at) VALUES (?,?,?,?,?)",
                        (cam, trigger, question, summary, now.strftime(TS_FMT)))
        if summary is None:
            return ToolResult("camera_inspect", False, _t(self.lang, f"A visao esta offline; registrei o evento de {cam}.",
                                                          f"Vision is offline; logged the {cam} event."),
                              {"event_id": cur.lastrowid, "vision": "offline"})
        return ToolResult("camera_inspect", True, summary, {"event_id": cur.lastrowid, "camera": cam})

    # ---- Creality K2 Plus -----------------------------------------------------------------------
    def printer_k2plus(self, a: dict) -> ToolResult:
        action = a["action"]
        if action == "pause":
            ok = self.printer.pause()
            return ToolResult("printer_k2plus", ok, _t(self.lang, "K2 Plus pausada." if ok else "Nao consegui pausar a K2 Plus.",
                                                       "K2 Plus paused." if ok else "Could not pause the K2 Plus."),
                              {"paused": ok, "reason": a["reason"]})
        if action == "spaghetti_check":
            q = ("Responda apenas SIM ou NAO: a impressao 3D mostra falha tipo espaguete, "
                 "filamento solto ou peca descolada da mesa?")
            verdict = self.vision.describe("printer_k2plus", q)
            self.db.x("INSERT INTO camera_events(camera, trigger, question, summary, created_at) VALUES (?,?,?,?,?)",
                      ("printer_k2plus", "schedule", q, verdict, self.now().strftime(TS_FMT)))
            if verdict is None:
                return ToolResult("printer_k2plus", False, _t(self.lang, "Visao offline; nao deu para checar a impressao.",
                                                              "Vision offline; could not check the print."), {"verdict": None})
            failed = verdict.strip().upper().startswith(("SIM", "YES"))
            paused = self.printer.pause() if (failed and self.k2_autopause) else False
            if failed:
                say = _t(self.lang, "Possivel espaguete na K2 Plus." + (" Pausei a impressao." if paused else " Confira a camera."),
                         "Possible spaghetti on the K2 Plus." + (" Print paused." if paused else " Check the camera."))
            else:
                say = _t(self.lang, "Impressao parece normal.", "Print looks normal.")
            return ToolResult("printer_k2plus", True, say, {"failed": failed, "paused": paused, "verdict": verdict})
        st = self.printer.status()
        if st is None:
            return ToolResult("printer_k2plus", False, _t(self.lang, "K2 Plus sem resposta na rede.", "K2 Plus not reachable."), {"status": None})
        data = {"status": st}
        if action == "eta" and st["state"] == "printing" and st["progress"] > 0:
            total = st["print_duration_s"] / (st["progress"] / 100.0)
            eta_min = max(0, round((total - st["print_duration_s"]) / 60))
            data["eta_min"] = eta_min
            return ToolResult("printer_k2plus", True, _t(self.lang, f"Faltam cerca de {eta_min} minutos ({st['progress']:g}%).",
                                                         f"About {eta_min} minutes left ({st['progress']:g}%)."), data)
        return ToolResult("printer_k2plus", True, _t(self.lang, f"K2 Plus: {st['state']}, {st['progress']:g}%.",
                                                     f"K2 Plus: {st['state']}, {st['progress']:g}%."), data)

    # ---- rede -----------------------------------------------------------------------------------
    def lan_check(self, a: dict) -> ToolResult:
        target = a["target"]
        if target == "host":
            host = (a["host"] or "").strip()
            if not HOST_RE.match(host):
                raise ValueError(_t(self.lang, "Host invalido.", "Invalid host."))
            hp = (host, 80)
        else:
            hp = self.lan_targets.get(target)
            if hp is None:
                return ToolResult("lan_check", False, _t(self.lang, f"Alvo {target} nao configurado.", f"Target {target} not configured."),
                                  {"target": target, "up": None})
        up, ms = tcp_probe(hp[0], hp[1], timeout=1.0)
        say = _t(self.lang, f"{target}: {'no ar' if up else 'fora do ar'}" + (f" ({ms:.0f} ms)." if up else "."),
                 f"{target}: {'up' if up else 'down'}" + (f" ({ms:.0f} ms)." if up else "."))
        return ToolResult("lan_check", True, say, {"target": target, "up": up, "latency_ms": round(ms, 1)})

    # ---- briefing -------------------------------------------------------------------------------
    def morning_briefing(self, a: dict) -> ToolResult:
        lang, parts, data = a["language"], [], {}
        for sec in dict.fromkeys(a["sections"]):  # dedup mantendo a ordem
            if sec == "reminders":
                rows = list(self._reminders_in("overdue")) + list(self._reminders_in("today"))
                seen, items = set(), []
                for r in rows:
                    if r["id"] not in seen:
                        seen.add(r["id"])
                        items.append(f"{dt.datetime.strptime(r['due'], DUE_FMT):%H:%M} {r['text']}")
                data["reminders"] = items
                parts.append(_t(lang, f"{len(items)} lembretes hoje" + (": " + "; ".join(items[:3]) if items else ""),
                                f"{len(items)} reminders today" + (": " + "; ".join(items[:3]) if items else "")))
            elif sec == "shopping":
                n = self.db.q("SELECT count(*) AS n FROM shopping WHERE bought=0")[0]["n"]
                data["shopping"] = n
                parts.append(_t(lang, f"{n} itens na lista de compras", f"{n} items on the shopping list"))
            elif sec == "inventory":
                low = [r["item"] for r in self.db.q("SELECT item FROM inventory WHERE quantity <= low_threshold")]
                data["low_stock"] = low
                if low:
                    parts.append(_t(lang, "acabando: " + ", ".join(low), "running low: " + ", ".join(low)))
            elif sec == "cameras":
                since = (self.now() - dt.timedelta(hours=12)).strftime(TS_FMT)
                n = self.db.q("SELECT count(*) AS n FROM camera_events WHERE created_at >= ?", (since,))[0]["n"]
                data["camera_events_12h"] = n
                parts.append(_t(lang, f"{n} eventos de camera nas ultimas 12 horas", f"{n} camera events in the last 12 hours"))
            elif sec == "printer":
                st = self.printer.status()
                data["printer"] = st
                parts.append(_t(lang, f"K2 Plus {st['state']}" if st else "K2 Plus sem resposta",
                                f"K2 Plus {st['state']}" if st else "K2 Plus unreachable"))
            elif sec == "lan":
                status = {}
                for name in ("internet", "laptop"):
                    hp = self.lan_targets.get(name)
                    status[name] = tcp_probe(hp[0], hp[1], 0.8)[0] if hp else None
                data["lan"] = status
                txt = ", ".join(f"{k} {'ok' if v else ('?' if v is None else _t(lang, 'fora', 'down'))}" for k, v in status.items())
                parts.append(_t(lang, f"rede: {txt}", f"network: {txt}"))
            elif sec in ("weather", "energy"):
                cached = self.db.q("SELECT text FROM notes WHERE tags LIKE ? ORDER BY id DESC LIMIT 1", (f'%"{sec}-cache"%',))
                data[sec] = cached[0]["text"] if cached else None
                label = {"weather": _t(lang, "clima", "weather"), "energy": _t(lang, "energia", "energy")}[sec]
                parts.append(f"{label}: {cached[0]['text']}" if cached else _t(lang, f"{label} sem dados", f"{label} no data"))
        greet = _t(lang, "Bom dia.", "Good morning.")
        return ToolResult("morning_briefing", True, greet + " " + "; ".join(parts) + ".", data)


def _add_month(d: dt.datetime) -> dt.datetime:
    y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    for day in (d.day, 30, 29, 28):
        try:
            return d.replace(year=y, month=m, day=day)
        except ValueError:
            continue
    raise ValueError("bad date")


# --------------------------------------------------------------------------------------------------
# Autonomia offline: intencoes minimas sem LLM (edge e laptop fora)
# --------------------------------------------------------------------------------------------------
_OFFLINE_RULES: list[tuple[re.Pattern, Callable[[re.Match], dict]]] = [
    (re.compile(r"(?:adiciona|coloca|add)\s+(.+?)\s+(?:na|a|to the|to)\s+(?:lista|shopping)", re.I),
     lambda m: {"tool": "shopping_list", "args": {"op": "add", "item": m.group(1).strip(), "quantity": None, "unit": None}}),
    (re.compile(r"\b(lista de compras|shopping list)\b", re.I),
     lambda m: {"tool": "shopping_list", "args": {"op": "list", "item": None, "quantity": None, "unit": None}}),
    (re.compile(r"\b(lembretes?|reminders?)\b", re.I),
     lambda m: {"tool": "reminder_list", "args": {"window": "today"}}),
    (re.compile(r"\b(bom dia|briefing|good morning)\b", re.I),
     lambda m: {"tool": "morning_briefing", "args": {"sections": ["reminders", "shopping", "inventory", "cameras"], "language": "pt-BR"}}),
    (re.compile(r"\b(anota|lembra que|note that)\b\s*(.+)", re.I),
     lambda m: {"tool": "memory_save", "args": {"text": m.group(2).strip()[:600] or m.group(0), "tags": ["offline"]}}),
    (re.compile(r"\b(internet|wifi|rede)\b", re.I),
     lambda m: {"tool": "lan_check", "args": {"target": "internet", "host": None}}),
]


def offline_intent(text: str) -> dict:
    for rx, build in _OFFLINE_RULES:
        m = rx.search(text)
        if m:
            return build(m)
    return {"tool": "reply", "args": {"text": "Estou sem o modelo agora; entendo lista de compras, lembretes, anotacoes, "
                                              "briefing e rede.", "language": "pt-BR"}}


# --------------------------------------------------------------------------------------------------
# Router: edge -> validacao -> despacho, com LAN Burst e autonomia offline
# --------------------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Voce e o assistente da casa (WarpGrid Edge, roda local num KickPi K2B). "
    "Responda SEMPRE com exatamente uma chamada de ferramenta em JSON: {{\"tool\": ..., \"args\": {{...}}}}. "
    "Use 'reply' para conversa, esclarecimento ou recusa segura (nada perigoso, ilegal ou que invada privacidade "
    "de terceiros). Use 'escalate' para perguntas longas, codigo ou raciocinio pesado. Datas em 'YYYY-MM-DDTHH:MM'. "
    "Fale no idioma do usuario (pt-BR ou en). Respostas curtas, para voz. Agora: {now} ({weekday})."
)


@dataclass
class RouterConfig:
    edge_url: str = "http://127.0.0.1:8888/v1"
    edge_model: str = "llama-3.2-1b-pt-en"
    burst_url: str = ""
    burst_model: str = "qwen4-35b-a3b"
    api_key_file: str | None = None
    edge_max_chars: int = 6000           # ~1.5k tokens: acima disso, o K2B nao vale a pena
    edge_timeout: float = 30.0
    burst_timeout: float = 120.0
    max_schema_retries: int = 1
    burst_probe_ttl_s: float = 30.0

    @classmethod
    def from_env(cls, env: dict | None = None) -> "RouterConfig":
        e = os.environ if env is None else env
        return cls(edge_url=e.get("WG_EDGE_URL", cls.edge_url), edge_model=e.get("WG_EDGE_MODEL", cls.edge_model),
                   burst_url=e.get("WG_BURST_URL", ""), burst_model=e.get("WG_BURST_MODEL", cls.burst_model),
                   api_key_file=e.get("WG_API_KEY_FILE") or None)


class Router:
    def __init__(self, dispatcher: Dispatcher, config: RouterConfig | None = None, schema: dict | None = None,
                 edge: LLMClient | None = None, burst: LLMClient | None = None):
        self.d = dispatcher
        self.cfg = config or RouterConfig()
        self.schema = schema or load_schema()
        self.edge = edge or LLMClient(self.cfg.edge_url, self.cfg.edge_model, self.cfg.api_key_file, self.cfg.edge_timeout)
        if burst is not None:
            self.burst: LLMClient | None = burst
        elif self.cfg.burst_url:
            self.burst = LLMClient(self.cfg.burst_url, self.cfg.burst_model, self.cfg.api_key_file, self.cfg.burst_timeout)
        else:
            self.burst = None
        self._burst_probe: tuple[float, bool] | None = None

    # -------------------------------------------------------------------------------------------
    def messages(self, text: str) -> list[dict]:
        now = self.d.now()
        return [{"role": "system", "content": SYSTEM_PROMPT.format(now=now.strftime(DUE_FMT), weekday=now.strftime("%A"))},
                {"role": "user", "content": text}]

    def burst_available(self) -> bool:
        if self.burst is None:
            return False
        t = time.monotonic()
        if self._burst_probe and t - self._burst_probe[0] < self.cfg.burst_probe_ttl_s:
            return self._burst_probe[1]
        ok = self.burst.reachable()
        self._burst_probe = (t, ok)
        return ok

    def parse_call(self, content: str) -> dict:
        try:
            call = json.loads(content)
        except json.JSONDecodeError as exc:
            raise SchemaError(f"not JSON: {exc.msg}") from None
        validate(call, self.schema)
        return call

    def _tool_call(self, client: LLMClient, text: str) -> dict:
        msgs = self.messages(text)
        last_err: SchemaError | None = None
        for _ in range(self.cfg.max_schema_retries + 1):
            content = client.chat(msgs, schema=self.schema)
            try:
                return self.parse_call(content)
            except SchemaError as exc:
                last_err = exc
                msgs = msgs + [{"role": "assistant", "content": content[:2000]},
                               {"role": "user", "content": f"JSON invalido ({exc}). Responda de novo so com a chamada valida."}]
        raise last_err or SchemaError("invalid tool call")

    def _burst_answer(self, question: str) -> str:
        assert self.burst is not None
        msgs = [{"role": "system", "content": "Voce e o cerebro de reforco da casa. Responda de forma objetiva e curta, "
                                              "no idioma do usuario."},
                {"role": "user", "content": question}]
        return self.burst.chat(msgs, schema=None, max_tokens=512, temperature=0.2).strip()

    def _escalate(self, question: str, reason: str, why: str) -> dict:
        if self.burst_available():
            try:
                answer = self._burst_answer(question)
                res = self.d.dispatch({"tool": "reply", "args": {"text": answer[:600] or "...", "language": "pt-BR"}}, source="burst")
                return {"source": "burst", "route": why, "call": {"tool": "escalate", "args": {"reason": reason, "question": question}},
                        "result": res.as_dict()}
            except EndpointError:
                self._burst_probe = (time.monotonic(), False)
        res = self.d.dispatch({"tool": "escalate", "args": {"reason": reason, "question": question[:600]}}, source="offline")
        return {"source": "offline", "route": why, "call": {"tool": "escalate", "args": {"reason": reason}}, "result": res.as_dict()}

    def handle(self, text: str) -> dict:
        text = text.strip()
        if not text:
            res = ToolResult("reply", True, "")
            return {"source": "none", "route": "empty", "call": None, "result": res.as_dict()}
        if len(text) > self.cfg.edge_max_chars:
            return self._escalate(text, "long_context", "too_long_for_edge")
        try:
            call = self._tool_call(self.edge, text)
            source = "edge"
        except EndpointError:
            # edge caiu: o laptop vira o cerebro (mesmo schema), senao autonomia offline
            if self.burst_available():
                try:
                    call = self._tool_call(self.burst, text)
                    source = "burst"
                except (EndpointError, SchemaError):
                    call, source = offline_intent(text), "offline"
            else:
                call, source = offline_intent(text), "offline"
        except SchemaError:
            return self._escalate(text, "complex_reasoning", "edge_invalid_schema")
        if call["tool"] == "escalate":
            return self._escalate(call["args"]["question"], call["args"]["reason"], "model_requested")
        validate(call, self.schema)
        res = self.d.dispatch(call, source=source)
        return {"source": source, "route": "tool", "call": call, "result": res.as_dict()}


# --------------------------------------------------------------------------------------------------
# Montagem a partir do ambiente e CLI
# --------------------------------------------------------------------------------------------------
def lan_targets_from_env(env: dict | None = None) -> dict[str, tuple[str, int]]:
    e = os.environ if env is None else env
    out = {}
    defaults = {"internet": "1.1.1.1:53", "router": "", "pihole": "", "laptop": "", "printer_k2plus": ""}
    for name, default in defaults.items():
        spec = e.get(f"WG_LAN_{name.upper()}", default)
        if spec and ":" in spec:
            h, p = spec.rsplit(":", 1)
            if p.isdigit():
                out[name] = (h, int(p))
    if "laptop" not in out and e.get("WG_BURST_URL"):
        out["laptop"] = host_port_from_url(e["WG_BURST_URL"])
    if "printer_k2plus" not in out and e.get("WG_MOONRAKER_URL"):
        out["printer_k2plus"] = host_port_from_url(e["WG_MOONRAKER_URL"])
    return out


def build_from_env(db_path: str | None = None) -> Router:
    e = os.environ
    db = MemoryDB(db_path or e.get("WG_DB", str(Path.home() / ".local/share/warpgrid-edge/agent.db")))
    disp = Dispatcher(
        db,
        home=HomeAdapter(db, e.get("WG_HA_URL"), e.get("WG_HA_TOKEN_FILE")),
        vision=VisionAdapter(e.get("WG_VISION_URL", "http://127.0.0.1:8082/v1"), e.get("WG_GO2RTC_URL", "http://127.0.0.1:1984")),
        printer=PrinterAdapter(e.get("WG_MOONRAKER_URL")),
        lan_targets=lan_targets_from_env(),
        allow_sensitive=e.get("WG_ALLOW_SENSITIVE") == "1",
        k2_autopause=e.get("WG_K2_AUTOPAUSE") == "1",
    )
    return Router(disp, RouterConfig.from_env())


class ScriptedLLM(LLMClient):
    """LLM de demonstracao: devolve chamadas prontas (modo demo, sem rede)."""

    def __init__(self, script: list[dict]):
        super().__init__("http://127.0.0.1:9/v1", "scripted")
        self.script = list(script)

    def reachable(self, timeout: float = 0.4) -> bool:
        return True

    def chat(self, messages, schema=None, max_tokens=256, temperature=0.0) -> str:
        if not self.script:
            raise EndpointError("script exhausted")
        return json.dumps(self.script.pop(0), ensure_ascii=False)


def demo() -> int:
    fixed = dt.datetime(2026, 12, 18, 7, 30)
    db = MemoryDB(":memory:")
    disp = Dispatcher(db, clock=lambda: fixed, lan_targets={})
    turns = [
        ("Liga a luz da sala em 40%", {"tool": "home_control", "args": {"device": "luz", "room": "sala", "action": "set_level", "value": 40}}),
        ("Me lembra de trocar o filtro da K2 amanha as 9", {"tool": "reminder_set", "args": {"text": "trocar o filtro da K2", "due": "2026-12-19T09:00", "recurrence": "none"}}),
        ("Tenho 2 litros de leite na geladeira", {"tool": "inventory_update", "args": {"op": "set", "item": "leite", "quantity": 2, "location": "geladeira"}}),
        ("Usei os 2 litros de leite", {"tool": "inventory_update", "args": {"op": "consume", "item": "leite", "quantity": 2, "location": None}}),
        ("Anota que a senha do wifi de visitas esta no cofre", {"tool": "memory_save", "args": {"text": "a senha do wifi de visitas esta no cofre", "tags": ["casa", "wifi"]}}),
        ("Onde esta a senha do wifi?", {"tool": "memory_search", "args": {"query": "wifi", "limit": 3}}),
        ("Destranca a porta da frente", {"tool": "home_control", "args": {"device": "fechadura", "room": "porta da frente", "action": "unlock", "value": None}}),
        ("Explica a diferenca entre MoE e denso com detalhes", {"tool": "escalate", "args": {"reason": "complex_reasoning", "question": "Explica a diferenca entre MoE e denso com detalhes"}}),
        ("Bom dia", {"tool": "morning_briefing", "args": {"sections": ["reminders", "shopping", "inventory", "cameras"], "language": "pt-BR"}}),
    ]
    router = Router(disp, RouterConfig(burst_url=""), edge=ScriptedLLM([c for _, c in turns]))
    for text, _ in turns:
        out = router.handle(text)
        print(f"> {text}\n  [{out['source']}/{out['result']['tool']}] {out['result']['say']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WarpGrid Edge Pi agent router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="demonstracao offline com LLM roteirizado e SQLite em memoria")
    p_ask = sub.add_parser("ask", help="um turno contra o warpgrid-nocuda (WG_EDGE_URL)")
    p_ask.add_argument("text")
    p_ask.add_argument("--db")
    p_call = sub.add_parser("call", help="despacha uma chamada JSON direto (sem LLM)")
    p_call.add_argument("json")
    p_call.add_argument("--db")
    sub.add_parser("check-schema", help="valida tools_schema.json contra o subconjunto da gramatica")
    args = ap.parse_args(argv)
    if args.cmd == "demo":
        return demo()
    if args.cmd == "check-schema":
        schema = load_schema()
        n = check_grammar_subset(schema)
        print(f"ok: {len(tool_names(schema))} tools, {n} schema nodes (limit {GRAMMAR_MAX_NODES})")
        return 0
    router = build_from_env(getattr(args, "db", None))
    if args.cmd == "ask":
        out = router.handle(args.text)
    else:
        call = json.loads(args.json)
        validate(call, router.schema)
        out = {"source": "cli", "call": call, "result": router.d.dispatch(call, source="cli").as_dict()}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
