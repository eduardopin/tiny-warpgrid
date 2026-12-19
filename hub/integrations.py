#!/usr/bin/env python3
"""Real device & internet integrations for WarpGrid Edge Pi (KickPi K2B).

Covers:
  - LAN Auto-Discovery (TCL Google TV / Chromecast via TCP + catt mDNS, Creality K2 Plus, Alexa Echo)
  - Creality K2 Plus (Moonraker/Fluidd status, nozzle/bed/chamber temps, ETA, webcam snapshot, safe pause)
  - TCL Google TV (Chromecast real controls via catt: volume/mute/play/pause/stop/cast_site/YouTube;
    Android TV Remote v2 PIN pairing & streaming app launcher for Netflix/Prime/Disney+/Max/Globoplay/Spotify/YouTube;
    TvOverlay port 5001 with automatic Cast-Card fallback so 'Postar na TV' always works!)
  - YouTube Search & Instant TV Cast (yt-dlp + catt, zero API key needed)
  - Voice TTS (Piper PT-BR neural -> espeak-ng fallback -> Browser / Alexa Bluetooth / TCL TV Cast)
  - Internet Tools (Open-Meteo real weather + DuckDuckGo web search)
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import html
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(os.environ.get("WG_HUB_CONFIG", "/var/lib/warpgrid-edge/devices.json"))
ATV_CERT_PATH = Path(os.environ.get("WG_ATV_CERT", "/var/lib/warpgrid-edge/atv_cert.pem"))
ATV_KEY_PATH = Path(os.environ.get("WG_ATV_KEY", "/var/lib/warpgrid-edge/atv_key.pem"))
TTS_DIR = Path(os.environ.get("WG_TTS_DIR", "/tmp/warpgrid-tts"))
PIPER_BIN = os.environ.get("WG_PIPER_BIN", "/opt/warpgrid-edge/piper/piper")
PIPER_VOICE = os.environ.get("WG_PIPER_VOICE", "/opt/warpgrid-edge/piper/pt_BR-faber-medium.onnx")

STREAMING_APPS: dict[str, dict[str, str]] = {
    "youtube": {"label": "YouTube", "url": "https://www.youtube.com", "pkg": "com.google.android.youtube.tv", "cast_app": "233637DE"},
    "netflix": {"label": "Netflix", "url": "https://www.netflix.com/title", "pkg": "com.netflix.ninja"},
    "prime": {"label": "Prime Video", "url": "https://app.primevideo.com", "pkg": "com.amazon.amazonvideo.livingroom"},
    "disney": {"label": "Disney+", "url": "https://www.disneyplus.com", "pkg": "com.disney.disneyplus"},
    "max": {"label": "Max", "url": "https://play.max.com", "pkg": "com.wbd.stream"},
    "globoplay": {"label": "Globoplay", "url": "https://globoplay.globo.com", "pkg": "com.globo.globotv"},
    "spotify": {"label": "Spotify", "url": "https://open.spotify.com", "pkg": "com.spotify.tv.android"},
    "twitch": {"label": "Twitch", "url": "https://www.twitch.tv", "pkg": "tv.twitch.android.app"},
}


def load_devices_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "k2b_ip": get_local_ip(),
        "tcl_tv_ip": os.environ.get("WG_TCL_TV_IP", ""),
        "tcl_tv_name": os.environ.get("WG_TCL_TV_NAME", "Living Room TV"),
        "tcl_overlay_port": 5001,
        "k2plus_ip": os.environ.get("WG_K2PLUS_IP", ""),
        "k2plus_hostname": os.environ.get("WG_K2PLUS_HOSTNAME", ""),
        "k2plus_port": 7125,
        "alexa_bt_mac": os.environ.get("WG_ALEXA_BT_MAC", ""),
        "alexa_bt_name": os.environ.get("WG_ALEXA_BT_NAME", "Echo Dot"),
        "google_cast_ip": os.environ.get("WG_CAST_IP", ""),
        "city": os.environ.get("WG_CITY", "Sao Paulo"),
        "lat": float(os.environ.get("WG_LAT", "-23.5505")),
        "lon": float(os.environ.get("WG_LON", "-46.6333")),
        "burst_url": os.environ.get("WG_BURST_URL", ""),
        "k2_guardian_enabled": True,
    }
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k, v in saved.items():
                    if v is not None and (v != "" or k in ("k2_guardian_enabled",)):
                        defaults[k] = v
        except Exception:
            pass
    return defaults


def save_devices_config(cfg: dict[str, Any], path: Path = CONFIG_PATH) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg


def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ---------------------------------------------------------------------------
# 1. LAN & Bluetooth Device Discovery
# ---------------------------------------------------------------------------
def discover_lan_devices(subnet_prefix: str | None = None) -> dict[str, Any]:
    """Sweep full /24 for TCL Google TV / Chromecast, Creality K2 Plus, and Alexa Echo."""
    if not subnet_prefix:
        ip = get_local_ip()
        parts = ip.split(".")
        subnet_prefix = ".".join(parts[:3]) if len(parts) == 4 else "192.168.0"

    ips: set[str] = {f"{subnet_prefix}.{i}" for i in range(1, 255)}
    ports = (8008, 8009, 6466, 5555, 7125, 4408, 5001, 4070, 55442)

    def probe(host: str) -> dict[str, Any] | None:
        open_ports: list[int] = []
        for port in ports:
            sock = socket.socket()
            sock.settimeout(0.22)
            try:
                if sock.connect_ex((host, port)) == 0:
                    open_ports.append(port)
            except OSError:
                pass
            finally:
                sock.close()
        if not open_ports:
            return None
        entry: dict[str, Any] = {"ip": host, "ports": open_ports, "kind": "unknown", "name": host}
        if 8008 in open_ports or 8009 in open_ports or 6466 in open_ports or 5001 in open_ports:
            entry["kind"] = "tcl_google_tv" if (6466 in open_ports or 5001 in open_ports) else "google_tv_or_cast"
            entry["name"] = f"Google TV / Cast ({host})"
            if 8008 in open_ports:
                try:
                    with urllib.request.urlopen(f"http://{host}:8008/setup/eureka_info", timeout=1.2) as r:
                        info = json.loads(r.read().decode("utf-8", "replace"))
                    name = info.get("name") or host
                    model = (info.get("detail") or {}).get("model_name") or ""
                    entry["name"] = name
                    entry["model"] = model
                    if "tcl" in (name + " " + model).lower() or 6466 in open_ports:
                        entry["kind"] = "tcl_google_tv"
                    else:
                        entry["kind"] = "chromecast"
                except Exception:
                    pass
        if 7125 in open_ports or 4408 in open_ports:
            entry["kind"] = "creality_k2plus"
            mport = 7125 if 7125 in open_ports else 4408
            entry["moonraker_port"] = mport
            entry["name"] = f"Creality K2 Plus ({host})"
            try:
                with urllib.request.urlopen(f"http://{host}:{mport}/printer/info", timeout=1.2) as r:
                    pinfo = (json.loads(r.read().decode("utf-8", "replace")) or {}).get("result") or {}
                if pinfo.get("hostname"):
                    entry["name"] = f"Creality {pinfo['hostname']} ({host})"
            except Exception:
                pass
        elif 4070 in open_ports or 55442 in open_ports:
            entry["kind"] = "alexa_echo"
            entry["name"] = f"Amazon Alexa Echo ({host})"
        return entry

    found: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
        for res in pool.map(probe, sorted(ips)):
            if res:
                found.append(res)

    if shutil.which("catt"):
        try:
            out = subprocess.check_output(["catt", "scan"], text=True, timeout=8, stderr=subprocess.DEVNULL)
            seen_ips = {d["ip"] for d in found}
            for line in out.splitlines():
                m = re.match(r"(\d+\.\d+\.\d+\.\d+)\s+-\s+(.+?)\s+-\s+(.+)", line.strip())
                if m:
                    cip, cname, cmodel = m.group(1), m.group(2).strip(), m.group(3).strip()
                    if cip not in seen_ips:
                        kind = "tcl_google_tv" if any(k in (cname + " " + cmodel).lower() for k in ("tcl", "tv", "android")) else "chromecast"
                        found.append({"ip": cip, "ports": [8009], "kind": kind, "name": cname, "model": cmodel})
                        seen_ips.add(cip)
        except Exception:
            pass

    return {
        "subnet": f"{subnet_prefix}.0/24",
        "devices": found,
        "bluetooth": list_bluetooth_devices(),
    }


def _parse_bt_lines(text: str, out: dict[str, str]) -> None:
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text or "")
    for line in clean.splitlines():
        m = re.search(r"Device\s+([0-9A-Fa-f:]{17})\s+(.+)", line)
        if m:
            mac = m.group(1).upper()
            name = m.group(2).strip()
            # Prefer human-readable name over MAC-formatted placeholder
            if mac not in out or re.fullmatch(r"[0-9A-Fa-f-]{17}", out[mac]):
                out[mac] = name


def list_bluetooth_devices(extra_text: str = "") -> list[dict[str, str]]:
    found: dict[str, str] = {}
    _parse_bt_lines(extra_text, found)
    if shutil.which("bluetoothctl"):
        try:
            out = subprocess.check_output(["bluetoothctl", "devices"], text=True, timeout=4, stderr=subprocess.DEVNULL)
            _parse_bt_lines(out, found)
        except Exception:
            pass
    # Sort named speakers/TVs before anonymous BLE MAC placeholders
    def sort_key(item: tuple[str, str]) -> tuple[int, str]:
        mac, name = item
        is_anon = 1 if re.fullmatch(r"[0-9A-Fa-f-]{17}", name) else 0
        is_echo = 0 if any(k in name.lower() for k in ("echo", "alexa", "dot", "jbl", "sony", "speaker")) else 1
        return (is_anon, is_echo, name.lower())
    return [{"mac": m, "name": n} for m, n in sorted(found.items(), key=sort_key)]


def bluetooth_scan_and_pair(mac: str = "") -> dict[str, Any]:
    if not shutil.which("bluetoothctl"):
        return {"ok": False, "devices": [], "say": "bluetoothctl nao instalado no K2B."}
    if not mac:
        scan_out = ""
        try:
            subprocess.run(["bluetoothctl", "power", "on"], capture_output=True, text=True, timeout=4)
            res = subprocess.run(["bluetoothctl", "--timeout", "6", "scan", "on"], capture_output=True, text=True, timeout=10)
            scan_out = (res.stdout or "") + "\n" + (res.stderr or "")
        except Exception:
            pass
        devs = list_bluetooth_devices(scan_out)
        named = [d for d in devs if not re.fullmatch(r"[0-9A-Fa-f-]{17}", d["name"])]
        say = (
            f"Encontrados {len(devs)} dispositivos BT ({len(named)} com nome). Clique em um para parear!"
            if devs else "Nenhum dispositivo BT encontrado agora. Diga 'Alexa, parear Bluetooth' e tente novamente."
        )
        return {"ok": True, "devices": devs[:12], "say": say}
    if not re.match(r"^[0-9A-Fa-f:]{17}$", mac):
        return {"ok": False, "say": "Endereco MAC Bluetooth invalido."}
    mac = mac.upper()
    logs: list[str] = []

    def _bt(*args: str, timeout: float = 15.0) -> str:
        try:
            r = subprocess.run(["bluetoothctl", *args], capture_output=True, text=True, timeout=timeout)
            out = ((r.stdout or "") + " " + (r.stderr or "")).strip()
            logs.append(f"$ bluetoothctl {' '.join(args)} -> {out[:160]}")
            return out
        except Exception as e:
            logs.append(f"$ bluetoothctl {' '.join(args)} -> ERR {e}")
            return str(e)

    try:
        _bt("power", "on", timeout=5)
        _bt("agent", "NoInputNoOutput", timeout=5)
        _bt("default-agent", timeout=5)
        _bt("pairable", "on", timeout=5)
        _bt("trust", mac, timeout=6)
        # Ensure device is visible in BlueZ cache before pairing
        info_pre = _bt("info", mac, timeout=5)
        if "not available" in info_pre.lower():
            _bt("--timeout", "5", "scan", "on", timeout=9)
        if "Paired: yes" not in info_pre:
            _bt("pair", mac, timeout=18)
        _bt("connect", mac, timeout=14)
        info_post = _bt("info", mac, timeout=5)
        paired = "Paired: yes" in info_post
        connected = "Connected: yes" in info_post
        if paired or connected:
            cfg = load_devices_config()
            cfg["alexa_bt_mac"] = mac
            save_devices_config(cfg)
        if connected:
            say = f"Alexa / alto-falante Bluetooth ({mac}) PAREADO e CONECTADO! Pronto para falar."
        elif paired:
            say = f"Pareado com {mac}, mas desconectado no momento. Diga 'Alexa, conectar Bluetooth' e tente novamente."
        else:
            say = f"Nao pareou com {mac}. Diga 'Alexa, parear Bluetooth' (anel azul girando) e clique em Parear imediatamente."
        return {"ok": connected, "paired": paired, "connected": connected, "mac": mac, "log": "\n".join(logs), "say": say}
    except Exception as exc:
        return {"ok": False, "say": f"Erro Bluetooth: {exc}", "log": "\n".join(logs)}


def heal_k2plus_ip(cfg: dict[str, Any]) -> str | None:
    """Auto-rediscover Creality K2 Plus if DHCP changed its IP (uses mDNS hostname -> /24 port 7125 scan)."""
    host_hint = (cfg.get("k2plus_hostname") or "").strip()
    if host_hint:
        try:
            resolved = socket.gethostbyname(f"{host_hint}.local")
            if resolved and resolved != cfg.get("k2plus_ip"):
                cfg["k2plus_ip"] = resolved
                save_devices_config(cfg)
                return resolved
        except OSError:
            pass
    disc = discover_lan_devices()
    for d in disc.get("devices") or []:
        if d.get("kind") == "creality_k2plus":
            cfg["k2plus_ip"] = d["ip"]
            cfg["k2plus_port"] = d.get("moonraker_port", 7125)
            save_devices_config(cfg)
            return d["ip"]
    return None


def heal_tcl_tv_ip(cfg: dict[str, Any]) -> str | None:
    """Auto-rediscover TCL Google TV by Cast friendly name if DHCP changed its IP."""
    target_name = (cfg.get("tcl_tv_name") or "Living Room TV").lower()
    catt = shutil.which("catt") or "/opt/warpgrid-edge/venv/bin/catt"
    if not Path(catt).is_file():
        return None
    try:
        out = subprocess.check_output([catt, "scan"], text=True, timeout=10, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            m = re.match(r"(\d+\.\d+\.\d+\.\d+)\s+-\s+(.+?)\s+-\s+(.+)", line.strip())
            if m:
                cip, cname, cmodel = m.group(1), m.group(2).strip(), m.group(3).strip()
                if target_name in cname.lower() or "tcl" in (cname + " " + cmodel).lower():
                    cfg["tcl_tv_ip"] = cip
                    cfg["tcl_tv_name"] = cname
                    save_devices_config(cfg)
                    return cip
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# 2. Creality K2 Plus (Moonraker / Fluidd API)
# ---------------------------------------------------------------------------
_LAST_K2PLUS_HEAL_TS: float = 0.0


class CrealityK2Client:
    def __init__(self, ip: str, port: int = 7125):
        self.ip = ip.strip()
        self.port = int(port)

    @property
    def base_url(self) -> str:
        return f"http://{self.ip}:{self.port}"

    def _get(self, path: str, timeout: float = 2.5) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def _post(self, path: str, timeout: float = 5.0) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, data=b"{}", method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def status(self) -> dict[str, Any]:
        global _LAST_K2PLUS_HEAL_TS
        if not self.ip:
            return {"ok": False, "configured": False, "say": "IP da Creality K2 Plus ainda nao configurado."}
        ports_try = [self.port] + [p for p in (7125, 4408, 80) if p != self.port]
        last_err = ""
        for p in ports_try:
            self.port = p
            try:
                q = "/printer/objects/query?print_stats&display_status&extruder&heater_bed&virtual_sdcard&temperature_sensor%20chamber_temp"
                data = self._get(q, timeout=1.5)
                st = (data.get("result") or {}).get("status") or {}
                ps = st.get("print_stats") or {}
                ds = st.get("display_status") or {}
                ext = st.get("extruder") or {}
                bed = st.get("heater_bed") or {}
                ch = st.get("temperature_sensor chamber_temp") or {}
                state = ps.get("state", "unknown")
                fname = ps.get("filename") or ""
                prog = round(float(ds.get("progress", 0.0)) * 100.0, 1)
                dur_s = float(ps.get("print_duration", 0.0))
                eta_min = round((dur_s / max(prog / 100.0, 0.01) - dur_s) / 60.0, 1) if prog > 1.0 and state == "printing" else None
                nozzle = round(float(ext.get("temperature", 0.0)), 1)
                nozzle_tgt = round(float(ext.get("target", 0.0)), 1)
                bed_t = round(float(bed.get("temperature", 0.0)), 1)
                bed_tgt = round(float(bed.get("target", 0.0)), 1)
                chamber_c = round(float(ch["temperature"]), 1) if "temperature" in ch and ch["temperature"] is not None else None
                say = f"K2 Plus ({state}): bico {nozzle}/{nozzle_tgt}C, mesa {bed_t}/{bed_tgt}C"
                if chamber_c is not None:
                    say += f", camara {chamber_c}C"
                if fname:
                    say += f", peca {fname} em {prog}%"
                if eta_min is not None:
                    say += f" (falta ~{eta_min} min)"
                return {
                    "ok": True, "configured": True, "ip": self.ip, "port": self.port,
                    "fluidd_url": f"http://{self.ip}:4408",
                    "state": state, "filename": fname, "progress_pct": prog,
                    "eta_min": eta_min, "nozzle_c": nozzle, "nozzle_target_c": nozzle_tgt,
                    "bed_c": bed_t, "bed_target_c": bed_tgt, "chamber_c": chamber_c, "say": say,
                }
            except Exception as exc:
                last_err = str(exc)
                # If the host itself timed out (printer powered off), don't waste seconds probing extra ports on the same dead IP.
                if "timed out" in last_err.lower() or "no route" in last_err.lower():
                    break
        # Auto-heal DHCP IP changes in background (rate-limited 120s) so offline printer responds in ~1.5s, never 30s!
        now_ts = time.time()
        if now_ts - _LAST_K2PLUS_HEAL_TS >= 120.0:
            _LAST_K2PLUS_HEAL_TS = now_ts
            threading.Thread(target=lambda: heal_k2plus_ip(load_devices_config()), daemon=True).start()
        return {"ok": False, "configured": True, "ip": self.ip, "say": f"K2 Plus ({self.ip}) desligada ou inacessivel: {last_err}"}

    def pause(self, reason: str = "") -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "say": "IP da Creality K2 Plus nao configurado."}
        try:
            self._post("/printer/print/pause")
            return {"ok": True, "say": f"Impressao na K2 Plus pausada.{(' Motivo: ' + reason) if reason else ''}"}
        except Exception as exc:
            return {"ok": False, "say": f"Falha ao pausar K2 Plus: {exc}"}

    def snapshot(self) -> tuple[bytes | None, str]:
        if not self.ip:
            return None, "IP da K2 Plus nao configurado."
        for url in (
            f"http://{self.ip}:8000/?action=snapshot",
            f"http://{self.ip}:8080/?action=snapshot",
            f"http://{self.ip}:{self.port}/webcam/?action=snapshot",
        ):
            try:
                with urllib.request.urlopen(url, timeout=3.0) as r:
                    data = r.read()
                    if data[:2] == b"\xff\xd8":
                        return data, url
            except Exception:
                continue
        return None, f"K2 Plus usa WebRTC na porta 8000 (abra Fluidd em http://{self.ip}:4408 para video ao vivo)."


# ---------------------------------------------------------------------------
# 3. Voice TTS (Piper PT-BR Neural -> espeak-ng -> Audio URL + Bluetooth Alexa)
# ---------------------------------------------------------------------------
class VoiceTTS:
    def __init__(self, tts_dir: Path = TTS_DIR):
        self.tts_dir = tts_dir
        self.tts_dir.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, prefer_mp3: bool = True) -> tuple[Path | None, str]:
        clean = re.sub(r"\s+", " ", (text or "").strip())[:500]
        if not clean:
            return None, "empty"
        h = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:12]
        out_wav = self.tts_dir / f"tts_{h}.wav"
        out_mp3 = self.tts_dir / f"tts_{h}.mp3"
        if prefer_mp3 and out_mp3.is_file() and out_mp3.stat().st_size > 800:
            return out_mp3, "cached-mp3"
        engine = ""
        if not (out_wav.is_file() and out_wav.stat().st_size > 1000):
            if Path(PIPER_BIN).is_file() and Path(PIPER_VOICE).is_file():
                try:
                    subprocess.run(
                        [str(PIPER_BIN), "--model", str(PIPER_VOICE), "--length_scale", "0.88", "--output_file", str(out_wav)],
                        input=clean.encode("utf-8"), check=True, timeout=35,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    if out_wav.is_file() and out_wav.stat().st_size > 1000:
                        engine = "piper"
                except Exception:
                    pass
            if not engine and shutil.which("espeak-ng"):
                try:
                    subprocess.run(["espeak-ng", "-v", "pt-br", "-s", "155", "-w", str(out_wav), clean],
                                   check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    engine = "espeak-ng"
                except Exception:
                    pass
        else:
            engine = "cached"
        if not engine or not out_wav.is_file():
            return None, "browser_only"
        # Convert to 44.1 kHz MP3 for 100% reliable Chromecast / Google TV / Mobile playback!
        if prefer_mp3 and shutil.which("lame"):
            try:
                subprocess.run(
                    ["lame", "--silent", "--resample", "44.1", "-b", "96", str(out_wav), str(out_mp3)],
                    check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if out_mp3.is_file() and out_mp3.stat().st_size > 800:
                    return out_mp3, f"{engine}+mp3"
            except Exception:
                pass
        return out_wav, engine

    def _bluealsa_pcm_spec(self, bt_mac: str) -> tuple[int, int]:
        """Query exact negotiated BlueALSA A2DP (sample_rate, channels) for bt_mac; fallback (44100, 2) Stereo."""
        rate, ch = 44100, 2
        if not shutil.which("bluealsa-cli"):
            return rate, ch
        mac_u = bt_mac.upper().replace(":", "_")
        try:
            out = subprocess.check_output(
                ["bluealsa-cli", "info", f"/org/bluealsa/hci0/dev_{mac_u}/a2dpsrc/sink"],
                text=True, timeout=2.0, stderr=subprocess.DEVNULL,
            )
            m_r = re.search(r"Sampling:\s*(\d+)\s*Hz", out)
            m_c = re.search(r"Channels:\s*(\d+)", out)
            if m_r:
                rate = int(m_r.group(1))
            if m_c:
                ch = int(m_c.group(1))
        except Exception:
            pass
        return rate, ch

    def _prepare_bt_wav(self, src: Path, sample_rate: int, channels: int) -> Path:
        """Resample & pad WAV to exact A2DP native PCM (with 300ms lead/trail silence) so BlueALSA plays at exact 1.0x speed."""
        out_wav = src.with_name(f"{src.stem}_bt_{sample_rate}_{channels}ch.wav")
        if out_wav.is_file() and out_wav.stat().st_size > 1000:
            return out_wav
        ff = shutil.which("ffmpeg")
        if ff:
            try:
                r = subprocess.run(
                    [
                        ff, "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(src),
                        "-af", "adelay=300:all=1,apad=pad_dur=0.35",
                        "-ar", str(sample_rate),
                        "-ac", str(channels),
                        "-c:a", "pcm_s16le",
                        str(out_wav),
                    ],
                    timeout=12.0, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if r.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 1000:
                    return out_wav
            except Exception:
                pass
        return src

    def play_local_bt(self, audio_path: Path, bt_mac: str = "") -> dict[str, Any]:
        wav_path = audio_path.with_suffix(".wav")
        src = wav_path if wav_path.is_file() else audio_path
        # 1. BlueALSA (rock-solid headless A2DP on Debian ARM64 — exact resampled PCM + 500ms ring buffer!)
        if bt_mac and shutil.which("aplay") and (shutil.which("bluealsad") or Path("/usr/bin/bluealsa-aplay").is_file() or Path("/run/bluealsa").exists()):
            try:
                rate, ch = self._bluealsa_pcm_spec(bt_mac)
                bt_wav = self._prepare_bt_wav(src, rate, ch)
                dev = f"bluealsa:DEV={bt_mac.upper()},PROFILE=a2dp"
                # 500ms buffer / 100ms period prevents ALSA underruns (slow/stuttery audio) under heavy LLM CPU load!
                subprocess.Popen(
                    ["aplay", "-q", "-D", dev, "--buffer-time=500000", "--period-time=100000", str(bt_wav)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                return {"ok": True, "player": "bluealsa", "device": dev, "rate_hz": rate, "channels": ch}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        # 2. PulseAudio system daemon (auto-select bluez_sink if present)
        if shutil.which("paplay"):
            try:
                if shutil.which("pactl"):
                    sinks = subprocess.check_output(["pactl", "list", "short", "sinks"], text=True, timeout=3, stderr=subprocess.DEVNULL)
                    for line in sinks.splitlines():
                        if "bluez" in line:
                            sink_name = line.split()[1]
                            subprocess.run(["pactl", "set-default-sink", sink_name], timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                            break
                subprocess.Popen(["paplay", str(src)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return {"ok": True, "player": "paplay"}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        if shutil.which("aplay"):
            try:
                subprocess.Popen(["aplay", str(src)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return {"ok": True, "player": "aplay"}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "Nenhum player de audio (bluealsa/paplay/aplay) disponivel."}


# ---------------------------------------------------------------------------
# 4. Android TV Remote v2 Bridge (PIN Pairing + Streaming App Launcher, port 6466)
# ---------------------------------------------------------------------------
class AndroidTVRemoteBridge:
    """Manages optional 6-digit PIN pairing with TCL Google TV on port 6466 (zero ADB needed!)."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending_remote: Any = None
        self._pending_loop: asyncio.AbstractEventLoop | None = None
        self._pending_ip: str = ""

    def is_paired(self) -> bool:
        return ATV_CERT_PATH.is_file() and ATV_KEY_PATH.is_file()

    def start_pairing(self, ip: str) -> dict[str, Any]:
        if not ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        try:
            from androidtvremote2 import AndroidTVRemote  # type: ignore
        except ImportError:
            return {"ok": False, "say": "androidtvremote2 nao instalado no K2B."}
        with self._lock:
            ATV_CERT_PATH.parent.mkdir(parents=True, exist_ok=True)
            loop = asyncio.new_event_loop()
            remote = AndroidTVRemote("WarpGrid Edge K2B", str(ATV_CERT_PATH), str(ATV_KEY_PATH), ip)
            try:
                loop.run_until_complete(remote.async_generate_cert_if_missing())
                loop.run_until_complete(remote.async_start_pairing())
                self._pending_remote = remote
                self._pending_loop = loop
                self._pending_ip = ip
                return {
                    "ok": True,
                    "say": f"Codigo de 6 digitos exibido na TV TCL ({ip})! Digite o PIN aqui para parear definitivamente.",
                }
            except Exception as exc:
                try:
                    loop.close()
                except Exception:
                    pass
                return {"ok": False, "say": f"Nao foi possivel iniciar pareamento na TV ({ip}): {exc}"}

    def finish_pairing(self, pin: str) -> dict[str, Any]:
        code = re.sub(r"\s+", "", (pin or "").strip())
        if not code:
            return {"ok": False, "say": "Digite o codigo PIN mostrado na TV."}
        with self._lock:
            if not self._pending_remote or not self._pending_loop:
                return {"ok": False, "say": "Clique primeiro em 'Parear Controle (PIN na TV)'."}
            try:
                self._pending_loop.run_until_complete(self._pending_remote.async_finish_pairing(code))
                ip = self._pending_ip
                return {"ok": True, "paired": True, "say": f"TV TCL ({ip}) pareada com sucesso! Netflix, Prime, Disney+, Home e D-Pad liberados."}
            except Exception as exc:
                return {"ok": False, "say": f"PIN rejeitado ou expirou: {exc}"}
            finally:
                try:
                    self._pending_loop.close()
                except Exception:
                    pass
                self._pending_remote = None
                self._pending_loop = None

    def _run_connected(self, ip: str, action_fn: Any) -> tuple[bool, str]:
        if not self.is_paired():
            return False, "not_paired"
        try:
            from androidtvremote2 import AndroidTVRemote  # type: ignore
        except ImportError:
            return False, "not_installed"

        async def _go() -> None:
            remote = AndroidTVRemote("WarpGrid Edge K2B", str(ATV_CERT_PATH), str(ATV_KEY_PATH), ip)
            await remote.async_connect()
            await asyncio.sleep(0.25)
            action_fn(remote)
            await asyncio.sleep(0.25)
            remote.disconnect()

        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(asyncio.wait_for(_go(), timeout=7.0))
            return True, "ok"
        except Exception as exc:
            return False, str(exc)
        finally:
            loop.close()

    def send_key(self, ip: str, key_name: str) -> tuple[bool, str]:
        return self._run_connected(ip, lambda r: r.send_key_command(key_name))

    def launch_app(self, ip: str, url_or_pkg: str) -> tuple[bool, str]:
        return self._run_connected(ip, lambda r: r.send_launch_app_command(url_or_pkg))


ATV_BRIDGE = AndroidTVRemoteBridge()


# ---------------------------------------------------------------------------
# 5. YouTube Search (yt-dlp, zero API key!)
# ---------------------------------------------------------------------------
def youtube_search(query: str, max_results: int = 5) -> dict[str, Any]:
    q = (query or "").strip()
    if not q:
        return {"ok": False, "results": [], "say": "Digite o que voce quer procurar no YouTube."}
    ytdlp = shutil.which("yt-dlp") or "/opt/warpgrid-edge/venv/bin/yt-dlp"
    if not Path(ytdlp).is_file():
        return {"ok": False, "results": [], "say": "yt-dlp nao instalado no K2B."}
    try:
        cmd = [ytdlp, "--flat-playlist", "--dump-json", "--no-warnings", f"ytsearch{max_results}:{q}"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=18)
        items = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                d = json.loads(line)
                vid = d.get("id") or ""
                url = d.get("url") or (f"https://www.youtube.com/watch?v={vid}" if vid else "")
                if url and not url.startswith("http"):
                    url = f"https://www.youtube.com/watch?v={vid}"
                dur = d.get("duration")
                dur_str = f"{int(dur // 60)}:{int(dur % 60):02d}" if isinstance(dur, (int, float)) and dur > 0 else ""
                items.append({
                    "id": vid,
                    "title": d.get("title") or "Video",
                    "channel": d.get("channel") or d.get("uploader") or "",
                    "duration": dur_str,
                    "url": url,
                    "thumb": f"https://i.ytimg.com/vi/{vid}/mqdefault.jpg" if vid else "",
                })
            except Exception:
                continue
        return {
            "ok": bool(items),
            "query": q,
            "results": items,
            "say": f"Encontrei {len(items)} videos para '{q}' no YouTube." if items else f"Nenhum video encontrado para '{q}'.",
        }
    except Exception as exc:
        return {"ok": False, "query": q, "results": [], "say": f"Erro na busca do YouTube: {exc}"}


# ---------------------------------------------------------------------------
# 6. TCL Google TV & Chromecast Integration (Cast-First — Works Out of the Box!)
# ---------------------------------------------------------------------------
class TCLGoogleTVClient:
    def __init__(self, ip: str, overlay_port: int = 5001):
        self.ip = ip.strip()
        self.overlay_port = int(overlay_port)

    def _catt(self, *args: str, timeout: float = 15.0) -> tuple[bool, str]:
        catt = shutil.which("catt") or "/opt/warpgrid-edge/venv/bin/catt"
        if not Path(catt).is_file():
            return False, "catt nao instalado no K2B."
        try:
            res = subprocess.run([catt, "-d", self.ip, *args], capture_output=True, text=True, timeout=timeout)
            out = (res.stdout or "").strip() or (res.stderr or "").strip()
            return res.returncode == 0, out
        except Exception as exc:
            return False, str(exc)

    def tv_status(self) -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "configured": False, "atv_paired": ATV_BRIDGE.is_paired()}
        ok, out = self._catt("info", timeout=8.0)
        if not ok:
            return {"ok": False, "configured": True, "ip": self.ip, "atv_paired": ATV_BRIDGE.is_paired(), "error": out}
        info: dict[str, str] = {}
        for line in out.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
        vol_raw = info.get("volume_level", "0")
        try:
            vol_pct = round(float(vol_raw) * 100)
        except ValueError:
            vol_pct = 0
        return {
            "ok": True,
            "configured": True,
            "ip": self.ip,
            "volume": vol_pct,
            "muted": info.get("volume_muted", "").lower() == "true",
            "app": info.get("display_name") or info.get("status_text") or "Idle",
            "state": info.get("player_state") or "IDLE",
            "title": info.get("title") or "",
            "atv_paired": ATV_BRIDGE.is_paired(),
        }

    def set_volume(self, level: int) -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        lvl = max(0, min(100, int(level)))
        ok, out = self._catt("volume", str(lvl), timeout=10.0)
        return {"ok": ok, "volume": lvl, "say": f"Volume da TV TCL ajustado para {lvl}%." if ok else f"Falha no volume: {out}"}

    def cast_dashboard(self, url: str) -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        ok, out = self._catt("cast_site", url, timeout=18.0)
        return {
            "ok": ok, "url": url,
            "say": "Painel WarpGrid TV aberto na sua TCL Google TV!" if ok else f"Falha ao abrir painel na TV: {out}",
        }

    def cast_youtube(self, url_or_query: str) -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        q = (url_or_query or "").strip()
        if not q:
            return {"ok": False, "say": "Informe um link ou busca do YouTube."}
        title = q
        url = q
        if not re.match(r"^https?://", q, re.I):
            sr = youtube_search(q, max_results=1)
            if not sr["ok"] or not sr["results"]:
                return {"ok": False, "say": sr["say"]}
            url = sr["results"][0]["url"]
            title = sr["results"][0]["title"]
        ok, out = self._catt("cast", url, timeout=25.0)
        return {
            "ok": ok, "url": url, "title": title,
            "say": f"Tocando '{title}' no YouTube da sua TV TCL!" if ok else f"Falha ao enviar YouTube para a TV: {out}",
        }

    def launch_app(self, app_key: str) -> dict[str, Any]:
        spec = STREAMING_APPS.get(app_key.lower())
        if not spec:
            return {"ok": False, "say": f"App desconhecido: {app_key}"}
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        # 1. Try Android TV Remote v2 if paired (works for ALL subscriptions: Netflix, Prime, Disney+, Max, Globoplay, Spotify!)
        if ATV_BRIDGE.is_paired():
            ok, msg = ATV_BRIDGE.launch_app(self.ip, spec["url"])
            if ok:
                return {"ok": True, "backend": "androidtvremote2", "app": app_key, "say": f"{spec['label']} aberto na sua TV TCL!"}
        # 2. YouTube works directly via Cast even without PIN pairing!
        if app_key.lower() == "youtube":
            return self.cast_youtube("https://www.youtube.com/watch?v=jfKfPfyJRdk")
        # 3. Try ADB monkey if enabled
        if shutil.which("adb"):
            try:
                subprocess.run(["adb", "connect", f"{self.ip}:5555"], capture_output=True, text=True, timeout=3)
                res = subprocess.run(["adb", "-s", f"{self.ip}:5555", "shell", "monkey", "-p", spec["pkg"], "1"],
                                     capture_output=True, text=True, timeout=4)
                if res.returncode == 0 and "Events injected" in res.stdout:
                    return {"ok": True, "backend": "adb", "app": app_key, "say": f"{spec['label']} aberto na TV TCL!"}
            except Exception:
                pass
        return {
            "ok": False,
            "needs_pin_pair": True,
            "say": f"Para abrir {spec['label']} com 1 clique, clique em 'Parear Controle (PIN na TV)' uma unica vez (leva 10s, sem mexer em configuracoes!).",
        }

    def notify_overlay(self, title: str, message: str, image_url: str | None = None,
                       duration_s: int = 8, k2b_base_url: str = "") -> dict[str, Any]:
        """Post toast via TvOverlay (5001) if installed, else cast gorgeous full-screen WarpGrid Card on TV!"""
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}
        payload: dict[str, Any] = {
            "id": "warpgrid-edge",
            "appTitle": "WarpGrid Edge",
            "title": title,
            "message": message,
            "seconds": duration_s,
            "color": "#0EA5E9",
        }
        if image_url:
            payload["image"] = image_url
        try:
            req = urllib.request.Request(
                f"http://{self.ip}:{self.overlay_port}/notify",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.2) as r:
                return {"ok": True, "backend": "tvoverlay", "status": r.status, "say": f"Aviso flutuante enviado para a TV TCL ({self.ip})."}
        except Exception:
            # Automatic zero-config fallback: cast our /tv dashboard with alert banner!
            if k2b_base_url:
                qs = urllib.parse.urlencode({"alert_title": title, "alert_msg": message})
                card_url = f"{k2b_base_url.rstrip('/')}/tv?{qs}"
                res = self.cast_dashboard(card_url)
                if res["ok"]:
                    return {"ok": True, "backend": "cast_card", "say": f"Card '{title}' exibido na tela da sua TV TCL!"}
            return {
                "ok": False,
                "say": f"TvOverlay nao encontrado em {self.ip}:{self.overlay_port} e fallback Cast indisponivel.",
            }

    def cast_media(self, media_url: str, title: str = "WarpGrid Edge") -> dict[str, Any]:
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL / Google Cast nao configurado."}
        # Ensure TV is unmuted and at an audible volume (>= 35%) when explicitly speaking!
        vol_note = ""
        st = self.tv_status()
        if not st.get("ok"):
            # Self-heal IP via mDNS Cast name if DHCP changed TV's IP!
            healed = heal_tcl_tv_ip(load_devices_config())
            if healed:
                self.ip = healed
                st = self.tv_status()
        if st.get("ok"):
            if st.get("muted"):
                self._catt("volumemute", "false", timeout=6.0)
            if int(st.get("volume", 0)) < 30:
                self._catt("volume", "38", timeout=6.0)
                vol_note = " (volume ajustado para 38%)"
            else:
                vol_note = f" (volume {st.get('volume')}%)"

        # Use pychromecast directly with explicit MIME type & autoplay=True (avoids catt PAUSED bug!)
        try:
            import pychromecast  # type: ignore
            cc = pychromecast.get_chromecast_from_host((self.ip, 8009, None, None, "Living Room TV"))
            cc.wait(timeout=6)
            mc = cc.media_controller
            ctype = "audio/mpeg" if media_url.endswith(".mp3") else "audio/wav"
            mc.play_media(media_url, ctype, title=title, autoplay=True)
            mc.block_until_active(timeout=6)
            mc.play()
            return {"ok": True, "backend": "pychromecast", "url": media_url, "say": f"Falando na TV TCL ({self.ip}){vol_note}!"}
        except Exception as pyc_exc:
            ok, out = self._catt("cast", media_url, timeout=18.0)
            if ok:
                return {"ok": True, "backend": "catt", "url": media_url, "say": f"Falando na TV TCL ({self.ip}){vol_note}!"}
            return {"ok": False, "say": f"Falha no Cast para {self.ip}: {pyc_exc} / {out}"}

    def remote_key(self, action: str) -> dict[str, Any]:
        """Cast-first remote control (works 100% out of the box!) + Android TV Remote v2 + ADB."""
        if not self.ip:
            return {"ok": False, "say": "IP da TV TCL nao configurado."}

        # 1. Direct Chromecast controls via catt (zero TV config required!)
        catt_actions: dict[str, tuple[tuple[str, ...], str]] = {
            "vol_up": (("volumeup", "8"), "Volume da TV aumentado (+8%)."),
            "vol_down": (("volumedown", "8"), "Volume da TV diminuido (-8%)."),
            "play_pause": (("play_toggle",), "Play/Pause enviado para a TV TCL."),
            "play": (("play",), "Play enviado para a TV TCL."),
            "pause": (("pause",), "Midia pausada na TV TCL."),
            "stop": (("stop",), "Midia parada na TV TCL."),
            "ffwd": (("ffwd", "30"), "Avancou 30s na TV TCL."),
            "rewind": (("rewind", "30"), "Voltou 30s na TV TCL."),
        }
        if action == "mute":
            st = self.tv_status()
            target = "false" if st.get("muted") else "true"
            ok, out = self._catt("volumemute", target, timeout=10.0)
            if ok:
                return {"ok": True, "backend": "catt", "muted": target == "true", "say": "TV silenciada." if target == "true" else "Som da TV reativado."}
        if action in catt_actions:
            cmd_args, msg = catt_actions[action]
            ok, out = self._catt(*cmd_args, timeout=10.0)
            if ok:
                return {"ok": True, "backend": "catt", "say": msg}

        # 2. Android TV Remote v2 (full Google TV remote if PIN-paired!)
        atv_map = {
            "home": "HOME", "back": "BACK", "power": "POWER", "mute": "MUTE",
            "up": "DPAD_UP", "down": "DPAD_DOWN", "left": "DPAD_LEFT", "right": "DPAD_RIGHT", "ok": "DPAD_CENTER",
            "play_pause": "MEDIA_PLAY_PAUSE", "vol_up": "VOLUME_UP", "vol_down": "VOLUME_DOWN",
        }
        if action in atv_map and ATV_BRIDGE.is_paired():
            ok, err = ATV_BRIDGE.send_key(self.ip, atv_map[action])
            if ok:
                return {"ok": True, "backend": "androidtvremote2", "say": f"Tecla '{action}' enviada para a TV TCL."}

        # 3. Clean fallback for 'home': stop active Cast session to return to TV home screen!
        if action == "home":
            ok, _ = self._catt("stop", timeout=8.0)
            if ok:
                return {"ok": True, "backend": "catt_stop", "say": "Cast encerrado — TV voltou para a tela inicial!"}

        return {
            "ok": False,
            "needs_pin_pair": True,
            "say": f"Para o comando '{action}', clique em 'Parear Controle (PIN na TV)' uma unica vez (ou use Volume/Play/Stop que ja funcionam via Cast).",
        }


# ---------------------------------------------------------------------------
# 7. Internet Tools (Open-Meteo Weather + DuckDuckGo Search)
# ---------------------------------------------------------------------------
WMO_PT = {
    0: "ceu limpo", 1: "poucas nuvens", 2: "parcialmente nublado", 3: "nublado",
    45: "neblina", 51: "garoa leve", 53: "garoa", 61: "chuva fraca", 63: "chuva moderada",
    65: "chuva forte", 80: "pancadas leves", 81: "pancadas moderadas", 95: "tempestade",
}


def fetch_weather(lat: float, lon: float, city: str = "Casa") -> dict[str, Any]:
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
        "&hourly=precipitation_probability&forecast_days=1&timezone=auto"
    )
    try:
        with urllib.request.urlopen(url, timeout=6.0) as r:
            d = json.loads(r.read().decode("utf-8"))
        cur = d.get("current") or {}
        temp = cur.get("temperature_2m")
        hum = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        wcode = int(cur.get("weather_code", 0))
        desc = WMO_PT.get(wcode, f"codigo {wcode}")
        probs = (d.get("hourly") or {}).get("precipitation_probability") or []
        max_rain = max(probs[:12]) if probs else 0
        rain_warn = " Alerta: alta chance de chuva, confira as janelas!" if max_rain >= 60 else ""
        say = f"Clima em {city}: {temp}C, {desc}, umidade {hum}%, vento {wind} km/h, chance de chuva {max_rain}%.{rain_warn}"
        return {
            "ok": True, "city": city, "temp_c": temp, "humidity_pct": hum,
            "wind_kmh": wind, "condition": desc, "rain_prob_12h": max_rain, "say": say,
        }
    except Exception as exc:
        return {"ok": False, "say": f"Clima indisponivel agora: {exc}"}


def web_search(query: str, max_results: int = 4) -> dict[str, Any]:
    """Live internet search (no API key): DuckDuckGo HTML -> Google News RSS PT-BR -> Wikipedia PT-BR."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "results": [], "say": "Consulta vazia."}
    results: list[dict[str, str]] = []
    source_used = "duckduckgo"
    # 1. DuckDuckGo HTML (general web)
    try:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(q)
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36",
                "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
            },
        )
        with urllib.request.urlopen(req, timeout=6.0) as r:
            body = r.read().decode("utf-8", "replace")
        titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', body, re.S)
        snips = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', body, re.S)
        for t, s in zip(titles[:max_results], snips[:max_results]):
            clean_t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
            clean_s = html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
            if clean_t and clean_s:
                results.append({"title": clean_t, "snippet": clean_s})
    except Exception:
        pass

    # 2. Google News RSS PT-BR fallback (always fresh for news, prices, sports, current events!)
    if not results:
        try:
            source_used = "google_news_rss"
            rss_url = (
                "https://news.google.com/rss/search?q="
                + urllib.parse.quote_plus(q)
                + "&hl=pt-BR&gl=BR&ceid=BR:pt-419"
            )
            req = urllib.request.Request(rss_url, headers={"User-Agent": "Mozilla/5.0 WarpGridEdge/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as r:
                xml_txt = r.read().decode("utf-8", "replace")
            items = re.findall(r"<item>(.*?)</item>", xml_txt, re.S)
            for it in items[:max_results]:
                tm = re.search(r"<title>(.*?)</title>", it, re.S)
                pm = re.search(r"<pubDate>(.*?)</pubDate>", it, re.S)
                if tm:
                    clean_t = html.unescape(re.sub(r"<[^>]+>", "", tm.group(1))).strip()
                    pub = pm.group(1).strip()[:22] if pm else ""
                    results.append({"title": clean_t, "snippet": f"Publicado em {pub}" if pub else clean_t})
        except Exception:
            pass

    # 3. Wikipedia PT-BR API fallback (encyclopedic facts)
    if not results:
        try:
            source_used = "wikipedia_pt"
            wurl = (
                "https://pt.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit="
                + str(max_results)
                + "&srsearch="
                + urllib.parse.quote_plus(q)
            )
            req = urllib.request.Request(wurl, headers={"User-Agent": "WarpGridEdge/1.0"})
            with urllib.request.urlopen(req, timeout=6.0) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            for item in ((data.get("query") or {}).get("search") or [])[:max_results]:
                clean_s = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))).strip()
                results.append({"title": str(item.get("title") or ""), "snippet": clean_s})
        except Exception as exc:
            return {"ok": False, "query": q, "results": [], "say": f"Busca web indisponivel: {exc}"}

    summary = " | ".join(f"{r['title']}: {r['snippet']}" for r in results[:3])
    return {
        "ok": bool(results),
        "query": q,
        "source": source_used,
        "results": results,
        "say": summary or "Nenhum resultado encontrado na internet.",
    }
