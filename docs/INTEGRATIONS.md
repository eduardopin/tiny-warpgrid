# Integrations & 12 Agentic Modules

Tiny-WarpGrid is not just a bare inference binary — it ships a **complete Home Hub PWA, 10-Foot Living Room TV App, and 14 deterministic tool integrations** ready to run on your SBC out of the box.

## Included Modules & Integrations

| # | Module | Implementation | Highlights |
|---|---|---|---|
| 1 | **Home Hub PWA Dashboard** | `hub/web_server.py`, `hub/static/index.html` | Installable mobile/desktop PWA, live chat, hot-swap Llama-1B ↔ Gemma-4, CPU/RAM/thermal gauges, LAN discovery |
| 2 | **10-Foot Living Room TV App** | `hub/static/tv.html` (`/tv`) | Ambient Google TV / Chromecast dashboard: 3D printer progress ring, weather, reminders, shopping list, 1-tap scenes |
| 3 | **TCL / Google TV & Chromecast** | `hub/integrations.py` (`TCLGoogleTVClient`) | Cast dashboard/YouTube (`catt`/`yt-dlp` — zero API key!), volume/mute/play/pause, Android TV PIN pairing for Netflix/Prime/Disney+/Spotify, auto-healing DHCP IP reconnect |
| 4 | **Alexa Echo Voice Skill + BT TTS** | `POST /api/alexa` + `BlueALSA` | Say *"Alexa, ask Gemma..."* via free Tailscale Funnel (`docs/ALEXA_SKILL_SETUP.md`) with >6.4s timeout protection that finishes & speaks via Bluetooth! |
| 5 | **Creality K2 Plus / Klipper Guardian** | `CrealityK2Client` + background thread | Live Moonraker/Fluidd nozzle/bed/chamber temps, ETA, webcam snapshot, automatic TV/voice failure alerts, human-confirmed safe pause |
| 6 | **Smart Home Control** | `home_control` tool (`agent/router.py`) | Home Assistant REST integration + local SQLite fallback; safety lock requires explicit confirmation for doors/gates |
| 7 | **Sovereign SQLite Personal Memory** | `memory_save`, `memory_search` | 100% local persistent memory (*"Where did I put the 3mm hex key?"*) |
| 8 | **Reminders & Recurrence** | `reminder_set`, `reminder_list`, `reminder_done` | SQLite-backed personal reminders with past-date validation |
| 9 | **Shopping List & Pantry Inventory** | `shopping_list`, `inventory_update` | Tracks household/workshop supplies and auto-adds low-stock items to shopping list |
| 10 | **RTSP Camera Vision Sentinel** | `camera_inspect` + `go2rtc` + `SmolVLM2-500M` | On-demand visual frame inspection (`vision` Docker profile) with motion cooldown |
| 11 | **LAN Watchdog & Weather/Search** | `lan_check` + Open-Meteo + DuckDuckGo | Monitors router, Pi-hole, GPU Burst host, and local internet with zero API keys |
| 12 | **LAN Burst to `cg-lab/warpgrid`** | `escalate` tool (`WG_BURST_URL`) | Transparently hands off heavy coding / 256K-context tasks to your desktop/laptop running [`cglab-public/warpgrid`](https://github.com/cglab-public/warpgrid) |
