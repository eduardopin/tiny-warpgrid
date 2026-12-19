# Security Policy

## Edge Security Design

Tiny-WarpGrid is designed for 100% private, local-first home & lab networks:

- **Loopback-only AI Engine by default:** `warpgrid-nocuda` binds to `127.0.0.1:8888` by default so the raw inference server is never exposed to the LAN unless explicitly configured with `--api-key-file`.
- **Deterministic JSON-Schema Guardrails:** Every model tool call is validated against `agent/tools_schema.json` before dispatch.
- **Human-in-the-loop Physical Safety:** Unlocking doors/gates (`WG_ALLOW_SENSITIVE=0` default) and pausing/resuming 3D printers (`WG_K2_AUTOPAUSE=0` default) require explicit human confirmation.
- **Fail-Closed SD Card Flasher:** `scripts/flash_sdcard.sh` refuses to write to NVMe drives, non-removable disks, or any block device containing `/`, `/home`, or `/boot`.
- **Zero Cloud Telemetry:** No prompts, voice clips, camera frames, or SQLite personal memories ever leave your local network unless you explicitly enable optional internet tools (Open-Meteo weather / DuckDuckGo search) or expose `/api/alexa` over your own Tailscale Funnel.

## Reporting a Vulnerability

If you discover a security issue (command injection, auth bypass, SSRF, or unsafe device control), please open a private **GitHub Security Advisory** on `eduardopin/tiny-warpgrid` instead of a public issue.
