<div align="center">

# ⚡ Tiny-WarpGrid

### **Bare-Metal Local AI for Raspberry Pi, KickPi, Banana Pi, Radxa & $25 ARM64 Boards**

**Turn a 4 GB single-board computer into a 100% private, always-on AI brain, Home Hub PWA, 10-foot Living Room TV dashboard, Voice Assistant, and 3D-Printer Guardian — with zero cloud bills and zero monthly fees.**

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-f59e0b.svg)](./LICENSE)
[![Built on cg-lab/warpgrid](https://img.shields.io/badge/Built%20on-cg--lab%2Fwarpgrid-22d3ee.svg)](https://github.com/cglab-public/warpgrid)
[![Upstream PR #184](https://img.shields.io/badge/Upstream%20PR-cglab--public%2Fwarpgrid%23184-38bdf8.svg)](https://github.com/cglab-public/warpgrid/pull/184)
[![ARMv8.0-A NEON](https://img.shields.io/badge/ARMv8.0--A%20NEON-Up%20to%2025.9x%20Speedup-10b981.svg)](./docs/BENCHMARKS.md)
[![Gemma-4 v4 Quality](https://img.shields.io/badge/Gemma--4%20v4%20Q6__K--PLE-6%2F6%20(100%25)-10b981.svg)](./docs/BENCHMARKS.md)
[![Live Product Page](https://img.shields.io/badge/Website-GitHub%20Pages-0ea5e9.svg)](https://eduardopin.github.io/tiny-warpgrid/)

<br/>

<img src="./docs/twitter-poster.png" alt="Tiny-WarpGrid — Bare-Metal Local AI & Autonomous Agent OS on $30 ARM64 Boards" width="100%" />

**[🌐 Live Landing Page](https://eduardopin.github.io/tiny-warpgrid/)** · **[📦 Download Image & Models (v0.1.0)](https://github.com/eduardopin/tiny-warpgrid/releases/tag/v0.1.0)** · **[🚀 Upstream `cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid)** · **[🦈 MAKO Harness](https://github.com/eduardopin/mako-harness)**

</div>

---

> ### 🏆 Built 100% Upon [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid) — Full Credits to CG/lab
>
> **Tiny-WarpGrid is completely based on [WarpGrid](https://github.com/cglab-public/warpgrid) by [CG/lab](https://github.com/cglab-public/warpgrid).**
> Every breakthrough inside Tiny-WarpGrid — the zero-bloat C++20 inference architecture, deterministic JSON-Schema grammar engine, GGUF loader, and n-gram speculative decoding — comes directly from CG/lab's extraordinary engineering on `cglab-public/warpgrid`.
>
> **⭐ Especially Recommended With [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid):** Tiny-WarpGrid is engineered as the always-on **5-Watt Edge Companion** to a full [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid) GPU server on your LAN. Your Raspberry Pi or KickPi handles 95% of daily voice, smart-home, memory, TV, and 3D-printer tasks locally in 4 GB RAM — and automatically **LAN-Bursts** heavy coding, deep reasoning, or 256K-context requests to your PC/laptop running `cg-lab/warpgrid` whenever it's awake!

---

## 🔥 Why Tiny-WarpGrid Is Revolutionary

Everyone assumed running real, reliable agentic LLMs — including **Gemma 4** and **Llama 3.2** with 100% strict JSON tool calling — required a $1,500 GPU or a $20/month cloud API subscription.

**Tiny-WarpGrid proves that wrong on real $25–$60 silicon.**

We took **CG/lab's bare-metal C++20 WarpGrid engine**, wrote hand-tuned **ARMv8.0-A baseline NEON SIMD kernels** (`vmull_s8` / `vmlal_s8` / `vpadalq_s16` — requiring **zero** `dotprod` or `i8mm` instructions so they run cleanly without `SIGILL` even on humble Cortex-A53 chips), **vocabulary-pruned Gemma-4-E2B** from 262,144 to 58,880 tokens (**cutting RAM/disk by 50% and LM-Head latency by 85%**), and bundled a **complete turnkey smart-home & personal AI appliance**:

| Breakthrough | Measured on Real Silicon (KickPi K2B · 4× Cortex-A53 · 4 GB DDR3) | Impact |
|---|---|---|
| **ARMv8.0-A NEON V3 Kernels** (`cglab-public/warpgrid#184`) | `0.28 tok/s` (scalar) → **`4.84–4.96 tok/s`** pure / **`5.50–7.25 tok/s`** (`--spec-ngram --draft-k 4`, `Llama-3.2-1B-51K Q4_0`, `7.9 tok/s` prefill) | **17.3×–25.9× faster** on 4.27 GB/s DDR3 |
| **Gemma-4 v4 Vocab-Pruned + `Q6_K`-PLE** (`262K → 57.4K`) | `1.36 tok/s` / `2.84 GB` → **`2.22–2.45 tok/s`** / **`1.51 GiB`** (`3.73 tok/s` prefill, **`6/6` (100%)** PT-BR/EN/Math/JSON bake-off vs `3/6` without `Q6_K`-PLE) | **+80% faster, -47% RAM & 6/6 quality** |
| **Autonomous Agent OS (OpenBot + Rakazo)** | 4 Personas, SQLite FTS5 long-term memory, 24/7 Cron routines, Fail-Closed Policy Gateway + Approvals, LAN Sentinel, WOL, anti-SSRF URL reader & Zero-Port-Forward Telegram Bot | **22.2 MiB RAM** · Always-on personal AI OS |
| **Strict JSON-Schema Grammar + Live Web RAG** | 20 live PT-BR/EN home-agent prompts + 3-source zero-API-key Web Search (`DuckDuckGo → Google News → Wikipedia`) | **`20/20` (100%)** JSON, Schema & Tool Accuracy |
| **Home Hub PWA + 10-Foot TV App + Stereo Alexa BT** | Responsive PWA (`/`), Google TV Dashboard (`/tv`), Creality K2 Plus Guardian, BlueALSA `44.1 kHz` Stereo Echo Dot (`1.00×` Piper PT-BR voice) | Works on phones, TV, Echo Dot & Telegram |
| **Native `cg-lab/warpgrid` LAN Burst** | Auto-escalates >6K char prompts or complex reasoning to your GPU PC | **3–5 W idle** + **256K GPU power** on demand |

> If you believe **private Local AI should run on a $30 board in every home**, **⭐ Star this repository** and share your board benchmarks!

---

## ⚡ 60-Second Turnkey Install (Raspberry Pi, KickPi, Banana Pi, Radxa, Orange Pi)

Everything you need — the prebuilt **ARMv8.0-A NEON binary**, our **custom distilled/pruned GGUF models**, the **Home Hub PWA Dashboard**, the **10-Foot TV UI**, and **all integrations** — installs in **one command** on any 64-bit ARM Linux SBC:

```bash
# Default: installs Tiny-WarpGrid + Llama-3.2-1B-PT-EN Q4_0 (671 MB · 3.85 tok/s on Cortex-A53)
curl -fsSL https://raw.githubusercontent.com/eduardopin/tiny-warpgrid/main/deploy/install.sh | bash
```

Want our **vocab-pruned Gemma-4-E2B-PT-EN** (1.4 GB · fluent bilingual reasoning) or **both models**?

```bash
MODEL=gemma4 curl -fsSL https://raw.githubusercontent.com/eduardopin/tiny-warpgrid/main/deploy/install.sh | bash
# or download both models:
MODEL=both   curl -fsSL https://raw.githubusercontent.com/eduardopin/tiny-warpgrid/main/deploy/install.sh | bash
```

Once installed, open in your browser:
- **📱 Home Hub PWA Dashboard (Mobile / Desktop):** `http://<your-sbc-ip>:8080`
- **📺 10-Foot Living Room TV App:** `http://<your-sbc-ip>:8080/tv`
- **🧠 OpenAI-Compatible Local AI API:** `http://127.0.0.1:8888/v1`

---

## 📦 Direct Downloads — Release `v0.1.0` (Complete Product Pack)

All prebuilt binaries, custom models, and the clean KickPi K2B Armbian OS image are hosted directly on **[GitHub Releases (`v0.1.0`)](https://github.com/eduardopin/tiny-warpgrid/releases/tag/v0.1.0)** with `SHA256SUMS.txt`:

| Asset | Size | Description | Download |
|---|---:|---|---|
| **`warpgrid-nocuda-neon-linux-arm64`** | 1.9 MB | Bare-metal C++20 ARMv8.0-A universal NEON binary (zero `dotprod`/`i8mm` required — runs on Cortex-A53/A55/A72/A76) | [Download Binary](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/warpgrid-nocuda-neon-linux-arm64) |
| **`Llama-3.2-1B-PT-EN-edge-Q4_0.gguf`** | 671 MB | Our QLoRA-distilled PT-BR + EN edge tool-caller (`3.85 tok/s` on K2B, `20/20` 100% tool accuracy) | [Download Model](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/Llama-3.2-1B-PT-EN-edge-Q4_0.gguf) |
| **`gemma-4-E2B-PT-EN-Q4_0.gguf`** | 1.4 GB | Our Kaggle vocabulary-pruned Gemma-4-E2B (`262K → 58.8K` PT/EN vocab, `-50%` RAM/disk, `-85%` LM Head, `2.47 tok/s` on K2B) | [Download Model](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/gemma-4-E2B-PT-EN-Q4_0.gguf) |
| **`Armbian_Kickpi-k2b-v2_trixie_6.18.68_minimal.img.xz`** | 408 MB | Clean, unmodified Armbian Debian 13 Trixie minimal OS image for KickPi K2B V2 (`scripts/flash_sdcard.sh` flashes it safely) | [Download OS Image](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/Armbian_Kickpi-k2b-v2_trixie_6.18.68_minimal.img.xz) |
| **`SHA256SUMS.txt`** | <1 KB | Cryptographic integrity checksums for every release asset | [Verify Checksums](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/SHA256SUMS.txt) |

### Flash an SD Card Safely (Fail-Closed Flasher)

Our `scripts/flash_sdcard.sh` refuses to touch NVMe drives, non-removable disks, or mounted root filesystems:

```bash
bash scripts/flash_sdcard.sh --list
sudo bash scripts/flash_sdcard.sh /dev/sdX   # flashes image & pre-bundles Tiny-WarpGrid
```

---

## 🏗️ How Tiny-WarpGrid Works (Technical Architecture)

```text
  Voice / PWA / 10-Foot TV / Alexa Webhook (/api/alexa)
                         │
                         ▼
       ┌───────────────────────────────────────┐
       │   Home Hub PWA (:8080) & Agent Router │  <256 MiB RAM · Python stdlib
       │   Strict JSON-Schema Validator        │  14 deterministic tools
       └──────────────────┬────────────────────┘
                          │ response_format = json_schema
                          ▼
       ┌───────────────────────────────────────┐
       │  warpgrid-nocuda-neon (:8888, ARM64)  │  1.9 MB binary · 0 MiB swap
       │  ARMv8.0-A NEON + Prefix KV Cache     │  Llama-1B Q4_0 / Gemma-4-E2B
       │  (Built on cg-lab/warpgrid C++20)     │  3.85 tok/s on 4x Cortex-A53
       └──────┬──────────────────────────┬─────┘
              │                          │
   ┌──────────▼──────────┐    ┌──────────▼──────────────────────────────┐
   │  Local Integrations │    │  🚀 LAN Burst → cg-lab/warpgrid (GPU)   │
   │  • SQLite Memory    │    │  Auto-escalates >6K chars, code, or     │
   │  • Home Assistant   │    │  complex reasoning to your RTX/ROCm/    │
   │  • TCL / Google TV  │    │  Metal machine running cg-lab/warpgrid  │
   │  • Alexa Echo BT/Sk │    │  (256K ctx Qwen4-35B-A3B). Graceful     │
   │  • Creality K2 Plus │    │  offline queue when GPU PC is asleep!   │
   │  • SmolVLM2 Vision  │    └─────────────────────────────────────────┘
   └─────────────────────┘
```

### Deep Technical Highlights

1. **ARMv8.0-A Baseline NEON Kernels (`vmull_s8` / `vmlal_s8` / `vpadalq_s16`):**
   Most edge inference optimizations assume ARMv8.2+ `sdot`/`i8mm`, crashing with `SIGILL` on Raspberry Pi 3, Zero 2W, and Allwinner H618 boards (KickPi K2B, Orange Pi Zero 3). Tiny-WarpGrid uses pure ARMv8.0-A NEON widening INT8 dot-products with **hoisted weight decode** and **4-block batched SIMD**, hitting **~63–66% of raw DDR3 memory bandwidth** (`4.27 GB/s`) on a 4-core Cortex-A53!
2. **BPE-Closure-Safe Vocabulary Pruning (`training/kaggle/prune_gemma4_pt_en.py`):**
   Multilingual models waste gigabytes of RAM and tens of milliseconds per token on 200K+ CJK/Arabic/Cyrillic/Indic/Thai tokens you never use on a home hub. Our Kaggle pipeline slices **both** `embed_tokens` (tied LM head) **and** `embed_tokens_per_layer` (PLE table), shrinking `Gemma-4-E2B` from `2.84 GB → 1.44 GB` and slashing LM Head latency from `104.1 ms → 15.6 ms` (`-85%`).
3. **Zero-Hallucination Tool Execution:**
   `agent/router.py` ships a strict JSON Schema grammar subset (`96` nodes across `14` tools) directly to WarpGrid's `json_schema_grammar` engine. Even a 1B model achieves **20/20 (100%) JSON, Schema, and Tool Accuracy**.
4. **Complete Home Hub Dashboard + Integrations (`hub/`):**
   - **📱 Mobile/Desktop PWA (`/`):** Live voice/text chat, model switcher (Llama-1B ↔ Gemma-4-E2B), LAN device auto-discovery, live CPU/RAM/thermal gauges, SQLite memories, reminders, shopping list & pantry inventory.
   - **📺 10-Foot Living Room TV App (`/tv`):** Ambient dashboard casted directly to TCL / Google TV / Chromecast with live 3D printer progress ring, weather, reminders, and 1-tap scenes (*Morning Briefing*, *Lo-Fi YouTube*, *Cinema Mode*).
   - **🖨️ Creality K2 Plus / Klipper / Moonraker Guardian:** Live nozzle/bed/chamber telemetry, ETA, webcam snapshot, proactive TV/voice failure alerts, and human-confirmed safe pause.
   - **🔊 Alexa Echo Integration (`/api/alexa` + BlueALSA BT):** Free personal Alexa Skill via Tailscale Funnel (`docs/ALEXA_SKILL_SETUP.md`) + Bluetooth audio fallback for long answers.
   - **🏠 Home Assistant + SmolVLM2 Vision + Open-Meteo Weather + LAN Watchdog:** All built-in with zero cloud lock-in.

👉 Dive deeper in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md), [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md), [`docs/MODELS.md`](./docs/MODELS.md), [`docs/INTEGRATIONS.md`](./docs/INTEGRATIONS.md), and [`docs/SUPPORTED_BOARDS.md`](./docs/SUPPORTED_BOARDS.md).

---

## 📊 Real-Silicon Benchmarks (Zero Estimates — Measured on KickPi K2B V2)

Hardware: **Allwinner H618** · 4× ARM Cortex-A53 @ 1.416 GHz (ARMv8.0-A, **NO** `dotprod`/`i8mm`) · 3.8 GiB DDR3 (`4.27 GB/s` 4-thread measured ceiling) · Armbian Debian 13 Trixie.

| Model & Engine Variant | Active Bytes/tok | DDR3 Ceiling | Prefill | Decode tok/s | Quality (6-prompt K2B) | Result |
|---|---:|---:|---:|---:|---:|---|
| `Llama-3.2-1B-PT-EN` Scalar (`Q4_K_M`) | 800 MB | 5.34 tok/s | — | `0.28 tok/s` | — | Baseline |
| `Llama-3.2-1B-PT-EN` ARM-NEON-V8 v1 (`Q4_K_M`) | 800 MB | 5.34 tok/s | 5.5 tok/s | `3.17–3.34 tok/s` | — | `+11.3×` |
| **`Llama-3.2-1B-PT-EN-51K` NEON-V3 (`Q4_0`, 582 MiB)** | **582 MB** | **7.34 tok/s** | **7.9 tok/s** | **`4.84–4.96` pure / `5.50–7.25` spec** | **3.5 / 6** *(20/20 JSON)* | **⚡ SPEED WINNER (`+17.3×–25.9×`)** |
| `Gemma-4-E2B` Original (`Q4_0`, 262K vocab, 2.84 GB) | 1,505 MB | 2.84 tok/s | 2.8 tok/s | `1.36 tok/s` | — | Baseline |
| `Gemma-4-E2B-PT-EN v3` (`Q4_0`, 57.4K, no `Q6_K`-PLE) | 1,138 MB | 3.75 tok/s | 3.85 tok/s | `2.23 tok/s` | `3 / 6` ❌ | Hallucinates facts (4-bit PLE) |
| `Gemma-4-E2B-PT-EN v4` (`Q4_K_M`, 57.4K, `Q6_K`-PLE) | 1,258 MB | 3.39 tok/s | 3.15 tok/s | `1.76 tok/s` | **`6 / 6` (100%)** | `-21%` slower than v4 `Q4_0` |
| **`Gemma-4-E2B-PT-EN v4` (`Q4_0` + `Q6_K`-PLE, 1.51 GiB)** | **1,196 MB** | **3.57 tok/s** | **3.73 tok/s** | **`2.22–2.45 tok/s`** | **`6 / 6` (100%)** | **🏆 QUALITY WINNER (`+26%` vs `Q4_K_M`)** |

> **Have a Raspberry Pi 5, Orange Pi 5, Radxa Rock 5B, or Banana Pi?** Those boards have 3–6× higher LPDDR4X/LPDDR5 bandwidth and Cortex-A76 cores — expect **10–25+ tok/s**! Run `make bench-dogfood` and open a **[Board Benchmark Report](https://github.com/eduardopin/tiny-warpgrid/issues/new?template=board_report.md)** so we can feature your board!

---

## 🖥️ Supported Boards

| Board Family | Tested / Target SoCs | Min RAM | Status |
|---|---|---:|---|
| **KickPi K2B (V1 & V2)** | Allwinner H618 (4× Cortex-A53) | 4 GB | ✅ **Reference Silicon (Verified + OS Image)** |
| **Raspberry Pi 5 / 4 / 3B+ / Zero 2W** | BCM2712 / BCM2711 / BCM2837 | 2–8 GB | ✅ Universal ARMv8.0-A binary (`install.sh`) |
| **Orange Pi Zero 3 / 3B / 5 / 5 Plus** | H618 / RK3566 / RK3588 | 2–16 GB | ✅ Universal ARMv8.0-A binary (`install.sh`) |
| **Banana Pi M4 Zero / M5 / M7** | H618 / S905X3 / RK3588 | 2–16 GB | ✅ Universal ARMv8.0-A binary (`install.sh`) |
| **Radxa Zero 3 / Rock 4 / Rock 5B** | RK3566 / RK3399 / RK3588 | 2–16 GB | ✅ Universal ARMv8.0-A binary (`install.sh`) |
| **Docker / Any 64-bit ARM Linux** | Any `linux/arm64` | 2 GB+ | ✅ `deploy/docker-compose.yml` |

---

## 🤝 Local Development & Contributing

Test the entire router, JSON-schema grammar checker, Home Hub API, and integrations on **any laptop (Linux/macOS/Windows) in under 2 seconds** — no SBC required:

```bash
git clone https://github.com/eduardopin/tiny-warpgrid.git
cd tiny-warpgrid
make test           # 51 unit tests (Python stdlib only — Agent Router, Hub & Agent OS)
make check-schema   # Validates 14 tools / 96 schema nodes for warpgrid-nocuda
make demo           # Interactive offline tool-routing demo
```

We love PRs for new SBC boards, language packs (ES/FR/DE/IT), Zigbee/Matter/Home-Assistant connectors, and thermal/benchmark reports! See [`CONTRIBUTING.md`](./CONTRIBUTING.md) before submitting a PR.

---

## ⚖️ License & Commercial Rights

- **Tiny-WarpGrid** is licensed under the **[PolyForm Noncommercial License 1.0.0](./LICENSE)** (`PolyForm-Noncommercial-1.0.0`).
- **Free forever** for personal use, home labs, makers, students, hobbyists, and noncommercial academic research.
- **Strictly noncommercial:** Any commercial use — including internal corporate deployment, OEM hardware pre-installation, commercial resale, or hosted/managed SaaS — is prohibited without a separate written commercial license from **Eduardo Pin**, who retains **100% exclusive commercial ownership and relicensing rights** (including via the CLA in [`CONTRIBUTING.md`](./CONTRIBUTING.md)).
- **Upstream Attribution:** Core WarpGrid C++20 engine credit belongs to **CG/lab** ([`cglab-public/warpgrid`](https://github.com/cglab-public/warpgrid), Apache License 2.0). See [`NOTICE`](./NOTICE) and [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).

---

## 🌐 The WarpGrid Local AI Ecosystem

| Project | Role | Repository |
|---|---|---|
| **🚀 WarpGrid (by CG/lab)** | Flagship bare-metal C++20 GPU inference engine (CUDA, ROCm, Metal) — **recommended LAN Burst host** | [`cglab-public/warpgrid`](https://github.com/cglab-public/warpgrid) |
| **⚡ Tiny-WarpGrid** | Always-on 5W ARM64 Edge AI Brain, Home Hub PWA, TV App & IoT Appliance | [`eduardopin/tiny-warpgrid`](https://github.com/eduardopin/tiny-warpgrid) |
| **🦈 MAKO Harness** | Native C++20 24-bit Terminal Agentic Coding IDE built for WarpGrid (98.9% RadixPrefixCache hits) | [`eduardopin/mako-harness`](https://github.com/eduardopin/mako-harness) |

---

<div align="center">

**⭐ Star this repo if you want fast, 100% private Local AI on every $30 board! ⭐**

`#LocalAI` `#EdgeAI` `#WarpGrid` `#TinyWarpGrid` `#RaspberryPi` `#KickPi` `#BananaPi` `#Radxa` `#OrangePi` `#ARM64` `#NEON` `#SLM` `#Gemma4` `#Llama3` `#SmartHome` `#SelfHosted` `#PrivacyFirst` `#OpenSource`

</div>
