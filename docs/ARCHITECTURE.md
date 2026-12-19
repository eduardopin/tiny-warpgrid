# Tiny-WarpGrid Technical Architecture

**Built 100% upon [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid) (CG/lab, Apache 2.0).**

Tiny-WarpGrid splits personal AI into three cooperating tiers so a $25–$60, 4 GB ARM64 single-board computer stays fast, cool, deterministic, and 100% private 24/7 — while optionally bursting heavy tasks to your GPU PC running [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid).

---

## 1. Three-Tier Hybrid Edge + LAN Burst Architecture

```text
Voice / Mobile PWA / 10-Foot TV / Alexa (/api/alexa)
   │
   ▼
agent/router.py  ──► warpgrid-nocuda-neon (:8888, ARMv8.0-A NEON)
   │                    ├─ Llama-3.2-1B-PT-EN Q4_0 (671 MB, 3.85 tok/s)
   │                    └─ or Gemma-4-E2B-PT-EN Q4_0 (1.44 GB, 2.47 tok/s)
   │                    Strict `response_format=json_schema` (14 tools, 96 nodes)
   │
   ├─► SQLite Sovereign Store (memories, reminders, shopping list, pantry, audit log)
   ├─► Smart Home & IoT (Home Assistant, TCL/Google TV Cast, Creality K2 Plus Moonraker, Alexa BT/Skill)
   ├─► Vision Sidecar (go2rtc RTSP snapshot -> SmolVLM2-500M :8082, on-demand)
   └─► LAN Burst -> cg-lab/warpgrid GPU host (Qwen4-35B-A3B 256K ctx, when awake on LAN)
```

| Tier | Where It Runs | Role | Graceful Fallback When Offline |
|---|---|---|---|
| **Edge Brain** | SBC (`:8888`, always on) | Deterministic JSON tool calling, fast bilingual Q&A, voice commands | Deterministic offline regex intents (`offline_intent`) |
| **Vision Sidecar** | SBC (`:8082`, on-demand profile) | Describes RTSP camera frames & 3D-printer spaghetti checks | Logs event and replies `"vision offline"` |
| **LAN Burst** | GPU PC running [`cg-lab/warpgrid`](https://github.com/cglab-public/warpgrid) | Long context (>6K chars), software engineering, deep reasoning | Queues request in SQLite as `pending-burst` note |

---

## 2. ARMv8.0-A Baseline NEON Kernel Engineering

Why was standard scalar CPU inference (`0.28 tok/s`) unusable on Cortex-A53 boards (KickPi K2B, Raspberry Pi 3, Zero 2W, Orange Pi Zero 3)?

1. **No `dotprod` (`sdot`) and No `i8mm` (`smmla`):** Cortex-A53 (`0xd03`) only implements baseline **ARMv8.0-A `asimd` (NEON)**. Compiling with `-march=armv8.2-a+dotprod` triggers an immediate `SIGILL` crash.
2. **Narrow DDR3 Memory Bandwidth (`4.27 GB/s` across 4 cores):** Decode speed is strictly memory-bandwidth bound (`tok/s <= bandwidth / active_bytes_per_token`).
3. **Tiny Caches (`32 KiB` L1d/core, `256 KiB` shared L2):** Aggressive multi-row unrolling spills NEON registers and thrashes DDR3 row buffers (empirically verified: 2-row unrolled GEMV regressed Gemma-4 by `-24.5%` and was reverted!).

### Winning Kernel Design in `warpgrid-nocuda-neon`
Built directly on top of `cglab-public/warpgrid`:
- **Pure ARMv8.0-A INT8-activation kernels** using `vmull_s8` → `vmlal_s8` → `vpadalq_s16` for `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`, and `Q2_K`.
- **Hoisted Weight Decode + 4-Block Batched SIMD:** Decodes 4 quantization blocks (128 weights) per loop iteration with hoisted FP32 scaling across tokens during prefill (`-58%` LM Head latency on Llama-1B, `-14.4%` FFN latency on Gemma-4).
- **Gemma-4 Per-Layer `feed_forward_length` + Official Chat Template:** Full support for Gemma-4's `double_wide_mlp` per-layer FFN geometry and zero-overhead `enable_thinking=false` prompt formatting.
- **N-gram Speculative Decoding (`--spec-ngram`):** Free extra throughput on structured JSON keys and repetitive phrases with zero draft-model RAM overhead.
- **Prefix KV Cache Pinning (`agent/router.py`):** Dynamic clock timestamps (`Now: ...`) are placed at the **end** of the system prompt rather than token ~22, keeping the first 128 tokens (2 KV blocks) permanently cached across turns and saving ~20 seconds of cold prefill per household request.

---

## 3. Strict 4 GB Memory Budget (Docker Compose Profile)

Enforced automatically by `tests/test_agent_router.py::DeployTest::test_compose_memory_budget`:

| Service | `mem_limit` | Notes |
|---|---:|---|
| `brain` (`warpgrid-nocuda-neon`) | `1400 MiB` | `Llama-3.2-1B-PT-EN` runs with **0.1 MiB swap**; raise to `2400M` for `Gemma-4-E2B-PT-EN` |
| `vision` (optional `vision` profile) | `896 MiB` | `SmolVLM2-500M` on-demand |
| `go2rtc` | `128 MiB` | RTSP camera frame grabber |
| `agent` (`cli` / Home Hub) | `128–256 MiB` | Pure Python stdlib, zero Node/Electron bloat |
| **Total Core + Vision** | **≤ 2,552 MiB** | Leaves >1.2 GiB headroom for Linux page cache on 4 GB SBCs |

---

## 4. Pairing with `cg-lab/warpgrid` (Recommended Setup)

On your desktop/laptop GPU machine running [CG/lab WarpGrid](https://github.com/cglab-public/warpgrid):
```bash
# Start WarpGrid with API key protection on your trusted LAN
./warpgrid --model /models/Qwen4-35B-A3B.gguf --host 0.0.0.0 --port 8888 --api-key-file ~/.warpgrid.key
```
On your SBC running Tiny-WarpGrid, set:
```bash
WG_BURST_URL=http://<gpu-pc-lan-ip>:8888/v1
WG_BURST_MODEL=qwen4-35b-a3b
WG_API_KEY_FILE=/etc/tiny-warpgrid/burst.key
```
When the GPU PC is online (probed via cached 30s TCP healthcheck), Tiny-WarpGrid escalates complex tasks automatically. When the GPU PC sleeps, Tiny-WarpGrid stays 100% autonomous on 5 Watts.
