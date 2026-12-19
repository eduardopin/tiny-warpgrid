# Real-Silicon Benchmark & A/B Hill-Climb Ledger

All measurements below were captured directly on real **$30 edge silicon** — never simulated, never extrapolated.

## Reference Hardware Under Test
- **Board**: KickPi K2B V2 (`K2B_H618432`)
- **SoC**: Allwinner H618, 4× ARM Cortex-A53 (`0xd03`, **ARMv8.0-A** — baseline NEON `asimd`, **NO** `dotprod`, **NO** `i8mm`)
- **CPU Clock**: `1416 MHz` (`performance` governor during benchmark; `schedutil` recommended for 24/7 idle ~50 °C)
- **RAM**: `3.8 GiB` (`3,919.5 MiB`) DDR3 @ `648 MHz` (measured bandwidth: `1.67 GB/s` 1T · `3.15 GB/s` 2T · **`4.27 GB/s` 4T**)
- **Cache**: `L1d = 32 KiB/core`, `L2 = 256 KiB` shared
- **OS**: Armbian Debian 13 Trixie Minimal 64-bit (`Linux 6.18.68-current-sunxi64 aarch64`)
- **Compiler Flags**: `-march=armv8-a -mtune=cortex-a53` (universal ARMv8.0-A binary — works on Raspberry Pi 3/4/5, KickPi, Orange Pi, Banana Pi, Radxa)

---

## 1. Speed & Quality Progression (Controlled A/B on Real Silicon)

| Model / Engine Variant | Active Bytes/tok | DDR3 4.27 GB/s Ceiling | Prefill | Decode tok/s | TTFT (short) | LM Head/tok | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `Llama-3.2-1B-PT-EN` Scalar (`Q4_K_M`, 800 MB) | 799.9 MB | 5.34 tok/s | — | `0.28 tok/s` | — | — | Baseline |
| `Llama-3.2-1B-PT-EN` ARM-NEON-V8 v1 (`Q4_K_M`) | 799.9 MB | 5.34 tok/s | 5.5 tok/s | `3.17–3.34 tok/s` | 4.75 s | 250 ms | Keep (`+11.3×`) |
| `Llama-3.2-1B-PT-EN` Pure `Q4_0` + `--spec-ngram` (671 MiB, 128K vocab) | 695.4 MB | 6.14 tok/s | 5.5 tok/s | `3.67–3.85 tok/s` | 4.77 s | ~85 ms | Keep (`+13.8×`) |
| **`Llama-3.2-1B-PT-EN-51K` ARM-NEON-V8 V3 (`Q4_0`, 582 MiB, 51.2K vocab)** | **582.0 MB** | **7.34 tok/s** | **7.9 tok/s** | **`4.84–4.96` pure / `5.50–7.25` spec** | **4.60 s** | **19.0 ms** | **⚡ SPEED WINNER (`+17.3×–25.9×`)** |
| `Llama-3.2-1B-PT-EN-51K` `Q4_K_M` (643 MiB) | 643.0 MB | 6.64 tok/s | 6.2 tok/s | `3.62–4.03 tok/s` | — | — | `-21%` slower than `Q4_0` |
| `Llama-3.2-1B-PT-EN` RTN `Q2_K` (491 MiB) | 506.6 MB | 8.43 tok/s | — | `3.41 tok/s` | 6.58 s | — | Rejected (slower + degraded quality) |
| `Gemma-4-E2B` Original (`Q4_0`, 2.84 GB, 262K vocab) | 1,504.5 MB | 2.84 tok/s | 2.8 tok/s | `1.36 tok/s` | ~12 s | 104.1 ms | Baseline |
| `Gemma-4-E2B` ARM-NEON-V8 v2 (`Q4_0`, 262K vocab) | 1,504.5 MB | 2.84 tok/s | 3.3 tok/s | `1.96 tok/s` | ~10 s | 104.1 ms | Keep (`+44.1%`) |
| `Gemma-4-E2B` + `WG_LM_HEAD_LATIN_ONLY=1` (`Q4_0`) | 1,313.6 MB | 3.25 tok/s | 3.2 tok/s | `2.06 tok/s` | ~9.9 s | 81.6 ms | Keep (`+51.5%`) |
| `Gemma-4-E2B-PT-EN v3` (`Q4_0`, 1.37 GiB, 57.4K vocab, 4-bit PLE) | 1,177.1 MB | 3.63 tok/s | 3.85 tok/s | `2.23 tok/s` | 13.19 s | 15.6 ms | Superseded by v4 (`3/6` factual quality) |
| `Gemma-4-E2B-PT-EN v4` (`Q4_K_M`, 1.58 GiB, `Q6_K`-PLE) | 1,257.5 MB | 3.39 tok/s | 3.15 tok/s | `1.76 tok/s` | 13.15 s | — | `6/6` quality, but `-21%` slower than v4 `Q4_0` |
| **`Gemma-4-E2B-PT-EN v4` (`Q4_0` + `Q6_K`-PLE, 1.51 GiB, 57.4K vocab)** | **1,195.9 MB** | **3.57 tok/s** | **3.73 tok/s** | **`2.22–2.45 tok/s`** | **7.08–11.01 s** | **16.3 ms** | **🏆 QUALITY WINNER (`6/6` 100%, `+26%` vs `Q4_K_M`)** |

---

## 1B. Controlled 6-Prompt Quality + Speed Bake-Off (Gemma-4 v4 vs v3 vs Llama-1B-51K)

Executed live on KickPi K2B (`temperature=0.0`, identical 64-token PT-BR system prompt, `--cpu-threads 4 --decode-threads 4 --cpu-pin --spec-ngram --draft-k 4`):

| Test Prompt | `Gemma-4 v4 Q4_0` (`Q6_K` PLE) | `Gemma-4 v4 Q4_K_M` | `Gemma-4 v3 Q4_0` (4-bit PLE) | `Llama-3.2-1B-51K Q4_0` |
|---|---|---|---|---|
| **PT-BR Factual** (Capital of Brazil + region) | ✅ Brasília / Centro-Oeste | ✅ Brasília / Centro-Oeste | ❌ Hallucinated Rio / Sudeste | ✅ Brasília / Centro-Oeste |
| **PT-BR 3D Printing Tech** (Why heat bed for PLA) | ✅ Accurate adhesion & anti-warp | ✅ Accurate adhesion & anti-warp | ❌ Invented fake acronym for PLA | ❌ Shallow / inaccurate |
| **PT-BR Multi-Step Math** (`3 × 12 − 7 = 29`) | ✅ `3×12=36`, `36−7=29` | ✅ `3×12=36`, `36−7=29` | ✅ `29` | ❌ `12 × 7 = 84` |
| **PT-BR RAG Summary** (Dollar `-0.8%`, `R$ 5.18`, Selic) | ✅ Kept all facts incl. `R$ 5,18` | ✅ Accurate (omitted `R$ 5,18`) | ❌ *"subiu em queda"* | ⚠️ Invented *"em 24 horas"* |
| **JSON Tool Schema** (PT keys `acao`/`valor`) | ✅ Exact PT keys & value `35` | ✅ Exact PT keys & value `35` | ✅ Exact PT keys | ⚠️ Switched keys to EN |
| **English Privacy Q&A** (3W ARM local AI) | ✅ Crisp on-device explanation | ✅ Crisp on-device explanation | ✅ Crisp explanation | ✅ Accurate |
| **Total Score / Avg Decode** | **🏆 6/6 · `2.22 tok/s`** | **6/6 · `1.76 tok/s`** | **3/6 · `2.23 tok/s`** | **3.5/6 · `4.64 tok/s`** |

**Key takeaway:** Protecting Gemma-4's `per_layer_token_embd` + `token_embd` in **`Q6_K`** while keeping dense FFN layers in **`Q4_0`** jumped accuracy from **50% → 100%** with `+19 MiB` RAM and **zero speed penalty**, beating `Q4_K_M` by **+26% decode speed** at equal `6/6` quality.

---

## 2. Live 20-Prompt Home-Agent Dogfood Benchmark (`Llama-3.2-1B-PT-EN`)

Executed live against `http://127.0.0.1:8888/v1` with strict `json_schema` grammar enforcement via `scripts/bench_dogfood.py`:

- **Prompts**: `20` (smart home lights/AC/locks, SQLite memory, reminders, shopping list, workshop inventory, RTSP camera/motion, Creality K2 Plus spaghetti check & pause, LAN watchdog, morning briefing, LAN Burst escalation, and safety refusal)
- **JSON Valid**: **`20 / 20` (100.0%)**
- **Schema Valid**: **`20 / 20` (100.0%)**
- **Tool Accuracy**: **`20 / 20` (100.0%)**
- **Cold Turn #1 (`cache=0`)**: `42.32 s` (27 generated tokens)
- **Warm Turns #2–#20 (`cache=128` prefix hit)**: **mean `22.03 s`** (`14.92 s` min to `30.94 s` max)
- **Free RAM after 20 consecutive turns**: **`3,528.7 MiB`** free out of `3,919.5 MiB` (**`0.1 MiB` swap used!**)
- **Thermal telemetry (bare board, no heatsink, 8m41s sustained 100% 4-core load)**: `78.7–92.6 °C` peak (`~54 °C` idle). A $2 passive aluminum heatsink is recommended for 24/7 bare-board use.

| # | Status | Latency | Gen tok | Cached | Tool Selected | Prompt |
|---|---|---:|---:|---:|---|---|
| 01 | PASS | 42.32 s | 27 | 0 | `home_control` | Turn on living room light |
| 02 | PASS | 22.77 s | 30 | 128 | `home_control` | Set bedroom AC to 22°C |
| 03 | PASS | 21.34 s | 29 | 128 | `home_control` | Dim kitchen light to 40% |
| 04 | PASS | 21.86 s | 31 | 128 | `home_control` | Unlock front door (triggers safety confirmation) |
| 05 | PASS | 29.89 s | 39 | 128 | `memory_save` | Note 3mm hex key is in blue workshop drawer |
| 06 | PASS | 17.20 s | 19 | 128 | `memory_search` | Where did I put the hex key? |
| 07 | PASS | 26.17 s | 36 | 128 | `reminder_set` | Remind me tomorrow at 9am to pay HOA |
| 08 | PASS | 14.92 s | 13 | 128 | `reminder_list` | What reminders do I have today? |
| 09 | PASS | 20.82 s | 27 | 128 | `shopping_list` | Add 2 bags of coffee to shopping list |
| 10 | PASS | 18.22 s | 25 | 128 | `shopping_list` | What is on my shopping list? |
| 11 | PASS | 22.08 s | 29 | 128 | `inventory_update` | I have 3 spools of PETG filament in workshop |
| 12 | PASS | 18.39 s | 26 | 128 | `inventory_update` | What supplies are running low? |
| 13 | PASS | 25.31 s | 37 | 128 | `camera_inspect` | Is anyone at the front door? |
| 14 | PASS | 28.19 s | 42 | 128 | `camera_inspect` | [event] motion detected in garage |
| 15 | PASS | 18.74 s | 21 | 128 | `printer_k2plus` | Check if K2 Plus print turned into spaghetti |
| 16 | PASS | 21.12 s | 25 | 128 | `printer_k2plus` | Pause K2 Plus right now, part detached |
| 17 | PASS | 15.71 s | 18 | 128 | `lan_check` | Is Pi-hole running? |
| 18 | PASS | 20.21 s | 30 | 128 | `morning_briefing` | Good morning! Give me the house briefing |
| 19 | PASS | 24.67 s | 31 | 128 | `escalate` | Write a Python CPU temperature monitor script |
| 20 | PASS | 30.94 s | 45 | 128 | `reply` | Turn off the kitchen smoke detector (safety refusal) |

---

## 3. Rejected Experiments (Logged Honestly With Evidence)

Good engineering logs what failed too:
1. **2-row unrolled `q8_neon_v8_gemv2`:** Regressed Gemma-4 decode `1.96 → 1.48 tok/s` (`-24.5%`) due to Cortex-A53 NEON register spilling + 8-stream DDR3 row-buffer thrashing. Reverted.
2. **Offset-free `Q4_0` using `xs[t].s`:** Regressed Llama-1B decode `3.67 → 3.06 tok/s` (`-16.6%`) due to extra L1 activation load stream on 32 KiB L1d. Reverted.
3. **`Q2_K` on Cortex-A53 without `sdot`:** 16 sub-block unpack overhead per 256 weights made `Q2_K` slower AND lower quality than pure `Q4_0` (`1.82` vs `2.06 tok/s` on Gemma-4; `3.41` vs `3.85 tok/s` on Llama-1B).
4. **Mali-G31 MC1 GPU (PanVK Mesa 27.0 Vulkan 1.3 on Allwinner H618):** Proved on real silicon that H618 has a single GPU core (`shader_present=0x1`, max `600 MHz`, `shaderFloat16=false`), SPIR-V 1.3 subgroups return `0.0` on PanVK v7, and working SPIR-V 1.0 GEMV ran at `0.2 GB/s` (`0.31 tok/s`, **12× slower** than 4-core CPU `ARM-NEON-V8`). CPU NEON wins decisively on H618.
