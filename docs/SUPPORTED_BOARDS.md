# Supported Single-Board Computers (SBCs)

Tiny-WarpGrid's prebuilt `warpgrid-nocuda-neon-linux-arm64` binary is compiled with **`-march=armv8-a -mtune=cortex-a53`** (baseline ARMv8.0-A NEON, zero `dotprod`/`i8mm` dependencies). That guarantees **zero `SIGILL` crashes** across virtually every 64-bit ARM board ever shipped — from $20 Cortex-A53 boards up to flagship RK3588 / Raspberry Pi 5 boards.

| Board | SoC & Architecture | RAM | Recommended Model | Status / Notes |
|---|---|---:|---|---|
| **KickPi K2B (V1 / V2)** | Allwinner H618 (4× Cortex-A53, ARMv8.0) | 4 GB | `Llama-3.2-1B-PT-EN` (`3.85 tok/s`) or `Gemma-4-E2B-PT-EN` (`2.47 tok/s`) | ✅ **Reference board** — verified silicon benchmarks + Armbian Trixie image in `v0.1.0` |
| **Raspberry Pi 5** | Broadcom BCM2712 (4× Cortex-A76, LPDDR4X) | 4–8 GB | `Gemma-4-E2B-PT-EN` or `Llama-3.2-1B-PT-EN` | ✅ Compatible via `install.sh` (can also build natively with `-mcpu=cortex-a76` for even faster decode!) |
| **Raspberry Pi 4B / CM4** | Broadcom BCM2711 (4× Cortex-A72, LPDDR4) | 2–8 GB | `Llama-3.2-1B-PT-EN` (2–4 GB) / `Gemma-4-E2B-PT-EN` (4–8 GB) | ✅ Compatible via `install.sh` |
| **Raspberry Pi 3B+ / Zero 2W** | BCM2837 / RP3A0 (4× Cortex-A53, ARMv8.0) | 512 MB–1 GB | Use 64-bit Raspberry Pi OS + zram; Hub-only or LAN Burst thin client | ⚠️ Hub + `cg-lab/warpgrid` LAN Burst mode recommended on ≤1 GB RAM |
| **Orange Pi Zero 3 / 3B** | Allwinner H618 / RK3566 | 2–8 GB | `Llama-3.2-1B-PT-EN` / `Gemma-4-E2B-PT-EN` | ✅ Same H618 silicon as KickPi K2B! |
| **Orange Pi 5 / 5 Plus** | Rockchip RK3588 (4× A76 + 4× A55, LPDDR4X) | 4–16 GB | `Gemma-4-E2B-PT-EN` + Vision Sidecar | ✅ Compatible via `install.sh` |
| **Banana Pi M4 Zero / M5 / M7** | Allwinner H618 / Amlogic S905X3 / RK3588 | 2–16 GB | `Llama-3.2-1B-PT-EN` / `Gemma-4-E2B-PT-EN` | ✅ Compatible via `install.sh` |
| **Radxa Zero 3 / Rock 4 / Rock 5B** | RK3566 / RK3399 / RK3588 | 2–16 GB | `Llama-3.2-1B-PT-EN` / `Gemma-4-E2B-PT-EN` | ✅ Compatible via `install.sh` |

## Native High-End ARMv8.2+ Build (Optional Speed Boost for Pi 5 / RK3588)

If you have a **Raspberry Pi 5 (Cortex-A76)** or **RK3588** board with `dotprod` / `i8mm` instructions, you can build an even faster native binary from upstream [`cglab-public/warpgrid`](https://github.com/cglab-public/warpgrid):

```bash
git clone https://github.com/cglab-public/warpgrid.git
make -C warpgrid NO_CUDA=1 NOCUDA_SIMD_FLAGS="-mcpu=native" warpgrid-nocuda
```
