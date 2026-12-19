# Third-Party Licenses & Attribution

Tiny-WarpGrid combines original noncommercial-licensed software with open-source
upstream components. Each component retains its own license terms:

| Component | Upstream / Author | License | Scope in Tiny-WarpGrid |
|---|---|---|---|
| **Tiny-WarpGrid** (Home Hub PWA, 10-foot TV UI, Agent Router, Integrations, Installer, SD Flasher, Kaggle Distillation/Pruning Pipeline, Docs) | Eduardo Pin (`eduardopin/tiny-warpgrid`) | **PolyForm Noncommercial 1.0.0** (Commercial Rights Reserved) | This repository |
| **WarpGrid Engine** (`warpgrid-nocuda-neon` ARM64 binary & C++20 inference core) | **CG/lab** (`cglab-public/warpgrid`) | **Apache License 2.0** | Upstream inference engine & ARMv8.0-A NEON kernel build |
| **Llama-3.2-1B-PT-EN-edge-Q4_0.gguf** | Derived from Meta Llama 3.2 1B Instruct | **Llama 3.2 Community License** | GitHub Release asset |
| **gemma-4-E2B-PT-EN-Q4_0.gguf** | Derived from Google Gemma 4 E2B IT | **Gemma Terms of Use** | GitHub Release asset |
| **Armbian Minimal OS Image** | Armbian Project / Debian | **GPL-2.0 / DFSG** | GitHub Release asset (stock unmodified minimal image) |

## Upstream WarpGrid (Apache License 2.0)

Full credit for the WarpGrid inference engine goes to **CG/lab**:
- Repository: <https://github.com/cglab-public/warpgrid>
- License: <https://www.apache.org/licenses/LICENSE-2.0>

Modifications built for Tiny-WarpGrid's ARM64 binary (`warpgrid-nocuda-neon`) on
top of `cglab-public/warpgrid`:
- ARMv8.0-A baseline NEON Q8/Q4_0/Q4_K/Q6_K/Q2_K kernels (`vmull_s8`/`vmlal_s8`/`vpadalq_s16`) requiring zero `dotprod`/`i8mm` extensions (safe on Cortex-A53 / Raspberry Pi 3 / KickPi K2B);
- Hoisted weight decode + 4-block batched SIMD micro-kernels;
- Gemma-4 per-layer `feed_forward_length` support & official `enable_thinking=false` chat template alignment;
- Optional `WG_LM_HEAD_LATIN_ONLY=1` filter for bilingual edge decode acceleration.

You may obtain the Apache-2.0 licensed WarpGrid engine source directly from
[cglab-public/warpgrid](https://github.com/cglab-public/warpgrid).
