# Tiny-WarpGrid Model Zoo

We created and benchmarked two specialized, edge-ready GGUF models tailored specifically for 2–4 GB ARM64 single-board computers running **Tiny-WarpGrid** (`warpgrid-nocuda-neon`).

Both models are hosted directly in **[GitHub Release `v0.1.0`](https://github.com/eduardopin/tiny-warpgrid/releases/tag/v0.1.0)** and auto-downloaded by `deploy/install.sh`.

---

## 1. `Llama-3.2-1B-PT-EN-edge-Q4_0.gguf` (671 MB) — **Speed & Tool-Calling Champion**

- **Base model:** Meta Llama 3.2 1B Instruct (built with Meta Llama 3.2)
- **Training method:** 5-epoch QLoRA SFT (`r=16` on `q/k/v/o/gate/up/down`, assistant-token-only loss) on our 1,823-row diverse bilingual PT-BR + EN agentic dataset (`training/kaggle/data/train_pt_en_v2.jsonl`), merged in FP16 and quantized to pure **`Q4_0`** to unlock the fastest ARMv8.0-A NEON path.
- **Validation metrics (raw unguided model on 180-row held-out eval):**
  - `eval_loss`: `0.0448`
  - `json_valid`: `100.0%`
  - `tool_accuracy`: `98.3%` (`100.0%` — `20/20` — live on K2B with WarpGrid `json_schema` grammar!)
- **Real KickPi K2B performance:** **`3.67–3.85 tok/s`** decode · `5.5 tok/s` prefill · `~85 ms` LM Head · **`3.5 GiB` RAM still free** on a 4 GB board!
- **Best for:** Always-on smart home router, voice assistant, 2 GB & 4 GB boards, instant JSON tool dispatch.
- **Download:** [`Llama-3.2-1B-PT-EN-edge-Q4_0.gguf`](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/Llama-3.2-1B-PT-EN-edge-Q4_0.gguf)

---

## 2. `gemma-4-E2B-PT-EN-Q4_0.gguf` (1.44 GB) — **Vocab-Pruned Bilingual Reasoning Champion**

- **Base model:** Google Gemma 4 E2B IT (subject to Gemma Terms of Use)
- **Innovation — BPE-Closure-Safe Vocabulary Pruning (`training/kaggle/prune_gemma4_pt_en.py`):**
  - Original Gemma 4 ships a massive **262,144-token** multilingual vocabulary (`2.84 GB` in `Q4_0`).
  - Our pruning script computes a BPE-closure-safe Portuguese + English keep-list of **58,880 tokens** (`-77.5%` vocabulary), slicing **both** `model.language_model.embed_tokens.weight` (tied LM head) **and** `model.language_model.embed_tokens_per_layer.weight` (PLE table), followed by lightweight PT-BR/EN LoRA recovery on free Kaggle T4 GPUs (~9 minutes total!).
- **Measured Before vs. After (Real KickPi K2B Silicon):**
  - **Disk / RAM footprint:** `2.84 GB` → **`1.44 GB`** (**`-50%`**!)
  - **LM Head latency per token:** `104.1 ms` → **`15.6 ms`** (**`-85%`**!)
  - **Decode throughput:** `1.36 tok/s` → **`2.31–2.47 tok/s`** (**`+81.6%`**!)
- **Best for:** Rich bilingual chat, summaries, general knowledge, Alexa Q&A, and 4 GB+ boards (Raspberry Pi 4/5, KickPi K2B, Orange Pi 5, Radxa Rock).
- **Download:** [`gemma-4-E2B-PT-EN-Q4_0.gguf`](https://github.com/eduardopin/tiny-warpgrid/releases/download/v0.1.0/gemma-4-E2B-PT-EN-Q4_0.gguf)

---

## Reproducing or Adapting for Your Own Language (ES, FR, DE, IT...)

Every training, dataset-generation, and vocabulary-pruning script is included in [`training/kaggle/`](../training/kaggle/). Change `PT_ACCENT_CHARS` and the seed dataset to generate a custom 58K-vocab Gemma-4 or distilled Llama-3.2 model for your own language on free Kaggle T4 GPUs in under 15 minutes!
