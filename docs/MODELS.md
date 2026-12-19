# Tiny-WarpGrid Model Zoo

We created and benchmarked two specialized, edge-ready GGUF models tailored specifically for 2–4 GB ARM64 single-board computers running **Tiny-WarpGrid** (`warpgrid-nocuda-neon`).

Both models are hosted directly in **[GitHub Release `v0.1.0`](https://github.com/eduardopin/tiny-warpgrid/releases/tag/v0.1.0)** and auto-downloaded by `deploy/install.sh`.

---

## 1. `Llama-3.2-1B-PT-EN-48K-Q4_0.gguf` (582 MiB · 51,264 vocab) — **Speed & Tool-Calling Champion**

- **Base model:** Meta Llama 3.2 1B Instruct (built with Meta Llama 3.2)
- **Training & pruning method:** 5-epoch QLoRA SFT (`r=16`, assistant-token-only loss) on our 1,823-row bilingual PT-BR + EN agentic dataset (`training/kaggle/data/train_pt_en_v2.jsonl`), merged in FP16, then vocabulary-pruned (`128,256 → 51,264` tokens, `-60.03%`, preserving 100% of 2,067 Portuguese accented tokens using 3,000 PT-BR Wikipedia articles) and quantized to pure **`Q4_0`**.
- **Validation metrics:** `json_valid=100%`, `tool_accuracy=100%` (raw & live `20/20` on K2B with WarpGrid `json_schema` grammar).
- **Real KickPi K2B performance (`ARM-NEON-V8 V3`):** **`4.84–4.96 tok/s`** pure decode / **`5.50–7.25 tok/s`** with `--spec-ngram --draft-k 4` · **`7.9 tok/s`** prefill · `19.0 ms` LM Head · **`639 MiB` RSS** (`3.3+ GiB` RAM still free on a 4 GB board!).
- **Best for:** Always-on smart home router, ultra-fast voice commands, 2 GB & 4 GB boards, instant JSON tool dispatch.

---

## 2. `gemma-4-E2B-PT-EN-v4-Q4_0.gguf` (1.51 GiB · 57,408 vocab · `Q6_K`-PLE) — **Bilingual Reasoning Champion**

- **Base model:** Google Gemma 4 E2B IT (subject to Gemma Terms of Use)
- **Innovation — BPE-Closure-Safe Vocab Pruning + `Q6_K`-Protected PLE (`training/kaggle/prune_gemma4_pt_en.py`):**
  - Original Gemma 4 ships a massive **262,144-token** multilingual vocabulary (`2.84 GB` in `Q4_0`).
  - Our Kaggle v4 pipeline slices **both** `embed_tokens` **and** `embed_tokens_per_layer` down to **57,408 PT-BR + EN tokens** (`-78.1%` vocab, 3,000 PT-BR Wikipedia docs + 5,667 accented tokens) AND **keeps `token_embd` + `per_layer_token_embd` in `Q6_K`** while quantizing dense FFN layers to fast `Q4_0` (`5.06 BPW`).
- **Measured Before vs. After (Real KickPi K2B Silicon):**
  - **Accuracy on 6-prompt K2B bake-off (PT-BR factual, 3D tech, multi-step math, RAG summary, PT JSON, EN privacy):** `3/6 (50%)` in naive 4-bit PLE (`v3`) → **`6/6 (100%)`** in **`v4 Q4_0` (`Q6_K`-PLE)**!
  - **Disk / RAM footprint:** `2.84 GB` → **`1.51 GiB`** (`1,196 MiB` RSS, **`-47%`**)
  - **Decode / Prefill throughput:** **`2.22–2.45 tok/s`** decode · **`3.73 tok/s`** prefill (**`+26%` faster** than `v4 Q4_K_M` at identical `6/6` quality!)
- **Best for:** Rich bilingual chat, math/reasoning, live Web RAG summaries, Alexa Q&A, and 4 GB+ boards (KickPi K2B, Raspberry Pi 4/5, Orange Pi 5, Radxa Rock).

---

## Reproducing or Adapting for Your Own Language (ES, FR, DE, IT...)

Every training, dataset-generation, and vocabulary-pruning script is included in [`training/kaggle/`](../training/kaggle/). Change `PT_ACCENT_CHARS` and the seed dataset to generate a custom 58K-vocab Gemma-4 or distilled Llama-3.2 model for your own language on free Kaggle T4 GPUs in under 15 minutes!
