# Edge Model Distillation & Vocabulary Pruning Pipeline (Free Kaggle T4 GPUs)

This folder contains the exact reproducible pipeline used to create Tiny-WarpGrid's custom GGUF models on free Kaggle T4 x2 GPUs (no expensive cloud GPU bills!):

| File | Purpose |
|---|---|
| `kaggle/generate_pt_en_dataset.py` | Generates / distills bilingual PT-BR + EN tool-calling training data from a teacher model (e.g., `cg-lab/warpgrid` running `Qwen4-35B-A3B`) |
| `kaggle/train_edge_slm.py` | 5-epoch QLoRA SFT (`r=16`) on `Llama-3.2-1B-Instruct`, FP16 merge, greedy JSON-schema evaluation & GGUF export |
| `kaggle/train_edge_slm_kaggle.ipynb` | Ready-to-run Kaggle notebook wrapper |
| `kaggle/prune_gemma4_pt_en.py` | BPE-closure-safe vocabulary pruner (`262,144 → 58,880` PT-BR + EN tokens) slicing both `embed_tokens` and `embed_tokens_per_layer`, cutting `Gemma-4-E2B` by **-50% RAM/disk** and **-85% LM Head latency** |
| `kaggle/prune_llama_pt_en.py` | Experimental 32K–48K vocabulary pruner for `Llama-3.2-1B` |
| `kaggle/prune_qwen4_pt_en.py` | MoE expert + PLE size calculator & pruning planner for future Tier-2 edge MoE models |
| `kaggle/data/*.jsonl` | Seed + v2 diverse PT-BR/EN training (`1,823` rows) and evaluation (`180` rows) datasets |

## Quick Local Dry-Run (No GPU Required)
```bash
python3 training/kaggle/train_edge_slm.py --dry-run --train training/kaggle/data/train_pt_en_v2.jsonl --eval training/kaggle/data/train_pt_en_v2_eval.jsonl
```
