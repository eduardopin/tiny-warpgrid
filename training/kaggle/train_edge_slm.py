#!/usr/bin/env python3
"""QLoRA SFT do aluno Tier-1 (Llama-3.2-1B-Instruct) no dataset PT-BR+EN do WarpGrid Edge -> GGUF Q4_K_M.

Designed for free Kaggle T4 x2 GPUs (15 GB each = 30 GB VRAM; T4 uses fp16).

Etapas (--stage):
  train   QLoRA nf4 + LoRA r=16 em q/k/v/o/gate/up/down; perda so nos tokens do assistant (a chamada JSON).
          2 GPUs: `torchrun --nproc_per_node=2 train_edge_slm.py --stage train ...` (DDP, um processo por T4).
  merge   recarrega a base em fp16, aplica o adapter, merge_and_unload, salva HF + tokenizer.
  eval    gera (greedy) no split de avaliacao: JSON valido, schema valido, acerto da ferramenta, match exato.
  gguf    llama.cpp convert_hf_to_gguf.py (f16) -> llama-quantize Q4_K_M -> confere compatibilidade com warpgrid-nocuda
          (arquitetura 'llama', tokenizer 'gpt2', tipos de tensor em F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K).
  all     train -> merge -> eval -> gguf (num processo so; use torchrun so no train).
  --dry-run  confere dados e plano sem importar torch (roda em qualquer maquina).

Base padrao: unsloth/Llama-3.2-1B-Instruct (espelho sem gate). Para meta-llama/Llama-3.2-1B-Instruct, defina o
segredo HF_TOKEN no Kaggle (Add-ons > Secrets); o token nunca e impresso.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARPGRID_GGUF_TYPES = {"F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q4_K", "Q5_K", "Q6_K"}
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def find_data(data_dir: Path) -> tuple[Path, Path | None]:
    train = sorted(p for p in data_dir.rglob("*.jsonl") if not p.stem.endswith("_eval"))
    evals = sorted(p for p in data_dir.rglob("*_eval.jsonl"))
    if not train:
        raise FileNotFoundError(f"nenhum *.jsonl de treino em {data_dir}")
    # prefere o maior arquivo de treino (destilado > seed)
    train.sort(key=lambda p: p.stat().st_size, reverse=True)
    ev = None
    if evals:
        match = [e for e in evals if e.stem == train[0].stem + "_eval"]
        ev = match[0] if match else evals[0]
    return train[0], ev


def load_rows(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            msgs = r.get("messages")
            if not (isinstance(msgs, list) and len(msgs) >= 2 and msgs[-1]["role"] == "assistant"):
                raise ValueError(f"{path}:{i}: precisa de 'messages' terminando no assistant")
            json.loads(msgs[-1]["content"])  # o alvo e sempre JSON
            rows.append(r)
    return rows


def split_rows(train_path: Path, eval_path: Path | None, eval_frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    train = load_rows(train_path)
    if eval_path is not None:
        return train, load_rows(eval_path)
    rng = random.Random(seed)
    rng.shuffle(train)
    n = max(1, int(len(train) * eval_frac))
    return train[n:], train[:n]


def _schema_validator():
    """Usa o validador do runtime (agent/router.py) se vier junto no dataset; senao so checa JSON."""
    for cand in (HERE, HERE.parent.parent / "agent", HERE / "agent"):
        if (cand / "router.py").exists() and (cand / "tools_schema.json").exists():
            sys.path.insert(0, str(cand))
            import router  # type: ignore
            schema = router.load_schema(cand / "tools_schema.json")
            return lambda obj: router.validate(obj, schema)
    return None


# ------------------------------------------------------------------------------------------------------------------
def tokenize_rows(rows: list[dict], tok, max_len: int) -> list[dict]:
    feats = []
    for r in rows:
        msgs = r["messages"]
        prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if hasattr(prompt_ids, "input_ids"):  # versoes novas podem devolver BatchEncoding
            prompt_ids, full_ids = prompt_ids["input_ids"], full_ids["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("chat template nao e prefixo-estavel; ajuste o template")
        full_ids = full_ids[:max_len]
        labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
        if all(x == -100 for x in labels):
            continue
        feats.append({"input_ids": full_ids, "labels": labels[:len(full_ids)], "attention_mask": [1] * len(full_ids)})
    return feats


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "labels": [], "attention_mask": []}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:  # Kaggle Secrets (nunca impresso)
        from kaggle_secrets import UserSecretsClient  # type: ignore
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def stage_train(a, train_rows, eval_rows) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    token = hf_token()
    tok = AutoTokenizer.from_pretrained(a.base_model, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.base_model, quantization_config=bnb, torch_dtype=torch.float16,
                                                 device_map={"": local_rank}, token=token)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    if local_rank == 0:
        model.print_trainable_parameters()
    tr = tokenize_rows(train_rows, tok, a.max_len)
    ev = tokenize_rows(eval_rows, tok, a.max_len)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    steps_per_epoch = max(1, len(tr) // max(1, a.batch * a.grad_accum * world_size))
    warmup_steps = max(1, int(round(steps_per_epoch * a.epochs * 0.05)))
    args = TrainingArguments(
        output_dir=str(Path(a.out) / "checkpoints"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        lr_scheduler_type="cosine", warmup_steps=warmup_steps, weight_decay=0.0, fp16=True, bf16=False,
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        gradient_checkpointing=True, ddp_find_unused_parameters=False, report_to="none", seed=a.seed,
        dataloader_num_workers=2, remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=ev, data_collator=Collator(tok.pad_token_id))
    trainer.train()
    metrics = trainer.evaluate()
    if trainer.is_world_process_zero():
        adapter = Path(a.out) / "adapter"
        trainer.model.save_pretrained(adapter)
        tok.save_pretrained(adapter)
        (Path(a.out) / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
        print(json.dumps({"adapter": str(adapter), **metrics}))


def stage_merge(a) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = hf_token()
    adapter = Path(a.out) / "adapter"
    base = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.float16, token=token,
                                                device_map={"": 0} if torch.cuda.is_available() else None)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    dst = Path(a.out) / "merged"
    merged.save_pretrained(dst, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter).save_pretrained(dst)
    print(json.dumps({"merged": str(dst)}))
    return dst


def stage_eval(a, eval_rows) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src = Path(a.out) / "merged"
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float16,
                                                 device_map={"": 0} if torch.cuda.is_available() else None).eval()
    check = _schema_validator()
    n = json_ok = schema_ok = tool_ok = exact = 0
    for r in eval_rows[: a.eval_max]:
        msgs, gold = r["messages"][:-1], json.loads(r["messages"][-1]["content"])
        encoded = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = (encoded["input_ids"] if hasattr(encoded, "input_ids") else encoded).to(model.device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        n += 1
        try:
            pred = json.loads(text)
            json_ok += 1
        except json.JSONDecodeError:
            continue
        if check is not None:
            try:
                check(pred)
                schema_ok += 1
            except Exception:
                pass
        tool_ok += int(isinstance(pred, dict) and pred.get("tool") == gold["tool"])
        exact += int(pred == gold)
    m = {"n": n, "json_valid": json_ok / max(n, 1), "schema_valid": (schema_ok / max(n, 1)) if check else None,
         "tool_accuracy": tool_ok / max(n, 1), "exact_match": exact / max(n, 1),
         "note": "em producao a gramatica json_schema do warpgrid-nocuda garante schema_valid=1.0; aqui medimos o modelo cru"}
    (Path(a.out) / "eval_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m))
    return m


def stage_gguf(a) -> Path:
    merged = Path(a.out) / "merged"
    work = Path(a.llama_cpp_dir)
    if not (work / "convert_hf_to_gguf.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(work)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(work / "requirements" / "requirements-convert_hf_to_gguf.txt")],
                   check=False)
    f16 = Path(a.out) / f"{a.gguf_name}-F16.gguf"
    q4 = Path(a.out) / f"{a.gguf_name}-Q4_K_M.gguf"
    subprocess.run([sys.executable, str(work / "convert_hf_to_gguf.py"), str(merged), "--outtype", "f16", "--outfile", str(f16)], check=True)
    quant = shutil.which("llama-quantize") or str(work / "build" / "bin" / "llama-quantize")
    if not Path(quant).exists():
        subprocess.run(["cmake", "-S", str(work), "-B", str(work / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF",
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", str(work / "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 2)], check=True)
    subprocess.run([quant, str(f16), str(q4), "Q4_K_M"], check=True)
    report = check_gguf_compat(q4)
    (Path(a.out) / "gguf_compat.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    if not report["compatible"]:
        raise SystemExit("GGUF incompativel com warpgrid-nocuda: " + json.dumps(report))
    if not a.keep_f16:
        f16.unlink(missing_ok=True)
    if a.cleanup_workdir:
        for d in (merged, Path(a.out) / "checkpoints", work):
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
    return q4


def check_gguf_compat(path: Path) -> dict:
    from gguf import GGUFReader  # pacote 'gguf' do llama.cpp

    r = GGUFReader(str(path))

    def field_str(name: str) -> str | None:
        f = r.fields.get(name)
        if f is None:
            return None
        return bytes(f.parts[f.data[0]]).decode("utf-8", "replace")

    types = sorted({t.tensor_type.name for t in r.tensors})
    arch, tokm = field_str("general.architecture"), field_str("tokenizer.ggml.model")
    bad = [t for t in types if t not in WARPGRID_GGUF_TYPES]
    return {"file": str(path), "size_mib": round(path.stat().st_size / 2**20, 1), "architecture": arch,
            "tokenizer_model": tokm, "tensor_types": types, "unsupported_types": bad,
            "compatible": arch == "llama" and tokm == "gpt2" and not bad}


# ------------------------------------------------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["train", "merge", "eval", "gguf", "all"], default="all")
    ap.add_argument("--base-model", default="unsloth/Llama-3.2-1B-Instruct")
    ap.add_argument("--data-dir", default="/kaggle/input/warpgrid-edge-pt-en")
    ap.add_argument("--out", default="/kaggle/working/edge-slm")
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--eval-max", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--llama-cpp-dir", default="/kaggle/working/llama.cpp")
    ap.add_argument("--gguf-name", default="Llama-3.2-1B-PT-EN-warpgrid-edge")
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--cleanup-workdir", action="store_true", default=True,
                    help="remove merged/, checkpoints/ e llama.cpp apos GGUF validado para download rapido")
    ap.add_argument("--no-cleanup-workdir", dest="cleanup_workdir", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    train_path, eval_path = find_data(Path(a.data_dir))
    train_rows, eval_rows = split_rows(train_path, eval_path, a.eval_frac, a.seed)
    plan = {"base_model": a.base_model, "train_file": str(train_path), "eval_file": str(eval_path) if eval_path else "split",
            "train_rows": len(train_rows), "eval_rows": len(eval_rows), "stage": a.stage, "out": a.out,
            "qlora": {"quant": "nf4+double", "compute": "fp16 (T4)", "r": a.lora_r, "alpha": a.lora_alpha, "targets": LORA_TARGETS},
            "export": f"{a.gguf_name}-Q4_K_M.gguf", "schema_validator": _schema_validator() is not None}
    print(json.dumps(plan, indent=2))
    if a.dry_run:
        return 0
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.stage in ("train", "all"):
        stage_train(a, train_rows, eval_rows)
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            return 0  # em DDP, merge/eval/gguf rodam depois num processo so
    if a.stage in ("merge", "all"):
        stage_merge(a)
    if a.stage in ("eval", "all"):
        stage_eval(a, eval_rows)
    if a.stage in ("gguf", "all"):
        stage_gguf(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
