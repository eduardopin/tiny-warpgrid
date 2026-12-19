#!/usr/bin/env python3
"""Tier-2: poda do Qwen4-35B-A3B para PT-BR+EN (stdlib only, streaming tensor a tensor, camada a camada).

O que faz:
  1. PLE wipe      remove os tensores `.ple.` e zera `ple_layer_ids`.
  2. Vocab prune   248.320 -> <=48.000 linhas de embed_tokens e lm_head (lista de ids em --keep-vocab).
  3. REAP          256 -> 64/48/32 experts por camada, pelos scores de --expert-scores; recorta as linhas do gate.
  4. top-k         opcional 8 -> 4 (so config).

Modos:
  --dry-run --config <config.json>   planejador: imprime a tabela de bytes (nao escreve nada).
                                     Com os *.safetensors ao lado do config, le so os cabecalhos e mede.
  --execute --model-dir D --out O --keep-vocab ids.json --experts 64 --expert-scores scores.json [--top-k 4]
                                     executor: escreve um checkpoint novo em O (D nunca e alterado).

Limites conhecidos (v1):
  * Os scores REAP (uma lista de 256 numeros por camada) vem de uma calibracao com forward pass que NAO esta aqui.
  * O executor NAO reescreve o tokenizer: grava `vocab_remap.json`. Sem tokenizer remapeado o checkpoint nao serve.
  * O executor NAO requantiza: densas continuam NVFP4, vocab BF16, experts Q3. As colunas "alvo" supoem requant.
  * Nenhuma saida foi validada em runtime; warpgrid-nocuda nao carrega qwen4_moe.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

GIB = 2**30
TARGET_VOCAB = 48_000
VARIANT_EXPERTS = (64, 48, 32)
# Alvo de densas + vocab DEPOIS de requantizar (nao implementado).
TARGET_DENSE_VOCAB_GIB = 0.455
Q3_BPW = 3.25
Q2_BPW = 2.13  # estimativa para Q2_K/IQ2_XXS; nenhum dos dois e carregado hoje pelo warpgrid
# Medidos nos cabecalhos do Qwen4-35B-A3B-Q3-warpgrid; usados quando nao ha *.safetensors ao lado do config.
REF_DENSE_OTHER_BYTES = 1_059_538_972  # densas sem vocab (inclui projecoes da PLE e gate)
REF_PLE_PROJ_BYTES = 11_911_460
REF_PLE_TABLE_BYTES = 20_480_458_752
REF_DENSE_PARAMS = 1_787_199_488  # pesos densos sem vocab e sem PLE

_EXPERT_RE = re.compile(r"^(?P<pre>.*\.layers\.(?P<layer>\d+)\.mlp\.experts\.)(?P<expert>\d+)(?P<post>\..+)$")
_GATE_RE = re.compile(r"\.layers\.(\d+)\.mlp\.gate\.weight$")
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
_VOCAB_SUFFIXES = ("embed_tokens.weight", "lm_head.weight")
SPECIAL_ID_KEYS = ("bos_token_id", "eos_token_id", "pad_token_id", "image_token_id", "video_token_id",
                   "vision_start_token_id", "vision_end_token_id")


class PruneError(RuntimeError):
    pass


# ---- leitura ----------------------------------------------------------------------------------------------------
def load_config(path: Path) -> tuple[dict, dict]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    need = ("hidden_size", "moe_intermediate_size", "num_experts", "num_experts_per_tok", "num_hidden_layers",
            "vocab_size")
    missing = [k for k in need if k not in tc]
    if missing:
        raise PruneError(f"config sem {missing}; esperado um config qwen4_moe")
    if not str(tc.get("model_type", cfg.get("model_type", ""))).startswith("qwen4"):
        raise PruneError("este podador so conhece a familia qwen4_moe")
    return cfg, tc


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        raw = fh.read(8)
        if len(raw) != 8:
            raise PruneError(f"{path.name}: safetensors truncado")
        n = struct.unpack("<Q", raw)[0]
        if n > 100_000_000:
            raise PruneError(f"{path.name}: cabecalho implausivel")
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def index_tensors(model_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(Path(model_dir).glob("*.safetensors")):
        header, base = read_header(path)
        for name, info in header.items():
            a, b = info["data_offsets"]
            out[name] = {"path": path, "offset": base + a, "length": b - a,
                         "dtype": info["dtype"], "shape": list(info["shape"])}
    return out


def measure(model_dir: Path) -> dict | None:
    tensors = index_tensors(model_dir)
    if not tensors:
        return None
    m = {"ple_table": 0, "ple_proj": 0, "experts": 0, "vocab": 0, "dense_other": 0}
    for name, t in tensors.items():
        if _EXPERT_RE.match(name):
            key = "experts"
        elif name.endswith(_VOCAB_SUFFIXES):
            key = "vocab"
        elif "ngram_embedding.shard_" in name:
            key = "ple_table"
        else:
            key = "dense_other"
            if ".ple." in name:
                m["ple_proj"] += t["length"]
        m[key] += t["length"]
    return m


# ---- matematica -------------------------------------------------------------------------------------------------
def expert_weights(tc: dict) -> int:
    return 3 * tc["moe_intermediate_size"] * tc["hidden_size"]


def expert_bytes_q3(tc: dict) -> int:
    """Um expert Q3_G32: 3 matrizes; 3 bits por peso + 1 byte de escala a cada 32 + escala global F32."""
    w = tc["moe_intermediate_size"] * tc["hidden_size"]
    return 3 * (w * 3 // 8 + w // 32 + 4)


def vocab_bytes(tc: dict, vocab: int) -> int:
    return 2 * vocab * tc["hidden_size"] * 2  # embed_tokens + lm_head, BF16


def gate_bytes(tc: dict, experts: int) -> int:
    return experts * tc["hidden_size"] * 2 * tc["num_hidden_layers"]


def plan(tc: dict, measured: dict | None = None, keep_vocab: int = TARGET_VOCAB) -> dict:
    layers, n_exp, hidden = tc["num_hidden_layers"], tc["num_experts"], tc["hidden_size"]
    exp_b = expert_bytes_q3(tc)
    ple_cfg = tc.get("ngram_vocab_size_base", 0) * tc.get("ple_embed_dim", 0) if tc.get("ple_layer_ids") else 0
    if measured:
        ple_table, dense_other, ple_proj = measured["ple_table"], measured["dense_other"], measured["ple_proj"]
        experts_full, vocab_full, source = measured["experts"], measured["vocab"], "cabecalhos safetensors"
    else:
        ple_table = REF_PLE_TABLE_BYTES if ple_cfg else 0
        dense_other, ple_proj = REF_DENSE_OTHER_BYTES, REF_PLE_PROJ_BYTES
        experts_full = exp_b * n_exp * layers
        vocab_full = vocab_bytes(tc, tc["vocab_size"])
        source = "config.json + constantes de referencia (densas e PLE)"
    keep_vocab = min(keep_vocab, tc["vocab_size"])
    dense_wiped = dense_other - ple_proj
    baseline = {"ple_bytes": ple_table, "dense_vocab_bytes": dense_other + vocab_full, "experts_bytes": experts_full,
                "total_bytes": ple_table + dense_other + vocab_full + experts_full}
    rows = []
    for n, topk in ((64, 8), (48, 8), (32, 4)):
        if n > n_exp:
            continue
        experts = exp_b * n * layers
        dense = dense_wiped - gate_bytes(tc, n_exp - n)
        active = REF_DENSE_PARAMS - n_exp * hidden * layers + n * hidden * layers \
            + keep_vocab * hidden + topk * layers * expert_weights(tc)
        rows.append({
            "name": {64: "Qwen4-9B-A3B-PT-EN", 48: "Qwen4-7B-A3B-PT-EN", 32: "Qwen4-5B-A1.7B-PT-EN"}[n],
            "experts_per_layer": n, "top_k": topk, "experts_q3_bytes": experts,
            "target_q3_gib": round(experts / GIB + TARGET_DENSE_VOCAB_GIB, 3),
            "target_q2_gib": round(experts / GIB * Q2_BPW / Q3_BPW + TARGET_DENSE_VOCAB_GIB, 3),
            "executor_output_bytes": experts + dense + vocab_bytes(tc, keep_vocab),
            "active_params_billion": round(active / 1e9, 2),
        })
    return {"source": source, "expert_bytes": exp_b, "total_experts": n_exp * layers, "keep_vocab": keep_vocab,
            "vocab_size": tc["vocab_size"], "ple_bytes_from_config": ple_cfg, "baseline": baseline, "variants": rows}


def format_table(p: dict) -> str:
    b, g = p["baseline"], lambda n: f"{n / GIB:.2f}"
    cut = 100 * (1 - p["keep_vocab"] / p["vocab_size"])
    lines = [
        f"Fonte dos bytes: {p['source']}",
        "",
        "Checkpoint original",
        f"  PLE (apagada na poda)        {g(b['ple_bytes']):>7} GiB  {b['ple_bytes']:>15,} B",
        f"  densas + vocab ({p['vocab_size']:,})   {g(b['dense_vocab_bytes']):>7} GiB  {b['dense_vocab_bytes']:>15,} B",
        f"  experts Q3 ({p['total_experts']:,})         {g(b['experts_bytes']):>7} GiB  {b['experts_bytes']:>15,} B",
        f"  total                        {g(b['total_bytes']):>7} GiB  {b['total_bytes']:>15,} B",
        "",
        f"Poda: PLE -{g(b['ple_bytes'])} GiB; vocab {p['vocab_size']:,} -> {p['keep_vocab']:,} (-{cut:.0f}%); "
        f"expert Q3 = {p['expert_bytes']:,} B",
        "",
        f"{'variante':<22}{'exp/cam':>8}{'top-k':>6}{'ativos':>8}{'experts Q3':>12}{'alvo Q3':>9}{'alvo Q2':>9}"
        f"{'executor v1':>13}",
    ]
    for r in p["variants"]:
        lines.append(f"{r['name']:<22}{r['experts_per_layer']:>8}{r['top_k']:>6}{r['active_params_billion']:>7.2f}B"
                     f"{g(r['experts_q3_bytes']):>12}{r['target_q3_gib']:>9.2f}{r['target_q2_gib']:>9.2f}"
                     f"{g(r['executor_output_bytes']):>13}")
    lines += [
        "",
        f"Tamanhos em GiB. 'alvo' = experts + {TARGET_DENSE_VOCAB_GIB} GiB de densas+vocab REQUANTIZADOS (nao "
        "implementado).",
        f"'alvo Q2' = estimativa a {Q2_BPW} bits/peso. 'executor v1' = saida real hoje (densas NVFP4, vocab BF16).",
    ]
    return "\n".join(lines)


# ---- executor ---------------------------------------------------------------------------------------------------
def select_experts(scores: dict, layers: int, n_experts: int, keep: int) -> list[list[int]]:
    kept = []
    for layer in range(layers):
        s = scores.get(str(layer))
        if not isinstance(s, list) or len(s) != n_experts:
            raise PruneError(f"--expert-scores: camada {layer} precisa de {n_experts} numeros")
        best = sorted(range(n_experts), key=lambda i: (-float(s[i]), i))[:keep]
        kept.append(sorted(best))
    return kept


def _row_spans(t: dict, rows: list[int]) -> list[tuple[int, int]]:
    """Trechos (offset, tamanho) das linhas pedidas, juntando linhas vizinhas."""
    if len(t["shape"]) != 2 or max(rows) >= t["shape"][0]:
        raise PruneError(f"tensor com forma {t['shape']} nao aceita recorte de linhas")
    width = t["length"] // t["shape"][0]
    spans: list[list[int]] = []
    for r in rows:
        off = t["offset"] + r * width
        if spans and spans[-1][0] + spans[-1][1] == off:
            spans[-1][1] += width
        else:
            spans.append([off, width])
    return [(o, n) for o, n in spans]


def _write_safetensors(path: Path, entries: list[dict]) -> None:
    header, pos = {}, 0
    for e in entries:
        size = sum(n for _, n in e["spans"])
        header[e["name"]] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [pos, pos + size]}
        pos += size
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "xb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for e in entries:
            with open(e["path"], "rb") as src:
                for off, size in e["spans"]:
                    src.seek(off)
                    while size:
                        chunk = src.read(min(size, 8 << 20))
                        if not chunk:
                            raise PruneError(f"{e['path'].name}: fim inesperado")
                        out.write(chunk)
                        size -= len(chunk)


def execute(model_dir: Path, out: Path, keep_ids: list[int], experts: int, scores: dict, top_k: int | None = None) -> dict:
    model_dir, out = Path(model_dir).resolve(), Path(out).resolve()
    if out == model_dir or model_dir in out.parents or out in model_dir.parents:
        raise PruneError("--out precisa ficar fora do diretorio do modelo original")
    if out.exists() and any(out.iterdir()):
        raise PruneError("--out precisa estar vazio")
    cfg, tc = load_config(model_dir / "config.json")
    n_exp, layers = tc["num_experts"], tc["num_hidden_layers"]
    topk = top_k if top_k is not None else tc["num_experts_per_tok"]
    if not 0 < experts <= n_exp or not 0 < topk <= experts:
        raise PruneError("exige 0 < top-k <= experts <= num_experts")
    keep_ids = sorted(set(keep_ids))
    if not keep_ids or len(keep_ids) > TARGET_VOCAB or keep_ids[0] < 0 or keep_ids[-1] >= tc["vocab_size"]:
        raise PruneError(f"--keep-vocab: de 1 a {TARGET_VOCAB} ids dentro do vocab original")
    remap = {old: new for new, old in enumerate(keep_ids)}
    holders = [d for d in (cfg, tc) if d is not None]
    for holder in holders:
        for key in SPECIAL_ID_KEYS:
            if isinstance(holder.get(key), int) and holder[key] not in remap:
                raise PruneError(f"--keep-vocab precisa conter o id especial {key}={holder[key]}")
    kept = select_experts(scores, layers, n_exp, experts)
    new_index = [{old: new for new, old in enumerate(k)} for k in kept]
    tensors = index_tensors(model_dir)
    if not tensors:
        raise PruneError("nenhum *.safetensors no diretorio do modelo")

    groups: dict[str, list[dict]] = {}
    for name, t in tensors.items():
        if ".ple." in name:
            continue
        new_name, shape, spans = name, t["shape"], [(t["offset"], t["length"])]
        m = _EXPERT_RE.match(name)
        gate = _GATE_RE.search(name)
        if m:
            layer, old = int(m["layer"]), int(m["expert"])
            if old not in new_index[layer]:
                continue
            new_name = f"{m['pre']}{new_index[layer][old]}{m['post']}"
        elif gate:
            spans = _row_spans(t, kept[int(gate[1])])
            shape = [experts, shape[1]]
        elif name.endswith(_VOCAB_SUFFIXES):
            spans = _row_spans(t, keep_ids)
            shape = [len(keep_ids), shape[1]]
        found = _LAYER_RE.search(name)
        group = f"model-layer-{int(found[1]):02d}" if found else "model-global"
        groups.setdefault(group, []).append(
            {"name": new_name, "dtype": t["dtype"], "shape": shape, "path": t["path"], "spans": spans})

    need = sum(n for g in groups.values() for e in g for _, n in e["spans"])
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free < need + (256 << 20):
        raise PruneError(f"disco insuficiente em --out: preciso de {need / GIB:.2f} GiB, ha {free / GIB:.2f}")
    weight_map = {}
    for group in sorted(groups):
        entries = sorted(groups[group], key=lambda e: e["name"])
        _write_safetensors(out / f"{group}.safetensors", entries)
        weight_map.update({e["name"]: f"{group}.safetensors" for e in entries})

    for holder in holders:
        for key in SPECIAL_ID_KEYS:
            if isinstance(holder.get(key), int):
                holder[key] = remap[holder[key]]
    tc.update(vocab_size=len(keep_ids), num_experts=experts, num_experts_per_tok=topk, ple_layer_ids=[])
    manifest = {"source": str(model_dir), "vocab_size": len(keep_ids), "experts_per_layer": experts, "top_k": topk,
                "kept_experts": kept, "data_bytes": need, "tokenizer_remapped": False, "runtime_validated": False}
    for fname, data in (("config.json", cfg), ("vocab_remap.json", {str(k): v for k, v in remap.items()}),
                        ("warpgrid_edge_prune.json", manifest),
                        ("model.safetensors.index.json", {"metadata": {"total_size": need}, "weight_map": weight_map})):
        (out / fname).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---- CLI --------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    ap.add_argument("--config", help="config.json (dry-run)")
    ap.add_argument("--json", action="store_true", help="dry-run em JSON")
    ap.add_argument("--model-dir")
    ap.add_argument("--out")
    ap.add_argument("--keep-vocab", help="JSON: lista de ids a manter")
    ap.add_argument("--experts", type=int, choices=VARIANT_EXPERTS)
    ap.add_argument("--expert-scores", help='JSON: {"0": [256 scores], ..., "39": [...]}')
    ap.add_argument("--top-k", type=int, choices=(4, 8))
    a = ap.parse_args(argv)
    try:
        if a.dry_run:
            if not a.config:
                ap.error("--dry-run exige --config")
            _, tc = load_config(Path(a.config))
            p = plan(tc, measure(Path(a.config).resolve().parent))
            print(json.dumps(p, indent=2) if a.json else format_table(p))
            return 0
        if not all((a.model_dir, a.out, a.keep_vocab, a.experts, a.expert_scores)):
            ap.error("--execute exige --model-dir --out --keep-vocab --experts --expert-scores")
        keep = json.loads(Path(a.keep_vocab).read_text(encoding="utf-8"))
        scores = json.loads(Path(a.expert_scores).read_text(encoding="utf-8"))
        m = execute(Path(a.model_dir), Path(a.out), keep, a.experts, scores, a.top_k)
        print(f"ok: {a.out} ({m['data_bytes'] / GIB:.2f} GiB). Falta remapear o tokenizer (vocab_remap.json).")
        return 0
    except (PruneError, OSError, json.JSONDecodeError) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
