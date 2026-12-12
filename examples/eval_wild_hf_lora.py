"""
Reproducible Evaluation Example: In-the-Wild HuggingFace LoRA Repair & Baseline Comparison.

Compares `Original LoRA`, `DG-Hard (Spectral Unforgetting, arXiv:2605.20296)`, `WiSE-FT (beta=0.5)`,
and `LORA-REPAIR` (`balanced` alpha=1.0, `strict` alpha=5.0) on any public PEFT LoRA from HuggingFace Hub
using zero target data and non-Wikipedia Alpaca-128 base covariances.

Usage:
    python examples/eval_wild_hf_lora.py \
        --base-model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --adapter higokri/RestoreKV-Llama-3.1-8B-Instruct \
        --n-hotpot 60 --n-mmlu 80
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_repair.covariance import collect_base_covariances, load_covariance_cache, save_covariance_cache
from lora_repair.repair import repair_lora_state_dict


ALL_LINEAR = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks or not g_toks:
        return 1.0 if p_toks == g_toks else 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p_toks), common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def parse_mc_letter(pred: str) -> str:
    m = re.search(r"\b([ABCD])\b", pred.upper())
    return m.group(1) if m else (pred.strip()[:1].upper() if pred.strip() else "")


def gavish_donoho_omega(beta: float) -> float:
    b = max(1e-6, min(1.0, float(beta)))
    return 0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43


@torch.no_grad()
def dg_hard_lorar_state_dict(state_dict: Dict[str, torch.Tensor], device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Applies Gavish-Donoho hard singular value thresholding to LoRA's r non-zero singular values."""
    out = {k: v.clone() for k, v in state_dict.items()}
    a_keys = {k[:k.find(".lora_A")]: k for k in state_dict if ".lora_A" in k and k.endswith(".weight")}
    b_keys = {k[:k.find(".lora_B")]: k for k in state_dict if ".lora_B" in k and k.endswith(".weight")}
    for pref, ak in a_keys.items():
        if pref not in b_keys:
            continue
        bk = b_keys[pref]
        A = state_dict[ak].to(device=device, dtype=torch.float32)
        B = state_dict[bk].to(device=device, dtype=torch.float32)
        d_out, r = B.shape
        d_in = A.shape[1]
        omega = gavish_donoho_omega(min(d_out, d_in) / max(d_out, d_in))
        Q_B, R_B = torch.linalg.qr(B, mode="reduced")
        Q_A, R_A = torch.linalg.qr(A.T, mode="reduced")
        U, S, Vh = torch.linalg.svd(R_B @ R_A.T, full_matrices=False)
        tau = omega * float(torch.median(S).item())
        S_new = torch.where(S >= tau, S, torch.zeros_like(S))
        sqrt_S = torch.sqrt(S_new.clamp(min=0.0))
        out[bk] = ((Q_B @ U) * sqrt_S.unsqueeze(0)).to(device=state_dict[bk].device, dtype=state_dict[bk].dtype)
        out[ak] = (sqrt_S.unsqueeze(1) * (Vh @ Q_A.T)).to(device=state_dict[ak].device, dtype=state_dict[ak].dtype)
    return out


def wise_ft_state_dict(state_dict: Dict[str, torch.Tensor], beta: float) -> Dict[str, torch.Tensor]:
    return {k: (v * beta if ".lora_A" in k and k.endswith(".weight") else v.clone()) for k, v in state_dict.items()}


def load_eval_benchmarks(n_hotpot: int = 60, n_mmlu: int = 80, seed: int = 42):
    rng = random.Random(seed)
    hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    hp_idxs = list(range(len(hp))); rng.shuffle(hp_idxs)
    hotpot_items = []
    for i in hp_idxs[: max(100, n_hotpot + 40)]:
        ex = hp[i]
        ctx_parts = [" ".join(sents) for _, sents in zip(ex["context"]["title"], ex["context"]["sentences"])]
        hotpot_items.append({
            "context": " ".join(ctx_parts[:3])[:1200],
            "question": ex["question"],
            "answer": ex["answer"],
        })
    hotpot_items = hotpot_items[40 : 40 + n_hotpot] if len(hotpot_items) >= 40 + n_hotpot else hotpot_items[:n_hotpot]

    letters = ["A", "B", "C", "D"]
    rng2 = random.Random(seed)
    mm = load_dataset("cais/mmlu", "all", split="test")
    mm_idxs = list(range(len(mm))); rng2.shuffle(mm_idxs)
    mmlu_items = []
    for i in mm_idxs[:n_mmlu]:
        ex = mm[i]
        opts = "\n".join(f"{letters[j]}. {ex['choices'][j]}" for j in range(4))
        mmlu_items.append({
            "context": f"Subject: {ex['subject']}\n{ex['question'].strip()}\n{opts}",
            "question": "Respond with ONLY the single letter (A, B, C, or D) of the correct answer.",
            "answer": letters[int(ex["answer"])],
        })
    return hotpot_items, mmlu_items


@torch.no_grad()
def greedy_chat(llm, tok, context: str, question: str, max_new_tokens: int) -> str:
    user = f"Context:\n{context}\n\nQuestion: {question}" if context else question
    text = tok.apply_chat_template(
        [{"role": "system", "content": "You are a helpful assistant. Answer concisely."}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(llm.device)
    out = llm.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def eval_general(llm, tok, hotpot_items, mmlu_items) -> Dict[str, float]:
    hp = [token_f1(greedy_chat(llm, tok, x["context"], x["question"], 20), x["answer"]) for x in hotpot_items]
    mm = [1.0 if parse_mc_letter(greedy_chat(llm, tok, x["context"], x["question"], 4)) == x["answer"] else 0.0 for x in mmlu_items]
    return {"hotpot": float(np.mean(hp)), "mmlu": float(np.mean(mm)), "avg": float(0.5 * (np.mean(hp) + np.mean(mm)))}


def _canonical(k: str) -> str:
    for pref in ("base_model.model.", "base_model."):
        if k.startswith(pref):
            k = k[len(pref):]
    for tag in (".lora_A", ".lora_B"):
        if tag in k:
            return k[:k.find(tag)]
    return k


@torch.no_grad()
def apply_peft_sd(mod_map: Dict[str, nn.Linear], sd: Dict[str, torch.Tensor], cfg: Dict) -> Tuple[Dict[str, torch.Tensor], float]:
    """Merges PEFT LoRA state_dict into linear weights and returns (backup_weights, total_eff_norm)."""
    r_def = int(cfg.get("r", 16))
    a_def = float(cfg.get("lora_alpha", r_def))
    use_rs = bool(cfg.get("use_rslora", False))
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".lora_A" in k and k.endswith(".weight"):
            pairs.setdefault(_canonical(k), {})["A"] = v
        elif ".lora_B" in k and k.endswith(".weight"):
            pairs.setdefault(_canonical(k), {})["B"] = v

    backup: Dict[str, torch.Tensor] = {}
    sq_sum = 0.0
    for mod, d in pairs.items():
        if "A" not in d or "B" not in d:
            continue
        key = mod if mod in mod_map else (f"model.{mod}" if f"model.{mod}" in mod_map else None)
        if key is None:
            continue
        lin = mod_map[key]
        backup[key] = lin.weight.data.detach().cpu().clone()
        A = d["A"].to(device=lin.weight.device, dtype=torch.float32)
        B = d["B"].to(device=lin.weight.device, dtype=torch.float32)
        r = A.shape[0]
        scale = a_def / math.sqrt(r) if use_rs else a_def / r
        sq_sum += max(0.0, float(((B.T @ B) * (A @ A.T)).sum().item())) * (scale ** 2)
        lin.weight.data.add_(((B @ A) * scale).to(lin.weight.dtype))
    return backup, math.sqrt(sq_sum)


@torch.no_grad()
def restore_weights(mod_map: Dict[str, nn.Linear], backup: Dict[str, torch.Tensor]):
    for k, w in backup.items():
        mod_map[k].weight.data.copy_(w.to(device=mod_map[k].weight.device))


def main():
    ap = argparse.ArgumentParser(description="Evaluate LORA-REPAIR vs DG-Hard & WiSE-FT on any public HuggingFace LoRA.")
    ap.add_argument("--base-model", required=True, help="HuggingFace base model ID")
    ap.add_argument("--adapter", required=True, help="HuggingFace PEFT LoRA repo ID")
    ap.add_argument("--cov-cache", default=None, help="Optional path to load/save base covariance cache (.pt)")
    ap.add_argument("--n-hotpot", type=int, default=60)
    ap.add_argument("--n-mmlu", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16, device_map="auto")
    llm.eval()
    mod_map = {n: m for n, m in llm.named_modules() if isinstance(m, nn.Linear)}

    if args.cov_cache and Path(args.cov_cache).exists():
        _, covs, _ = load_covariance_cache(args.cov_cache)
    else:
        t0 = time.perf_counter()
        covs = collect_base_covariances(llm, tok, target_module_suffixes=ALL_LINEAR, n_prompts=128, max_len=128, seed=args.seed)
        print(f"Collected base covariances in {time.perf_counter()-t0:.2f}s ({len(covs)} modules).")
        if args.cov_cache:
            save_covariance_cache(args.cov_cache, args.base_model, covs)

    cfg = json.loads(Path(hf_hub_download(args.adapter, "adapter_config.json")).read_text(encoding="utf-8"))
    try:
        sd = load_file(hf_hub_download(args.adapter, "adapter_model.safetensors"))
    except Exception:
        sd = torch.load(hf_hub_download(args.adapter, "adapter_model.bin"), map_location="cpu", weights_only=True)

    hotpot_items, mmlu_items = load_eval_benchmarks(args.n_hotpot, args.n_mmlu, args.seed)
    base_res = eval_general(llm, tok, hotpot_items, mmlu_items)
    print(f"[Base Frozen]     HP={base_res['hotpot']*100:.2f}% | MMLU={base_res['mmlu']*100:.1f}% | Avg={base_res['avg']*100:.2f}%")

    dev = str(next(llm.parameters()).device)
    variants = [
        ("Original", sd),
        ("DG_Hard_LoRAr", dg_hard_lorar_state_dict(sd, device=dev)),
        ("WiSE_FT_0.5", wise_ft_state_dict(sd, 0.5)),
        ("LORA_REPAIR_a1", repair_lora_state_dict(sd, covs, alpha=1.0, device=dev)[0]),
        ("LORA_REPAIR_a5", repair_lora_state_dict(sd, covs, alpha=5.0, device=dev)[0]),
    ]

    orig_norm: Optional[float] = None
    for name, vsd in variants:
        backup, norm = apply_peft_sd(mod_map, vsd, cfg)
        if orig_norm is None:
            orig_norm = max(norm, 1e-8)
        res = eval_general(llm, tok, hotpot_items, mmlu_items)
        restore_weights(mod_map, backup)
        print(f"[{name:15s}] HP={res['hotpot']*100:5.2f}% | MMLU={res['mmlu']*100:5.1f}% | Avg={res['avg']*100:5.2f}% | norm_ret={norm/orig_norm*100:5.1f}%")


if __name__ == "__main__":
    main()
