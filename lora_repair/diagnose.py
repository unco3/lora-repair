"""
Forgetting Diagnosis & Automated Alpha Optimization (`lora-repair diagnose` / `lora-repair optimize`).

Allows practitioners to:
  1. `diagnose_adapter`: Measure whether a LoRA actually suffers from general-capability forgetting
     (using a fast built-in or MMLU diagnostic probe) and preview `light` / `balanced` / `strict`
     recovery without modifying the adapter. Automatically recommends `identity` (no repair) if healthy!
  2. `optimize_alpha`: Given an optional user-provided specialist evaluation JSONL (`prompt`, `answer`),
     searches candidate alpha values (generated in <0.1s each via Woodbury cache) and picks the
     alpha that maximizes general recovery while guaranteeing specialist retention >= `min_retention`.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_repair.repair import (
    PRESETS,
    _canonical_module_name,
    load_adapter_weights,
    read_adapter_config,
    repair_lora_state_dict,
    repair_peft_adapter,
    resolve_adapter_dir,
)


# Compact offline general-knowledge diagnostic probes (used when MMLU dataset is unavailable/offline)
BUILTIN_GENERAL_PROBES: List[Dict[str, str]] = [
    {"prompt": "Which planet is known as the Red Planet?\nA. Venus\nB. Mars\nC. Jupiter\nD. Saturn\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "B"},
    {"prompt": "What is the chemical symbol for sodium?\nA. So\nB. Sd\nC. Na\nD. Ni\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
    {"prompt": "What is the capital city of Australia?\nA. Sydney\nB. Melbourne\nC. Canberra\nD. Perth\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
    {"prompt": "In binary, what is the decimal number 13?\nA. 1011\nB. 1101\nC. 1110\nD. 1001\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "B"},
    {"prompt": "Which organelle is primarily responsible for ATP production in eukaryotic cells?\nA. Ribosome\nB. Golgi apparatus\nC. Mitochondria\nD. Lysosome\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
    {"prompt": "What is the worst-case time complexity of merge sort?\nA. O(n)\nB. O(n log n)\nC. O(n^2)\nD. O(log n)\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "B"},
    {"prompt": "Who formulated the laws of universal gravitation?\nA. Galileo Galilei\nB. Albert Einstein\nC. Isaac Newton\nD. Niels Bohr\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
    {"prompt": "Which gas makes up approximately 78% of Earth's atmosphere?\nA. Oxygen\nB. Carbon dioxide\nC. Argon\nD. Nitrogen\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "D"},
    {"prompt": "In economics, what is the term for the value of the next best alternative foregone?\nA. Sunk cost\nB. Marginal utility\nC. Opportunity cost\nD. Fixed cost\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
    {"prompt": "Which HTTP status code indicates 'Not Found'?\nA. 200\nB. 301\nC. 403\nD. 404\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "D"},
    {"prompt": "What is the derivative of f(x) = x^3 with respect to x?\nA. x^2\nB. 3x^2\nC. 3x\nD. 2x^3\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "B"},
    {"prompt": "Which river flows through Cairo?\nA. Amazon\nB. Euphrates\nC. Nile\nD. Danube\nRespond with ONLY the single letter (A, B, C, or D).", "answer": "C"},
]


def _parse_mc_letter(pred: str) -> str:
    m = re.search(r"\b([ABCD])\b", pred.upper())
    return m.group(1) if m else (pred.strip()[:1].upper() if pred.strip() else "")


def load_diagnostic_probes(n_probes: int = 40, seed: int = 42) -> List[Dict[str, str]]:
    """Loads MMLU diagnostic probes when `datasets` is available, falling back cleanly to offline probes."""
    try:
        from datasets import load_dataset

        rng = random.Random(seed)
        letters = ["A", "B", "C", "D"]
        ds = load_dataset("cais/mmlu", "all", split="test")
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        items = []
        for i in idxs[:n_probes]:
            ex = ds[i]
            opts = "\n".join(f"{letters[j]}. {ex['choices'][j]}" for j in range(4))
            items.append({
                "prompt": f"Subject: {ex['subject']}\n{ex['question'].strip()}\n{opts}\nRespond with ONLY the single letter (A, B, C, or D).",
                "answer": letters[int(ex["answer"])],
            })
        return items
    except Exception:
        return BUILTIN_GENERAL_PROBES[: min(n_probes, len(BUILTIN_GENERAL_PROBES))]


def load_specialist_eval_jsonl(path: str | Path) -> List[Dict[str, str]]:
    p = Path(path)
    items = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        prompt = obj.get("prompt") or obj.get("question") or obj.get("input") or ""
        answer = str(obj.get("answer") or obj.get("target") or obj.get("output") or "").strip()
        if prompt and answer:
            items.append({"prompt": prompt, "answer": answer})
    if not items:
        raise ValueError(f"No valid (prompt, answer) entries found in {p}")
    return items


@torch.no_grad()
def _batch_generate(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 8,
    batch_size: int = 8,
) -> List[str]:
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dev = next(model.parameters()).device
    formatted = []
    for p in prompts:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": "You are a helpful assistant. Answer concisely."}, {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        else:
            formatted.append(f"User: {p}\nAssistant:")

    preds = []
    for i in range(0, len(formatted), batch_size):
        batch = formatted[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        for row in gen:
            preds.append(tokenizer.decode(row[in_len:], skip_special_tokens=True).strip())
    return preds


@torch.no_grad()
def _apply_sd_temporarily(
    mod_map: Dict[str, nn.Linear],
    sd: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    r_def = int(cfg.get("r", 16))
    a_def = float(cfg.get("lora_alpha", r_def))
    use_rs = bool(cfg.get("use_rslora", False))
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if ".lora_A" in k and k.endswith(".weight"):
            pairs.setdefault(_canonical_module_name(k), {})["A"] = v
        elif ".lora_B" in k and k.endswith(".weight"):
            pairs.setdefault(_canonical_module_name(k), {})["B"] = v

    backup: Dict[str, torch.Tensor] = {}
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
        if A.ndim != 2 or B.ndim != 2 or A.numel() == 0 or B.numel() == 0 or B.shape[1] != A.shape[0]:
            continue
        r = A.shape[0]
        scale = a_def / math.sqrt(r) if use_rs else a_def / r
        lin.weight.data.add_(((B @ A) * scale).to(lin.weight.dtype))
    return backup


@torch.no_grad()
def _restore_backup(mod_map: Dict[str, nn.Linear], backup: Dict[str, torch.Tensor]) -> None:
    for k, w in backup.items():
        mod_map[k].weight.data.copy_(w.to(device=mod_map[k].weight.device))


def _score_mc(model, tokenizer, probes: List[Dict[str, str]]) -> float:
    preds = _batch_generate(model, tokenizer, [x["prompt"] for x in probes], max_new_tokens=6, batch_size=12)
    return float(np.mean([1.0 if _parse_mc_letter(p) == x["answer"] else 0.0 for p, x in zip(preds, probes)]))


def _normalize_exact(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\s]+", " ", s)
    return s.strip(" .,:;\"'`")


def _extract_last_number(s: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", s)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])", s)
    return nums[-1].replace(",", "") if nums else ""


def score_prediction(pred: str, gold: str, match_mode: str = "exact") -> float:
    """
    Strict specialist evaluation scorer (avoids false-positive substring matches like '28' in '128'
    or 'paid' in 'unpaid').
      - `exact`:   normalized full-string exact match (default)
      - `numeric`: extracts `#### <num>` or final standalone number and compares exact numeric equality
      - `word`:    standalone word-boundary regex match
    """
    if match_mode == "exact":
        return 1.0 if _normalize_exact(pred) == _normalize_exact(gold) else 0.0
    elif match_mode == "numeric":
        p_num = _extract_last_number(pred)
        g_num = _extract_last_number(gold)
        if not p_num or not g_num:
            return 0.0
        try:
            return 1.0 if abs(float(p_num) - float(g_num)) < 1e-6 else 0.0
        except ValueError:
            return 1.0 if p_num == g_num else 0.0
    elif match_mode == "word":
        pat = rf"(?<![A-Za-z0-9_]){re.escape(gold.strip())}(?![A-Za-z0-9_])"
        return 1.0 if re.search(pat, pred, flags=re.IGNORECASE) else 0.0
    else:
        raise ValueError(f"Unknown match_mode '{match_mode}'. Choose from 'exact', 'numeric', 'word'.")


def _score_specialist(
    model,
    tokenizer,
    eval_items: List[Dict[str, str]],
    max_new_tokens: int = 32,
    match_mode: str = "exact",
    score_fn=None,
) -> float:
    preds = _batch_generate(model, tokenizer, [x["prompt"] for x in eval_items], max_new_tokens=max_new_tokens, batch_size=8)
    scores = []
    for pred, ex in zip(preds, eval_items):
        if score_fn is not None:
            scores.append(float(score_fn(pred, ex["answer"])))
        else:
            scores.append(score_prediction(pred, ex["answer"], match_mode=match_mode))
    return float(np.mean(scores)) if scores else 0.0


def recommend_repair_mode(
    orig_pct: float,
    forgetting_pt: float,
    candidates: Dict[str, float],
    forgetting_threshold_pt: float = 5.0,
    min_gain_pt: float = 1.0,
) -> str:
    """Recommends a repair mode only if forgetting is detected AND a candidate beats Original."""
    if forgetting_pt > -forgetting_threshold_pt:
        return "identity (no repair needed)"
    best_score = max(candidates.values()) if candidates else orig_pct
    if best_score < orig_pct + min_gain_pt:
        return "identity (no candidate improved over original)"
    if candidates.get("strict", -1e9) >= max(orig_pct + min_gain_pt, candidates.get("balanced", -1e9) + 2.0):
        return "strict"
    if candidates.get("balanced", -1e9) >= max(orig_pct + min_gain_pt, candidates.get("light", -1e9) + 1.0):
        return "balanced"
    if candidates.get("light", -1e9) >= orig_pct + min_gain_pt:
        return "light"
    # Fallback to whichever single candidate actually beat original
    best_mode = max(candidates, key=lambda k: candidates[k])
    return best_mode if candidates[best_mode] >= orig_pct + min_gain_pt else "identity (no candidate improved over original)"


def diagnose_adapter(
    adapter_dir: str | Path,
    covariances: Dict[str, Any],
    base_model_id: Optional[str] = None,
    n_probes: int = 40,
    forgetting_threshold_pt: float = 5.0,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> Dict[str, Any]:
    """
    Diagnoses catastrophic forgetting on an existing PEFT LoRA checkpoint and previews
    `light` (0.1), `balanced` (1.0), and `strict` (5.0) repair candidates.
    """
    src = resolve_adapter_dir(adapter_dir)
    cfg = read_adapter_config(src)
    base_id = base_model_id or cfg.get("base_model_name_or_path")
    if not base_id:
        raise ValueError("Could not determine base_model_id; pass --base-model explicitly.")

    tokenizer = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map=device_map)
    model.eval()
    mod_map = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}

    probes = load_diagnostic_probes(n_probes=n_probes)
    base_score = _score_mc(model, tokenizer, probes)

    orig_sd, _, _ = load_adapter_weights(src)
    backup = _apply_sd_temporarily(mod_map, orig_sd, cfg)
    orig_score = _score_mc(model, tokenizer, probes)
    _restore_backup(mod_map, backup)

    forgetting_pt = (orig_score - base_score) * 100.0
    candidates: Dict[str, float] = {}
    for mode_name in ("light", "balanced", "strict"):
        rep_sd, _ = repair_lora_state_dict(orig_sd, covariances, alpha=PRESETS[mode_name])
        b = _apply_sd_temporarily(mod_map, rep_sd, cfg)
        candidates[mode_name] = round(_score_mc(model, tokenizer, probes) * 100.0, 2)
        _restore_backup(mod_map, b)

    orig_pct = round(orig_score * 100.0, 2)
    recommended = recommend_repair_mode(
        orig_pct=orig_pct,
        forgetting_pt=forgetting_pt,
        candidates=candidates,
        forgetting_threshold_pt=forgetting_threshold_pt,
    )

    return {
        "adapter": str(adapter_dir),
        "base_model": base_id,
        "n_probes": len(probes),
        "base_general_pct": round(base_score * 100.0, 2),
        "original_general_pct": round(orig_score * 100.0, 2),
        "forgetting_pt": round(forgetting_pt, 2),
        "candidates_general_pct": candidates,
        "recommended_mode": recommended,
    }


def optimize_alpha(
    adapter_dir: str | Path,
    output_dir: str | Path,
    covariances: Dict[str, Any],
    eval_data_path: str | Path,
    base_model_id: Optional[str] = None,
    min_retention: float = 0.98,
    match_mode: str = "exact",
    score_fn=None,
    alpha_grid: Sequence[float] = (0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0),
    n_probes: int = 40,
    max_new_tokens: int = 32,
    dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
) -> Dict[str, Any]:
    """
    Searches `alpha_grid` to maximize general-capability recovery subject to
    `specialist_score(alpha) >= min_retention * specialist_score(0.0)`, then writes
    the winning repaired adapter to `output_dir`.
    """
    src = resolve_adapter_dir(adapter_dir)
    cfg = read_adapter_config(src)
    base_id = base_model_id or cfg.get("base_model_name_or_path")
    if not base_id:
        raise ValueError("Could not determine base_model_id; pass --base-model explicitly.")

    eval_items = load_specialist_eval_jsonl(eval_data_path)
    probes = load_diagnostic_probes(n_probes=n_probes)

    tokenizer = AutoTokenizer.from_pretrained(base_id)
    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype, device_map=device_map)
    model.eval()
    mod_map = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}

    orig_sd, _, _ = load_adapter_weights(src)
    orig_b = _apply_sd_temporarily(mod_map, orig_sd, cfg)
    orig_spec = _score_specialist(model, tokenizer, eval_items, max_new_tokens=max_new_tokens, match_mode=match_mode, score_fn=score_fn)
    orig_gen = _score_mc(model, tokenizer, probes)
    _restore_backup(mod_map, orig_b)

    min_spec_target = orig_spec * float(min_retention)
    history = []
    best_alpha = 0.0
    best_gen = orig_gen

    for a in alpha_grid:
        rep_sd, _ = repair_lora_state_dict(orig_sd, covariances, alpha=float(a))
        b = _apply_sd_temporarily(mod_map, rep_sd, cfg)
        spec = _score_specialist(model, tokenizer, eval_items, max_new_tokens=max_new_tokens, match_mode=match_mode, score_fn=score_fn)
        gen = _score_mc(model, tokenizer, probes)
        _restore_backup(mod_map, b)
        feasible = spec >= min_spec_target - 1e-9
        history.append({
            "alpha": float(a),
            "specialist_pct": round(spec * 100.0, 2),
            "general_pct": round(gen * 100.0, 2),
            "feasible": feasible,
        })
        if feasible and gen > best_gen + 1e-9:
            best_gen = gen
            best_alpha = float(a)

    manifest = repair_peft_adapter(src, output_dir, covariances, alpha=best_alpha)
    return {
        "selected_alpha": best_alpha,
        "min_retention": min_retention,
        "original_specialist_pct": round(orig_spec * 100.0, 2),
        "original_general_pct": round(orig_gen * 100.0, 2),
        "best_general_pct": round(best_gen * 100.0, 2),
        "search_history": history,
        "manifest": manifest,
    }
