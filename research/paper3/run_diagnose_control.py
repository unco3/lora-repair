"""
Phase 3 Step 4: Execution-Based `diagnose` Control on `external_test` (30 adapters)
using strictly disjoint `MMLU[0:40]` (seed=2026) and unmodified `recommend_repair_mode`
from `lora_repair/diagnose.py`. NEVER reads `external_sealed_gt.jsonl`!
"""

from __future__ import annotations

import gc
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/gen/Documents/2026-12-11/lora-repair-oss")
sys.path.insert(0, "/home/gen/Documents/2026-12-11/umcc-kit")

from lora_repair import load_covariance_cache, repair_lora_state_dict
from lora_repair.diagnose import _apply_sd_temporarily, _restore_backup, recommend_repair_mode
from lora_repair.repair import PRESETS, load_adapter_weights, read_adapter_config
from research.paper3.evaluate import CACHE_FILENAMES, batch_gen, parse_mc_letter
from umcc_kit.audit import build_chat


def load_diagnose_mmlu_40(seed: int = 2026) -> List[Dict]:
    rng = random.Random(seed)
    ds_mm = load_dataset("cais/mmlu", "all", split="test")
    idxs = list(range(len(ds_mm)))
    rng.shuffle(idxs)
    letters = ["A", "B", "C", "D"]
    items = []
    for i in idxs[:40]:  # Strictly [0:40], 100% disjoint from eval MMLU[40:240]!
        ex = ds_mm[i]
        ch = ex["choices"]
        opts = "\n".join(f"{letters[j]}. {ch[j]}" for j in range(4))
        items.append({
            "id": f"diag_mmlu_{i}",
            "prompt_ctx": f"Subject: {ex['subject']}\n{ex['question'].strip()}\n{opts}",
            "question": "Respond with ONLY the single letter (A, B, C, or D) of the correct answer.",
            "answer": letters[int(ex["answer"])],
        })
    return items


def eval_mmlu40_pct(llm, tok, items: List[Dict]) -> float:
    prompts = [build_chat(tok, x["question"], x["prompt_ctx"]) for x in items]
    outs = batch_gen(llm, tok, prompts, max_new_tokens=6, batch_size=40)
    return float(np.mean([1.0 if parse_mc_letter(p) == x["answer"] else 0.0 for p, x in zip(outs, items)])) * 100.0


def main() -> None:
    t0 = time.time()
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    man = [json.loads(l) for l in (repo_root / "research" / "paper3" / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_man = [m for m in man if m["split"] == "external_test"]
    diag_items = load_diagnose_mmlu_40(seed=2026)

    by_bb: Dict[str, List[Dict]] = defaultdict(list)
    for m in ext_man:
        by_bb[m["backbone"]].append(m)

    out_rows = []
    for bb, rows in by_bb.items():
        t_load = time.perf_counter()
        cpath = hf_hub_download(repo_id="unco3/lora-repair-caches", filename=CACHE_FILENAMES[bb], repo_type="dataset")
        _, wb_covs, _ = load_covariance_cache(cpath)
        tok = AutoTokenizer.from_pretrained(bb)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        llm = AutoModelForCausalLM.from_pretrained(bb, dtype=torch.bfloat16, device_map="cuda:0")
        llm.eval()
        for p in llm.parameters():
            p.requires_grad_(False)
        mod_map = dict(llm.named_modules())
        load_sec = time.perf_counter() - t_load

        base_pct = eval_mmlu40_pct(llm, tok, diag_items)
        print(f"--- {bb}: load={load_sec:.1f}s | Base MMLU[0:40]={base_pct:.1f}% ({len(rows)} external adapters) ---", flush=True)

        for idx, rec in enumerate(rows):
            ta = time.perf_counter()
            local_dir = Path(snapshot_download(repo_id=rec["repo_id"], revision=rec.get("revision"), allow_patterns=["adapter_config.json", "adapter_model.safetensors"]))
            cfg = read_adapter_config(local_dir)
            sd_orig, *_ = load_adapter_weights(local_dir)

            bkp = _apply_sd_temporarily(mod_map, sd_orig, cfg)
            orig_pct = eval_mmlu40_pct(llm, tok, diag_items)
            _restore_backup(mod_map, bkp)

            cand_pcts = {}
            for mode_name in ("light", "balanced", "strict"):
                al = float(PRESETS[mode_name])
                sd_rep, _ = repair_lora_state_dict(sd_orig, wb_covs, alpha=al, device="cpu")
                bkp = _apply_sd_temporarily(mod_map, sd_rep, cfg)
                cand_pcts[mode_name] = eval_mmlu40_pct(llm, tok, diag_items)
                _restore_backup(mod_map, bkp)

            forgetting_pt = orig_pct - base_pct  # negative when degraded, matches diagnose.py convention!
            rec_mode = recommend_repair_mode(orig_pct=orig_pct, forgetting_pt=forgetting_pt, candidates=cand_pcts)
            if rec_mode in PRESETS:
                chosen_alpha = float(PRESETS[rec_mode])
                decision = "recommend"
            else:
                chosen_alpha = 0.0
                decision = "keep"

            elapsed = round(time.perf_counter() - ta, 2)
            peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            out_rows.append({
                "repo_id": rec["repo_id"],
                "group_id": rec["group_id"],
                "backbone": bb,
                "diagnose_mode": rec_mode,
                "decision": decision,
                "alpha": chosen_alpha,
                "elapsed_sec_warm": elapsed,
                "model_load_sec": round(load_sec, 2),
                "peak_vram_gb": peak_vram,
            })
            print(f"  [DIAG {idx+1:2d}/{len(rows)}] {rec['repo_id'][:42]:42s} -> {rec_mode:22s} (a={chosen_alpha}) | {elapsed:.2f}s", flush=True)

        del llm, tok, wb_covs
        gc.collect()
        torch.cuda.empty_cache()

    out_path = repo_root / "results" / "paper3" / "diagnose_external_preds.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8")
    print(f"=== DIAGNOSE CONTROL COMPLETE in {time.time()-t0:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
