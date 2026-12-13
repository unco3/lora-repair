"""
Targeted `library="peft"` HF Hub discovery for Llama-3.1-8B-Instruct & Qwen2.5-7B-Instruct
across objectively scorable tasks (gsm8k, sql, mnli, sst2, boolq, mbpp).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download
from research.paper3.discover_loras import canon_backbone


def infer_objective_task(repo_id: str) -> Optional[str]:
    s = repo_id.lower()
    if any(k in s for k in ("gsm8k", "metamath", "math", "numina", "orca-math")):
        return "gsm8k"
    if any(k in s for k in ("sql", "spider", "wikisql")):
        return "sql"
    if any(k in s for k in ("mnli", "snli", "anli", "nli")):
        return "mnli"
    if any(k in s for k in ("sst2", "sst-2", "sentiment")):
        return "sst2"
    if "boolq" in s:
        return "boolq"
    if any(k in s for k in ("mbpp", "humaneval", "python", "coder", "code")):
        return "mbpp"
    return None


def main() -> None:
    t0 = time.time()
    api = HfApi()
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    disc_path = repo_root / "research" / "paper3" / "discovered_candidates.json"
    existing = json.loads(disc_path.read_text(encoding="utf-8"))
    valid: List[Dict[str, Any]] = existing["valid"]
    known_ids = {v["repo_id"] for v in valid}

    seen_new: Dict[str, str] = {}
    for q in [
        "Qwen2.5-7B-Instruct",
        "Qwen2.5-7B",
        "Llama-3.1-8B-Instruct",
        "Llama-3.1-8B",
    ]:
        models = list(api.list_models(search=q, filter="peft", limit=500, sort="downloads"))
        hits = 0
        for m in models:
            if m.id in known_ids or m.id in seen_new:
                continue
            task = infer_objective_task(m.id)
            if task is not None:
                seen_new[m.id] = task
                hits += 1
        print(f"  PEFT query '{q}': {len(models)} total PEFT -> {hits} new objective-task repos", flush=True)

    added = 0
    for rid, task in sorted(seen_new.items()):
        try:
            info = api.model_info(rid)
            files = {s.rfilename for s in (info.siblings or [])}
        except Exception:
            continue
        if "adapter_config.json" not in files or "adapter_model.safetensors" not in files:
            continue
        try:
            cfg_path = hf_hub_download(repo_id=rid, filename="adapter_config.json")
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
            continue
        bb = canon_backbone(cfg.get("base_model_name_or_path", ""))
        if bb is None:
            continue
        if cfg.get("use_dora") or cfg.get("modules_to_save") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            continue
        tmods = cfg.get("target_modules") or []
        if isinstance(tmods, str):
            tmods = [tmods]
        valid.append({
            "repo_id": rid,
            "revision": info.sha,
            "author": rid.split("/")[0],
            "backbone": bb,
            "raw_base_model": cfg.get("base_model_name_or_path"),
            "task": task,
            "r": int(cfg.get("r", 16)),
            "lora_alpha": float(cfg.get("lora_alpha", cfg.get("r", 16))),
            "use_rslora": bool(cfg.get("use_rslora", False)),
            "target_modules": sorted(tmods),
            "has_mlp": any(m in ("gate_proj", "up_proj", "down_proj") for m in tmods),
            "in_p1_historical": False,
            "downloads": getattr(info, "downloads", 0),
        })
        added += 1

    existing["valid"] = valid
    disc_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    by_bb_authors: Dict[str, set] = {}
    by_bb_task: Dict[str, int] = {}
    for v in valid:
        bb = "Llama-3.1-8B" if "Llama" in v["backbone"] else "Qwen2.5-7B"
        by_bb_authors.setdefault(bb, set()).add(v["author"].lower())
        by_bb_task[f"{bb}:{v['task']}"] = by_bb_task.get(f"{bb}:{v['task']}", 0) + 1

    print(f"\n=== PEFT DISCOVERY DONE in {time.time()-t0:.1f}s (+{added} valid -> total {len(valid)}) ===", flush=True)
    print(f"Unique authors per backbone: { {k: len(v) for k, v in by_bb_authors.items()} }", flush=True)
    print(f"By backbone x task: {by_bb_task}", flush=True)


if __name__ == "__main__":
    main()
