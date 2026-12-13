"""
Phase 2 Step 1: Systematic Hugging Face Hub Discovery of Compatible Public PEFT LoRAs
for `Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct` across objectively scorable tasks
(`gsm8k`, `sql`, `mnli`).

Selection criteria are STRICTLY structural/compatibility-only (NEVER by performance):
  - Public repo with `adapter_config.json` + `adapter_model.safetensors`
  - `peft_type == "LORA"`, compatible base model ID
  - No `use_dora`, no `modules_to_save`, no `rank_pattern`, no `alpha_pattern`
  - Clear objective task inferable from repo name/tags (`gsm8k`, `sql`, `mnli`)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download

QUERIES = [
    # Llama-3.1-8B-Instruct
    ("llama", "gsm8k", "Llama-3.1-8B-Instruct gsm8k"),
    ("llama", "gsm8k", "Llama-3.1-8B gsm8k"),
    ("llama", "gsm8k", "Llama-3.1-8B math lora"),
    ("llama", "gsm8k", "Llama-3.1-8B metamath"),
    ("llama", "gsm8k", "llama3.1 gsm8k"),
    ("llama", "sql", "Llama-3.1-8B sql"),
    ("llama", "sql", "Llama-3.1-8B text-to-sql"),
    ("llama", "sql", "Llama-3.1-8B spider"),
    ("llama", "sql", "llama3.1 sql"),
    ("llama", "mnli", "Llama-3.1-8B mnli"),
    ("llama", "mnli", "Llama-3.1-8B nli"),
    ("llama", "mnli", "Llama-3.1-8B glue"),
    # Qwen2.5-7B-Instruct
    ("qwen", "gsm8k", "Qwen2.5-7B-Instruct gsm8k"),
    ("qwen", "gsm8k", "Qwen2.5-7B gsm8k"),
    ("qwen", "gsm8k", "Qwen2.5-7B math lora"),
    ("qwen", "gsm8k", "Qwen2.5-7B metamath"),
    ("qwen", "gsm8k", "qwen2.5-7b-instruct math"),
    ("qwen", "sql", "Qwen2.5-7B sql"),
    ("qwen", "sql", "Qwen2.5-7B text-to-sql"),
    ("qwen", "sql", "Qwen2.5-7B spider"),
    ("qwen", "sql", "qwen2.5-7b-instruct sql"),
    ("qwen", "mnli", "Qwen2.5-7B mnli"),
    ("qwen", "mnli", "Qwen2.5-7B nli"),
    ("qwen", "mnli", "Qwen2.5-7B glue"),
]


def canon_backbone(base_id: str) -> Optional[str]:
    s = (base_id or "").strip().lower()
    leaf = s.split("/")[-1]
    if leaf in ("llama-3.1-8b-instruct", "meta-llama-3.1-8b-instruct"):
        return "NousResearch/Meta-Llama-3.1-8B-Instruct"
    if leaf == "qwen2.5-7b-instruct":
        return "Qwen/Qwen2.5-7B-Instruct"
    return None


def main() -> None:
    t0 = time.time()
    api = HfApi()
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    p1 = json.loads((repo_root / "results" / "p1_15_public_pareto.json").read_text(encoding="utf-8"))
    existing_p1 = {a["repo_id"] for a in p1["adapters"]}

    seen_repos: Dict[str, str] = {}  # repo_id -> task
    for bb_hint, task, q in QUERIES:
        try:
            models = list(api.list_models(search=q, limit=80, sort="downloads"))
        except Exception as e:
            print(f"  [WARN] Query '{q}' failed: {e}", flush=True)
            continue
        for m in models:
            rid = m.id
            if rid not in seen_repos:
                seen_repos[rid] = task
        print(f"  Query '{q}': {len(models)} hits (unique so far: {len(seen_repos)})", flush=True)

    # Also ensure all existing P1 repos are inspected
    for a in p1["adapters"]:
        seen_repos[a["repo_id"]] = a["task"]

    valid: List[Dict[str, Any]] = []
    rejected_counts: Dict[str, int] = {}

    def rej(reason: str):
        rejected_counts[reason] = rejected_counts.get(reason, 0) + 1

    print(f"\nChecking {len(seen_repos)} unique HF repos for PEFT LoRA compatibility...", flush=True)
    for idx, (rid, task) in enumerate(sorted(seen_repos.items())):
        try:
            info = api.model_info(rid)
            files = {s.rfilename for s in (info.siblings or [])}
        except Exception:
            rej("api_error")
            continue

        if "adapter_config.json" not in files:
            rej("no_adapter_config")
            continue
        if "adapter_model.safetensors" not in files:
            rej("no_safetensors")
            continue

        try:
            cfg_path = hf_hub_download(repo_id=rid, filename="adapter_config.json")
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            rej("config_load_error")
            continue

        if str(cfg.get("peft_type", "LORA")).upper() != "LORA":
            rej("not_lora")
            continue
        bb = canon_backbone(cfg.get("base_model_name_or_path", ""))
        if bb is None:
            rej("other_base_model")
            continue
        if cfg.get("use_dora"):
            rej("use_dora")
            continue
        if cfg.get("modules_to_save"):
            rej("modules_to_save")
            continue
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            rej("rank_or_alpha_pattern")
            continue

        tmods = cfg.get("target_modules") or []
        if isinstance(tmods, str):
            tmods = [tmods]
        has_mlp = any(m in ("gate_proj", "up_proj", "down_proj") for m in tmods)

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
            "has_mlp": has_mlp,
            "in_p1_historical": rid in existing_p1,
            "downloads": getattr(info, "downloads", 0),
        })

    out_path = repo_root / "research" / "paper3" / "discovered_candidates.json"
    out_path.write_text(
        json.dumps({"valid": valid, "rejected_counts": rejected_counts, "elapsed_sec": round(time.time() - t0, 1)}, indent=2),
        encoding="utf-8",
    )

    # Summary by backbone x task and unique authors
    by_bb: Dict[str, int] = {}
    by_bb_authors: Dict[str, set] = {}
    by_task: Dict[str, int] = {}
    for v in valid:
        bb = "Llama-3.1-8B" if "Llama" in v["backbone"] else "Qwen2.5-7B"
        by_bb[bb] = by_bb.get(bb, 0) + 1
        by_bb_authors.setdefault(bb, set()).add(v["author"].lower())
        by_task[f"{bb}:{v['task']}"] = by_task.get(f"{bb}:{v['task']}", 0) + 1

    print(f"\n=== DISCOVERY COMPLETE in {time.time()-t0:.1f}s -> {out_path} ===", flush=True)
    print(f"Total valid compatible LoRAs: {len(valid)}", flush=True)
    print(f"By backbone: {by_bb}", flush=True)
    print(f"Unique authors per backbone: { {k: len(v) for k, v in by_bb_authors.items()} }", flush=True)
    print(f"By backbone x task: {by_task}", flush=True)
    print(f"Rejected counts: {rejected_counts}", flush=True)


if __name__ == "__main__":
    main()
