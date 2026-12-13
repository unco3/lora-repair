"""
Command-line interface for `lora-repair` v0.3.0.

Commands:
  1. `lora-repair cache-cov` — Collect & compress base-model input covariance (Woodbury k=256, ~416 MB)
  2. `lora-repair repair`    — One-command post-hoc repair (local dir or HF repo; auto-caches if omitted)
  3. `lora-repair diagnose`  — Measure forgetting & preview light/balanced/strict recovery
  4. `lora-repair optimize`  — Search alpha maximizing general recovery s.t. specialist retention >= threshold
  5. `lora-repair merge`     — Data-free covariance-protected multi-LoRA merging (`covsum` / `fuse`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_repair.covariance import (
    ALL_LINEAR_SUFFIXES,
    collect_base_covariances,
    load_covariance_cache,
    load_prompts_from_file,
    save_covariance_cache,
)
from lora_repair.diagnose import diagnose_adapter, optimize_alpha
from lora_repair.inspect_adapter import DEFAULT_CANDIDATE_ALPHAS, inspect_adapter
from lora_repair.repair import (
    PRESETS,
    merge_peft_adapters,
    read_adapter_config,
    repair_peft_adapter,
    resolve_adapter_dir,
)


# Identical-weight base model mirrors so gated-repo LoRAs can reuse public caches seamlessly
BASE_MODEL_CACHE_ALIASES: Dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "NousResearch/Meta-Llama-3.1-8B-Instruct",
}


def _cache_filename(base_model_id: str, protect_file: Optional[str], woodbury_rank: Optional[int]) -> str:
    canonical_id = BASE_MODEL_CACHE_ALIASES.get(base_model_id, base_model_id)
    slug = canonical_id.replace("/", "__")
    tag = f"wb{woodbury_rank}" if woodbury_rank else "full"
    if protect_file:
        # Hash file CONTENTS (not file path!) so editing protect.jsonl never reuses a stale cache
        content_bytes = Path(protect_file).read_bytes()
        h = hashlib.sha256(content_bytes).hexdigest()[:12]
        tag += f"_prot_{h}"
    return f"{slug}_{tag}.pt"


def _default_cache_path(base_model_id: str, protect_file: Optional[str], woodbury_rank: Optional[int]) -> Path:
    cache_dir = Path.home() / ".cache" / "lora-repair"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / _cache_filename(base_model_id, protect_file, woodbury_rank)


DEFAULT_CACHE_HUB_REPO = "unco3/lora-repair-caches"


def _try_download_remote_cache(
    cache_repo: Optional[str],
    filename: str,
) -> Optional[Path]:
    repo = cache_repo or os.environ.get("LORA_REPAIR_CACHE_REPO") or DEFAULT_CACHE_HUB_REPO
    if not repo or repo.lower() in ("none", "off", "false"):
        return None
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        print(f"[lora-repair] Downloaded precomputed cache from {repo}/{filename}")
        return Path(downloaded)
    except Exception:
        return None


def _load_or_build_covs(
    cov_cache: Optional[str],
    base_model: Optional[str],
    adapter_ref: Optional[str],
    protect_file: Optional[str],
    woodbury_rank: Optional[int] = 256,
    n_prompts: int = 128,
    dtype_str: str = "bfloat16",
    device_map: str = "auto",
    cache_repo: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    if cov_cache and Path(cov_cache).exists():
        b_id, covs, _ = load_covariance_cache(cov_cache)
        return b_id, covs

    target_suffixes = list(ALL_LINEAR_SUFFIXES)
    inferred_base = base_model
    if adapter_ref:
        cfg = read_adapter_config(adapter_ref)
        inferred_base = inferred_base or cfg.get("base_model_name_or_path")
        tmods = cfg.get("target_modules")
        if isinstance(tmods, list) and tmods:
            # Always include all matched suffixes; default to all 7 if standard Transformer names
            target_suffixes = sorted(set(target_suffixes) | set(tmods))

    if not inferred_base:
        raise ValueError("Provide --cov-cache or --base-model (or an adapter with base_model_name_or_path).")

    auto_path = Path(cov_cache) if cov_cache else _default_cache_path(inferred_base, protect_file, woodbury_rank)
    if auto_path.exists():
        print(f"[lora-repair] Using cached covariance: {auto_path}")
        b_id, covs, _ = load_covariance_cache(auto_path)
        return b_id, covs

    # Try downloading a precomputed Woodbury cache from HuggingFace Hub (enables CPU-only repair!)
    if not protect_file:
        remote = _try_download_remote_cache(cache_repo, _cache_filename(inferred_base, None, woodbury_rank))
        if remote is not None:
            b_id, covs, _ = load_covariance_cache(remote)
            return b_id, covs

    print(f"[lora-repair] Building Trace-Preserving Woodbury (k={woodbury_rank}) covariance cache for {inferred_base}...")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    custom_prompts = load_prompts_from_file(protect_file, max_prompts=n_prompts) if protect_file else None
    tok = AutoTokenizer.from_pretrained(inferred_base)
    model = AutoModelForCausalLM.from_pretrained(inferred_base, dtype=dtype_map[dtype_str], device_map=device_map)
    covs = collect_base_covariances(
        model,
        tok,
        target_module_suffixes=target_suffixes,
        n_prompts=n_prompts,
        custom_prompts=custom_prompts,
        woodbury_rank=woodbury_rank,
    )
    save_covariance_cache(auto_path, inferred_base, covs, metadata={"protect_file": protect_file, "woodbury_rank": woodbury_rank})
    print(f"[lora-repair] Saved reusable cache -> {auto_path}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return inferred_base, covs


def _cmd_cache_cov(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    suffixes = [s.strip() for s in args.target_modules.split(",") if s.strip()]
    custom_prompts = load_prompts_from_file(args.protect, max_prompts=args.n_prompts) if args.protect else None

    print(f"[lora-repair] Loading base model: {args.base_model}")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype_map[args.dtype], device_map=args.device_map)
    wb_rank = None if args.full else args.woodbury_rank
    covs = collect_base_covariances(
        model=model,
        tokenizer=tok,
        target_module_suffixes=suffixes,
        n_prompts=args.n_prompts,
        max_len=args.max_len,
        custom_prompts=custom_prompts,
        woodbury_rank=wb_rank,
        seed=args.seed,
    )
    out = save_covariance_cache(
        args.output,
        base_model_id=args.base_model,
        covariances=covs,
        metadata={
            "target_modules": suffixes,
            "n_prompts": args.n_prompts,
            "woodbury_rank": wb_rank,
            "protect_file": args.protect,
        },
    )
    size_mb = out.stat().st_size / (1024 ** 2)
    print(f"[lora-repair] Saved covariance cache ({size_mb:.1f} MB) -> {out} in {time.perf_counter() - t0:.1f}s")


def _cmd_repair(args: argparse.Namespace) -> None:
    _, covs = _load_or_build_covs(
        cov_cache=args.cov_cache,
        base_model=args.base_model,
        adapter_ref=args.adapter,
        protect_file=args.protect,
        woodbury_rank=args.woodbury_rank,
        dtype_str=args.dtype,
        cache_repo=args.cache_repo,
    )
    manifest = repair_peft_adapter(
        adapter_dir=args.adapter,
        output_dir=args.output,
        covariances=covs,
        alpha=args.alpha,
        mode=args.mode,
        device=args.device,
    )
    print(json.dumps(manifest, indent=2))
    if manifest["coverage_ratio"] < 1.0:
        print(
            f"[lora-repair] WARNING: Repaired {manifest['modules_repaired']}/{manifest['modules_repaired'] + manifest['modules_skipped']} "
            f"modules ({manifest['coverage_ratio']*100:.1f}% coverage). Rebuild cache with all target modules for 100% coverage.",
            file=sys.stderr,
        )


def _cmd_diagnose(args: argparse.Namespace) -> None:
    base_id, covs = _load_or_build_covs(
        cov_cache=args.cov_cache,
        base_model=args.base_model,
        adapter_ref=args.adapter,
        protect_file=args.protect,
        woodbury_rank=args.woodbury_rank,
        dtype_str=args.dtype,
    )
    rep = diagnose_adapter(
        adapter_dir=args.adapter,
        covariances=covs,
        base_model_id=args.base_model or base_id,
        n_probes=args.n_probes,
    )
    print(json.dumps(rep, indent=2))


def _cmd_optimize(args: argparse.Namespace) -> None:
    base_id, covs = _load_or_build_covs(
        cov_cache=args.cov_cache,
        base_model=args.base_model,
        adapter_ref=args.adapter,
        protect_file=args.protect,
        woodbury_rank=args.woodbury_rank,
        dtype_str=args.dtype,
    )
    res = optimize_alpha(
        adapter_dir=args.adapter,
        output_dir=args.output,
        covariances=covs,
        eval_data_path=args.eval_data,
        base_model_id=args.base_model or base_id,
        min_retention=args.min_retention,
        match_mode=args.match_mode,
        n_probes=args.n_probes,
    )
    print(json.dumps(res, indent=2))


def _cmd_merge(args: argparse.Namespace) -> None:
    _, covs = _load_or_build_covs(
        cov_cache=args.cov_cache,
        base_model=args.base_model,
        adapter_ref=args.adapters[0],
        protect_file=args.protect,
        woodbury_rank=args.woodbury_rank,
        dtype_str=args.dtype,
    )
    weights = [float(w) for w in args.weights.split(",")] if args.weights else None
    manifest = merge_peft_adapters(
        adapter_dirs=args.adapters,
        output_dir=args.output,
        covariances=covs,
        alpha=args.alpha,
        method=args.method,
        out_rank=args.out_rank,
        weights=weights,
        device=args.device,
    )
    print(json.dumps(manifest, indent=2))


def _cmd_inspect(args: argparse.Namespace) -> None:
    alphas = [float(x) for x in args.alphas.split(",")] if args.alphas else list(DEFAULT_CANDIDATE_ALPHAS)
    res = inspect_adapter(
        adapter_dir=args.adapter,
        cov_cache_path=args.cov_cache,
        candidate_alphas=alphas,
        predictor_path=args.predictor,
        features_only=args.features_only or (args.predictor is None),
        cache_mode=args.cache_mode,
        use_fast_path=not args.exact_direct,
        expected_cache_sha256=args.cache_sha256,
    )
    print(json.dumps(res, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="lora-repair",
        description="Keep what your LoRA learned. Recover what it forgot.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. cache-cov
    p_cov = sub.add_parser("cache-cov", help="Collect and cache base-model input covariance (Woodbury k=256 default).")
    p_cov.add_argument("--base-model", required=True)
    p_cov.add_argument("--output", required=True)
    p_cov.add_argument("--target-modules", default=",".join(ALL_LINEAR_SUFFIXES))
    p_cov.add_argument("--protect", default=None, help="Optional .jsonl/.txt file of unlabeled prompts to protect.")
    p_cov.add_argument("--woodbury-rank", type=int, default=256)
    p_cov.add_argument("--full", action="store_true", help="Save exact full FP32 matrices instead of Woodbury factors.")
    p_cov.add_argument("--n-prompts", type=int, default=128)
    p_cov.add_argument("--max-len", type=int, default=128)
    p_cov.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_cov.add_argument("--device-map", default="auto")
    p_cov.add_argument("--seed", type=int, default=42)
    p_cov.set_defaults(func=_cmd_cache_cov)

    # 2. repair
    p_rep = sub.add_parser("repair", help="Post-hoc repair a local or HuggingFace PEFT LoRA checkpoint.")
    p_rep.add_argument("--adapter", required=True, help="Local PEFT adapter dir OR HuggingFace Hub repo ID.")
    p_rep.add_argument("--output", required=True)
    p_rep.add_argument("--cov-cache", default=None, help="Optional covariance cache (.pt). Auto-generated if omitted.")
    p_rep.add_argument("--cache-repo", default=None, help="Optional HF dataset repo ID with precomputed Woodbury caches.")
    p_rep.add_argument("--base-model", default=None, help="Override base model ID if building cache automatically.")
    p_rep.add_argument("--protect", default=None, help="Optional .jsonl/.txt prompts specifying capability to protect.")
    p_rep.add_argument("--mode", default="balanced", choices=sorted(PRESETS))
    p_rep.add_argument("--alpha", type=float, default=None)
    p_rep.add_argument("--woodbury-rank", type=int, default=256)
    p_rep.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_rep.add_argument("--device", default=None)
    p_rep.set_defaults(func=_cmd_repair)

    # 3. diagnose
    p_diag = sub.add_parser("diagnose", help="Measure forgetting and preview repair candidates.")
    p_diag.add_argument("--adapter", required=True)
    p_diag.add_argument("--cov-cache", default=None)
    p_diag.add_argument("--base-model", default=None)
    p_diag.add_argument("--protect", default=None)
    p_diag.add_argument("--n-probes", type=int, default=40)
    p_diag.add_argument("--woodbury-rank", type=int, default=256)
    p_diag.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_diag.set_defaults(func=_cmd_diagnose)

    # 4. optimize
    p_opt = sub.add_parser("optimize", help="Optimize alpha given specialist eval JSONL and min retention.")
    p_opt.add_argument("--adapter", required=True)
    p_opt.add_argument("--eval-data", required=True, help="Specialist eval JSONL with `prompt` and `answer` fields.")
    p_opt.add_argument("--output", required=True)
    p_opt.add_argument("--cov-cache", default=None)
    p_opt.add_argument("--base-model", default=None)
    p_opt.add_argument("--protect", default=None)
    p_opt.add_argument("--min-retention", type=float, default=0.98)
    p_opt.add_argument("--match-mode", default="exact", choices=("exact", "numeric", "word"))
    p_opt.add_argument("--n-probes", type=int, default=40)
    p_opt.add_argument("--woodbury-rank", type=int, default=256)
    p_opt.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_opt.set_defaults(func=_cmd_optimize)

    # 5. merge
    p_mrg = sub.add_parser("merge", help="Data-free covariance-protected multi-LoRA merging (`joint` / `covsum` / `cov-isoc` / `fuse`).")
    p_mrg.add_argument("--adapters", nargs="+", required=True, help="Two or more local dirs or HuggingFace repo IDs.")
    p_mrg.add_argument("--output", required=True)
    p_mrg.add_argument("--cov-cache", default=None)
    p_mrg.add_argument("--base-model", default=None)
    p_mrg.add_argument("--protect", default=None)
    p_mrg.add_argument("--method", default="covsum", choices=("joint", "covsum", "cov-isoc", "fuse"))
    p_mrg.add_argument("--alpha", type=float, default=1.0)
    p_mrg.add_argument("--out-rank", type=int, default=None)
    p_mrg.add_argument("--weights", default=None, help="Optional comma-separated merge weights.")
    p_mrg.add_argument("--woodbury-rank", type=int, default=256)
    p_mrg.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    p_mrg.add_argument("--device", default=None)
    p_mrg.set_defaults(func=_cmd_merge)

    # 6. inspect (CPU-only offline inspection & prediction)
    p_ins = sub.add_parser("inspect", help="CPU-only offline LoRA inspection & repair prediction (zero LLM load).")
    p_ins.add_argument("--adapter", required=True, help="Local PEFT adapter directory (safetensors).")
    p_ins.add_argument("--cov-cache", required=True, help="Local precomputed woodbury_v1 cache (.pt).")
    p_ins.add_argument("--predictor", default=None, help="Optional JSON predictor file.")
    p_ins.add_argument("--features-only", action="store_true", help="Output raw features only (decision/alpha=null).")
    p_ins.add_argument("--alphas", default=None, help="Comma-separated candidate alphas (default: 0,0.1,0.5,1,3,5).")
    p_ins.add_argument("--cache-mode", default="real", choices=("real", "permuted", "identity"))
    p_ins.add_argument("--exact-direct", action="store_true", help="Use direct low-rank path instead of fast eigen path.")
    p_ins.add_argument("--cache-sha256", default=None, help="Optional expected SHA-256 of cov-cache.")
    p_ins.add_argument("--json", action="store_true", help="Print JSON output (default).")
    p_ins.set_defaults(func=_cmd_inspect)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
