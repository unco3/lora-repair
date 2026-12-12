"""Command-line interface for `lora-repair`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_repair.covariance import (
    collect_base_covariances,
    load_covariance_cache,
    save_covariance_cache,
)
from lora_repair.repair import PRESETS, repair_peft_adapter


def _cmd_cache_cov(args: argparse.Namespace) -> int:
    print(f"[lora-repair] Loading frozen base model: {args.base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    suffixes = [s.strip() for s in args.target_modules.split(",") if s.strip()]
    covs = collect_base_covariances(
        model, tokenizer, target_module_suffixes=suffixes, n_prompts=args.n_prompts, max_len=args.max_len
    )
    out = save_covariance_cache(
        args.output,
        base_model_id=args.base_model,
        covariances=covs,
        metadata={"target_modules": suffixes, "n_prompts": args.n_prompts, "max_len": args.max_len},
    )
    print(f"[lora-repair] Saved {len(covs)} normalized layer covariances -> {out}", flush=True)
    return 0


def _cmd_repair(args: argparse.Namespace) -> int:
    if args.cov_cache:
        base_id, covs, _ = load_covariance_cache(args.cov_cache)
        print(f"[lora-repair] Loaded cached covariances ({len(covs)} modules, base={base_id})", flush=True)
    else:
        if not args.base_model:
            print("Error: Provide either --cov-cache or --base-model.", file=sys.stderr)
            return 2
        cfg_path = Path(args.adapter) / "adapter_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            suffixes = cfg.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
        else:
            suffixes = ["q_proj", "k_proj", "v_proj", "o_proj"]
        print(f"[lora-repair] Loading base model {args.base_model} for covariance collection ({suffixes})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        covs = collect_base_covariances(
            model, tokenizer, target_module_suffixes=suffixes, n_prompts=args.n_prompts, max_len=args.max_len
        )
        if args.save_cov_cache:
            save_covariance_cache(args.save_cov_cache, args.base_model, covs)
            print(f"[lora-repair] Cached covariances -> {args.save_cov_cache}", flush=True)

    manifest = repair_peft_adapter(
        adapter_dir=args.adapter,
        output_dir=args.output,
        covariances=covs,
        alpha=args.alpha,
        mode=args.mode,
    )
    print(f"[lora-repair] Repaired PEFT adapter saved -> {args.output}", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lora-repair",
        description="Zero-retraining closed-form post-hoc catastrophic forgetting repair for PEFT LoRA adapters.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cov = sub.add_parser("cache-cov", help="Precompute and cache normalized base-model general chat covariances.")
    p_cov.add_argument("--base-model", required=True, help="HuggingFace model ID or local path.")
    p_cov.add_argument("--output", required=True, help="Output .pt cache file path.")
    p_cov.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj", help="Comma-separated linear suffixes.")
    p_cov.add_argument("--n-prompts", type=int, default=128)
    p_cov.add_argument("--max-len", type=int, default=96)
    p_cov.set_defaults(func=_cmd_cache_cov)

    p_rep = sub.add_parser("repair", help="Repair an existing PEFT LoRA adapter directory without retraining.")
    p_rep.add_argument("--adapter", required=True, help="Input PEFT LoRA directory (containing adapter_model.safetensors/bin).")
    p_rep.add_argument("--output", required=True, help="Output directory for the repaired PEFT LoRA.")
    p_rep.add_argument("--cov-cache", default=None, help="Precomputed covariance .pt file (enables <1s repair without loading base LLM).")
    p_rep.add_argument("--base-model", default=None, help="Base LLM ID/path if --cov-cache is not supplied.")
    p_rep.add_argument("--save-cov-cache", default=None, help="Optional path to save computed covariances for reuse.")
    p_rep.add_argument("--mode", choices=sorted(PRESETS.keys()), default="balanced", help="Preset repair strength: balanced (alpha=1.0) or strict (alpha=5.0).")
    p_rep.add_argument("--alpha", type=float, default=None, help="Explicit Tikhonov repair strength alpha (overrides --mode).")
    p_rep.add_argument("--n-prompts", type=int, default=128)
    p_rep.add_argument("--max-len", type=int, default=96)
    p_rep.set_defaults(func=_cmd_repair)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
