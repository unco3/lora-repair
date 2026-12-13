"""
Unlabeled Base-Model Input Covariance Collection & Trace-Preserving Woodbury Caching for `lora-repair`.

Supports two cache formats:
  1. `woodbury_v1` (default, ~75x smaller, CPU-only 0.09s repair):
     Stores top-k eigenpairs (U_k in FP16, lam_k in FP32) plus residual tail mean tau_tail
     per unique input space (sharing q/k/v and gate/up).
       Sigma ≈ tau_tail * I + U_k (Lambda_k - tau_tail * I) U_k^T
       (I + alpha * Sigma)^{-1} = (1 / (1 + alpha * tau_tail)) * (I - U_k diag(c) U_k^T)
  2. `full_v0` (legacy exact full FP32 matrices, still fully supported for loading).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoTokenizer


ALL_LINEAR_SUFFIXES: Tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
)

# Built-in offline fallback general chat prompts (zero Wikipedia, zero task labels).
DEFAULT_GENERAL_PROMPTS: List[str] = [
    "Explain the difference between synchronous and asynchronous I/O in operating systems.",
    "Summarize three practical ways to reduce memory usage in a Python data pipeline.",
    "What are the main trade-offs between relational databases and document stores?",
    "Describe how public-key cryptography enables secure communication over untrusted networks.",
    "Give a concise overview of how photosynthesis converts sunlight into chemical energy.",
    "Explain why ocean currents strongly influence regional climates across continents.",
    "Compare merge sort and quicksort in terms of worst-case time complexity and memory footprint.",
    "What causes inflation in a modern economy, and how do central banks respond to it?",
    "Describe the role of unit testing versus integration testing in software engineering.",
    "Explain the basic physical principle behind how a lithium-ion battery charges and discharges.",
    "List four common causes of deadlock in concurrent programming and how to prevent them.",
    "How does HTTP/2 improve latency compared to HTTP/1.1 for modern web applications?",
    "Explain the difference between precision, recall, and F1 score in binary classification.",
    "Describe how a compiler translates high-level source code into executable machine instructions.",
    "What is the greenhouse effect, and why do trace gases have a large thermal impact?",
    "Compare TCP and UDP, giving a concrete use case where each protocol is preferred.",
    "Explain how garbage collection works in managed runtime environments.",
    "Summarize the key differences between supervised, unsupervised, and reinforcement learning.",
    "How do suspension bridges distribute traffic and wind loads safely into the ground?",
    "Explain what a hash collision is and two standard strategies for resolving it.",
    "Describe how DNS translates human-readable domain names into IP addresses.",
    "What are the advantages and risks of using caching in a distributed web architecture?",
    "Explain the concept of opportunity cost with a simple everyday example.",
    "How does an electric motor convert electrical current into rotational torque?",
    "Compare vertical scaling and horizontal scaling for cloud backend services.",
    "Describe the lifecycle of a star similar in mass to the Sun.",
    "Explain why floating-point arithmetic can produce small rounding errors in computers.",
    "What is the difference between authentication and authorization in API security?",
    "Summarize how vaccines train the human immune system to recognize pathogens.",
    "Explain the purpose of version control branching and pull requests in team development.",
    "How do optical fibers transmit data over long distances with minimal signal loss?",
    "Describe the basic steps involved in conducting a randomized controlled experiment.",
]


def load_prompts_from_file(path: str | Path, max_prompts: int = 256) -> List[str]:
    """
    Loads unlabeled protection prompts for `--protect <file>`.
    Supports:
      - `.jsonl`: reads `prompt`, `text`, `instruction`, or `question` field (or `messages` user turn)
      - `.txt` / other: one non-empty prompt per line.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Protect prompt file not found: {p}")
    prompts: List[str] = []
    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, str):
                text = obj
            elif isinstance(obj, dict):
                text = (
                    obj.get("prompt")
                    or obj.get("text")
                    or obj.get("instruction")
                    or obj.get("question")
                    or ""
                )
                if not text and isinstance(obj.get("messages"), list):
                    user_msgs = [m.get("content", "") for m in obj["messages"] if m.get("role") == "user"]
                    text = "\n".join(m for m in user_msgs if m)
            else:
                text = ""
            if text.strip():
                prompts.append(text.strip())
            if len(prompts) >= max_prompts:
                break
    else:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                prompts.append(line.strip())
            if len(prompts) >= max_prompts:
                break
    if not prompts:
        raise ValueError(f"No valid prompts found in {p}")
    return prompts


def load_unlabeled_chat_prompts(
    tokenizer: AutoTokenizer,
    n_prompts: int = 128,
    max_len: int = 128,
    custom_prompts: Optional[Sequence[str]] = None,
    seed: int = 42,
) -> List[torch.Tensor]:
    """
    Tokenizes unlabeled prompts in the model's native chat template.
    Priority: `custom_prompts` -> `tatsu-lab/alpaca` -> built-in `DEFAULT_GENERAL_PROMPTS`.
    """
    raw_prompts: List[str] = []
    if custom_prompts is not None:
        raw_prompts = [p.strip() for p in custom_prompts if p and p.strip()]
    else:
        try:
            from datasets import load_dataset

            rng = random.Random(seed)
            ds = load_dataset("tatsu-lab/alpaca", split="train")
            idxs = list(range(len(ds)))
            rng.shuffle(idxs)
            for i in idxs:
                ex = ds[i]
                inst = ex["instruction"].strip()
                inp = ex["input"].strip()
                if len(inst) >= 20:
                    raw_prompts.append(f"{inst}\n\n{inp}" if inp else inst)
                if len(raw_prompts) >= n_prompts:
                    break
        except Exception:
            raw_prompts = list(DEFAULT_GENERAL_PROMPTS)

    seqs: List[torch.Tensor] = []
    for p in raw_prompts[:n_prompts]:
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": p},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = f"User: {p}\nAssistant:"
        ids = tokenizer.encode(text, add_special_tokens=False)[:max_len]
        if len(ids) >= 8:
            seqs.append(torch.tensor(ids, dtype=torch.long))
    return seqs


@torch.no_grad()
def compress_covariance_to_woodbury(
    S: torch.Tensor,
    rank: int = 256,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compresses a trace-normalized PSD covariance matrix S (d x d, trace(S) = d)
    into a Trace-Preserving Woodbury low-rank factor:
        S ≈ tau_tail * I + U_k (Lambda_k - tau_tail * I) U_k^T
    Stored in FP16 U_k (d x k) + FP32 lam_k (k,) + scalar tau_tail (~75x smaller than FP32 full).
    """
    d = S.shape[0]
    k = min(rank, max(1, d - 1))
    run_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Sf = S.to(device=run_dev, dtype=torch.float32)
    Sf = 0.5 * (Sf + Sf.T)
    q = min(k + 32, d)
    U, lam, _ = torch.svd_lowrank(Sf, q=q, niter=2)
    U_k = U[:, :k]
    lam_k = lam[:k].clamp(min=0.0)
    tr_s = float(Sf.trace().item())
    tau_tail = max(0.0, (tr_s - float(lam_k.sum().item())) / max(1, d - k))
    return {
        "U": U_k.to(device="cpu", dtype=torch.float16),
        "lam": lam_k.to(device="cpu", dtype=torch.float32),
        "tau": float(tau_tail),
        "d": int(d),
    }


@torch.no_grad()
def collect_base_covariances(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    target_module_suffixes: Sequence[str] = ALL_LINEAR_SUFFIXES,
    n_prompts: int = 128,
    max_len: int = 128,
    custom_prompts: Optional[Sequence[str]] = None,
    woodbury_rank: Optional[int] = 256,
    device: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Collects trace-normalized input covariances for every `nn.Linear` module matching
    `target_module_suffixes` (defaults to all 7 Transformer linear layers).

    When `woodbury_rank` is set (default: 256), returns a compact Trace-Preserving Woodbury
    dictionary (`format == "woodbury_v1"`) that is ~75x smaller (~416 MB for Llama-8B all-linear)
    and enables CPU-only <0.1s LoRA repair. Pass `woodbury_rank=None` for full FP32 matrices.
    """
    model.eval()
    run_device = device or str(next(model.parameters()).device)
    seqs = load_unlabeled_chat_prompts(
        tokenizer, n_prompts=n_prompts, max_len=max_len, custom_prompts=custom_prompts, seed=seed
    )
    if not seqs:
        raise ValueError("No valid unlabeled prompts were available to collect covariances.")

    suffix_set = set(target_module_suffixes)
    matched: List[Tuple[str, nn.Linear]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in suffix_set
    ]
    if not matched:
        raise ValueError(f"No nn.Linear modules matched suffixes {sorted(suffix_set)}.")

    gpu_sums: Dict[str, torch.Tensor] = {}
    cpu_acts: Dict[str, List[torch.Tensor]] = {}
    tok_counts: Dict[str, int] = {}
    canonical_of: Dict[str, str] = {}
    hooked = set()
    hooks = []

    def _make_hook(canon: str, dim: int):
        if dim <= 4096:
            def _hk_small(_m, inp, _out):
                x = inp[0].detach().float().reshape(-1, dim)
                g = x.T @ x
                if canon not in gpu_sums:
                    gpu_sums[canon] = g
                    tok_counts[canon] = x.shape[0]
                else:
                    gpu_sums[canon].add_(g)
                    tok_counts[canon] += x.shape[0]
            return _hk_small
        else:
            cpu_acts[canon] = []
            def _hk_large(_m, inp, _out):
                x = inp[0].detach().reshape(-1, dim).to(device="cpu", dtype=torch.bfloat16)
                cpu_acts[canon].append(x)
                tok_counts[canon] = tok_counts.get(canon, 0) + x.shape[0]
            return _hk_large

    for name, mod in matched:
        parts = name.split(".")
        proj = parts[-1]
        parent = ".".join(parts[:-1])
        if proj in ("q_proj", "k_proj", "v_proj"):
            canon = f"{parent}.__qkv_in__"
        elif proj in ("gate_proj", "up_proj"):
            canon = f"{parent}.__gateup_in__"
        else:
            canon = name
        canonical_of[name] = canon
        if canon not in hooked:
            hooked.add(canon)
            hooks.append(mod.register_forward_hook(_make_hook(canon, mod.in_features)))

    try:
        for sq in seqs:
            model(input_ids=sq.unsqueeze(0).to(run_device), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    # Build either Woodbury compressed factors or Full FP32 matrices per canonical input group
    if woodbury_rank is not None:
        factors: Dict[str, Dict[str, Any]] = {}
        for canon, g in gpu_sums.items():
            n_tok = max(1, tok_counts[canon])
            S = g / float(n_tok)
            d_in = S.shape[0]
            S.div_(max(float(S.trace().item()) / float(d_in), 1e-8))
            factors[canon] = compress_covariance_to_woodbury(S, rank=woodbury_rank, device=run_device)
        gpu_sums.clear()

        for canon, chunks in cpu_acts.items():
            X = torch.cat(chunks, dim=0)
            chunks.clear()
            d_in = X.shape[1]
            g = torch.zeros((d_in, d_in), dtype=torch.float32, device=run_device)
            for start in range(0, X.shape[0], 2048):
                xb = X[start:start + 2048].to(device=run_device, dtype=torch.float32)
                g.addmm_(xb.T, xb)
            del X
            n_tok = max(1, tok_counts[canon])
            S = g / float(n_tok)
            S.div_(max(float(S.trace().item()) / float(d_in), 1e-8))
            factors[canon] = compress_covariance_to_woodbury(S, rank=woodbury_rank, device=run_device)
            del g, S
        cpu_acts.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "format": "woodbury_v1",
            "rank": int(woodbury_rank),
            "factors": factors,
            "module_to_factor": canonical_of,
        }

    cov_by_canon: Dict[str, torch.Tensor] = {}
    for canon, g in gpu_sums.items():
        n_tok = max(1, tok_counts[canon])
        S = g / float(n_tok)
        d_in = S.shape[0]
        S.div_(max(float(S.trace().item()) / float(d_in), 1e-8))
        cov_by_canon[canon] = S.cpu().to(torch.float32)
    gpu_sums.clear()

    for canon, chunks in cpu_acts.items():
        X = torch.cat(chunks, dim=0)
        chunks.clear()
        d_in = X.shape[1]
        g = torch.zeros((d_in, d_in), dtype=torch.float32, device=run_device)
        for start in range(0, X.shape[0], 2048):
            xb = X[start:start + 2048].to(device=run_device, dtype=torch.float32)
            g.addmm_(xb.T, xb)
        del X
        n_tok = max(1, tok_counts[canon])
        S = g / float(n_tok)
        S.div_(max(float(S.trace().item()) / float(d_in), 1e-8))
        cov_by_canon[canon] = S.cpu().to(torch.float32)
        del g, S
    cpu_acts.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {name: cov_by_canon[canonical_of[name]] for name, _ in matched}


def is_woodbury_cache(covariances: Dict[str, Any]) -> bool:
    return isinstance(covariances, dict) and covariances.get("format") == "woodbury_v1"


def save_covariance_cache(
    path: str | Path,
    base_model_id: str,
    covariances: Dict[str, Any],
    metadata: Optional[Dict] = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "base_model_id": base_model_id,
        "covariances": covariances,
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_covariance_cache(path: str | Path) -> Tuple[str, Dict[str, Any], Dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return payload["base_model_id"], payload["covariances"], payload.get("metadata", {})
