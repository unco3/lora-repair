"""
Closed-Form Post-Hoc Tikhonov LoRA Repair & Multi-LoRA Merging (`lora-repair`).

Supports:
  1. Single-LoRA post-hoc forgetting repair (`repair_lora_state_dict`, `repair_peft_adapter`):
       A_l_repaired = A_l (I + alpha * Sigma_gen_l)^{-1}
     - Uses Trace-Preserving Woodbury factors (`woodbury_v1`) purely on CPU in <0.1s (zero GPU!)
       or exact Cholesky solve on full FP32 caches.
     - Directly accepts either a local directory or a HuggingFace Hub repo ID.
  2. Multi-LoRA covariance-protected merging (`merge_lora_state_dicts`, `merge_peft_adapters`):
     - `covsum`: applies LORA-REPAIR per adapter, then sums into a single merged rank-r_out PEFT LoRA.
     - `fuse`:   applies LORA-REPAIR per adapter + closed-form TSV polar orthogonalization.
"""

from __future__ import annotations

import json
import math
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from lora_repair.covariance import is_woodbury_cache


PRESETS: Dict[str, float] = {
    "identity": 0.0,
    "light": 0.1,
    "balanced": 1.0,
    "strict": 5.0,
}


def _canonical_module_name(lora_key: str) -> str:
    """
    Maps a PEFT `lora_A` / `lora_B` weight key to the corresponding base-model `nn.Linear` module path.
    Example:
      `base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight`
        -> `model.layers.0.self_attn.q_proj`
    """
    name = lora_key
    for prefix in ("base_model.model.", "base_model."):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for tag in (".lora_A", ".lora_B"):
        idx = name.find(tag)
        if idx != -1:
            name = name[:idx]
            break
    return name


def _resolve_key(mod_name: str, mapping: Dict[str, Any]) -> Optional[str]:
    if mod_name in mapping:
        return mod_name
    if mod_name.startswith("model.") and mod_name[6:] in mapping:
        return mod_name[6:]
    if f"model.{mod_name}" in mapping:
        return f"model.{mod_name}"
    return None


def resolve_adapter_dir(adapter_ref: str | Path) -> Path:
    """Resolves a local adapter directory OR downloads a HuggingFace Hub PEFT repo automatically."""
    p = Path(adapter_ref)
    if p.exists() and p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        repo_id=str(adapter_ref),
        allow_patterns=["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin", "README.md"],
    )
    return Path(local_dir)


def read_adapter_config(adapter_dir: str | Path) -> Dict[str, Any]:
    cfg_path = resolve_adapter_dir(adapter_dir) / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found in {adapter_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


@torch.no_grad()
def _repair_A_woodbury(A: torch.Tensor, factor: Dict[str, Any], alpha: float) -> torch.Tensor:
    """
    Trace-Preserving Woodbury closed-form solve on CPU/GPU in O(r * k * d):
        (I + alpha * (tau * I + U (Lam - tau I) U^T))^{-1}
          = (1 / (1 + alpha * tau)) * (I - U diag(alpha*(lam - tau)/(1 + alpha*lam)) U^T)
    """
    U = factor["U"].to(device=A.device, dtype=torch.float32)       # (d, k)
    lam = factor["lam"].to(device=A.device, dtype=torch.float32)   # (k,)
    tau = float(factor.get("tau", 0.0))
    coeff = (alpha * (lam - tau)) / (1.0 + alpha * lam)            # (k,)
    AU = A @ U                                                     # (r, k)
    return (A - (AU * coeff.unsqueeze(0)) @ U.T) / (1.0 + alpha * tau)


@torch.no_grad()
def repair_lora_state_dict(
    state_dict: Dict[str, torch.Tensor],
    covariances: Dict[str, Any],
    alpha: float = 1.0,
    device: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Repairs all matched `lora_A` matrices in a PEFT LoRA state_dict:
        A_l' = A_l (I + alpha * Sigma_l)^{-1}

    Automatically uses CPU-only O(r*k*d) Woodbury solve when `covariances` is `woodbury_v1`,
    or ref-counted Cholesky solve for full FP32 covariance dictionaries.
    """
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0.0, got {alpha}")

    t0 = time.perf_counter()
    woodbury = is_woodbury_cache(covariances)
    # Woodbury is O(r*k*d) -> runs in <0.1s on CPU with zero GPU needed!
    run_device = device or ("cpu" if woodbury else ("cuda" if torch.cuda.is_available() else "cpu"))
    repaired = {k: v.clone() for k, v in state_dict.items()}

    n_repaired = 0
    n_skipped = 0
    norm_ratios: List[float] = []

    if woodbury:
        factors = covariances["factors"]
        mod_to_fac = covariances["module_to_factor"]
        for key, tensor in state_dict.items():
            if ".lora_A" not in key or not key.endswith(".weight"):
                continue
            if alpha == 0.0:
                n_repaired += 1
                norm_ratios.append(1.0)
                continue
            mod_name = _canonical_module_name(key)
            mk = _resolve_key(mod_name, mod_to_fac)
            if mk is None:
                n_skipped += 1
                continue
            fac = factors[mod_to_fac[mk]]
            if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] != fac["U"].shape[0]:
                n_skipped += 1
                continue
            A = tensor.to(device=run_device, dtype=torch.float32)
            old_norm = float(A.norm().item())
            A_new = _repair_A_woodbury(A, fac, alpha)
            new_norm = float(A_new.norm().item())
            norm_ratios.append(new_norm / max(old_norm, 1e-8))
            repaired[key] = A_new.to(device=tensor.device, dtype=tensor.dtype)
            n_repaired += 1
    else:
        matched_keys = []
        ref_counts: Dict[int, int] = {}
        for key in state_dict:
            if ".lora_A" not in key or not key.endswith(".weight"):
                continue
            mod_name = _canonical_module_name(key)
            cov_key = _resolve_key(mod_name, covariances)
            matched_keys.append((key, cov_key))
            if cov_key is not None and alpha > 0.0:
                ptr = covariances[cov_key].data_ptr()
                ref_counts[ptr] = ref_counts.get(ptr, 0) + 1

        chol_cache: Dict[int, torch.Tensor] = {}
        for key, cov_key in matched_keys:
            tensor = state_dict[key]
            if alpha == 0.0:
                n_repaired += 1
                norm_ratios.append(1.0)
                continue
            if cov_key is None:
                n_skipped += 1
                continue

            cov = covariances[cov_key]
            if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] != cov.shape[0]:
                n_skipped += 1
                continue
            ptr = cov.data_ptr()
            if ptr not in chol_cache:
                S = cov.to(device=run_device, dtype=torch.float32)
                M = 0.5 * (S + S.T)
                M.mul_(alpha)
                M.diagonal().add_(1.0)
                chol_cache[ptr] = torch.linalg.cholesky(M)
                del S, M

            A = tensor.to(device=run_device, dtype=torch.float32)
            old_norm = float(A.norm().item())
            A_new = torch.cholesky_solve(A.T, chol_cache[ptr]).T
            new_norm = float(A_new.norm().item())
            norm_ratios.append(new_norm / max(old_norm, 1e-8))
            repaired[key] = A_new.to(device=tensor.device, dtype=tensor.dtype)
            n_repaired += 1

            ref_counts[ptr] -= 1
            if ref_counts[ptr] <= 0:
                del chol_cache[ptr]

        chol_cache.clear()
        if run_device.startswith("cuda"):
            torch.cuda.empty_cache()

    total_lora = n_repaired + n_skipped
    stats = {
        "alpha": float(alpha),
        "cache_format": "woodbury_v1" if woodbury else "full_v0",
        "modules_repaired": n_repaired,
        "modules_skipped": n_skipped,
        "coverage_ratio": round(n_repaired / max(1, total_lora), 4),
        "mean_A_norm_retention": round(sum(norm_ratios) / max(1, len(norm_ratios)), 4),
        "repair_sec": round(time.perf_counter() - t0, 4),
    }
    return repaired, stats


def load_adapter_weights(adapter_dir: Path) -> Tuple[Dict[str, torch.Tensor], Path, bool]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        return load_file(str(st_path)), st_path, True
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=True), bin_path, False
    raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin found in {adapter_dir}")


def save_adapter_weights(state_dict: Dict[str, torch.Tensor], out_dir: Path, is_safetensors: bool = True) -> Path:
    if is_safetensors:
        from safetensors.torch import save_file

        out_path = out_dir / "adapter_model.safetensors"
        save_file({k: v.contiguous().cpu() for k, v in state_dict.items()}, str(out_path))
        return out_path
    out_path = out_dir / "adapter_model.bin"
    torch.save({k: v.cpu() for k, v in state_dict.items()}, out_path)
    return out_path


def repair_peft_adapter(
    adapter_dir: str | Path,
    output_dir: str | Path,
    covariances: Dict[str, Any],
    alpha: Optional[float] = None,
    mode: str = "balanced",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Repairs a PEFT LoRA checkpoint directory (or HuggingFace Hub repo ID) and writes a
    drop-in compatible repaired PEFT adapter to `output_dir`.
    """
    if alpha is None:
        if mode not in PRESETS:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {sorted(PRESETS)} or pass explicit alpha.")
        use_alpha = PRESETS[mode]
    else:
        use_alpha = float(alpha)

    src = resolve_adapter_dir(adapter_dir)
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    for fname in ("adapter_config.json", "README.md"):
        fsrc = src / fname
        if fsrc.exists():
            shutil.copy2(fsrc, dst / fname)

    state_dict, _, is_st = load_adapter_weights(src)
    repaired_sd, stats = repair_lora_state_dict(state_dict, covariances, alpha=use_alpha, device=device)
    save_adapter_weights(repaired_sd, dst, is_safetensors=is_st)

    manifest = {
        "source_adapter": str(adapter_dir),
        "output_adapter": str(dst),
        "mode": mode if alpha is None else "custom",
        **stats,
    }
    (dst / "lora_repair_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@torch.no_grad()
def _apply_cov_power_single(
    A: torch.Tensor,
    covariances: Dict[str, Any],
    mod_name: str,
    alpha: float,
    power: float,
) -> Tuple[torch.Tensor, bool]:
    """Computes A @ (I + alpha * Sigma_mod)^{power} for both woodbury_v1 and full FP32 caches.
    Returns `(transformed_A, matched_covariance)`.
    """
    if alpha <= 0.0 or power == 0.0:
        return A, True
    if is_woodbury_cache(covariances):
        mod_to_fac = covariances["module_to_factor"]
        mk = _resolve_key(mod_name, mod_to_fac)
        if mk is None:
            return A, False
        fac = covariances["factors"][mod_to_fac[mk]]
        if A.shape[1] != fac["U"].shape[0]:
            return A, False
        dev = A.device
        U = fac["U"].to(device=dev, dtype=torch.float32)
        lam = fac["lam"].to(device=dev, dtype=torch.float32)
        tau = float(fac["tau"])
        g_tail = (1.0 + alpha * tau) ** power
        g_k = (1.0 + alpha * lam) ** power
        coeff = g_k - g_tail
        return g_tail * A + ((A @ U) * coeff.unsqueeze(0)) @ U.T, True
    else:
        mk = _resolve_key(mod_name, covariances)
        if mk is None:
            return A, False
        S = covariances[mk]
        if S.shape[0] != A.shape[1]:
            return A, False
        dev = A.device
        d = S.shape[0]
        M = torch.eye(d, dtype=torch.float32, device=dev) + float(alpha) * S.to(device=dev, dtype=torch.float32)
        M = 0.5 * (M + M.T)
        if power == -1.0:
            L = torch.linalg.cholesky(M)
            return torch.cholesky_solve(A.T, L).T, True
        evals, evecs = torch.linalg.eigh(M)
        inv_p = evals.clamp(min=1e-12).pow(power)
        return ((A @ evecs) * inv_p.unsqueeze(0)) @ evecs.T, True


@torch.no_grad()
def merge_lora_state_dicts(
    adapters: Sequence[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]],
    covariances: Dict[str, Any],
    alpha: float = 1.0,
    method: str = "covsum",
    out_rank: Optional[int] = None,
    weights: Optional[Sequence[float]] = None,
    device: Optional[str] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
    """
    Data-free covariance-protected multi-LoRA merging:
      - `joint`:    global optimal rank-r minimizer X* = [M C^{-1/2}]_r C^{-1/2} of ||X - M||_F^2 + alpha tr(X Sigma X^T).
      - `covsum`:   Repair-then-Compress [M C^{-1}]_r (near-optimal backward-compatible default).
      - `cov-isoc`: covariance filtering + Iso-C singular-value flattening Polar_r(M C^{-1}) (strong on heterogeneous-scale LoRAs).
      - `fuse`:     covariance filtering + per-adapter TSV polar orthogonalization (backward-compatible).
    Returns `(merged_state_dict, merged_adapter_config, stats)`.
    """
    if len(adapters) < 2:
        raise ValueError("merge_lora_state_dicts requires at least 2 adapters.")
    if method not in ("joint", "covsum", "cov-isoc", "fuse"):
        raise ValueError(f"Unknown merge method '{method}'. Choose 'joint', 'covsum', 'cov-isoc', or 'fuse'.")

    t0 = time.perf_counter()
    run_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ws = list(weights) if weights is not None else [1.0] * len(adapters)
    if len(ws) != len(adapters):
        raise ValueError(f"Expected {len(adapters)} weights to match adapters, got {len(ws)}.")

    # Step 1: Extract (and for non-joint methods, repair) each adapter individually with base covariance
    repaired_pairs: List[Dict[str, Tuple[torch.Tensor, torch.Tensor, float, str, str]]] = []
    all_mods = set()
    max_r = 0
    non_joint_repaired_total = 0
    non_joint_skipped_total = 0
    for (sd, cfg), w_k in zip(adapters, ws):
        if method == "joint":
            src_sd = sd
        else:
            src_sd, rep_stats = repair_lora_state_dict(
                sd, covariances, alpha=alpha, device="cpu" if is_woodbury_cache(covariances) else run_dev
            )
            non_joint_repaired_total += int(rep_stats.get("modules_repaired", 0))
            non_joint_skipped_total += int(rep_stats.get("modules_skipped", 0))
        r_def = int(cfg.get("r", 16))
        a_def = float(cfg.get("lora_alpha", r_def))
        use_rs = bool(cfg.get("use_rslora", False))
        mod_dict: Dict[str, Dict[str, Any]] = {}
        for k, v in src_sd.items():
            if ".lora_A" in k and k.endswith(".weight"):
                m = _canonical_module_name(k)
                mod_dict.setdefault(m, {})["A"] = v
                mod_dict[m]["A_key"] = k
            elif ".lora_B" in k and k.endswith(".weight"):
                m = _canonical_module_name(k)
                mod_dict.setdefault(m, {})["B"] = v
                mod_dict[m]["B_key"] = k
        clean_mod = {}
        for m, d in mod_dict.items():
            if "A" in d and "B" in d:
                r = d["A"].shape[0]
                if r == 0 or d["B"].numel() == 0:
                    continue
                max_r = max(max_r, r)
                sc = (a_def / math.sqrt(r) if use_rs else a_def / r) * float(w_k)
                clean_mod[m] = (d["A"], d["B"], sc, d["A_key"], d["B_key"])
                all_mods.add(m)
        repaired_pairs.append(clean_mod)

    target_rank = int(out_rank or max_r)
    merged_sd: Dict[str, torch.Tensor] = {}
    joint_cov_matched = 0

    for m in sorted(all_mods):
        present = [rp[m] for rp in repaired_pairs if m in rp]
        ref_dtype = present[0][0].dtype
        a_key, b_key = present[0][3], present[0][4]

        if method in ("joint", "covsum", "cov-isoc"):
            # Exact O(d * R^2) low-rank factorization of sum_k (sc_k * B_k @ A_k) = B_cat @ A_cat
            B_cat = torch.cat([B.to(device=run_dev, dtype=torch.float32) * sc for _, B, sc, _, _ in present], dim=1)
            A_cat = torch.cat([A.to(device=run_dev, dtype=torch.float32) for A, _, _, _, _ in present], dim=0)
            if method == "joint":
                A_in, matched = _apply_cov_power_single(A_cat, covariances, m, alpha=alpha, power=-0.5)
                if matched:
                    joint_cov_matched += 1
            else:
                A_in = A_cat
            Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
            Qa, Ra = torch.linalg.qr(A_in.T, mode="reduced")
            Um, S, Vhm = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
            k = min(target_rank, S.shape[0])
            S_k = S[:k].clone()
            if method == "cov-isoc" and k > 0 and float(S_k[0].item()) > 0.0:
                # Flatten ONLY numerically non-zero singular directions (avoid amplifying rank-deficient noise!)
                tol = float(S_k[0].item()) * 1e-5
                eff_k = int((S_k > tol).sum().item())
                if eff_k > 0:
                    orig_norm = torch.linalg.norm(S_k[:eff_k]).clamp(min=1e-12)
                    S_k[:eff_k] = orig_norm / math.sqrt(eff_k)
                    if eff_k < k:
                        S_k[eff_k:] = 0.0
            sq = torch.sqrt(S_k.clamp(min=0.0))
            B_out = (Qb @ Um[:, :k]) * sq.unsqueeze(0)
            A_out = sq.unsqueeze(1) * (Vhm[:k, :] @ Qa.T)
            if method == "joint":
                A_out, _ = _apply_cov_power_single(A_out, covariances, m, alpha=alpha, power=-0.5)
        else:
            # TSV Polar orthogonalization via thin QR-SVD per task (also O(d * R^2) without dense SVD!)
            Us, Ss, Vs = [], [], []
            for A, B, sc, _, _ in present:
                Bf = B.to(device=run_dev, dtype=torch.float32)
                Af = A.to(device=run_dev, dtype=torch.float32)
                Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
                Qa, Ra = torch.linalg.qr(Af.T, mode="reduced")
                U, S, Vh = torch.linalg.svd((Rb @ Ra.T) * abs(sc), full_matrices=False)
                Us.append(Qb @ U)
                Ss.append(S if sc >= 0 else -S)
                Vs.append(Qa @ Vh.T)
            U_cat = torch.cat(Us, dim=1)
            V_cat = torch.cat(Vs, dim=1)
            S_cat = torch.cat(Ss, dim=0)
            Uu, _, Vhu = torch.linalg.svd(U_cat, full_matrices=False)
            Uv, _, Vhv = torch.linalg.svd(V_cat, full_matrices=False)
            U_orth = Uu @ Vhu  # (d_out, R) orthonormal
            V_orth = Uv @ Vhv  # (d_in,  R) orthonormal
            # Already in exact SVD form U_orth diag(S_cat) V_orth^T -> simply pick top-k by |S_cat|!
            order = torch.argsort(S_cat.abs(), descending=True)
            k = min(target_rank, S_cat.shape[0])
            idx = order[:k]
            s_top = S_cat[idx]
            sq = torch.sqrt(s_top.abs().clamp(min=0.0))
            signs = torch.where(s_top >= 0, torch.ones_like(s_top), -torch.ones_like(s_top))
            B_out = U_orth[:, idx] * (sq * signs).unsqueeze(0)
            A_out = sq.unsqueeze(1) * V_orth[:, idx].T

        if k < target_rank:
            pad_b = torch.zeros((B_out.shape[0], target_rank - k), device=run_dev, dtype=torch.float32)
            pad_a = torch.zeros((target_rank - k, A_out.shape[1]), device=run_dev, dtype=torch.float32)
            B_out = torch.cat([B_out, pad_b], dim=1)
            A_out = torch.cat([A_out, pad_a], dim=0)
        merged_sd[a_key] = A_out.to(device="cpu", dtype=ref_dtype)
        merged_sd[b_key] = B_out.to(device="cpu", dtype=ref_dtype)

    merged_cfg = dict(adapters[0][1])
    merged_cfg["r"] = target_rank
    merged_cfg["lora_alpha"] = target_rank
    merged_cfg["use_rslora"] = False
    merged_cfg["target_modules"] = sorted({m.split(".")[-1] for m in all_mods})

    # Verify covariance cache compatibility when alpha > 0
    if method == "joint":
        cov_matched = joint_cov_matched
        cov_total = len(all_mods)
    else:
        cov_matched = non_joint_repaired_total
        cov_total = non_joint_repaired_total + non_joint_skipped_total
    cov_match_rate = (cov_matched / cov_total) if cov_total > 0 else 0.0
    if alpha > 0.0 and cov_total > 0:
        if cov_matched == 0:
            raise ValueError(
                "Covariance cache matched 0 modules (0% match rate) with alpha > 0. "
                "Verify that the covariance cache matches the base model / target modules, or pass alpha=0.0 explicitly."
            )
        if cov_matched < cov_total:
            warnings.warn(
                f"Covariance cache partially matched {cov_matched}/{cov_total} modules "
                f"({cov_match_rate * 100:.1f}%). Unmatched modules were left unfiltered.",
                RuntimeWarning,
                stacklevel=2,
            )

    stats = {
        "method": method,
        "alpha": float(alpha),
        "n_adapters": len(adapters),
        "out_rank": target_rank,
        "modules_merged": len(all_mods),
        "cov_matched_modules": cov_matched,
        "cov_total_modules": cov_total,
        "cov_match_rate": round(cov_match_rate, 4),
        "merge_sec": round(time.perf_counter() - t0, 3),
    }
    return merged_sd, merged_cfg, stats


def merge_peft_adapters(
    adapter_dirs: Sequence[str | Path],
    output_dir: str | Path,
    covariances: Dict[str, Any],
    alpha: float = 1.0,
    method: str = "covsum",
    out_rank: Optional[int] = None,
    weights: Optional[Sequence[float]] = None,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    loaded = []
    for ad in adapter_dirs:
        p = resolve_adapter_dir(ad)
        cfg = read_adapter_config(p)
        sd, _, _ = load_adapter_weights(p)
        loaded.append((sd, cfg))

    merged_sd, merged_cfg, stats = merge_lora_state_dicts(
        loaded, covariances, alpha=alpha, method=method, out_rank=out_rank, weights=weights, device=device
    )
    dst = Path(output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "adapter_config.json").write_text(json.dumps(merged_cfg, indent=2), encoding="utf-8")
    save_adapter_weights(merged_sd, dst, is_safetensors=True)
    manifest = {"source_adapters": [str(a) for a in adapter_dirs], "output_adapter": str(dst), **stats}
    (dst / "lora_repair_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
