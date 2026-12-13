"""
CPU-Only Offline LoRA Adapter Inspection & Feature Extraction (`lora_repair.inspect_adapter`).

Strictly prohibits loading base LLM weights, GPU inference, network access, or auto-building
caches. Extracts exact low-rank covariance-weighted diagnostics N(a), D(a), L(a) using
existing `woodbury_v1` (or full FP32) caches in O(r * k * d) on CPU without ever materializing
dense (d_out x d_in) or (d_in x d_in) matrices.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from safetensors.torch import load_file as safetensors_load_file

from .covariance import is_woodbury_cache, load_covariance_cache
from .repair import _canonical_module_name, _repair_A_woodbury, _resolve_key, read_adapter_config

SCHEMA_VERSION = "paper3_inspect_v1"
DEFAULT_CANDIDATE_ALPHAS: Tuple[float, ...] = (0.0, 0.1, 0.5, 1.0, 3.0, 5.0)
ATTN_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_SUFFIXES = ("gate_proj", "up_proj", "down_proj")
EPS = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_layer_index(mod_name: str) -> Optional[int]:
    m = re.search(r"layers\.(\d+)\.", mod_name)
    return int(m.group(1)) if m else None


def _is_mlp_module(mod_name: str) -> bool:
    return mod_name.split(".")[-1] in MLP_SUFFIXES


def _is_attn_module(mod_name: str) -> bool:
    return mod_name.split(".")[-1] in ATTN_SUFFIXES


def _permute_woodbury_factor(fac: Dict[str, Any], seed: int = 12345) -> Dict[str, Any]:
    """Fixed-seed random coordinate permutation of U rows (preserves rank & eigenvalue spectrum)."""
    U = fac["U"]
    d = U.shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed + d)
    perm = torch.randperm(d, generator=g)
    return {"U": U[perm], "lam": fac["lam"], "tau": fac["tau"], "d": fac["d"]}


def _identity_woodbury_factor(d: int) -> Dict[str, Any]:
    """Exact Sigma = I represented in Woodbury format (tau=1.0, lam=1.0, k=1)."""
    U = torch.zeros((d, 1), dtype=torch.float32)
    U[0, 0] = 1.0
    return {"U": U, "lam": torch.ones(1, dtype=torch.float32), "tau": 1.0, "d": int(d)}


@torch.no_grad()
def compute_module_ndl_direct(
    B: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    fac: Dict[str, Any],
    alphas: Sequence[float],
) -> Dict[float, Tuple[float, float, float]]:
    """
    Reference direct low-rank computation of N(a), D(a), L(a) without forming dense W or Sigma:
        H = B^T B
        N(a) = s^2 tr(H A_a A_a^T)
        D(a) = s^2 tr(H A_a Sigma A_a^T)
        L(a) = s^2 tr(H (A - A_a)(A - A_a)^T)
    where A_a Sigma A_a^T = tau * A_a A_a^T + (A_a U) diag(lam - tau) (A_a U)^T.
    """
    Bf = B.to(device="cpu", dtype=torch.float32)
    Af = A.to(device="cpu", dtype=torch.float32)
    U = fac["U"].to(device="cpu", dtype=torch.float32)
    lam = fac["lam"].to(device="cpu", dtype=torch.float32)
    tau = float(fac["tau"])
    s2 = float(scale) * float(scale)
    H = Bf.T @ Bf  # (r, r)

    out: Dict[float, Tuple[float, float, float]] = {}
    for a in alphas:
        af = float(a)
        Aa = Af if af == 0.0 else _repair_A_woodbury(Af, fac, af)
        G_aa = Aa @ Aa.T  # (r, r)
        N_val = s2 * float((H * G_aa).sum().item())

        AaU = Aa @ U  # (r, k)
        # (Aa U) diag(lam - tau) (Aa U)^T
        Sigma_aa = tau * G_aa + (AaU * (lam - tau).unsqueeze(0)) @ AaU.T
        D_val = s2 * float((H * Sigma_aa).sum().item())

        diff = Af - Aa
        L_val = s2 * float((H * (diff @ diff.T)).sum().item())
        out[af] = (max(0.0, N_val), max(0.0, D_val), max(0.0, L_val))
    return out


@torch.no_grad()
def compute_module_ndl_fast(
    B: torch.Tensor,
    A: torch.Tensor,
    scale: float,
    fac: Dict[str, Any],
    alphas: Sequence[float],
) -> Tuple[Dict[float, Tuple[float, float, float]], bool]:
    """
    Fast candidate-shared eigen-energy path:
        e_j = s^2 (A u_j)^T H (A u_j),   e_tail = N(0) - sum_j e_j
        f_j = 1 / (1 + a * lam_j),       f_tail = 1 / (1 + a * tau)
    Automatically falls back to `compute_module_ndl_direct` if e_tail < -1e-4 * max(N0, 1.0)
    due to FP16 non-orthogonality of U. Returns `(ndl_dict, used_fallback)`.
    """
    Bf = B.to(device="cpu", dtype=torch.float32)
    Af = A.to(device="cpu", dtype=torch.float32)
    U = fac["U"].to(device="cpu", dtype=torch.float32)
    lam = fac["lam"].to(device="cpu", dtype=torch.float32)
    tau = float(fac["tau"])
    s2 = float(scale) * float(scale)

    H = Bf.T @ Bf
    N0 = s2 * float((H * (Af @ Af.T)).sum().item())
    AU = Af @ U  # (r, k)
    e_j = s2 * ((H @ AU) * AU).sum(dim=0)  # (k,)
    e_tail = N0 - float(e_j.sum().item())

    if e_tail < -1e-4 * max(N0, 1.0):
        return compute_module_ndl_direct(Bf, Af, scale, fac, alphas), True
    e_tail_clamped = max(0.0, e_tail)

    out: Dict[float, Tuple[float, float, float]] = {}
    for a in alphas:
        af = float(a)
        f_j = 1.0 / (1.0 + af * lam)
        f_tail = 1.0 / (1.0 + af * tau)
        f_j2 = f_j * f_j
        f_tail2 = f_tail * f_tail
        one_m_fj = 1.0 - f_j
        one_m_ft = 1.0 - f_tail

        N_val = float((e_j * f_j2).sum().item()) + e_tail_clamped * f_tail2
        D_val = float((lam * e_j * f_j2).sum().item()) + tau * e_tail_clamped * f_tail2
        L_val = float((e_j * one_m_fj * one_m_fj).sum().item()) + e_tail_clamped * one_m_ft * one_m_ft
        out[af] = (max(0.0, N_val), max(0.0, D_val), max(0.0, L_val))
    return out, False


@torch.no_grad()
def compute_module_weight_svd_summary(B: torch.Tensor, A: torch.Tensor, scale: float) -> Tuple[float, float]:
    """Weight-only canonical QR+SVD summary: (top1_energy_frac, effective_rank_entropy)."""
    Bf = B.to(device="cpu", dtype=torch.float32) * float(scale)
    Af = A.to(device="cpu", dtype=torch.float32)
    _, Rb = torch.linalg.qr(Bf, mode="reduced")
    _, Ra = torch.linalg.qr(Af.T, mode="reduced")
    sv = torch.linalg.svdvals(Rb @ Ra.T)
    e = sv * sv
    tot = float(e.sum().item())
    if tot <= EPS:
        return 0.0, 0.0
    p = (e / tot).clamp(min=1e-12)
    top1 = float(p[0].item())
    eff_rank = float(math.exp(-float((p * p.log()).sum().item())))
    return top1, eff_rank


def _check_adapter_compatibility(
    adapter_dir: Path,
    cfg: Dict[str, Any],
    cache_base_model_id: str,
) -> Optional[str]:
    """Returns abstention reason string if adapter is unsupported or incompatible, else None."""
    if cfg.get("use_dora"):
        return "unsupported_peft:use_dora"
    if cfg.get("modules_to_save"):
        return "unsupported_peft:modules_to_save"
    if cfg.get("rank_pattern"):
        return "unsupported_peft:rank_pattern"
    if cfg.get("alpha_pattern"):
        return "unsupported_peft:alpha_pattern"
    if not (adapter_dir / "adapter_model.safetensors").exists():
        return "unsupported_weights:requires_safetensors"
    adp_base = (cfg.get("base_model_name_or_path") or "").strip()
    if adp_base and cache_base_model_id:
        def _canon_base(s: str) -> str:
            leaf = s.lower().split("/")[-1]
            # Official Meta vs NousResearch ungated mirror share identical weights
            if leaf == "meta-llama-3.1-8b-instruct":
                leaf = "llama-3.1-8b-instruct"
            return leaf
        if _canon_base(adp_base) != _canon_base(cache_base_model_id):
            return f"base_model_mismatch:{adp_base}!={cache_base_model_id}"
    return None


@torch.no_grad()
def inspect_adapter(
    adapter_dir: str | Path,
    cov_cache_path: str | Path,
    candidate_alphas: Sequence[float] = DEFAULT_CANDIDATE_ALPHAS,
    predictor_path: Optional[str | Path] = None,
    features_only: bool = True,
    cache_mode: str = "real",
    use_fast_path: bool = True,
    expected_cache_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Strictly CPU-only, offline inspection of a local PEFT LoRA adapter.
    Never loads any LLM, never accesses the network, never mutates the adapter.
    """
    t0 = time.perf_counter()
    adir = Path(adapter_dir)
    cpath = Path(cov_cache_path)

    if not adir.is_dir():
        raise FileNotFoundError(f"Local adapter directory not found (offline mode): {adir}")
    if not cpath.is_file():
        raise FileNotFoundError(f"Local covariance cache not found (offline mode): {cpath}")

    cache_sha = sha256_file(cpath)
    if expected_cache_sha256 and cache_sha != expected_cache_sha256:
        raise ValueError(f"Cache SHA-256 mismatch: expected {expected_cache_sha256}, got {cache_sha}")

    cfg = read_adapter_config(adir)
    cache_base_id, covariances, _ = load_covariance_cache(cpath)
    if not is_woodbury_cache(covariances):
        raise ValueError("inspect_adapter requires a `woodbury_v1` covariance cache.")

    alphas = [float(a) for a in candidate_alphas]
    if 0.0 not in alphas:
        alphas = [0.0] + alphas

    def _abstain_payload(reason: str, coverage: float = 0.0) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "base_model_id": cfg.get("base_model_name_or_path") or cache_base_id,
            "cache_sha256": cache_sha,
            "coverage": round(coverage, 4),
            "candidate_scores": None,
            "decision": "abstain",
            "alpha": None,
            "reason": reason,
            "predictor_version": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    compat_err = _check_adapter_compatibility(adir, cfg, cache_base_id)
    if compat_err is not None:
        return _abstain_payload(compat_err, coverage=0.0)

    sd = safetensors_load_file(str(adir / "adapter_model.safetensors"), device="cpu")
    r_def = int(cfg.get("r", 16))
    a_def = float(cfg.get("lora_alpha", r_def))
    use_rs = bool(cfg.get("use_rslora", False))

    mod_pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if not torch.isfinite(v).all():
            return _abstain_payload(f"non_finite_weight:{k}", coverage=0.0)
        if ".lora_A" in k and k.endswith(".weight"):
            mod_pairs.setdefault(_canonical_module_name(k), {})["A"] = v
        elif ".lora_B" in k and k.endswith(".weight"):
            mod_pairs.setdefault(_canonical_module_name(k), {})["B"] = v

    if not mod_pairs:
        return _abstain_payload("no_lora_modules_found", coverage=0.0)

    factors = covariances["factors"]
    mod_to_fac = covariances["module_to_factor"]

    n_total = len(mod_pairs)
    n_matched = 0
    n_fallbacks = 0

    # Per-module accumulators
    sum_N: Dict[float, float] = {a: 0.0 for a in alphas}
    sum_D: Dict[float, float] = {a: 0.0 for a in alphas}
    sum_L: Dict[float, float] = {a: 0.0 for a in alphas}
    sum_D_attn: Dict[float, float] = {a: 0.0 for a in alphas}
    sum_D_mlp: Dict[float, float] = {a: 0.0 for a in alphas}
    layer_D0: Dict[int, float] = {}
    ranks_seen: List[int] = []
    top1_list: List[float] = []
    eff_rank_list: List[float] = []
    n_mlp_matched = 0

    for mod_name, pair in sorted(mod_pairs.items()):
        if "A" not in pair or "B" not in pair:
            return _abstain_payload(f"missing_ab_pair:{mod_name}", coverage=n_matched / max(1, n_total))
        A, B = pair["A"], pair["B"]
        if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1] or A.shape[0] == 0:
            return _abstain_payload(f"invalid_shape:{mod_name}", coverage=n_matched / max(1, n_total))

        mk = _resolve_key(mod_name, mod_to_fac)
        if mk is None:
            continue
        fac_raw = factors[mod_to_fac[mk]]
        if A.shape[1] != fac_raw["U"].shape[0]:
            return _abstain_payload(f"shape_mismatch_with_cache:{mod_name}", coverage=n_matched / max(1, n_total))
        if not torch.isfinite(fac_raw["U"]).all() or not torch.isfinite(fac_raw["lam"]).all() or not math.isfinite(float(fac_raw["tau"])):
            return _abstain_payload(f"non_finite_cache:{mod_name}", coverage=n_matched / max(1, n_total))

        if cache_mode == "real":
            fac = fac_raw
        elif cache_mode == "permuted":
            fac = _permute_woodbury_factor(fac_raw, seed=12345 + n_matched)
        elif cache_mode == "identity":
            fac = _identity_woodbury_factor(A.shape[1])
        else:
            raise ValueError(f"Unknown cache_mode: {cache_mode}")

        r_mod = A.shape[0]
        sc = a_def / math.sqrt(r_mod) if use_rs else a_def / r_mod
        ranks_seen.append(r_mod)
        n_matched += 1

        if use_fast_path:
            ndl, fb = compute_module_ndl_fast(B, A, sc, fac, alphas)
            if fb:
                n_fallbacks += 1
        else:
            ndl = compute_module_ndl_direct(B, A, sc, fac, alphas)

        is_mlp = _is_mlp_module(mod_name)
        is_attn = _is_attn_module(mod_name)
        if is_mlp:
            n_mlp_matched += 1

        for a in alphas:
            nv, dv, lv = ndl[a]
            sum_N[a] += nv
            sum_D[a] += dv
            sum_L[a] += lv
            if is_attn:
                sum_D_attn[a] += dv
            if is_mlp:
                sum_D_mlp[a] += dv

        li = _extract_layer_index(mod_name)
        if li is not None:
            layer_D0[li] = layer_D0.get(li, 0.0) + ndl[0.0][1]

        t1, er = compute_module_weight_svd_summary(B, A, sc)
        top1_list.append(t1)
        eff_rank_list.append(er)

    coverage = n_matched / max(1, n_total)
    if n_matched == 0 or coverage < 1.0:
        return _abstain_payload(
            f"incomplete_cache_coverage:{n_matched}/{n_total}",
            coverage=coverage,
        )

    N0_tot = sum_N[0.0]
    D0_tot = sum_D[0.0]
    invalid_denom = 1 if (N0_tot <= EPS or D0_tot <= EPS) else 0

    if layer_D0:
        max_layer_idx = max(layer_D0.keys())
        cutoff = max_layer_idx - (max_layer_idx + 1) / 3.0
        last_third_D0 = sum(v for k, v in layer_D0.items() if k > cutoff)
        max_layer_D0 = max(layer_D0.values())
    else:
        last_third_D0 = 0.0
        max_layer_D0 = 0.0

    # Group 1: Static features
    static_features = {
        "log_1p_sum_N0": math.log1p(max(0.0, N0_tot)),
        "log_1p_sum_D0": math.log1p(max(0.0, D0_tot)),
        "D0_over_N0": D0_tot / (N0_tot + EPS),
        "mlp_D0_ratio": sum_D_mlp[0.0] / (D0_tot + EPS),
        "last_third_D0_ratio": last_third_D0 / (D0_tot + EPS),
        "max_layer_D0_ratio": max_layer_D0 / (D0_tot + EPS),
        "invalid_denom_flag": invalid_denom,
        # Weight-only control summaries
        "mean_rank": float(sum(ranks_seen) / max(1, len(ranks_seen))),
        "n_modules": n_matched,
        "mlp_module_frac": n_mlp_matched / max(1, n_matched),
        "mean_top1_svd_frac": float(sum(top1_list) / max(1, len(top1_list))),
        "mean_eff_rank": float(sum(eff_rank_list) / max(1, len(eff_rank_list))),
    }

    # Group 2: Per-candidate features
    candidate_features: Dict[str, Dict[str, float]] = {}
    for a in alphas:
        candidate_features[str(a)] = {
            "log_1p_alpha": math.log1p(a),
            "D_reduction_ratio": 1.0 - sum_D[a] / (D0_tot + EPS),
            "L_over_N0": sum_L[a] / (N0_tot + EPS),
            "N_reduction_ratio": 1.0 - sum_N[a] / (N0_tot + EPS),
            "attn_D_reduction_ratio": 1.0 - sum_D_attn[a] / (sum_D_attn[0.0] + EPS) if sum_D_attn[0.0] > EPS else 0.0,
            "mlp_D_reduction_ratio": 1.0 - sum_D_mlp[a] / (sum_D_mlp[0.0] + EPS) if sum_D_mlp[0.0] > EPS else 0.0,
            "sum_N": sum_N[a],
            "sum_D": sum_D[a],
            "sum_L": sum_L[a],
        }

    # Prediction path (if predictor JSON provided and not features_only)
    candidate_scores = None
    decision = None if features_only else "abstain"
    chosen_alpha = None
    reason = "features_only" if features_only else "no_predictor_provided"
    predictor_version = None

    if not features_only and predictor_path is not None:
        pred_obj = json.loads(Path(predictor_path).read_text(encoding="utf-8"))
        predictor_version = pred_obj.get("predictor_version", "unknown")
        # JSON-only linear Ridge predictor evaluation (never loads arbitrary code)
        if invalid_denom:
            decision = "abstain"
            reason = "invalid_zero_norm_adapter"
        else:
            decision, chosen_alpha, candidate_scores, reason = _score_with_json_predictor(
                pred_obj, static_features, candidate_features, alphas
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "base_model_id": cfg.get("base_model_name_or_path") or cache_base_id,
        "cache_sha256": cache_sha,
        "coverage": round(coverage, 4),
        "cache_mode": cache_mode,
        "fast_path_fallbacks": n_fallbacks,
        "static_features": static_features,
        "candidate_features": candidate_features,
        "candidate_scores": candidate_scores,
        "decision": decision,
        "alpha": chosen_alpha,
        "reason": reason,
        "predictor_version": predictor_version,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _score_with_json_predictor(
    pred_obj: Dict[str, Any],
    static_features: Dict[str, float],
    candidate_features: Dict[str, Dict[str, float]],
    alphas: Sequence[float],
) -> Tuple[str, Optional[float], Dict[str, Dict[str, float]], str]:
    """Evaluates a JSON-serialized standardized Ridge predictor (no code execution)."""
    feat_order: List[str] = pred_obj["feature_order"]
    mean: List[float] = pred_obj["scaler_mean"]
    scale: List[float] = pred_obj["scaler_scale"]
    coef_g: List[float] = pred_obj["coef_g"]
    intercept_g: float = float(pred_obj["intercept_g"])
    coef_h: List[float] = pred_obj["coef_h"]
    intercept_h: float = float(pred_obj["intercept_h"])
    margin_g: float = float(pred_obj.get("margin_g", 0.0))
    margin_h: float = float(pred_obj.get("margin_h", 0.0))
    tol: float = float(pred_obj.get("tol", 2.0))
    penalty: float = float(pred_obj.get("penalty", 2.0))

    scores: Dict[str, Dict[str, float]] = {}
    feasible: List[Tuple[float, float]] = []
    max_point_u = 0.0

    for a in alphas:
        if a == 0.0:
            scores["0.0"] = {"g_hat": 0.0, "h_hat": 0.0, "g_low": 0.0, "h_high": 0.0, "U_hat": 0.0}
            continue
        merged_f = {**static_features, **candidate_features[str(a)]}
        x_std = [(float(merged_f[name]) - mean[i]) / max(scale[i], 1e-12) for i, name in enumerate(feat_order)]
        g_hat = intercept_g + sum(c * xv for c, xv in zip(coef_g, x_std))
        h_hat = intercept_h + sum(c * xv for c, xv in zip(coef_h, x_std))
        g_low = g_hat - margin_g
        h_high = h_hat + margin_h
        u_hat = g_hat - penalty * max(0.0, h_hat - tol)
        max_point_u = max(max_point_u, u_hat)
        scores[str(a)] = {
            "g_hat": round(g_hat, 3),
            "h_hat": round(h_hat, 3),
            "g_low": round(g_low, 3),
            "h_high": round(h_high, 3),
            "U_hat": round(u_hat, 3),
        }
        if g_low >= 3.0 and h_high <= 2.0:
            feasible.append((u_hat, a))

    if feasible:
        # Max predicted U, tie-break preferring smaller alpha
        best_u, best_a = min(feasible, key=lambda pair: (-pair[0], pair[1]))
        return "recommend", best_a, scores, f"confident_beneficial_U={best_u:.2f}"
    if max_point_u <= 0.0:
        return "keep", 0.0, scores, "all_candidates_nonpositive_U"
    return "abstain", None, scores, "uncertain_run_diagnose_or_optimize"
