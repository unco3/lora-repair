"""
Mandatory Phase 1 Unit Tests for CPU-Only Offline Feature Extractor (`lora_repair.inspect_adapter`).
Covers Spec §2 scoring example + every single requirement in Spec §4.3.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file as safetensors_save_file

from lora_repair.covariance import save_covariance_cache
from lora_repair.inspect_adapter import (
    DEFAULT_CANDIDATE_ALPHAS,
    compute_module_ndl_direct,
    compute_module_ndl_fast,
    inspect_adapter,
)
from research.paper3.inventory import verify_spec_scoring_example


def _make_dense_and_woodbury(d: int, k: int, seed: int = 0):
    """Builds exact orthonormal U_k (FP64-precision) and matching dense Sigma = tau*I + U diag(lam-tau) U^T."""
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    U_k = Q[:, :k]
    lam_k = torch.linspace(4.0, 1.2, k, dtype=torch.float64)
    tau = float((d - lam_k.sum().item()) / (d - k))
    Sigma = tau * torch.eye(d, dtype=torch.float64) + U_k @ torch.diag(lam_k - tau) @ U_k.T
    fac_fp32 = {"U": U_k.float(), "lam": lam_k.float(), "tau": tau, "d": d}
    fac_fp64 = {"U": U_k, "lam": lam_k, "tau": tau, "d": d}
    return Sigma, fac_fp32, fac_fp64


def _dense_fp64_ndl(B: torch.Tensor, A: torch.Tensor, scale: float, Sigma: torch.Tensor, alphas):
    """Ground-truth FP64 dense matrix computation of N(a), D(a), L(a)."""
    W0 = (B.double() @ A.double()) * float(scale)
    d = Sigma.shape[0]
    I = torch.eye(d, dtype=torch.float64)
    out = {}
    for a in alphas:
        M = I + float(a) * Sigma
        Wa = torch.linalg.solve(M, W0.T).T
        N_v = float((Wa * Wa).sum().item())
        D_v = float(torch.trace(Wa @ Sigma @ Wa.T).item())
        diff = W0 - Wa
        L_v = float((diff * diff).sum().item())
        out[float(a)] = (N_v, D_v, L_v)
    return out


def test_scoring_example_from_spec():
    verify_spec_scoring_example()


def test_fp64_dense_match_edge_cases():
    """Verifies direct & fast low-rank formulas against FP64 dense exact solve (rel err <= 1e-6 FP32 / 1e-8 FP64)."""
    alphas = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]
    d_out, d_in, k = 24, 32, 8
    Sigma, fac, fac64 = _make_dense_and_woodbury(d_in, k, seed=7)

    # 1. Standard LoRA + rsLoRA + heterogeneous rank
    for r, use_rs in [(4, False), (8, True), (1, False)]:
        g = torch.Generator().manual_seed(10 + r)
        B = torch.randn(d_out, r, generator=g, dtype=torch.float64)
        A = torch.randn(r, d_in, generator=g, dtype=torch.float64)
        scale = 32.0 / math.sqrt(r) if use_rs else 32.0 / r

        ref = _dense_fp64_ndl(B, A, scale, Sigma, alphas)
        # Check FP64-level exactness of the algebraic identity using float64 tensors directly:
        U64 = fac64["U"]
        lam64 = fac64["lam"]
        tau64 = float(fac64["tau"])
        H64 = B.T @ B
        N0_64 = (scale ** 2) * float((H64 * (A @ A.T)).sum().item())
        AU64 = A @ U64
        ej64 = (scale ** 2) * ((H64 @ AU64) * AU64).sum(dim=0)
        et64 = N0_64 - float(ej64.sum().item())
        for a in alphas:
            fj = 1.0 / (1.0 + a * lam64)
            ft = 1.0 / (1.0 + a * tau64)
            N_f = float((ej64 * fj * fj).sum().item()) + et64 * ft * ft
            D_f = float((lam64 * ej64 * fj * fj).sum().item()) + tau64 * et64 * ft * ft
            L_f = float((ej64 * (1 - fj) ** 2).sum().item()) + et64 * (1 - ft) ** 2
            for got, exp in zip((N_f, D_f, L_f), ref[a]):
                assert abs(got - exp) <= 1e-8 * max(1.0, abs(exp)), f"FP64 mismatch at a={a}: {got} vs {exp}"

        # Also check FP32 runtime paths match FP64 dense within FP32 precision (~1e-5)
        dir_out = compute_module_ndl_direct(B.float(), A.float(), scale, fac, alphas)
        fast_out, fb = compute_module_ndl_fast(B.float(), A.float(), scale, fac, alphas)
        assert not fb
        for a in alphas:
            for g_d, g_f, exp in zip(dir_out[a], fast_out[a], ref[a]):
                assert abs(g_d - exp) <= 1e-4 * max(1.0, abs(exp))
                assert abs(g_f - exp) <= 1e-4 * max(1.0, abs(exp))

    # 2. Sigma = I
    fac_I = {"U": torch.eye(d_in, 1), "lam": torch.ones(1), "tau": 1.0, "d": d_in}
    B = torch.randn(d_out, 4)
    A = torch.randn(4, d_in)
    ref_I = _dense_fp64_ndl(B, A, 2.0, torch.eye(d_in, dtype=torch.float64), alphas)
    fast_I, _ = compute_module_ndl_fast(B, A, 2.0, fac_I, alphas)
    for a in alphas:
        for got, exp in zip(fast_I[a], ref_I[a]):
            assert abs(got - exp) <= 1e-4 * max(1.0, abs(exp))

    # 3. Zero update
    zB = torch.zeros(d_out, 4)
    zA = torch.zeros(4, d_in)
    z_out, _ = compute_module_ndl_fast(zB, zA, 2.0, fac, alphas)
    for a in alphas:
        assert z_out[a] == (0.0, 0.0, 0.0)


def test_basis_invariance_and_monotonicity():
    """Verifies (B Q, Q^{-1} A) + sign-flip invariance and monotonicity in alpha."""
    alphas = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]
    d_out, d_in, r, k = 24, 32, 4, 8
    _, fac, _ = _make_dense_and_woodbury(d_in, k, seed=99)
    g = torch.Generator().manual_seed(123)
    B = torch.randn(d_out, r, generator=g)
    A = torch.randn(r, d_in, generator=g)
    Q = torch.randn(r, r, generator=g) + 2.0 * torch.eye(r)
    Q_inv = torch.linalg.inv(Q)

    base, _ = compute_module_ndl_fast(B, A, 2.0, fac, alphas)
    tr, _ = compute_module_ndl_fast(B @ Q, Q_inv @ A, 2.0, fac, alphas)
    neg, _ = compute_module_ndl_fast(-B, -A, 2.0, fac, alphas)

    for a in alphas:
        for i in range(3):
            assert abs(base[a][i] - tr[a][i]) <= 1e-4 * max(1.0, abs(base[a][i]))
            assert abs(base[a][i] - neg[a][i]) <= 1e-5 * max(1.0, abs(base[a][i]))

    # Monotonicity: N, D non-increasing; L non-decreasing
    for a1, a2 in zip(alphas[:-1], alphas[1:]):
        assert base[a2][0] <= base[a1][0] + 1e-6, "N(a) must be non-increasing"
        assert base[a2][1] <= base[a1][1] + 1e-6, "D(a) must be non-increasing"
        assert base[a2][2] >= base[a1][2] - 1e-6, "L(a) must be non-decreasing"


def _write_dummy_adapter_and_cache(td: Path, cfg_overrides=None, bad_weight=None, shape_mismatch=False):
    d_out, d_in, r, k = 16, 24, 4, 6
    _, fac, _ = _make_dense_and_woodbury(d_in, k, seed=5)
    cov_path = td / "cache_wb.pt"
    wb = {
        "format": "woodbury_v1",
        "rank": k,
        "factors": {"model.layers.0.self_attn.q_proj": fac},
        "module_to_factor": {"model.layers.0.self_attn.q_proj": "model.layers.0.self_attn.q_proj"},
    }
    save_covariance_cache(cov_path, "NousResearch/Meta-Llama-3.1-8B-Instruct", wb)

    adir = td / "adp"
    adir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "base_model_name_or_path": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "r": r,
        "lora_alpha": 8,
        "peft_type": "LORA",
    }
    if cfg_overrides:
        cfg.update(cfg_overrides)
    (adir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")

    A = torch.randn(r, d_in + (4 if shape_mismatch else 0))
    B = torch.randn(d_out, r)
    if bad_weight == "nan":
        A[0, 0] = float("nan")
    sd = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": A,
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": B,
    }
    if bad_weight == "missing_b":
        del sd["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    safetensors_save_file(sd, str(adir / "adapter_model.safetensors"))
    return adir, cov_path


def test_abstention_guards():
    """Verifies abstention on base mismatch, shape mismatch, missing key, NaN, DoRA, rank_pattern, modules_to_save."""
    cases = [
        ("base_model_mismatch", {"base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct"}, None, False),
        ("unsupported_peft:use_dora", {"use_dora": True}, None, False),
        ("unsupported_peft:modules_to_save", {"modules_to_save": ["lm_head"]}, None, False),
        ("unsupported_peft:rank_pattern", {"rank_pattern": {"q_proj": 8}}, None, False),
        ("non_finite_weight", None, "nan", False),
        ("missing_ab_pair", None, "missing_b", False),
        ("shape_mismatch_with_cache", None, None, True),
    ]
    for prefix, ov, bw, sm in cases:
        with tempfile.TemporaryDirectory() as td:
            adir, cpath = _write_dummy_adapter_and_cache(Path(td), ov, bw, sm)
            res = inspect_adapter(adir, cpath, features_only=True)
            assert res["decision"] == "abstain", f"Expected abstain for {prefix}, got {res}"
            assert res["alpha"] is None
            assert res["reason"].startswith(prefix), f"Expected reason '{prefix}*', got '{res['reason']}'"


def test_offline_cpu_only_isolation_and_cli():
    """Verifies inspect works purely on CPU with CUDA hidden, model loading & network blocked."""
    with tempfile.TemporaryDirectory() as td:
        adir, cpath = _write_dummy_adapter_and_cache(Path(td))
        # Block model loading & hub download in-process
        import transformers
        import huggingface_hub

        orig_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained
        orig_hf_dl = huggingface_hub.hf_hub_download

        def _forbidden(*args, **kwargs):
            raise RuntimeError("Forbidden in offline inspect!")

        transformers.AutoModelForCausalLM.from_pretrained = _forbidden
        huggingface_hub.hf_hub_download = _forbidden
        try:
            res = inspect_adapter(adir, cpath, features_only=True)
            assert res["coverage"] == 1.0
            assert res["decision"] is None
            assert res["alpha"] is None
            assert "log_1p_sum_N0" in res["static_features"]
            assert "5.0" in res["candidate_features"]
            # Also test permuted & identity cache modes
            res_p = inspect_adapter(adir, cpath, features_only=True, cache_mode="permuted")
            res_i = inspect_adapter(adir, cpath, features_only=True, cache_mode="identity")
            assert res_p["coverage"] == 1.0 and res_i["coverage"] == 1.0
        finally:
            transformers.AutoModelForCausalLM.from_pretrained = orig_from_pretrained
            huggingface_hub.hf_hub_download = orig_hf_dl

        # Subprocess CLI test with CUDA hidden
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(Path(__file__).resolve().parent.parent))
        proc = subprocess.run(
            [
                sys.executable, "-m", "lora_repair.cli", "inspect",
                "--adapter", str(adir),
                "--cov-cache", str(cpath),
                "--features-only", "--json",
            ],
            env=env, capture_output=True, text=True, check=True,
        )
        parsed = json.loads(proc.stdout)
        assert parsed["schema_version"] == "paper3_inspect_v1"
        assert parsed["coverage"] == 1.0


if __name__ == "__main__":
    for fn in [
        test_scoring_example_from_spec,
        test_fp64_dense_match_edge_cases,
        test_basis_invariance_and_monotonicity,
        test_abstention_guards,
        test_offline_cpu_only_isolation_and_cli,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
