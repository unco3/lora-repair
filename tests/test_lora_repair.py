"""Unit tests for `lora-repair` v0.3.0 (offline, CPU-safe, fast)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from lora_repair import (
    DEFAULT_GENERAL_PROMPTS,
    PRESETS,
    compress_covariance_to_woodbury,
    load_prompts_from_file,
    merge_lora_state_dicts,
    repair_lora_state_dict,
    repair_peft_adapter,
)


def _make_spd_cov(d: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    X = torch.randn((d * 2, d), generator=g)
    S = (X.T @ X) / (d * 2)
    return S / (S.trace() / d)


def test_alpha_zero_is_exact_identity():
    torch.manual_seed(0)
    d = 32
    sd = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(4, d),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d, 4),
    }
    covs = {"model.layers.0.self_attn.q_proj": _make_spd_cov(d, seed=1)}
    rep, stats = repair_lora_state_dict(sd, covs, alpha=0.0, device="cpu")
    assert stats["modules_repaired"] == 1
    assert torch.equal(
        rep["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"],
        sd["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"],
    )


def test_strict_contraction_and_b_untouched():
    torch.manual_seed(1)
    d = 48
    kA = "base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight"
    kB = "base_model.model.model.layers.3.self_attn.v_proj.lora_B.weight"
    sd = {kA: torch.randn(8, d), kB: torch.randn(d, 8)}
    covs = {"model.layers.3.self_attn.v_proj": _make_spd_cov(d, seed=2)}
    rep, stats = repair_lora_state_dict(sd, covs, alpha=5.0, device="cpu")
    assert stats["modules_repaired"] == 1
    assert stats["modules_skipped"] == 0
    assert stats["coverage_ratio"] == 1.0
    assert rep[kA].shape == sd[kA].shape
    assert float(rep[kA].norm()) < float(sd[kA].norm())
    assert torch.equal(rep[kB], sd[kB])


def test_woodbury_matches_exact_cholesky():
    torch.manual_seed(7)
    d = 64
    kA = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kB = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd = {kA: torch.randn(8, d), kB: torch.randn(d, 8)}
    # Low-rank dominated covariance (rank 12 + small isotropic tail, matching LLM residual spectra)
    g = torch.Generator().manual_seed(7)
    U_true = torch.randn((d, 12), generator=g)
    S = U_true @ U_true.T + 0.05 * torch.eye(d)
    S = S / (S.trace() / d)

    full_covs = {"model.layers.0.self_attn.q_proj": S}
    wb_covs = {
        "format": "woodbury_v1",
        "rank": 16,
        "factors": {"f0": compress_covariance_to_woodbury(S, rank=16, device="cpu")},
        "module_to_factor": {"model.layers.0.self_attn.q_proj": "f0"},
    }
    rep_full, _ = repair_lora_state_dict(sd, full_covs, alpha=5.0, device="cpu")
    rep_wb, stats_wb = repair_lora_state_dict(sd, wb_covs, alpha=5.0, device="cpu")
    assert stats_wb["cache_format"] == "woodbury_v1"
    rel_err = float((rep_wb[kA] - rep_full[kA]).norm() / rep_full[kA].norm())
    assert rel_err < 0.01, f"Woodbury relative error too high: {rel_err}"


def test_peft_safetensors_roundtrip():
    torch.manual_seed(2)
    d = 32
    kA = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kB = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd = {kA: torch.randn(4, d), kB: torch.randn(d, 4)}
    covs = {"model.layers.0.self_attn.q_proj": _make_spd_cov(d, seed=3)}

    with tempfile.TemporaryDirectory() as td:
        in_dir = Path(td) / "in_adapter"
        out_dir = Path(td) / "out_adapter"
        in_dir.mkdir()
        (in_dir / "adapter_config.json").write_text(
            json.dumps({"peft_type": "LORA", "r": 4, "target_modules": ["q_proj"]}), encoding="utf-8"
        )
        save_file(sd, str(in_dir / "adapter_model.safetensors"))

        manifest = repair_peft_adapter(in_dir, out_dir, covs, mode="strict", device="cpu")
        assert manifest["alpha"] == PRESETS["strict"]
        assert manifest["modules_repaired"] == 1
        assert (out_dir / "adapter_config.json").exists()
        assert (out_dir / "lora_repair_manifest.json").exists()
        loaded = load_file(str(out_dir / "adapter_model.safetensors"))
        assert float(loaded[kA].norm()) < float(sd[kA].norm())
        assert torch.equal(loaded[kB], sd[kB])


def test_merge_covsum_and_fuse():
    torch.manual_seed(9)
    d = 32
    kA = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    kB = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"
    sd1 = {kA: torch.randn(4, d), kB: torch.randn(d, 4)}
    sd2 = {kA: torch.randn(4, d), kB: torch.randn(d, 4)}
    cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "target_modules": ["q_proj"]}
    S = _make_spd_cov(d, seed=4)
    wb_covs = {
        "format": "woodbury_v1",
        "rank": 16,
        "factors": {"f0": compress_covariance_to_woodbury(S, rank=16, device="cpu")},
        "module_to_factor": {"model.layers.0.self_attn.q_proj": "f0"},
    }
    for method in ("covsum", "fuse"):
        m_sd, m_cfg, stats = merge_lora_state_dicts([(sd1, cfg), (sd2, cfg)], wb_covs, alpha=1.0, method=method, out_rank=6, device="cpu")
        assert stats["method"] == method
        assert m_cfg["r"] == 6 and m_cfg["lora_alpha"] == 6
        assert m_sd[kA].shape == (6, d) and m_sd[kB].shape == (d, 6)
        assert torch.isfinite(m_sd[kA]).all() and torch.isfinite(m_sd[kB]).all()


def test_load_protect_prompts_jsonl_and_txt():
    with tempfile.TemporaryDirectory() as td:
        p_jsonl = Path(td) / "prot.jsonl"
        p_jsonl.write_text('{"prompt": "Hello Japanese"}\n{"instruction": "Write Python"}\n', encoding="utf-8")
        assert load_prompts_from_file(p_jsonl) == ["Hello Japanese", "Write Python"]

        p_txt = Path(td) / "prot.txt"
        p_txt.write_text("Prompt 1\n\nPrompt 2\n", encoding="utf-8")
        assert load_prompts_from_file(p_txt) == ["Prompt 1", "Prompt 2"]


def test_strict_scorer_no_false_positives():
    from lora_repair.diagnose import score_prediction

    # Exact mode rejects substring false positives
    assert score_prediction("128", "28", match_mode="exact") == 0.0
    assert score_prediction("unpaid", "paid", match_mode="exact") == 0.0
    assert score_prediction("  28. ", "28", match_mode="exact") == 1.0
    # Numeric mode extracts final standalone number
    assert score_prediction("The total is 128", "28", match_mode="numeric") == 0.0
    assert score_prediction("Step 1: 3*12=36. #### 28", "28", match_mode="numeric") == 1.0
    # Word mode enforces word boundaries
    assert score_prediction("Status: unpaid", "paid", match_mode="word") == 0.0
    assert score_prediction("Status: paid!", "paid", match_mode="word") == 1.0


def test_protect_cache_key_hashes_contents_not_path():
    from lora_repair.cli import _cache_filename

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "protect.jsonl"
        p.write_text('{"prompt": "Math prompt"}\n', encoding="utf-8")
        key1 = _cache_filename("Qwen/Qwen2.5-7B-Instruct", str(p), 256)
        p.write_text('{"prompt": "Japanese conversation prompt"}\n', encoding="utf-8")
        key2 = _cache_filename("Qwen/Qwen2.5-7B-Instruct", str(p), 256)
        assert key1 != key2, "Editing protect.jsonl contents must invalidate cache key!"


def test_diagnose_never_recommends_worse_than_original():
    from lora_repair.diagnose import recommend_repair_mode

    # Forgetting detected (-10pt), but all repair candidates are worse than original (60.0%)
    rec = recommend_repair_mode(
        orig_pct=60.0,
        forgetting_pt=-10.0,
        candidates={"light": 58.0, "balanced": 55.0, "strict": 52.0},
    )
    assert rec.startswith("identity"), f"Should not recommend degrading repair, got {rec}"
    # When balanced improves clearly over original, recommend balanced
    rec2 = recommend_repair_mode(
        orig_pct=60.0,
        forgetting_pt=-10.0,
        candidates={"light": 62.0, "balanced": 68.0, "strict": 68.5},
    )
    assert rec2 == "balanced"


def test_default_prompts_nonempty():
    assert len(DEFAULT_GENERAL_PROMPTS) >= 24


def test_merge_joint_global_optimality_and_cov_isoc():
    torch.manual_seed(7)
    d_out, d_in, r = 32, 48, 4
    # Strongly anisotropic covariance to stress-test global optimality of `joint`
    G = torch.randn(d_in, d_in)
    S = (G @ G.T)
    S = S * (d_in / float(S.trace().item()))
    covs = {"model.layers.0.self_attn.q_proj": S}

    def make_adp(scale_factor: float):
        sd = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, d_in) * scale_factor,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d_out, r),
        }
        return sd, {"r": r, "lora_alpha": r}

    adps = [make_adp(3.0), make_adp(0.5)]
    M = sum(sd["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ sd["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] for sd, _ in adps)

    alpha = 5.0
    sd_jo, _, _ = merge_lora_state_dicts(adps, covs, alpha=alpha, method="joint", out_rank=r, device="cpu")
    sd_cs, _, _ = merge_lora_state_dicts(adps, covs, alpha=alpha, method="covsum", out_rank=r, device="cpu")
    sd_ic, _, _ = merge_lora_state_dicts(adps, covs, alpha=alpha, method="cov-isoc", out_rank=r, device="cpu")

    def obj(sd):
        X = sd["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ sd["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
        return float(((X - M) ** 2).sum().item() + alpha * torch.trace(X @ S @ X.T).item())

    j_jo = obj(sd_jo)
    j_cs = obj(sd_cs)
    assert j_jo <= j_cs + 1e-4, f"JointOpt must achieve <= covsum objective: {j_jo} vs {j_cs}"

    # Verify cov-isoc equalizes all r singular values of X_ic
    X_ic = sd_ic["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ sd_ic["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    sv = torch.linalg.svdvals(X_ic)[:r]
    assert float((sv.max() - sv.min()).item()) < 1e-4, f"cov-isoc singular values should be equalized, got {sv}"


def test_merge_rejects_mismatched_weights_length():
    torch.manual_seed(0)
    d_out, d_in, r = 16, 16, 2
    covs = {"model.layers.0.self_attn.q_proj": torch.eye(d_in)}
    adp = (
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, d_in),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d_out, r),
        },
        {"r": r, "lora_alpha": r},
    )
    raised = False
    try:
        merge_lora_state_dicts([adp, adp, adp], covs, alpha=1.0, method="joint", weights=[1.0, 1.0], device="cpu")
    except ValueError:
        raised = True
    assert raised, "merge_lora_state_dicts must raise ValueError when len(weights) != len(adapters)"


def test_merge_rejects_unmatched_covariance_cache():
    torch.manual_seed(1)
    d_out, d_in, r = 16, 16, 2
    adp = (
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, d_in),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d_out, r),
        },
        {"r": r, "lora_alpha": r},
    )
    for meth in ("joint", "covsum", "cov-isoc", "fuse"):
        raised = False
        try:
            merge_lora_state_dicts([adp, adp], {}, alpha=1.0, method=meth, device="cpu")
        except ValueError:
            raised = True
        assert raised, f"{meth} must raise ValueError on 0% covariance cache match when alpha > 0"
        # alpha=0.0 must still succeed with empty cache
        _, _, st = merge_lora_state_dicts([adp, adp], {}, alpha=0.0, method=meth, device="cpu")
        assert st["alpha"] == 0.0


def test_cov_isoc_does_not_amplify_zero_singular_directions():
    torch.manual_seed(2)
    d_out, d_in = 16, 16
    # Strictly rank-1 LoRA duplicated twice, merged at out_rank=2
    u = torch.randn(d_out, 1)
    v = torch.randn(1, d_in)
    adp = (
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.cat([v, torch.zeros_like(v)], dim=0),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.cat([u, torch.zeros_like(u)], dim=1),
        },
        {"r": 2, "lora_alpha": 2},
    )
    covs = {"model.layers.0.self_attn.q_proj": torch.eye(d_in)}
    sd_ic, _, _ = merge_lora_state_dicts([adp, adp], covs, alpha=1.0, method="cov-isoc", out_rank=2, device="cpu")
    X = sd_ic["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] @ sd_ic["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    sv = torch.linalg.svdvals(X)
    assert float(sv[0].item()) > 1.0 and float(sv[1].item()) < 1e-4, f"Second singular value must stay ~0, got {sv[:2]}"


if __name__ == "__main__":
    for fn in [
        test_alpha_zero_is_exact_identity,
        test_strict_contraction_and_b_untouched,
        test_woodbury_matches_exact_cholesky,
        test_peft_safetensors_roundtrip,
        test_merge_covsum_and_fuse,
        test_load_protect_prompts_jsonl_and_txt,
        test_strict_scorer_no_false_positives,
        test_protect_cache_key_hashes_contents_not_path,
        test_diagnose_never_recommends_worse_than_original,
        test_default_prompts_nonempty,
        test_merge_joint_global_optimality_and_cov_isoc,
        test_merge_rejects_mismatched_weights_length,
        test_merge_rejects_unmatched_covariance_cache,
        test_cov_isoc_does_not_amplify_zero_singular_directions,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
