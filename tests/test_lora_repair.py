"""Unit tests for `lora-repair` (offline, CPU-safe, fast)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from lora_repair import (
    DEFAULT_GENERAL_PROMPTS,
    PRESETS,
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
    assert rep[kA].shape == sd[kA].shape
    assert float(rep[kA].norm()) < float(sd[kA].norm())
    assert torch.equal(rep[kB], sd[kB])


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
        assert (out_dir / "repair_manifest.json").exists()
        loaded = load_file(str(out_dir / "adapter_model.safetensors"))
        assert float(loaded[kA].norm()) < float(sd[kA].norm())
        assert torch.equal(loaded[kB], sd[kB])


def test_default_prompts_nonempty():
    assert len(DEFAULT_GENERAL_PROMPTS) >= 24
