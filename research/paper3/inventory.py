"""
Phase 0 Audit & Oracle Upper-Bound Analysis for Paper III.

Audits all historical public LoRA evaluation JSONs (Paper I P1 15-LoRA Pareto,
Phase 2B 21-LoRA Wild, Abliterated OR-Bench), deduplicates into independent series
(`group_id`), reports exact missingness, verifies the scoring formula unit test from
Spec §2, and computes exact Fixed-alpha vs Oracle Utility U(a) upper bounds.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# --- Spec §2 Scoring Functions (0..100 scale) ---

def compute_utility(g: float, h: float, tol: float = 2.0, penalty: float = 2.0) -> float:
    return float(g) - float(penalty) * max(0.0, float(h) - float(tol))


def classify_outcome(g: float, h: float) -> str:
    if h > 2.0 or g < -2.0:
        return "harmful"
    if g >= 3.0 and h <= 2.0:
        return "beneficial"
    return "neutral"


def verify_spec_scoring_example() -> None:
    """Mandatory unit test from Spec §2 example."""
    s0, g0 = 90.0, 60.0
    # alpha=0
    u0 = compute_utility(0.0, 0.0)
    # alpha=0.5: S=89, G=66 -> g=6, h=1 -> U=6
    u05 = compute_utility(66.0 - g0, s0 - 89.0)
    # alpha=1.0: S=82, G=70 -> g=10, h=8 -> U=10 - 2*(8-2) = -2
    u10 = compute_utility(70.0 - g0, s0 - 82.0)
    assert math.isclose(u0, 0.0, abs_tol=1e-9), u0
    assert math.isclose(u05, 6.0, abs_tol=1e-9), u05
    assert math.isclose(u10, -2.0, abs_tol=1e-9), u10
    oracle_u = max(u0, u05, u10)
    assert math.isclose(oracle_u - u0, 6.0, abs_tol=1e-9)
    assert math.isclose(oracle_u - u10, 8.0, abs_tol=1e-9)
    assert classify_outcome(66.0 - g0, s0 - 89.0) == "beneficial"
    assert classify_outcome(70.0 - g0, s0 - 82.0) == "harmful"


def infer_group_id(repo_id: str, backbone: str) -> str:
    """Conservative grouping by author + backbone (links same author/run/family)."""
    author = repo_id.split("/")[0].lower()
    bb_short = "llama31_8b" if "llama" in backbone.lower() else "qwen25_7b"
    # Group same author + same backbone into one independent series
    return f"{author}__{bb_short}"


def main() -> None:
    verify_spec_scoring_example()

    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    p1_path = repo_root / "results" / "p1_15_public_pareto.json"
    p2b_path = Path("/home/gen/Documents/2026-12-11/lora_repair/results_phase2b_wild_hf_loras.json")
    abl_path = repo_root / "results" / "abliterated_orbench_study.json"

    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    p2b = json.loads(p2b_path.read_text(encoding="utf-8")) if p2b_path.exists() else {"adapters": []}
    abl = json.loads(abl_path.read_text(encoding="utf-8")) if abl_path.exists() else {"adapters": []}

    p1_ids = {a["repo_id"] for a in p1["adapters"]}
    p2b_ids = {a["repo_id"] for a in p2b.get("adapters", [])}
    abl_ids = {a["repo_id"] for a in abl.get("adapters", [])}

    overlap_p1_p2b = sorted(p1_ids & p2b_ids)
    p2b_with_target = [a["repo_id"] for a in p2b.get("adapters", []) if a.get("target_eval") is not None]

    # Audit P1 adapters (common candidates: {0, 0.5, 1.0, 3.0, 5.0}; alpha=0.1 is missing)
    common_alphas = [0.0, 0.5, 1.0, 3.0, 5.0]
    method_map = {
        0.0: "Original",
        0.5: "LORA_REPAIR_a0.5",
        1.0: "LORA_REPAIR_a1.0",
        3.0: "LORA_REPAIR_a3.0",
        5.0: "LORA_REPAIR_a5.0",
    }

    per_adapter_rows: List[Dict[str, Any]] = []
    manifest_rows: List[Dict[str, Any]] = []

    for a in p1["adapters"]:
        bb = a["backbone"]
        repo_id = a["repo_id"]
        task = a["task"]
        gid = infer_group_id(repo_id, bb)
        bb_info = p1["backbones"][bb]
        g_base = bb_info["gen_avg"] * 100.0
        s_base = bb_info["tasks"][task] * 100.0

        methods = a["methods"]
        present_alphas = [al for al in common_alphas if method_map[al] in methods]
        missing_alphas = [0.1] + [al for al in common_alphas if method_map[al] not in methods]

        orig = methods["Original"]
        g0 = orig["gen_avg"] * 100.0
        s0 = orig["task_score"] * 100.0
        forgetting_F = g_base - g0
        s_gain_over_base = s0 - s_base

        cand_stats: Dict[str, Dict[str, Any]] = {}
        for al in present_alphas:
            m = methods[method_map[al]]
            ga = m["gen_avg"] * 100.0
            sa = m["task_score"] * 100.0
            g_diff = ga - g0
            h_diff = s0 - sa
            u_val = compute_utility(g_diff, h_diff, tol=2.0, penalty=2.0)
            cls = classify_outcome(g_diff, h_diff)
            cand_stats[str(al)] = {
                "G": round(ga, 3),
                "S": round(sa, 3),
                "g": round(g_diff, 3),
                "h": round(h_diff, 3),
                "U": round(u_val, 3),
                "class": cls,
            }

        # Oracle: max U, tie-break preferring smaller alpha
        best_al = min(
            present_alphas,
            key=lambda al: (-cand_stats[str(al)]["U"], al),
        )
        oracle_u = cand_stats[str(best_al)]["U"]
        # Constrained max g subject to h <= 2
        feasible = [al for al in present_alphas if cand_stats[str(al)]["h"] <= 2.0]
        best_constrained_g = max(cand_stats[str(al)]["g"] for al in feasible) if feasible else 0.0

        row = {
            "repo_id": repo_id,
            "backbone": bb,
            "group_id": gid,
            "task": task,
            "r": a["r"],
            "mods": a["mods"],
            "G_base": round(g_base, 3),
            "S_base": round(s_base, 3),
            "G0": round(g0, 3),
            "S0": round(s0, 3),
            "F_forgetting": round(forgetting_F, 3),
            "S0_minus_Sbase": round(s_gain_over_base, 3),
            "missing_alphas": missing_alphas,
            "candidates": cand_stats,
            "oracle_alpha": best_al,
            "oracle_U": round(oracle_u, 3),
            "constrained_max_g": round(best_constrained_g, 3),
        }
        per_adapter_rows.append(row)
        manifest_rows.append({
            "repo_id": repo_id,
            "backbone": bb,
            "group_id": gid,
            "split": "dev_historical",
            "source": "p1_15_public_pareto.json",
            "task": task,
            "r": a["r"],
            "mods": a["mods"],
            "observed_alphas": present_alphas,
            "missing_alphas": missing_alphas,
        })

    # Also log P2B non-overlapping adapters in manifest as exploratory_no_specialist
    for a in p2b.get("adapters", []):
        if a["repo_id"] in p1_ids:
            continue
        manifest_rows.append({
            "repo_id": a["repo_id"],
            "backbone": a["backbone"],
            "group_id": infer_group_id(a["repo_id"], a["backbone"]),
            "split": "exploratory_no_specialist" if a.get("target_eval") is None else "dev_historical_partial_alphas",
            "source": "results_phase2b_wild_hf_loras.json",
            "task": a.get("target_eval"),
            "r": a.get("r"),
            "mods": a.get("n_matched_modules"),
            "observed_alphas": [0.0, 1.0, 5.0],
            "missing_alphas": [0.1, 0.5, 3.0],
        })

    # Group-level aggregation (equal weight per independent series group_id!)
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in per_adapter_rows:
        groups[r["group_id"]].append(r)

    group_summaries: List[Dict[str, Any]] = []
    for gid, items in sorted(groups.items()):
        g_u_by_a = {
            al: sum(it["candidates"][str(al)]["U"] for it in items) / len(items)
            for al in common_alphas
        }
        g_harm_by_a = {
            al: sum(1.0 if it["candidates"][str(al)]["class"] == "harmful" else 0.0 for it in items) / len(items)
            for al in common_alphas
        }
        g_oracle_u = sum(it["oracle_U"] for it in items) / len(items)
        g_no_repair_best = sum(1.0 if it["oracle_alpha"] == 0.0 else 0.0 for it in items) / len(items)
        group_summaries.append({
            "group_id": gid,
            "n_adapters": len(items),
            "repo_ids": [it["repo_id"] for it in items],
            "backbone": items[0]["backbone"],
            "U_by_alpha": {str(al): round(v, 3) for al, v in g_u_by_a.items()},
            "harmful_rate_by_alpha": {str(al): round(v, 3) for al, v in g_harm_by_a.items()},
            "oracle_U": round(g_oracle_u, 3),
            "no_repair_best_frac": round(g_no_repair_best, 3),
        })

    n_series = len(group_summaries)
    fixed_mean_u = {
        al: sum(gs["U_by_alpha"][str(al)] for gs in group_summaries) / n_series
        for al in common_alphas
    }
    fixed_harm_rate = {
        al: sum(gs["harmful_rate_by_alpha"][str(al)] for gs in group_summaries) / n_series
        for al in common_alphas
    }
    oracle_mean_u = sum(gs["oracle_U"] for gs in group_summaries) / n_series
    best_fixed_al = max(common_alphas, key=lambda al: (fixed_mean_u[al], -al))
    best_fixed_u = fixed_mean_u[best_fixed_al]
    gap_all = oracle_mean_u - best_fixed_u

    # Excluding top-1 improvement series (max(oracle_U - U(best_fixed_al)))
    top1_gs = max(group_summaries, key=lambda gs: gs["oracle_U"] - gs["U_by_alpha"][str(best_fixed_al)])
    rem = [gs for gs in group_summaries if gs["group_id"] != top1_gs["group_id"]]
    rem_fixed_u = {al: sum(gs["U_by_alpha"][str(al)] for gs in rem) / len(rem) for al in common_alphas}
    rem_oracle_u = sum(gs["oracle_U"] for gs in rem) / len(rem)
    rem_best_fixed_al = max(common_alphas, key=lambda al: (rem_fixed_u[al], -al))
    gap_excl_top1 = rem_oracle_u - rem_fixed_u[rem_best_fixed_al]

    # Sensitivity grid (tol in {0, 2, 5}, penalty in {1, 2, 5})
    sensitivity = {}
    for tol in (0.0, 2.0, 5.0):
        for pen in (1.0, 2.0, 5.0):
            s_fixed = {al: 0.0 for al in common_alphas}
            s_oracle = 0.0
            for gid, items in groups.items():
                for al in common_alphas:
                    u_m = sum(compute_utility(it["candidates"][str(al)]["g"], it["candidates"][str(al)]["h"], tol, pen) for it in items) / len(items)
                    s_fixed[al] += u_m / n_series
                o_m = sum(
                    max(compute_utility(it["candidates"][str(al)]["g"], it["candidates"][str(al)]["h"], tol, pen) for al in common_alphas)
                    for it in items
                ) / len(items)
                s_oracle += o_m / n_series
            bf_al = max(common_alphas, key=lambda al: (s_fixed[al], -al))
            sensitivity[f"tol{int(tol)}_pen{int(pen)}"] = {
                "best_fixed_alpha": bf_al,
                "best_fixed_U": round(s_fixed[bf_al], 3),
                "oracle_U": round(s_oracle, 3),
                "gap": round(s_oracle - s_fixed[bf_al], 3),
            }

    out = {
        "sources": {
            "p1_count": len(p1["adapters"]),
            "p2b_count": len(p2b.get("adapters", [])),
            "p2b_with_specialist_count": len(p2b_with_target),
            "overlap_p1_p2b": overlap_p1_p2b,
            "abliterated_count": len(abl.get("adapters", [])),
            "abliterated_note": "OR-Bench compliance metric (not standard specialist S); excluded from primary U aggregation",
        },
        "p1_audit": {
            "n_adapters": len(per_adapter_rows),
            "n_independent_series": n_series,
            "common_observed_alphas": common_alphas,
            "missing_from_spec_grid": [0.1],
            "fixed_mean_U_series_weighted": {str(al): round(v, 3) for al, v in fixed_mean_u.items()},
            "fixed_harmful_rate_series_weighted": {str(al): round(v, 3) for al, v in fixed_harm_rate.items()},
            "optimistic_best_fixed_alpha": best_fixed_al,
            "optimistic_best_fixed_U": round(best_fixed_u, 3),
            "oracle_mean_U_series_weighted": round(oracle_mean_u, 3),
            "oracle_minus_best_fixed_pt": round(gap_all, 3),
            "top1_gap_series": top1_gs["group_id"],
            "excl_top1_best_fixed_alpha": rem_best_fixed_al,
            "excl_top1_gap_pt": round(gap_excl_top1, 3),
            "n_adapters_no_repair_best": sum(1 for r in per_adapter_rows if r["oracle_alpha"] == 0.0),
            "n_adapters_beneficial_any": sum(1 for r in per_adapter_rows if any(c["class"] == "beneficial" for al, c in r["candidates"].items() if al != "0.0")),
            "n_adapters_harmful_at_a1": sum(1 for r in per_adapter_rows if r["candidates"]["1.0"]["class"] == "harmful"),
            "n_adapters_harmful_at_a5": sum(1 for r in per_adapter_rows if r["candidates"]["5.0"]["class"] == "harmful"),
        },
        "sensitivity": sensitivity,
        "groups": group_summaries,
        "adapters": per_adapter_rows,
    }

    res_dir = repo_root / "results" / "paper3"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "phase0_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    man_path = repo_root / "research" / "paper3" / "manifest.jsonl"
    man_path.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    print("=== PHASE 0 AUDIT COMPLETE ===")
    print(f"P1 adapters: {len(per_adapter_rows)} -> Independent series (group_id): {n_series}")
    print(f"Overlap P1 & P2B: {len(overlap_p1_p2b)} ({overlap_p1_p2b})")
    print(f"P2B adapters with specialist eval: {len(p2b_with_target)} ({p2b_with_target})")
    print(f"Series-weighted Fixed Mean U: {out['p1_audit']['fixed_mean_U_series_weighted']}")
    print(f"Series-weighted Harmful Rate: {out['p1_audit']['fixed_harmful_rate_series_weighted']}")
    print(f"Optimistic Best Fixed alpha={best_fixed_al}: U={best_fixed_u:.3f} | Oracle U={oracle_mean_u:.3f} | Gap={gap_all:+.3f} pt")
    print(f"Excluding top-1 series ({top1_gs['group_id']}): Gap={gap_excl_top1:+.3f} pt (best fixed={rem_best_fixed_al})")
    print(f"No-repair best adapters: {out['p1_audit']['n_adapters_no_repair_best']}/{len(per_adapter_rows)}")
    print("\nPer-Adapter Summary:")
    for r in per_adapter_rows:
        u_str = " ".join(f"a{al}:{r['candidates'][str(al)]['U']:+5.2f}({r['candidates'][str(al)]['class'][0]})" for al in common_alphas)
        print(f"  [{r['group_id']:24s}] {r['repo_id'][:46]:46s} | F={r['F_forgetting']:+5.1f} | {u_str} | Orc=a{r['oracle_alpha']}({r['oracle_U']:+.2f})")


if __name__ == "__main__":
    main()
