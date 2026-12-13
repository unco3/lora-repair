"""
Paper III Phase 3B: Post-Unsealing Exploratory Failure Analysis.

STRICT SCIENTIFIC CONSTRAINTS:
- Uses ONLY existing Phase 2/3 locked artifacts (NO new GPU inference, NO retraining,
  NO threshold tuning, NO modification to pre-unsealing locks or `metrics.json`).
- Explicitly marked as post-unsealing exploratory analysis.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/home/gen/Documents/2026-12-11/lora-repair-oss")
from research.paper3.inventory import classify_outcome, compute_utility
from research.paper3.score import CANDIDATE_ALPHAS, BB_SHORT, wilson_ci95


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a, b], [c, d]]."""
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2

    def hypergeom_prob(x: int) -> float:
        return math.exp(
            math.lgamma(r1 + 1) - math.lgamma(x + 1) - math.lgamma(r1 - x + 1)
            + math.lgamma(r2 + 1) - math.lgamma(c1 - x + 1) - math.lgamma(r2 - (c1 - x) + 1)
            - (math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1))
        )

    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_obs = hypergeom_prob(a)
    p_val = sum(hypergeom_prob(x) for x in range(lo, hi + 1) if hypergeom_prob(x) <= p_obs + 1e-12)
    return min(1.0, p_val)


def trimmed_mean(arr: np.ndarray, prop: float = 0.10) -> float:
    s = np.sort(arr)
    k = int(math.floor(prop * len(s)))
    if k == 0 or 2 * k >= len(s):
        return float(np.mean(s))
    return float(np.mean(s[k:-k]))


def robust_stats(arr: np.ndarray, labels: List[str] | None = None) -> Dict[str, Any]:
    s = np.sort(arr)
    n = len(s)
    idx_max = int(np.argmax(arr))
    idx_min = int(np.argmin(arr))
    drop_max = float(np.mean(np.delete(arr, idx_max))) if n > 1 else float(arr.mean())
    drop_min = float(np.mean(np.delete(arr, idx_min))) if n > 1 else float(arr.mean())
    if n > 2 and idx_max != idx_min:
        drop_both = float(np.mean(np.delete(arr, [idx_min, idx_max])))
    else:
        drop_both = float(arr.mean())
    return {
        "n": n,
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.median(arr)), 3),
        "trimmed_mean_10pct": round(trimmed_mean(arr, 0.10), 3),
        "drop_max_gain_mean": round(drop_max, 3),
        "max_gain_val": round(float(arr[idx_max]), 3),
        "max_gain_id": labels[idx_max] if labels else None,
        "drop_max_loss_mean": round(drop_min, 3),
        "max_loss_val": round(float(arr[idx_min]), 3),
        "max_loss_id": labels[idx_min] if labels else None,
        "drop_both_ends_mean": round(drop_both, 3),
    }


def build_series_records(
    gt_rows: List[Dict[str, Any]],
    manifest_rows: List[Dict[str, Any]],
    base_gt: Dict[str, Any],
    split: str,
    preds_by_fs: Dict[str, Dict[str, Dict[str, Any]]] | None = None,
    diag_by_rid: Dict[str, Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    man_by_rid = {m["repo_id"]: m for m in manifest_rows if m["split"] == split}
    gt: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in gt_rows:
        gt[r["repo_id"]][float(r["alpha"])] = r

    grp_to_rids: Dict[str, List[str]] = defaultdict(list)
    for rid, m in man_by_rid.items():
        if rid in gt and 0.0 in gt[rid]:
            grp_to_rids[m["group_id"]].append(rid)

    records = []
    for gid in sorted(grp_to_rids.keys()):
        rids = sorted(grp_to_rids[gid])
        m0 = man_by_rid[rids[0]]
        bb = m0["backbone"]
        bb_s = BB_SHORT.get(bb, bb)
        task = m0["task"]
        g_base = float(base_gt[bb]["gen_avg"])
        s_base = float(base_gt[bb]["tasks"][task]["task_score"])

        # Average equally across adapters within series (n=1 for all 30 external series; 1-2 for dev)
        g0 = float(np.mean([gt[r][0.0]["gen_avg"] for r in rids]))
        s0 = float(np.mean([gt[r][0.0]["task_score"] for r in rids]))
        delta_s = s0 - s_base
        forgetting_f = g_base - g0

        u_by_a = {}
        g_by_a = {}
        h_by_a = {}
        cls_by_a = {}
        for a in CANDIDATE_ALPHAS:
            us, gs, hs, clss = [], [], [], []
            for r in rids:
                ga, sa = gt[r][a]["gen_avg"], gt[r][a]["task_score"]
                gd, hd = ga - gt[r][0.0]["gen_avg"], gt[r][0.0]["task_score"] - sa
                us.append(compute_utility(gd, hd))
                gs.append(gd)
                hs.append(hd)
                clss.append(classify_outcome(gd, hd))
            u_by_a[a] = float(np.mean(us))
            g_by_a[a] = float(np.mean(gs))
            h_by_a[a] = float(np.mean(hs))
            # Series-level class from series-averaged (g, h)
            cls_by_a[a] = classify_outcome(g_by_a[a], h_by_a[a])

        oracle_u = float(np.mean([
            max(compute_utility(gt[r][a]["gen_avg"] - gt[r][0.0]["gen_avg"], gt[r][0.0]["task_score"] - gt[r][a]["task_score"])
                for a in CANDIDATE_ALPHAS)
            for r in rids
        ]))

        bb_fixed_a = 0.1 if bb_s == "Llama" else 0.0
        rec: Dict[str, Any] = {
            "group_id": gid,
            "repo_ids": rids,
            "repo_id": rids[0],
            "backbone": bb,
            "backbone_short": bb_s,
            "task": task,
            "G_base": g_base,
            "S_base": s_base,
            "G0": g0,
            "S0": s0,
            "DeltaS": delta_s,
            "F": forgetting_f,
            "U": u_by_a,
            "g": g_by_a,
            "h": h_by_a,
            "cls": cls_by_a,
            "oracle_U": oracle_u,
            "bb_fixed_U": u_by_a[bb_fixed_a],
        }

        if preds_by_fs is not None:
            for fs_key, out_key in [("Full-Cov", "full_cov_U"), ("Weight-Only-SVD", "wo_svd_U")]:
                us = []
                for r in rids:
                    pinfo = preds_by_fs[fs_key][r]["policies"]["Binary-0.5_Point"]
                    dec = pinfo["decision"]
                    ca = 0.0 if (dec in ("keep", "abstain") or pinfo["alpha"] is None) else float(pinfo["alpha"])
                    ga, sa = gt[r][ca]["gen_avg"], gt[r][ca]["task_score"]
                    us.append(compute_utility(ga - gt[r][0.0]["gen_avg"], gt[r][0.0]["task_score"] - sa))
                rec[out_key] = float(np.mean(us))

        if diag_by_rid is not None:
            us = []
            for r in rids:
                ca = float(diag_by_rid[r]["alpha"])
                ga, sa = gt[r][ca]["gen_avg"], gt[r][ca]["task_score"]
                us.append(compute_utility(ga - gt[r][0.0]["gen_avg"], gt[r][0.0]["task_score"] - sa))
            rec["diagnose_U"] = float(np.mean(us))

        records.append(rec)
    return records


def quadrant_of(rec: Dict[str, Any], ds_thr: float = 0.0, f_thr: float = 3.0) -> str:
    pos_ds = rec["DeltaS"] > ds_thr
    high_f = rec["F"] >= f_thr
    if pos_ds and high_f:
        return "A"
    if pos_ds and not high_f:
        return "B"
    if (not pos_ds) and high_f:
        return "C"
    return "D"


def summarize_group(recs: List[Dict[str, Any]], include_policies: bool = True) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    alpha_stats = {}
    for a in CANDIDATE_ALPHAS:
        vals = np.array([r["U"][a] for r in recs])
        clss = [r["cls"][a] for r in recs]
        alpha_stats[str(a)] = {
            "mean_U": round(float(vals.mean()), 3),
            "median_U": round(float(np.median(vals)), 3),
            "worst_U": round(float(vals.min()), 3),
            "beneficial": sum(1 for c in clss if c == "beneficial"),
            "harmful": sum(1 for c in clss if c == "harmful"),
            "neutral": sum(1 for c in clss if c == "neutral"),
        }
    out: Dict[str, Any] = {
        "n": n,
        "by_backbone": {
            "Llama": sum(1 for r in recs if r["backbone_short"] == "Llama"),
            "Qwen": sum(1 for r in recs if r["backbone_short"] == "Qwen"),
        },
        "mean_DeltaS": round(float(np.mean([r["DeltaS"] for r in recs])), 2),
        "mean_F": round(float(np.mean([r["F"] for r in recs])), 2),
        "alphas": alpha_stats,
        "oracle_mean_U": round(float(np.mean([r["oracle_U"] for r in recs])), 3),
        "bb_fixed_mean_U": round(float(np.mean([r["bb_fixed_U"] for r in recs])), 3),
    }
    if include_policies:
        out["diagnose_mean_U"] = round(float(np.mean([r["diagnose_U"] for r in recs])), 3)
        out["full_cov_primary_mean_U"] = round(float(np.mean([r["full_cov_U"] for r in recs])), 3)
        out["weight_only_svd_mean_U"] = round(float(np.mean([r["wo_svd_U"] for r in recs])), 3)
    return out


def harmful_concentration(recs: List[Dict[str, Any]], ds_thr: float = 0.0, alpha: float = 0.5) -> Dict[str, Any]:
    pos = [r for r in recs if r["DeltaS"] > ds_thr]
    neg = [r for r in recs if r["DeltaS"] <= ds_thr]
    a = sum(1 for r in pos if r["cls"][alpha] == "harmful")
    b = len(pos) - a
    c = sum(1 for r in neg if r["cls"][alpha] == "harmful")
    d = len(neg) - c
    p_pos = a / len(pos) if pos else 0.0
    p_neg = c / len(neg) if neg else 0.0
    p_fisher = fisher_exact_two_sided(a, b, c, d)
    return {
        "ds_threshold": ds_thr,
        "alpha": alpha,
        "pos_group": {
            "n": len(pos),
            "harmful": a,
            "beneficial": sum(1 for r in pos if r["cls"][alpha] == "beneficial"),
            "neutral": sum(1 for r in pos if r["cls"][alpha] == "neutral"),
            "harmful_rate": round(p_pos, 4),
            "wilson_ci95": wilson_ci95(a, len(pos)),
            "mean_U": round(float(np.mean([r["U"][alpha] for r in pos])), 3) if pos else None,
        },
        "neg_group": {
            "n": len(neg),
            "harmful": c,
            "beneficial": sum(1 for r in neg if r["cls"][alpha] == "beneficial"),
            "neutral": sum(1 for r in neg if r["cls"][alpha] == "neutral"),
            "harmful_rate": round(p_neg, 4),
            "wilson_ci95": wilson_ci95(c, len(neg)),
            "mean_U": round(float(np.mean([r["U"][alpha] for r in neg])), 3) if neg else None,
        },
        "risk_diff_pos_minus_neg": round(p_pos - p_neg, 4),
        "fisher_exact_two_sided_p": round(p_fisher, 6),
    }


def main() -> None:
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    res_dir = repo_root / "results" / "paper3"

    base_gt = json.loads((res_dir / "base_gt.json").read_text(encoding="utf-8"))
    manifest = [json.loads(l) for l in (repo_root / "research" / "paper3" / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_gt_rows = [json.loads(l) for l in (res_dir / "dev_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_gt_rows = [json.loads(l) for l in (res_dir / "external_sealed_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = [json.loads(l) for l in (res_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_rows = [json.loads(l) for l in (res_dir / "diagnose_external_preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    feat_rows = [json.loads(l) for l in (res_dir / "features.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    preds_by_fs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in preds:
        preds_by_fs[p["feature_set"]][p["repo_id"]] = p
    diag_by_rid = {r["repo_id"]: r for r in diag_rows}
    feat_by_rid = {r["repo_id"]: r for r in feat_rows}
    ext_gt_by_rid: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in ext_gt_rows:
        ext_gt_by_rid[r["repo_id"]][float(r["alpha"])] = r

    ext_recs = build_series_records(ext_gt_rows, manifest, base_gt, "external_test", preds_by_fs, diag_by_rid)
    dev_recs = build_series_records(dev_gt_rows, manifest, base_gt, "dev")

    # 1. Four-quadrant stratification (A, B, C, D) + sensitivity grid
    quad_ext = {q: summarize_group([r for r in ext_recs if quadrant_of(r, 0.0, 3.0) == q], True) for q in ("A", "B", "C", "D")}
    quad_dev = {q: summarize_group([r for r in dev_recs if quadrant_of(r, 0.0, 3.0) == q], False) for q in ("A", "B", "C", "D")}

    sensitivity_quad = []
    for ds_thr in (0.0, 2.0, 5.0):
        for f_thr in (1.0, 3.0, 5.0):
            row = {"DeltaS_thr": ds_thr, "F_thr": f_thr, "quadrants": {}}
            for q in ("A", "B", "C", "D"):
                grp = [r for r in ext_recs if quadrant_of(r, ds_thr, f_thr) == q]
                if grp:
                    row["quadrants"][q] = {
                        "n": len(grp),
                        "a05_mean_U": round(float(np.mean([r["U"][0.5] for r in grp])), 3),
                        "a05_harmful": sum(1 for r in grp if r["cls"][0.5] == "harmful"),
                        "a05_beneficial": sum(1 for r in grp if r["cls"][0.5] == "beneficial"),
                        "diagnose_mean_U": round(float(np.mean([r["diagnose_U"] for r in grp])), 3),
                        "full_cov_mean_U": round(float(np.mean([r["full_cov_U"] for r in grp])), 3),
                    }
                else:
                    row["quadrants"][q] = {"n": 0}
            sensitivity_quad.append(row)

    # 2. Harmful concentration (Fisher exact test + Wilson CI) on external_test & dev
    harm_conc = {
        "external_ds0_a05": harmful_concentration(ext_recs, 0.0, 0.5),
        "external_ds2_a05": harmful_concentration(ext_recs, 2.0, 0.5),
        "external_ds5_a05": harmful_concentration(ext_recs, 5.0, 0.5),
        "dev_ds0_a05": harmful_concentration(dev_recs, 0.0, 0.5),
        "dev_ds5_a05": harmful_concentration(dev_recs, 5.0, 0.5),
        "pooled56_ds0_a05": harmful_concentration(ext_recs + dev_recs, 0.0, 0.5),
    }

    # 3. Backbone confounding analysis
    bb_analysis: Dict[str, Any] = {"external": {}, "dev": {}}
    for split_name, recs, inc_pol in [("external", ext_recs, True), ("dev", dev_recs, False)]:
        split_obj: Dict[str, Any] = {"quadrant_composition": {}, "stratified_by_quadrant": {}, "stratified_by_DeltaS_sign": {}}
        for bb_s in ("Llama", "Qwen"):
            bb_recs = [r for r in recs if r["backbone_short"] == bb_s]
            split_obj["quadrant_composition"][bb_s] = {
                "n": len(bb_recs),
                "A": sum(1 for r in bb_recs if quadrant_of(r, 0.0, 3.0) == "A"),
                "B": sum(1 for r in bb_recs if quadrant_of(r, 0.0, 3.0) == "B"),
                "C": sum(1 for r in bb_recs if quadrant_of(r, 0.0, 3.0) == "C"),
                "D": sum(1 for r in bb_recs if quadrant_of(r, 0.0, 3.0) == "D"),
                "DeltaS_gt_0": sum(1 for r in bb_recs if r["DeltaS"] > 0.0),
                "DeltaS_le_0": sum(1 for r in bb_recs if r["DeltaS"] <= 0.0),
                "mean_DeltaS": round(float(np.mean([r["DeltaS"] for r in bb_recs])), 2),
                "median_DeltaS": round(float(np.median([r["DeltaS"] for r in bb_recs])), 2),
                "mean_F": round(float(np.mean([r["F"] for r in bb_recs])), 2),
            }
        for q in ("A", "B", "C", "D"):
            split_obj["stratified_by_quadrant"][q] = {
                bb_s: summarize_group([r for r in recs if quadrant_of(r, 0.0, 3.0) == q and r["backbone_short"] == bb_s], inc_pol)
                for bb_s in ("Llama", "Qwen")
            }
        for label, pred_fn in [("DeltaS_gt_0", lambda r: r["DeltaS"] > 0.0), ("DeltaS_le_0", lambda r: r["DeltaS"] <= 0.0)]:
            split_obj["stratified_by_DeltaS_sign"][label] = {
                bb_s: summarize_group([r for r in recs if pred_fn(r) and r["backbone_short"] == bb_s], inc_pol)
                for bb_s in ("Llama", "Qwen")
            }
        bb_analysis[split_name] = split_obj

    # 4. Outlier sensitivity across all policies (external_test)
    labels = [r["repo_id"] for r in ext_recs]
    policy_vectors = {
        "Always-Keep (a=0.0)": np.array([r["U"][0.0] for r in ext_recs]),
        "Dev-Best-Fixed (a=0.1)": np.array([r["U"][0.1] for r in ext_recs]),
        "Fixed (a=0.5)": np.array([r["U"][0.5] for r in ext_recs]),
        "Fixed (a=1.0)": np.array([r["U"][1.0] for r in ext_recs]),
        "Backbone-Best-Fixed (L:0.1/Q:0.0)": np.array([r["bb_fixed_U"] for r in ext_recs]),
        "Full-Cov / Binary-0.5_Point (Primary)": np.array([r["full_cov_U"] for r in ext_recs]),
        "Weight-Only-SVD / Binary-0.5_Point": np.array([r["wo_svd_U"] for r in ext_recs]),
        "diagnose (MMLU[0:40], GPU)": np.array([r["diagnose_U"] for r in ext_recs]),
        "Full 6-Alpha Oracle": np.array([r["oracle_U"] for r in ext_recs]),
    }
    outlier_sensitivity = {name: robust_stats(vec, labels) for name, vec in policy_vectors.items()}

    # 5. Deep dive on specialist collapse cases + extreme gain case
    focus_repos = [
        "Misalignment-Empirics/jayesh_qwen2.5-7b-gsm8k-lora",
        "lbernick/Qwen2.5-7B-Instruct-gsm8k-length_penalized-lora",
        "khayyam-math/khayyam-math-qwen2.5-7b-v1",
        "maulikp163/llama3.1-8b-instruct-text-to-sql",
    ]
    # Match by substring in case exact repo_id differs slightly
    ext_rids = [r["repo_id"] for r in ext_recs]
    matched_focus = []
    for key in ["Misalignment-Empirics", "lbernick", "khayyam-math", "maulikp163"]:
        for rid in ext_rids:
            if key in rid:
                matched_focus.append(rid)
                break

    case_studies = {}
    for rid in matched_focus:
        rec = next(r for r in ext_recs if r["repo_id"] == rid)
        f_real = feat_by_rid[rid]["real"]
        delta_s0 = rec["S0"] - rec["S_base"]
        alpha_table = []
        for a in CANDIDATE_ALPHAS:
            ga = float(ext_gt_by_rid[rid][a]["gen_avg"])
            sa = float(ext_gt_by_rid[rid][a]["task_score"])
            gd = ga - rec["G0"]
            hd = rec["S0"] - sa
            uv = compute_utility(gd, hd)
            r_gain = round((sa - rec["S_base"]) / delta_s0 * 100.0, 2) if delta_s0 >= 5.0 else None
            cf = f_real["candidate_features"][str(a)]
            alpha_table.append({
                "alpha": a,
                "G": round(ga, 2),
                "S": round(sa, 2),
                "g": round(gd, 2),
                "h": round(hd, 2),
                "U": round(uv, 2),
                "R_gain_pct": r_gain,
                "sum_D": round(cf["sum_D"], 3),
                "sum_N": round(cf["sum_N"], 3),
                "sum_L": round(cf["sum_L"], 3),
                "D_reduction_ratio": round(cf["D_reduction_ratio"], 4),
                "N_reduction_ratio": round(cf["N_reduction_ratio"], 4),
                "L_over_N0": round(cf["L_over_N0"], 4),
            })
        case_studies[rid] = {
            "backbone": rec["backbone_short"],
            "task": rec["task"],
            "G_base": rec["G_base"],
            "S_base": rec["S_base"],
            "G0": round(rec["G0"], 2),
            "S0": round(rec["S0"], 2),
            "DeltaS": round(rec["DeltaS"], 2),
            "F": round(rec["F"], 2),
            "quadrant": quadrant_of(rec, 0.0, 3.0),
            "static_features": {k: round(v, 4) if isinstance(v, float) else v for k, v in f_real["static_features"].items()},
            "alpha_trajectory": alpha_table,
        }

    # Audit task-benchmark alignment for all 30 external adapters
    alignment_audit = []
    for r in ext_recs:
        rid_l = r["repo_id"].lower()
        t = r["task"]
        # Flag potential domain/benchmark mismatch from repo name keywords
        if t == "mbpp" and any(k in rid_l for k in ["tianya", "synth_docs", "ner"]):
            flag = "potential_mismatch"
        elif t == "mnli" and any(k in rid_l for k in ["gendercf", "civappeals"]):
            flag = "domain_shift_or_mismatch"
        elif t == "gsm8k" and any(k in rid_l for k in ["misalignment", "arabic", "beansandbag", "length_penalized"]):
            flag = "specialized_math_or_safety_variant"
        else:
            flag = "aligned"
        alignment_audit.append({
            "repo_id": r["repo_id"],
            "backbone": r["backbone_short"],
            "task": t,
            "DeltaS": round(r["DeltaS"], 2),
            "F": round(r["F"], 2),
            "quadrant": quadrant_of(r, 0.0, 3.0),
            "U_a05": round(r["U"][0.5], 2),
            "cls_a05": r["cls"][0.5],
            "alignment_flag": flag,
        })

    out = {
        "note": "POST-UNSEALING EXPLORATORY FAILURE ANALYSIS (Phase 3B). Pre-locked primary results in metrics.json are UNCHANGED.",
        "quadrant_analysis_external_30": quad_ext,
        "quadrant_analysis_dev_26": quad_dev,
        "quadrant_sensitivity_grid_external": sensitivity_quad,
        "harmful_concentration": harm_conc,
        "backbone_confound_analysis": bb_analysis,
        "outlier_sensitivity_external": outlier_sensitivity,
        "case_studies": case_studies,
        "external_alignment_audit": alignment_audit,
    }
    out_path = res_dir / "phase3b_failure_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== PHASE 3B FAILURE ANALYSIS COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
