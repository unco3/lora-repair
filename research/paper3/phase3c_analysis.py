"""
Paper III Phase 3C: Drop-Adapter Control, Balanced Auxiliary Utility,
Split-Half Coupling/Regression-to-the-Mean Audit, and Reproducibility Audit.

STRICT CONSTRAINTS:
- Uses ONLY existing Phase 2/3 locked JSON/JSONL files (ZERO new GPU inference,
  ZERO retraining, ZERO modification to pre-unsealing locks or `metrics.json`).
- Repeated random splits are NEVER treated as independent samples for p-values.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, "/home/gen/Documents/2026-12-11/lora-repair-oss")
from research.paper3.inventory import classify_outcome, compute_utility
from research.paper3.phase3b_failure_analysis import build_series_records, quadrant_of, robust_stats
from research.paper3.score import CANDIDATE_ALPHAS, BB_SHORT


def eval_quadrant_c_vs_base(recs: List[Dict[str, Any]], gt_by_rid: Dict[str, Dict[float, Dict[str, Any]]], diag_by_rid: Dict[str, Dict[str, Any]] | None) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(recs), "repos": [r["repo_id"] for r in recs], "methods": {}}

    def summarize_method(name: str, alpha_fn) -> Dict[str, Any]:
        s_diffs, g_diffs, u_vals = [], [], []
        beat_s, beat_both, weak_both, dom_by_base, tradeoff = 0, 0, 0, 0, 0
        per_item = []
        for r in recs:
            rid = r["repo_id"]
            a = alpha_fn(r)
            if a == "drop":
                ga, sa = r["G_base"], r["S_base"]
            else:
                ga = float(gt_by_rid[rid][a]["gen_avg"])
                sa = float(gt_by_rid[rid][a]["task_score"])
            gd = ga - r["G0"]
            hd = r["S0"] - sa
            uv = compute_utility(gd, hd)
            sd = sa - r["S_base"]
            gbd = ga - r["G_base"]
            s_diffs.append(sd)
            g_diffs.append(gbd)
            u_vals.append(uv)
            if sd > 0:
                beat_s += 1
            if sd > 0 and gbd > 0:
                beat_both += 1
            if sd >= 0 and gbd >= 0:
                weak_both += 1
            if sd <= 0 and gbd <= 0 and (sd < 0 or gbd < 0):
                dom_by_base += 1
            elif not (sd >= 0 and gbd >= 0):
                tradeoff += 1
            per_item.append({
                "repo_id": rid,
                "alpha": a,
                "S": round(sa, 2),
                "S_base": round(r["S_base"], 2),
                "S_minus_Base": round(sd, 2),
                "G": round(ga, 2),
                "G_base": round(r["G_base"], 2),
                "G_minus_Base": round(gbd, 2),
                "U": round(uv, 2),
            })
        return {
            "mean_U": round(float(np.mean(u_vals)), 3),
            "median_U": round(float(np.median(u_vals)), 3),
            "mean_S_minus_Base": round(float(np.mean(s_diffs)), 2),
            "median_S_minus_Base": round(float(np.median(s_diffs)), 2),
            "mean_G_minus_Base": round(float(np.mean(g_diffs)), 2),
            "beat_Base_specialist_count": beat_s,
            "beat_Base_both_strict_count": beat_both,
            "weakly_dominate_Base_count": weak_both,
            "dominated_by_Base_count": dom_by_base,
            "tradeoff_vs_Base_count": tradeoff,
            "items": per_item,
        }

    out["methods"]["Original (a=0)"] = summarize_method("Original", lambda r: 0.0)
    out["methods"]["Drop-Adapter (Base)"] = summarize_method("Drop", lambda r: "drop")
    for a in CANDIDATE_ALPHAS[1:]:
        out["methods"][f"Repair a={a}"] = summarize_method(f"a={a}", lambda r, al=a: al)
    if diag_by_rid is not None:
        out["methods"]["diagnose"] = summarize_method("diagnose", lambda r: float(diag_by_rid[r["repo_id"]]["alpha"]))
    out["methods"]["Full-Alpha Oracle"] = summarize_method(
        "Oracle",
        lambda r: max(CANDIDATE_ALPHAS, key=lambda al: r["U"][al]),
    )
    return out


def split_half_coupling_check(
    recs: List[Dict[str, Any]],
    gt_by_rid: Dict[str, Dict[float, Dict[str, Any]]],
    n_iter: int = 1000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Random 100/100 split of the 200 items (specialist, hotpot, mmlu) repeated 1,000 times.
    Split A computes DeltaS = S0(A) - S_base; Split B computes h(0.5) = S0(B) - S0.5(B),
    g(0.5) = G0.5(B) - G0(B), U(0.5), and harmful_B; then A and B are swapped.
    NOTE: Repeated splits are NOT independent samples; no p-values are computed across splits.
    """
    rng = np.random.default_rng(seed)
    n_series = len(recs)

    # Pre-extract 200-item arrays per series (average across adapters if series has >1 adapter)
    s0_mat = np.zeros((n_series, 200), dtype=np.float64)
    s5_mat = np.zeros((n_series, 200), dtype=np.float64)
    g0_mat = np.zeros((n_series, 200), dtype=np.float64)
    g5_mat = np.zeros((n_series, 200), dtype=np.float64)
    s_base_vec = np.zeros(n_series, dtype=np.float64)

    for i, r in enumerate(recs):
        rids = r["repo_ids"]
        s_base_vec[i] = r["S_base"]
        s0_mat[i] = np.mean([np.array(gt_by_rid[rid][0.0]["task_scores"], dtype=np.float64) * 100.0 for rid in rids], axis=0)
        s5_mat[i] = np.mean([np.array(gt_by_rid[rid][0.5]["task_scores"], dtype=np.float64) * 100.0 for rid in rids], axis=0)
        g0_mat[i] = np.mean([
            0.5 * (np.array(gt_by_rid[rid][0.0]["hp_scores"], dtype=np.float64) + np.array(gt_by_rid[rid][0.0]["mm_scores"], dtype=np.float64)) * 100.0
            for rid in rids
        ], axis=0)
        g5_mat[i] = np.mean([
            0.5 * (np.array(gt_by_rid[rid][0.5]["hp_scores"], dtype=np.float64) + np.array(gt_by_rid[rid][0.5]["mm_scores"], dtype=np.float64)) * 100.0
            for rid in rids
        ], axis=0)

    harm_pos_list, harm_neg_list, rd_list = [], [], []
    conc_share_list = []
    mean_h_pos_list, mean_h_neg_list = [], []
    mean_u_pos_list, mean_u_neg_list = [], []

    for _ in range(n_iter):
        perm = rng.permutation(200)
        idx_a = perm[:100]
        idx_b = perm[100:]
        for idx_ds, idx_eval in ((idx_a, idx_b), (idx_b, idx_a)):
            ds = s0_mat[:, idx_ds].mean(axis=1) - s_base_vec
            h_ev = s0_mat[:, idx_eval].mean(axis=1) - s5_mat[:, idx_eval].mean(axis=1)
            g_ev = g5_mat[:, idx_eval].mean(axis=1) - g0_mat[:, idx_eval].mean(axis=1)
            u_ev = g_ev - 2.0 * np.maximum(0.0, h_ev - 2.0)
            harm_ev = (h_ev > 2.0) | (g_ev < -2.0)

            pos_m = ds > 0.0
            neg_m = ~pos_m
            if pos_m.sum() == 0 or neg_m.sum() == 0:
                continue
            hp = float(harm_ev[pos_m].mean())
            hn = float(harm_ev[neg_m].mean())
            harm_pos_list.append(hp)
            harm_neg_list.append(hn)
            rd_list.append(hp - hn)
            tot_h = int(harm_ev.sum())
            if tot_h > 0:
                conc_share_list.append(float(harm_ev[pos_m].sum() / tot_h))
            mean_h_pos_list.append(float(h_ev[pos_m].mean()))
            mean_h_neg_list.append(float(h_ev[neg_m].mean()))
            mean_u_pos_list.append(float(u_ev[pos_m].mean()))
            mean_u_neg_list.append(float(u_ev[neg_m].mean()))

    def qsum(vals: List[float]) -> Dict[str, float]:
        a = np.array(vals)
        return {
            "median": round(float(np.median(a)), 4),
            "mean": round(float(np.mean(a)), 4),
            "p05": round(float(np.percentile(a, 5)), 4),
            "p25": round(float(np.percentile(a, 25)), 4),
            "p75": round(float(np.percentile(a, 75)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
        }

    rd_arr = np.array(rd_list)
    mh_diff = np.array(mean_h_pos_list) - np.array(mean_h_neg_list)
    mu_diff = np.array(mean_u_pos_list) - np.array(mean_u_neg_list)

    return {
        "n_series": n_series,
        "n_iterations": n_iter,
        "n_half_evals": len(rd_list),
        "harm_rate_pos_DeltaS": qsum(harm_pos_list),
        "harm_rate_neg_DeltaS": qsum(harm_neg_list),
        "risk_diff_pos_minus_neg": qsum(rd_list),
        "frac_splits_risk_diff_gt_0": round(float((rd_arr > 0).mean()), 4),
        "harmful_concentration_share_in_pos_DeltaS": qsum(conc_share_list),
        "mean_h_pos_DeltaS": qsum(mean_h_pos_list),
        "mean_h_neg_DeltaS": qsum(mean_h_neg_list),
        "frac_splits_mean_h_pos_gt_neg": round(float((mh_diff > 0).mean()), 4),
        "mean_U_pos_DeltaS": qsum(mean_u_pos_list),
        "mean_U_neg_DeltaS": qsum(mean_u_neg_list),
        "frac_splits_mean_U_pos_lt_neg": round(float((mu_diff < 0).mean()), 4),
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

    preds_by_fs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for p in preds:
        preds_by_fs[p["feature_set"]][p["repo_id"]] = p
    diag_by_rid = {r["repo_id"]: r for r in diag_rows}

    ext_gt_by_rid: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in ext_gt_rows:
        ext_gt_by_rid[r["repo_id"]][float(r["alpha"])] = r
    dev_gt_by_rid: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in dev_gt_rows:
        dev_gt_by_rid[r["repo_id"]][float(r["alpha"])] = r

    ext_recs = build_series_records(ext_gt_rows, manifest, base_gt, "external_test", preds_by_fs, diag_by_rid)
    dev_recs = build_series_records(dev_gt_rows, manifest, base_gt, "dev")

    # 1. Drop-Adapter (Base) control across all 30 external series & Quadrant C
    def method_gh_for_rec(r: Dict[str, Any], method: str) -> tuple[float, float]:
        rid = r["repo_id"]
        if method == "Original (a=0.0)":
            return 0.0, 0.0
        if method == "Drop-Adapter (Base)":
            return r["G_base"] - r["G0"], r["S0"] - r["S_base"]
        if method.startswith("Repair a="):
            a = float(method.split("=")[1])
            return r["g"][a], r["h"][a]
        if method == "Backbone-Best-Fixed":
            a = 0.1 if r["backbone_short"] == "Llama" else 0.0
            return r["g"][a], r["h"][a]
        if method == "Full-Cov (Primary)":
            pinfo = preds_by_fs["Full-Cov"][rid]["policies"]["Binary-0.5_Point"]
            a = 0.0 if (pinfo["decision"] in ("keep", "abstain") or pinfo["alpha"] is None) else float(pinfo["alpha"])
            return r["g"][a], r["h"][a]
        if method == "Weight-Only-SVD":
            pinfo = preds_by_fs["Weight-Only-SVD"][rid]["policies"]["Binary-0.5_Point"]
            a = 0.0 if (pinfo["decision"] in ("keep", "abstain") or pinfo["alpha"] is None) else float(pinfo["alpha"])
            return r["g"][a], r["h"][a]
        if method == "diagnose":
            a = float(diag_by_rid[rid]["alpha"])
            return r["g"][a], r["h"][a]
        if method == "Full-Alpha Oracle":
            a = max(CANDIDATE_ALPHAS, key=lambda al: r["U"][al])
            return r["g"][a], r["h"][a]
        raise ValueError(method)

    method_list = [
        "Original (a=0.0)",
        "Drop-Adapter (Base)",
        "Repair a=0.1",
        "Repair a=0.5",
        "Repair a=1.0",
        "Repair a=3.0",
        "Repair a=5.0",
        "Backbone-Best-Fixed",
        "Full-Cov (Primary)",
        "Weight-Only-SVD",
        "diagnose",
        "Full-Alpha Oracle",
    ]

    labels_30 = [r["repo_id"] for r in ext_recs]
    drop_vs_methods_all30 = {}
    for m in method_list:
        ghs = [method_gh_for_rec(r, m) for r in ext_recs]
        u_prim = np.array([compute_utility(g, h) for g, h in ghs])
        harm = np.array([1.0 if classify_outcome(g, h) == "harmful" else 0.0 for g, h in ghs])
        st = robust_stats(u_prim, labels_30)
        st["harmful_count"] = int(harm.sum())
        st["harmful_rate"] = round(float(harm.mean()), 4)
        st["mean_g"] = round(float(np.mean([g for g, _ in ghs])), 3)
        st["mean_h"] = round(float(np.mean([h for _, h in ghs])), 3)
        drop_vs_methods_all30[m] = st

    # Quadrant C detailed vs Base (all 7, and excluding maulikp163 -> 6)
    quad_c_ext = [r for r in ext_recs if quadrant_of(r, 0.0, 3.0) == "C"]
    quad_c_ext_no_maulik = [r for r in quad_c_ext if "maulikp163" not in r["repo_id"]]
    quad_c_dev = [r for r in dev_recs if quadrant_of(r, 0.0, 3.0) == "C"]

    quad_c_analysis = {
        "external_all7": eval_quadrant_c_vs_base(quad_c_ext, ext_gt_by_rid, diag_by_rid),
        "external_drop_maulikp163_6": eval_quadrant_c_vs_base(quad_c_ext_no_maulik, ext_gt_by_rid, diag_by_rid),
        "dev_all3": eval_quadrant_c_vs_base(quad_c_dev, dev_gt_by_rid, None),
    }

    # 2. Auxiliary balanced utility: 25:75, 50:50 (U_balanced), 75:25 (w_g * g - w_h * h)
    # Note: "専門・汎用の重みを25:75、50:50、75:25" -> (w_spec, w_gen) = (0.25, 0.75), (0.50, 0.50), (0.75, 0.25)
    weight_configs = [
        ("spec25_gen75", 0.75, 0.25),
        ("spec50_gen50_U_balanced", 0.50, 0.50),
        ("spec75_gen25", 0.25, 0.75),
    ]
    aux_utilities: Dict[str, Any] = {}
    idx_maulik = next(i for i, r in enumerate(ext_recs) if "maulikp163" in r["repo_id"])
    for w_name, wg, wh in weight_configs:
        aux_utilities[w_name] = {"w_gen": wg, "w_spec": wh, "methods": {}}
        for m in method_list:
            ghs = [method_gh_for_rec(r, m) for r in ext_recs]
            u_w = np.array([wg * g - wh * h for g, h in ghs])
            u_w_no_m = np.delete(u_w, idx_maulik)
            per_q = {}
            for q in ("A", "B", "C", "D"):
                q_idx = [i for i, r in enumerate(ext_recs) if quadrant_of(r, 0.0, 3.0) == q]
                per_q[q] = round(float(u_w[q_idx].mean()), 3) if q_idx else None
            aux_utilities[w_name]["methods"][m] = {
                "all30_mean": round(float(u_w.mean()), 3),
                "all30_median": round(float(np.median(u_w)), 3),
                "drop_maulikp163_29_mean": round(float(u_w_no_m.mean()), 3),
                "worst": round(float(u_w.min()), 3),
                "per_quadrant_mean": per_q,
            }

    # 3. Split-half coupling / regression-to-the-mean check (1,000 iterations)
    coupling_check = {
        "external_30": split_half_coupling_check(ext_recs, ext_gt_by_rid, n_iter=1000, seed=2026),
        "dev_26": split_half_coupling_check(dev_recs, dev_gt_by_rid, n_iter=1000, seed=2026),
    }

    # 5. Reproducibility audit: dev harmful rate 13.46% (3.5/26) vs 11.54% (3/26)
    dev_multi_series = []
    adapter_first_harm_sum = 0.0
    series_avg_first_harm_sum = 0.0
    for r in dev_recs:
        rids = r["repo_ids"]
        ad_rows = []
        ad_harms = []
        for rid in rids:
            gd = dev_gt_by_rid[rid][0.5]["gen_avg"] - dev_gt_by_rid[rid][0.0]["gen_avg"]
            hd = dev_gt_by_rid[rid][0.0]["task_score"] - dev_gt_by_rid[rid][0.5]["task_score"]
            cls = classify_outcome(gd, hd)
            ad_harms.append(1.0 if cls == "harmful" else 0.0)
            ad_rows.append({"repo_id": rid, "g_05": round(gd, 3), "h_05": round(hd, 3), "cls_05": cls})
        ad_first_val = float(np.mean(ad_harms))
        ser_avg_val = 1.0 if r["cls"][0.5] == "harmful" else 0.0
        adapter_first_harm_sum += ad_first_val
        series_avg_first_harm_sum += ser_avg_val
        if len(rids) > 1:
            dev_multi_series.append({
                "group_id": r["group_id"],
                "n_adapters": len(rids),
                "adapters": ad_rows,
                "series_avg_g_05": round(r["g"][0.5], 3),
                "series_avg_h_05": round(r["h"][0.5], 3),
                "series_avg_first_cls": r["cls"][0.5],
                "adapter_first_harm_weight": ad_first_val,
                "series_avg_first_harm_weight": ser_avg_val,
            })

    repro_audit = {
        "n_dev_adapters": sum(len(r["repo_ids"]) for r in dev_recs),
        "n_dev_series": len(dev_recs),
        "adapter_first_then_series_avg": {
            "sum": adapter_first_harm_sum,
            "rate": round(adapter_first_harm_sum / len(dev_recs), 4),
            "description": "Classify each adapter's (g, h) into harmful {0,1} first, then average within group_id (used in fit.py / score.py).",
        },
        "series_avg_gh_then_classify": {
            "sum": series_avg_first_harm_sum,
            "rate": round(series_avg_first_harm_sum / len(dev_recs), 4),
            "description": "Average (g, h) within group_id first, then apply classify_outcome threshold (used in Phase 3B 2x2 table).",
        },
        "multi_adapter_series_in_dev": dev_multi_series,
        "external_test_discrepancy": "None (all 30 external series have exactly 1 adapter per group_id, so both orders are strictly identical).",
    }

    out = {
        "note": "Phase 3C Exploratory Analysis (Post-Unsealing). Pre-locked primary verdict (REJECT_PRIMARY_CRITERIA) in metrics.json is UNCHANGED.",
        "drop_adapter_vs_methods_external_30": drop_vs_methods_all30,
        "quadrant_c_vs_base": quad_c_analysis,
        "auxiliary_balanced_utilities": aux_utilities,
        "split_half_coupling_check": coupling_check,
        "reproducibility_audit_dev_harmful_rate": repro_audit,
    }
    out_path = res_dir / "phase3c_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== PHASE 3C COMPLETE -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
