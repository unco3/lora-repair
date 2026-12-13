"""
Phase 3 Unsealing & Statistical Scoring (`research/paper3/score.py`).

ONLY to be executed ONCE AFTER:
  1. `protocol.md`, `fit.py`, `score.py`, `predictor_v1.json`, `primary_policy_lock.json`,
     `predictions.jsonl`, and `diagnose_external_preds.jsonl` are SHA-256 locked in
     `results/paper3/pre_unseal_lock.sha256`.
  2. Never adjust thresholds, retrain, or cherry-pick best-of-48 after unsealing.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, "/home/gen/Documents/2026-12-11/lora-repair-oss")
from research.paper3.inventory import classify_outcome, compute_utility

CANDIDATE_ALPHAS = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]
BB_SHORT = {
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "Llama",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen",
}


def series_bootstrap_ci(
    u_prop: np.ndarray, u_base: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diffs = u_prop - u_base
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return {
        "mean_diff": round(float(diffs.mean()), 3),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 3),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 3),
    }


def wilson_ci95(k: float, n: int) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rankdata_avg(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    rx = rankdata_avg(x)
    ry = rankdata_avg(y)
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return round(float((prec * y_sorted).sum() / n_pos), 4)


def max_loss_reduction(worst_u_prop: float, worst_u_ref: float) -> float | None:
    loss_ref = max(0.0, -worst_u_ref)
    if loss_ref <= 1e-9:
        return None
    loss_prop = max(0.0, -worst_u_prop)
    return round(float(1.0 - loss_prop / loss_ref), 4)


def oracle_gap_recovery(u_prop: float, u_fixed: float, u_oracle: float) -> float | None:
    gap = u_oracle - u_fixed
    if abs(gap) <= 1e-9:
        return None
    return round(float((u_prop - u_fixed) / gap), 4)


def verify_pre_unseal_locks(repo_root: Path, res_dir: Path) -> Dict[str, str]:
    lock_file = res_dir / "pre_unseal_lock.sha256"
    assert lock_file.exists(), f"Missing {lock_file}! Run SHA-256 lock before unsealing."
    verified: Dict[str, str] = {}
    for line in lock_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_sha, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*")
        fpath = repo_root / rel_path
        assert fpath.exists(), f"Locked file missing: {fpath}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel_path}: {actual_sha} != {expected_sha}"
        verified[rel_path] = actual_sha
    return verified


def main() -> None:
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    res_dir = repo_root / "results" / "paper3"

    verified_shas = verify_pre_unseal_locks(repo_root, res_dir)
    print(f"Verified {len(verified_shas)} pre-unsealing SHA-256 locks.", flush=True)

    lock_cfg = json.loads((res_dir / "primary_policy_lock.json").read_text(encoding="utf-8"))
    primary_fs = lock_cfg["primary_feature_set"]
    primary_pol = lock_cfg["primary_policy"]
    dev_best_fixed_alpha = float(lock_cfg["dev_best_fixed_alpha"])
    bb_best_fixed_map = {k: float(v) for k, v in lock_cfg["backbone_best_fixed_alpha"].items()}

    preds = [json.loads(l) for l in (res_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    diag_path = res_dir / "diagnose_external_preds.jsonl"
    diag_rows = [json.loads(l) for l in diag_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_gt_rows = [json.loads(l) for l in (res_dir / "external_sealed_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    gt: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in ext_gt_rows:
        gt[r["repo_id"]][float(r["alpha"])] = r

    by_fs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in preds:
        if p["repo_id"] in gt and 0.0 in gt[p["repo_id"]]:
            by_fs[p["feature_set"]].append(p)

    sample_fs = by_fs[primary_fs]
    series_ids = sorted({p["group_id"] for p in sample_fs})
    grp_to_rids: Dict[str, List[str]] = defaultdict(list)
    grp_to_bb: Dict[str, str] = {}
    grp_to_task: Dict[str, str] = {}
    for p in sample_fs:
        grp_to_rids[p["group_id"]].append(p["repo_id"])
        grp_to_bb[p["group_id"]] = p["backbone"]
        grp_to_task[p["group_id"]] = p["task"]

    def eval_alpha_for_rid(
        rid: str, a: float, tol: float = 2.0, pen: float = 2.0
    ) -> Tuple[float, str, float, float]:
        g0, s0 = gt[rid][0.0]["gen_avg"], gt[rid][0.0]["task_score"]
        ga, sa = gt[rid][a]["gen_avg"], gt[rid][a]["task_score"]
        g_d, h_d = ga - g0, s0 - sa
        return compute_utility(g_d, h_d, tol=tol, penalty=pen), classify_outcome(g_d, h_d), g_d, h_d

    def series_eval_fixed(alpha_fn) -> Tuple[np.ndarray, np.ndarray]:
        us, hs = [], []
        for gid in series_ids:
            u_s, h_s = [], []
            for rid in grp_to_rids[gid]:
                a = float(alpha_fn(gid, rid))
                u_v, cls_v, _, _ = eval_alpha_for_rid(rid, a)
                u_s.append(u_v)
                h_s.append(1.0 if cls_v == "harmful" else 0.0)
            us.append(float(np.mean(u_s)))
            hs.append(float(np.mean(h_s)))
        return np.array(us), np.array(hs)

    # Fixed baselines & Oracles
    always_keep_u = np.zeros(len(series_ids), dtype=np.float64)
    dev_fixed_u, dev_fixed_h = series_eval_fixed(lambda gid, rid: dev_best_fixed_alpha)
    bb_fixed_u, bb_fixed_h = series_eval_fixed(lambda gid, rid: bb_best_fixed_map[grp_to_bb[gid]])

    fixed_grid_summary: Dict[str, Any] = {}
    fixed_u_by_a: Dict[float, np.ndarray] = {}
    for a in CANDIDATE_ALPHAS:
        u_a, h_a = series_eval_fixed(lambda gid, rid, al=a: al)
        fixed_u_by_a[a] = u_a
        k10 = max(1, int(math.ceil(0.10 * len(u_a))))
        per_bb = {}
        for bb_full, bb_s in BB_SHORT.items():
            mask = np.array([grp_to_bb[g] == bb_full for g in series_ids])
            per_bb[bb_s] = {
                "n": int(mask.sum()),
                "mean_U": round(float(u_a[mask].mean()), 3),
                "harmful_rate": round(float(h_a[mask].mean()), 4),
                "worst_series_U": round(float(u_a[mask].min()), 3),
            }
        fixed_grid_summary[str(a)] = {
            "mean_U": round(float(u_a.mean()), 3),
            "harmful_rate": round(float(h_a.mean()), 4),
            "harmful_count": round(float(h_a.sum()), 2),
            "harmful_wilson_ci95": wilson_ci95(float(h_a.sum()), len(series_ids)),
            "worst_series_U": round(float(u_a.min()), 3),
            "bottom10pct_mean_U": round(float(np.mean(np.sort(u_a)[:k10])), 3),
            "per_backbone": per_bb,
        }

    oracle_u = np.array([
        np.mean([max(eval_alpha_for_rid(rid, a)[0] for a in CANDIDATE_ALPHAS) for rid in grp_to_rids[gid]])
        for gid in series_ids
    ])
    bin05_oracle_u = np.array([
        np.mean([max(eval_alpha_for_rid(rid, a)[0] for a in (0.0, 0.5)) for rid in grp_to_rids[gid]])
        for gid in series_ids
    ])
    bin10_oracle_u = np.array([
        np.mean([max(eval_alpha_for_rid(rid, a)[0] for a in (0.0, 1.0)) for rid in grp_to_rids[gid]])
        for gid in series_ids
    ])
    constrained_g_oracle = np.array([
        np.mean([
            max((eval_alpha_for_rid(rid, a)[2] for a in CANDIDATE_ALPHAS if eval_alpha_for_rid(rid, a)[3] <= 2.0), default=0.0)
            for rid in grp_to_rids[gid]
        ])
        for gid in series_ids
    ])

    def summarize_policy_vectors(
        u_arr: np.ndarray,
        h_arr: np.ndarray,
        rec_arr: np.ndarray,
        abs_arr: np.ndarray,
    ) -> Dict[str, Any]:
        k10 = max(1, int(math.ceil(0.10 * len(u_arr))))
        bottom10_u = float(np.mean(np.sort(u_arr)[:k10]))
        diffs_dev = u_arr - dev_fixed_u
        top1_idx = int(np.argmax(diffs_dev))
        drop_top1_diff = float(np.delete(diffs_dev, top1_idx).mean())

        per_bb = {}
        for bb_full, bb_s in BB_SHORT.items():
            mask = np.array([grp_to_bb[g] == bb_full for g in series_ids])
            per_bb[bb_s] = {
                "n": int(mask.sum()),
                "mean_U": round(float(u_arr[mask].mean()), 3),
                "harmful_rate": round(float(h_arr[mask].mean()), 4),
                "recommend_rate": round(float(rec_arr[mask].mean()), 4),
                "worst_series_U": round(float(u_arr[mask].min()), 3),
            }

        return {
            "mean_U": round(float(u_arr.mean()), 3),
            "diff_vs_dev_best_fixed": series_bootstrap_ci(u_arr, dev_fixed_u),
            "diff_vs_backbone_best_fixed": series_bootstrap_ci(u_arr, bb_fixed_u),
            "diff_vs_always_keep": series_bootstrap_ci(u_arr, always_keep_u),
            "diff_vs_dev_best_fixed_drop_top1": round(drop_top1_diff, 3),
            "oracle_gap_recovery_vs_dev_fixed": oracle_gap_recovery(float(u_arr.mean()), float(dev_fixed_u.mean()), float(oracle_u.mean())),
            "oracle_gap_recovery_vs_bb_fixed": oracle_gap_recovery(float(u_arr.mean()), float(bb_fixed_u.mean()), float(oracle_u.mean())),
            "mean_regret": round(float((oracle_u - u_arr).mean()), 3),
            "harmful_rate": round(float(h_arr.mean()), 4),
            "harmful_count": round(float(h_arr.sum()), 2),
            "n_series": len(series_ids),
            "harmful_wilson_ci95": wilson_ci95(float(h_arr.sum()), len(series_ids)),
            "recommend_rate": round(float(rec_arr.mean()), 4),
            "abstain_rate": round(float(abs_arr.mean()), 4),
            "worst_series_U": round(float(u_arr.min()), 3),
            "bottom10pct_mean_U": round(bottom10_u, 3),
            "max_loss_reduction_vs_alpha05": max_loss_reduction(float(u_arr.min()), float(fixed_u_by_a[0.5].min())),
            "max_loss_reduction_vs_dev_fixed": max_loss_reduction(float(u_arr.min()), float(dev_fixed_u.min())),
            "per_backbone": per_bb,
        }

    # Evaluate execution-based diagnose control
    diag_by_rid = {r["repo_id"]: r for r in diag_rows}
    d_u, d_h, d_rec, d_abs = [], [], [], []
    for gid in series_ids:
        us, hs, recs, abss = [], [], [], []
        for rid in grp_to_rids[gid]:
            dr = diag_by_rid[rid]
            a = float(dr["alpha"])
            u_v, cls_v, _, _ = eval_alpha_for_rid(rid, a)
            us.append(u_v)
            hs.append(1.0 if cls_v == "harmful" else 0.0)
            recs.append(1.0 if dr["decision"] == "recommend" else 0.0)
            abss.append(0.0)
        d_u.append(float(np.mean(us)))
        d_h.append(float(np.mean(hs)))
        d_rec.append(float(np.mean(recs)))
        d_abs.append(float(np.mean(abss)))
    diagnose_summary = summarize_policy_vectors(np.array(d_u), np.array(d_h), np.array(d_rec), np.array(d_abs))
    diagnose_summary["timing_and_vram"] = {
        "mean_elapsed_sec_warm": round(float(np.mean([r["elapsed_sec_warm"] for r in diag_rows])), 2),
        "total_elapsed_sec_warm": round(float(np.sum([r["elapsed_sec_warm"] for r in diag_rows])), 1),
        "max_peak_vram_gb": round(float(np.max([r["peak_vram_gb"] for r in diag_rows])), 2),
        "model_load_sec_by_bb": {
            BB_SHORT.get(r["backbone"], r["backbone"]): r["model_load_sec"] for r in diag_rows
        },
    }

    # Actual α=0.5 vectors for exploratory auxiliary risk metrics
    actual_g05 = np.array([
        np.mean([eval_alpha_for_rid(rid, 0.5)[2] for rid in grp_to_rids[gid]]) for gid in series_ids
    ])
    actual_h05 = np.array([
        np.mean([eval_alpha_for_rid(rid, 0.5)[3] for rid in grp_to_rids[gid]]) for gid in series_ids
    ])
    actual_harm05 = np.array([
        1 if np.mean([1.0 if eval_alpha_for_rid(rid, 0.5)[1] == "harmful" else 0.0 for rid in grp_to_rids[gid]]) > 0.5 else 0
        for gid in series_ids
    ])

    policy_names = [
        "Binary-0.5_Margin", "Binary-1.0_Margin", "Multi-Alpha_Margin",
        "Binary-0.5_Point", "Binary-1.0_Point", "Multi-Alpha_Point",
    ]

    results_48: Dict[str, Any] = {}
    auxiliary_by_fs: Dict[str, Any] = {}
    primary_choice_map: Dict[str, float] = {}

    for fs_name, rows in sorted(by_fs.items()):
        row_by_rid = {r["repo_id"]: r for r in rows}
        results_48[fs_name] = {}
        for pol in policy_names:
            u_vec, harm_vec, rec_vec, abs_vec = [], [], [], []
            for gid in series_ids:
                us, hs, recs, abss = [], [], [], []
                for rid in grp_to_rids[gid]:
                    pinfo = row_by_rid[rid]["policies"][pol]
                    dec = pinfo["decision"]
                    chosen_a = 0.0 if (dec in ("keep", "abstain") or pinfo["alpha"] is None) else float(pinfo["alpha"])
                    if fs_name == primary_fs and pol == primary_pol:
                        primary_choice_map[rid] = chosen_a
                    u_v, cls_v, _, _ = eval_alpha_for_rid(rid, chosen_a)
                    us.append(u_v)
                    hs.append(1.0 if cls_v == "harmful" else 0.0)
                    recs.append(1.0 if dec == "recommend" else 0.0)
                    abss.append(1.0 if dec == "abstain" else 0.0)
                u_vec.append(float(np.mean(us)))
                harm_vec.append(float(np.mean(hs)))
                rec_vec.append(float(np.mean(recs)))
                abs_vec.append(float(np.mean(abss)))
            results_48[fs_name][pol] = summarize_policy_vectors(
                np.array(u_vec), np.array(harm_vec), np.array(rec_vec), np.array(abs_vec)
            )

        # Exploratory auxiliary metrics at α=0.5
        pred_g05 = np.array([
            np.mean([row_by_rid[rid]["candidate_preds"]["0.5"]["g_hat"] for rid in grp_to_rids[gid]])
            for gid in series_ids
        ])
        pred_h05 = np.array([
            np.mean([row_by_rid[rid]["candidate_preds"]["0.5"]["h_hat"] for rid in grp_to_rids[gid]])
            for gid in series_ids
        ])
        pred_u05 = np.array([
            compute_utility(float(g_v), float(h_v)) for g_v, h_v in zip(pred_g05, pred_h05)
        ])

        # Top-20% highest predicted-risk (largest h_hat(0.5)) kept unrepaired (α=0), rest α=0.5 (and also rest α=0.1)
        k20 = max(1, int(round(0.20 * len(series_ids))))
        top20_risk_idx = set(np.argsort(-pred_h05, kind="mergesort")[:k20].tolist())

        u_top20_a05 = np.array([0.0 if i in top20_risk_idx else float(fixed_u_by_a[0.5][i]) for i in range(len(series_ids))])
        u_top20_a01 = np.array([0.0 if i in top20_risk_idx else float(dev_fixed_u[i]) for i in range(len(series_ids))])
        u_top20_bb = np.array([0.0 if i in top20_risk_idx else float(bb_fixed_u[i]) for i in range(len(series_ids))])

        auxiliary_by_fs[fs_name] = {
            "spearman_h_hat_vs_h_a05": spearman_rho(pred_h05, actual_h05),
            "spearman_g_hat_vs_g_a05": spearman_rho(pred_g05, actual_g05),
            "harmful_a05_prevalence": round(float(actual_harm05.mean()), 4),
            "harmful_a05_count": int(actual_harm05.sum()),
            "harmful_pr_auc_by_h_hat_a05": average_precision(actual_harm05, pred_h05),
            "harmful_pr_auc_by_neg_U_hat_a05": average_precision(actual_harm05, -pred_u05),
            "top20pct_risk_kept_unrepaired_rest_a05": {
                "mean_U": round(float(u_top20_a05.mean()), 3),
                "worst_series_U": round(float(u_top20_a05.min()), 3),
                "max_loss_reduction_vs_all_a05": max_loss_reduction(float(u_top20_a05.min()), float(fixed_u_by_a[0.5].min())),
            },
            "top20pct_risk_kept_unrepaired_rest_a01": {
                "mean_U": round(float(u_top20_a01.mean()), 3),
                "worst_series_U": round(float(u_top20_a01.min()), 3),
                "max_loss_reduction_vs_all_a01": max_loss_reduction(float(u_top20_a01.min()), float(dev_fixed_u.min())),
            },
            "top20pct_risk_kept_unrepaired_rest_bb_fixed": {
                "mean_U": round(float(u_top20_bb.mean()), 3),
                "worst_series_U": round(float(u_top20_bb.min()), 3),
            },
        }

    # Sensitivity grid (tolerance in {0, 2, 5}, penalty in {1, 2, 5})
    sensitivity_grid = []
    for tol in (0.0, 2.0, 5.0):
        for pen in (1.0, 2.0, 5.0):
            u_prim = np.array([np.mean([eval_alpha_for_rid(r, primary_choice_map[r], tol, pen)[0] for r in grp_to_rids[g]]) for g in series_ids])
            u_dev = np.array([np.mean([eval_alpha_for_rid(r, dev_best_fixed_alpha, tol, pen)[0] for r in grp_to_rids[g]]) for g in series_ids])
            u_bb = np.array([np.mean([eval_alpha_for_rid(r, bb_best_fixed_map[grp_to_bb[g]], tol, pen)[0] for r in grp_to_rids[g]]) for g in series_ids])
            u_diag = np.array([np.mean([eval_alpha_for_rid(r, float(diag_by_rid[r]["alpha"]), tol, pen)[0] for r in grp_to_rids[g]]) for g in series_ids])
            sensitivity_grid.append({
                "tol": tol,
                "penalty": pen,
                "primary_mean_U": round(float(u_prim.mean()), 3),
                "dev_fixed_mean_U": round(float(u_dev.mean()), 3),
                "bb_fixed_mean_U": round(float(u_bb.mean()), 3),
                "diagnose_mean_U": round(float(u_diag.mean()), 3),
                "primary_minus_dev_fixed": round(float((u_prim - u_dev).mean()), 3),
                "primary_minus_bb_fixed": round(float((u_prim - u_bb).mean()), 3),
            })

    # Pre-registered acceptance check on the SOLE locked primary policy
    prim_res = results_48[primary_fs][primary_pol]
    wo_best_u = max(
        results_48["Weight-Only-Basic"][primary_pol]["mean_U"],
        results_48["Weight-Only-SVD"][primary_pol]["mean_U"],
    )
    criteria = {
        "delta_U_vs_dev_fixed_ge_1pt": prim_res["diff_vs_dev_best_fixed"]["mean_diff"] >= 1.0,
        "ci95_lo_gt_0": prim_res["diff_vs_dev_best_fixed"]["ci95_lo"] > 0.0,
        "harmful_rate_le_10pct": prim_res["harmful_rate"] <= 0.10,
        "recommend_rate_ge_20pct": prim_res["recommend_rate"] >= 0.20,
        "beats_best_weight_only": prim_res["mean_U"] > wo_best_u,
    }
    verdict = "ADOPT" if all(criteria.values()) else "REJECT_PRIMARY_CRITERIA"

    # Backbone-Best-Fixed summary
    bb_k10 = max(1, int(math.ceil(0.10 * len(bb_fixed_u))))
    bb_fixed_summary = {
        "map": {BB_SHORT.get(k, k): v for k, v in bb_best_fixed_map.items()},
        "mean_U": round(float(bb_fixed_u.mean()), 3),
        "diff_vs_dev_best_fixed": series_bootstrap_ci(bb_fixed_u, dev_fixed_u),
        "harmful_rate": round(float(bb_fixed_h.mean()), 4),
        "harmful_count": round(float(bb_fixed_h.sum()), 2),
        "harmful_wilson_ci95": wilson_ci95(float(bb_fixed_h.sum()), len(series_ids)),
        "worst_series_U": round(float(bb_fixed_u.min()), 3),
        "bottom10pct_mean_U": round(float(np.mean(np.sort(bb_fixed_u)[:bb_k10])), 3),
    }

    # Per-adapter external summary (for transparent reporting)
    per_series_external = []
    prim_by_rid = {r["repo_id"]: r for r in by_fs[primary_fs]}
    for gid in series_ids:
        rids = grp_to_rids[gid]
        rid = rids[0]
        base_g = gt[rid][0.0]["gen_avg"]
        base_s = gt[rid][0.0]["task_score"]
        u_a05, cls_a05, g_a05, h_a05 = eval_alpha_for_rid(rid, 0.5)
        u_a01, cls_a01, g_a01, h_a01 = eval_alpha_for_rid(rid, 0.1)
        best_a = max(CANDIDATE_ALPHAS, key=lambda a: eval_alpha_for_rid(rid, a)[0])
        best_u = eval_alpha_for_rid(rid, best_a)[0]
        per_series_external.append({
            "group_id": gid,
            "repo_id": rid,
            "backbone": BB_SHORT.get(grp_to_bb[gid], grp_to_bb[gid]),
            "task": grp_to_task[gid],
            "G0": round(float(base_g), 2),
            "S0": round(float(base_s), 2),
            "U_a01": round(float(u_a01), 2),
            "U_a05": round(float(u_a05), 2),
            "g_a05": round(float(g_a05), 2),
            "h_a05": round(float(h_a05), 2),
            "cls_a05": cls_a05,
            "oracle_alpha": best_a,
            "oracle_U": round(float(best_u), 2),
            "primary_alpha": primary_choice_map[rid],
            "primary_U": round(float(eval_alpha_for_rid(rid, primary_choice_map[rid])[0]), 2),
            "pred_g05": prim_by_rid[rid]["candidate_preds"]["0.5"]["g_hat"],
            "pred_h05": prim_by_rid[rid]["candidate_preds"]["0.5"]["h_hat"],
            "diagnose_mode": diag_by_rid[rid]["diagnose_mode"],
            "diagnose_alpha": float(diag_by_rid[rid]["alpha"]),
            "diagnose_U": round(float(eval_alpha_for_rid(rid, float(diag_by_rid[rid]["alpha"]))[0]), 2),
        })

    metrics: Dict[str, Any] = {
        "verified_pre_unseal_shas": verified_shas,
        "n_external_series": len(series_ids),
        "n_by_backbone": {
            bb_s: int(sum(1 for g in series_ids if grp_to_bb[g] == bb_full))
            for bb_full, bb_s in BB_SHORT.items()
        },
        "primary_policy_lock": lock_cfg,
        "primary_result": prim_res,
        "acceptance_criteria": criteria,
        "verdict": verdict,
        "fixed_grid": fixed_grid_summary,
        "backbone_best_fixed": bb_fixed_summary,
        "oracles": {
            "full_6_oracle_mean_U": round(float(oracle_u.mean()), 3),
            "binary05_oracle_mean_U": round(float(bin05_oracle_u.mean()), 3),
            "binary10_oracle_mean_U": round(float(bin10_oracle_u.mean()), 3),
            "constrained_max_g_h_le_2_mean": round(float(constrained_g_oracle.mean()), 3),
            "full_6_oracle_by_backbone": {
                bb_s: round(float(oracle_u[np.array([grp_to_bb[g] == bb_full for g in series_ids])].mean()), 3)
                for bb_full, bb_s in BB_SHORT.items()
            },
        },
        "diagnose_control": diagnose_summary,
        "results_48": results_48,
        "auxiliary_exploratory_by_fs": auxiliary_by_fs,
        "sensitivity_grid": sensitivity_grid,
        "per_series_external": per_series_external,
    }

    out_path = res_dir / "metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"=== EXTERNAL SCORING COMPLETE -> {out_path} ===", flush=True)
    print(f"VERDICT: {verdict}", flush=True)
    print(f"PRIMARY ({primary_fs} / {primary_pol}): mean_U={prim_res['mean_U']}, "
          f"dU_dev_fixed={prim_res['diff_vs_dev_best_fixed']}, "
          f"dU_bb_fixed={prim_res['diff_vs_backbone_best_fixed']}, "
          f"harm={prim_res['harmful_rate']} ({prim_res['harmful_count']}/{prim_res['n_series']}), "
          f"rec={prim_res['recommend_rate']}", flush=True)
    print(f"DIAGNOSE (MMLU[0:40]): mean_U={diagnose_summary['mean_U']}, "
          f"dU_dev_fixed={diagnose_summary['diff_vs_dev_best_fixed']}, "
          f"harm={diagnose_summary['harmful_rate']}, rec={diagnose_summary['recommend_rate']}", flush=True)
    print(f"BASELINES: Keep=0.000 | DevFixed(a={dev_best_fixed_alpha})={dev_fixed_u.mean():.3f} | "
          f"BBFixed={bb_fixed_u.mean():.3f} | Oracle={oracle_u.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
