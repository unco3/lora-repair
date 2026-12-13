"""
Phase 3 CPU Predictor Fitting & Pre-Unsealing Prediction Export (`research/paper3/fit.py`).

STRICT DATA SEPARATION:
  - Reads ONLY `research/paper3/manifest.jsonl`, `results/paper3/features.jsonl`,
    `results/paper3/base_gt.json`, and `results/paper3/dev_gt.jsonl`.
  - NEVER opens or reads `results/paper3/external_sealed_gt.jsonl`!
  - Fits standardized Ridge regressors for g(a) and h(a) via nested GroupKFold (5-fold),
    computes empirical 90th-percentile OOF safety margins, exports a pure-JSON predictor
    (`results/paper3/predictor_v1.json`), and writes SHA-256-locked external predictions
    (`results/paper3/predictions.jsonl` + `predictions.sha256`) BEFORE unsealing.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.paper3.inventory import classify_outcome, compute_utility

CANDIDATE_ALPHAS = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]
NONZERO_ALPHAS = [0.1, 0.5, 1.0, 3.0, 5.0]
RIDGE_LAMBDAS = [0.1, 1.0, 10.0, 100.0]

# Pre-fixed feature sets (Spec §4.2 & §6)
FEATURE_SETS: Dict[str, Tuple[str, List[str]]] = {
    "Full-Cov": (
        "real",
        [
            "log_1p_sum_N0", "log_1p_sum_D0", "D0_over_N0",
            "mlp_D0_ratio", "last_third_D0_ratio", "max_layer_D0_ratio",
            "log_1p_alpha", "D_reduction_ratio", "L_over_N0", "N_reduction_ratio",
            "attn_D_reduction_ratio", "mlp_D_reduction_ratio",
            "ix_alpha_x_D0", "ix_alpha_x_D0_over_N0",
        ],
    ),
    "D0-Alpha-Only": (
        "real",
        ["log_1p_sum_D0", "log_1p_alpha", "ix_alpha_x_D0"],
    ),
    "D0-Da-Alpha": (
        "real",
        ["log_1p_sum_D0", "log_1p_alpha", "D_reduction_ratio", "ix_alpha_x_D0"],
    ),
    "No-MLP-Cov": (
        "real",
        [
            "log_1p_sum_N0", "log_1p_sum_D0", "D0_over_N0",
            "last_third_D0_ratio", "max_layer_D0_ratio",
            "log_1p_alpha", "D_reduction_ratio", "L_over_N0", "N_reduction_ratio",
            "attn_D_reduction_ratio",
            "ix_alpha_x_D0", "ix_alpha_x_D0_over_N0",
        ],
    ),
    "Permuted-Cache": (
        "permuted",
        [
            "log_1p_sum_N0", "log_1p_sum_D0", "D0_over_N0",
            "mlp_D0_ratio", "last_third_D0_ratio", "max_layer_D0_ratio",
            "log_1p_alpha", "D_reduction_ratio", "L_over_N0", "N_reduction_ratio",
            "attn_D_reduction_ratio", "mlp_D_reduction_ratio",
            "ix_alpha_x_D0", "ix_alpha_x_D0_over_N0",
        ],
    ),
    "Identity-Cache": (
        "identity",
        [
            "log_1p_sum_N0", "log_1p_sum_D0", "D0_over_N0",
            "mlp_D0_ratio", "last_third_D0_ratio", "max_layer_D0_ratio",
            "log_1p_alpha", "D_reduction_ratio", "L_over_N0", "N_reduction_ratio",
            "attn_D_reduction_ratio", "mlp_D_reduction_ratio",
            "ix_alpha_x_D0", "ix_alpha_x_D0_over_N0",
        ],
    ),
    "Weight-Only-Basic": (
        "real",
        ["log_1p_sum_N0", "mean_rank", "n_modules", "mlp_module_frac", "log_1p_alpha"],
    ),
    "Weight-Only-SVD": (
        "real",
        [
            "log_1p_sum_N0", "mean_rank", "n_modules", "mlp_module_frac",
            "mean_top1_svd_frac", "mean_eff_rank", "log_1p_alpha",
        ],
    ),
}


def build_feature_dict(feat_rec: Dict[str, Any], cache_mode: str, alpha: float) -> Dict[str, float]:
    block = feat_rec[cache_mode]
    sf = block["static_features"]
    cf = block["candidate_features"][str(float(alpha))]
    d = {**sf, **cf}
    d["ix_alpha_x_D0"] = d["log_1p_alpha"] * d["log_1p_sum_D0"]
    d["ix_alpha_x_D0_over_N0"] = d["log_1p_alpha"] * d["D0_over_N0"]
    return d


def fit_weighted_ridge(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, lam: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Standardized weighted Ridge regression (never regularizes intercept)."""
    w_sum = float(np.sum(w))
    mu = np.sum(X * w[:, None], axis=0) / max(w_sum, 1e-12)
    var = np.sum(((X - mu) ** 2) * w[:, None], axis=0) / max(w_sum, 1e-12)
    sd = np.sqrt(np.maximum(var, 1e-12))
    Xs = (X - mu) / sd

    sw = np.sqrt(w)
    Xw = Xs * sw[:, None]
    yw = y * sw
    # Center y using weighted mean for exact intercept
    y_mu = float(np.sum(y * w) / max(w_sum, 1e-12))
    yw_c = (y - y_mu) * sw

    d = Xs.shape[1]
    A = Xw.T @ Xw + float(lam) * np.eye(d, dtype=np.float64)
    coef = np.linalg.solve(A, Xw.T @ yw_c)
    return mu, sd, coef, y_mu


def predict_ridge(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, coef: np.ndarray, intercept: float) -> np.ndarray:
    return intercept + ((X - mu) / sd) @ coef


def make_group_folds(group_ids: List[str], n_folds: int = 5, seed: int = 42) -> Dict[str, int]:
    uniq = sorted(set(group_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    return {uniq[i]: int(idx % n_folds) for idx, i in enumerate(perm)}


def select_ridge_lambda_inner_cv(
    rows: List[Dict[str, Any]],
    feat_names: List[str],
    target_key: str,
    n_folds: int = 5,
) -> float:
    gids = [r["group_id"] for r in rows]
    uniq_g = sorted(set(gids))
    k = min(n_folds, len(uniq_g))
    if k < 2:
        return 10.0
    g2f = make_group_folds(uniq_g, n_folds=k, seed=101)
    best_lam, best_mse = 10.0, float("inf")
    for lam in RIDGE_LAMBDAS:
        sq_errs = []
        ws = []
        for f in range(k):
            tr = [r for r in rows if g2f[r["group_id"]] != f]
            va = [r for r in rows if g2f[r["group_id"]] == f]
            if not tr or not va:
                continue
            X_tr = np.array([[r["feats"][n] for n in feat_names] for r in tr], dtype=np.float64)
            y_tr = np.array([r[target_key] for r in tr], dtype=np.float64)
            w_tr = np.array([r["weight"] for r in tr], dtype=np.float64)
            mu, sd, coef, ic = fit_weighted_ridge(X_tr, y_tr, w_tr, lam)

            X_va = np.array([[r["feats"][n] for n in feat_names] for r in va], dtype=np.float64)
            y_va = np.array([r[target_key] for r in va], dtype=np.float64)
            w_va = np.array([r["weight"] for r in va], dtype=np.float64)
            pred = predict_ridge(X_va, mu, sd, coef, ic)
            sq_errs.append(float(np.sum(w_va * ((pred - y_va) ** 2))))
            ws.append(float(np.sum(w_va)))
        mse = sum(sq_errs) / max(sum(ws), 1e-12)
        if mse < best_mse:
            best_mse = mse
            best_lam = lam
    return best_lam


def decide_policy(
    cand_preds: Dict[float, Tuple[float, float]],  # alpha -> (g_hat, h_hat)
    allowed_alphas: Sequence[float],
    margin_g: float,
    margin_h: float,
    use_margins: bool = True,
    tol: float = 2.0,
    penalty: float = 2.0,
) -> Tuple[str, Optional[float], str]:
    feasible = []
    max_point_u = 0.0
    for a in allowed_alphas:
        if a == 0.0:
            continue
        gh, hh = cand_preds[a]
        u_hat = compute_utility(gh, hh, tol=tol, penalty=penalty)
        max_point_u = max(max_point_u, u_hat)
        if use_margins:
            if (gh - margin_g) >= 3.0 and (hh + margin_h) <= 2.0:
                feasible.append((u_hat, a))
        else:
            if u_hat > 0.0 and hh <= tol:
                feasible.append((u_hat, a))
    if feasible:
        best_u, best_a = min(feasible, key=lambda p: (-p[0], p[1]))
        return "recommend", best_a, f"U_hat={best_u:.2f}"
    if max_point_u <= 0.0:
        return "keep", 0.0, "all_nonpositive_U_hat"
    return ("abstain", None, "uncertain_margin") if use_margins else ("keep", 0.0, "below_threshold")


def main() -> None:
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    p3_dir = repo_root / "research" / "paper3"
    res_dir = repo_root / "results" / "paper3"

    manifest = [json.loads(l) for l in (p3_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    feat_by_id = {
        obj["repo_id"]: obj
        for obj in (json.loads(l) for l in (res_dir / "features.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
    }
    dev_gt_rows = [json.loads(l) for l in (res_dir / "dev_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Organize dev ground truth by repo_id -> alpha -> {G, S}
    gt_map: Dict[str, Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in dev_gt_rows:
        gt_map[r["repo_id"]][float(r["alpha"])] = r

    dev_man = [m for m in manifest if m["split"] == "dev" and m["repo_id"] in gt_map and 0.0 in gt_map[m["repo_id"]]]
    ext_man = [m for m in manifest if m["split"] == "external_test"]

    # Series weights: each group_id sums to 1.0 across its adapters
    dev_group_counts: Dict[str, int] = defaultdict(int)
    for m in dev_man:
        dev_group_counts[m["group_id"]] += 1

    # Compute dev-best fixed alpha (series-weighted)
    fixed_u_dev = {}
    for a in CANDIDATE_ALPHAS:
        g_us = defaultdict(list)
        for m in dev_man:
            rid = m["repo_id"]
            if a not in gt_map[rid]:
                continue
            g0, s0 = gt_map[rid][0.0]["gen_avg"], gt_map[rid][0.0]["task_score"]
            ga, sa = gt_map[rid][a]["gen_avg"], gt_map[rid][a]["task_score"]
            g_us[m["group_id"]].append(compute_utility(ga - g0, s0 - sa))
        fixed_u_dev[a] = float(np.mean([np.mean(v) for v in g_us.values()]))
    dev_best_fixed_alpha = max(CANDIDATE_ALPHAS, key=lambda a: (fixed_u_dev[a], -a))
    print(f"Dev series: {len(dev_group_counts)} | Dev fixed mean U: { {k: round(v, 3) for k, v in fixed_u_dev.items()} } | Best fixed={dev_best_fixed_alpha}", flush=True)

    # Fit all feature sets on dev (5-fold GroupKFold OOF + full-dev fit) and predict external_test!
    dev_oof_summary: Dict[str, Any] = {}
    ext_predictions: List[Dict[str, Any]] = []
    full_cov_predictor_json: Optional[Dict[str, Any]] = None

    g2fold = make_group_folds(list(dev_group_counts.keys()), n_folds=5, seed=42)

    for fs_name, (cache_mode, feat_names) in FEATURE_SETS.items():
        # Build flat candidate training rows for nonzero alphas
        train_rows = []
        for m in dev_man:
            rid = m["repo_id"]
            gid = m["group_id"]
            w_adp = 1.0 / (dev_group_counts[gid] * len(NONZERO_ALPHAS))
            g0, s0 = gt_map[rid][0.0]["gen_avg"], gt_map[rid][0.0]["task_score"]
            for a in NONZERO_ALPHAS:
                if a not in gt_map[rid]:
                    continue
                ga, sa = gt_map[rid][a]["gen_avg"], gt_map[rid][a]["task_score"]
                train_rows.append({
                    "repo_id": rid,
                    "group_id": gid,
                    "alpha": a,
                    "weight": w_adp,
                    "g": ga - g0,
                    "h": s0 - sa,
                    "feats": build_feature_dict(feat_by_id[rid], cache_mode, a),
                })

        # 5-fold GroupKFold OOF predictions for safety margin estimation & dev evaluation
        oof_preds: Dict[str, Dict[float, Tuple[float, float]]] = defaultdict(dict)
        for f in range(5):
            tr = [r for r in train_rows if g2fold[r["group_id"]] != f]
            va = [r for r in train_rows if g2fold[r["group_id"]] == f]
            if not tr or not va:
                continue
            lam_g = select_ridge_lambda_inner_cv(tr, feat_names, "g")
            lam_h = select_ridge_lambda_inner_cv(tr, feat_names, "h")
            X_tr = np.array([[r["feats"][n] for n in feat_names] for r in tr], dtype=np.float64)
            w_tr = np.array([r["weight"] for r in tr], dtype=np.float64)
            mu_g, sd_g, c_g, ic_g = fit_weighted_ridge(X_tr, np.array([r["g"] for r in tr]), w_tr, lam_g)
            mu_h, sd_h, c_h, ic_h = fit_weighted_ridge(X_tr, np.array([r["h"] for r in tr]), w_tr, lam_h)

            X_va = np.array([[r["feats"][n] for n in feat_names] for r in va], dtype=np.float64)
            pg = predict_ridge(X_va, mu_g, sd_g, c_g, ic_g)
            ph = predict_ridge(X_va, mu_h, sd_h, c_h, ic_h)
            for r, g_h, h_h in zip(va, pg, ph):
                oof_preds[r["repo_id"]][r["alpha"]] = (float(g_h), float(h_h))

        # Group-level 90th-percentile OOF safety margins
        max_over_g_by_grp: Dict[str, List[float]] = defaultdict(list)
        max_under_h_by_grp: Dict[str, List[float]] = defaultdict(list)
        for m in dev_man:
            rid = m["repo_id"]
            gid = m["group_id"]
            if rid not in oof_preds:
                continue
            g0, s0 = gt_map[rid][0.0]["gen_avg"], gt_map[rid][0.0]["task_score"]
            og = max(oof_preds[rid][a][0] - (gt_map[rid][a]["gen_avg"] - g0) for a in NONZERO_ALPHAS if a in oof_preds[rid])
            uh = max((s0 - gt_map[rid][a]["task_score"]) - oof_preds[rid][a][1] for a in NONZERO_ALPHAS if a in oof_preds[rid])
            max_over_g_by_grp[gid].append(og)
            max_under_h_by_grp[gid].append(uh)

        grp_og = [float(np.mean(v)) for v in max_over_g_by_grp.values()]
        grp_uh = [float(np.mean(v)) for v in max_under_h_by_grp.values()]
        margin_g = max(0.0, float(np.percentile(grp_og, 90)))
        margin_h = max(0.0, float(np.percentile(grp_uh, 90)))

        # Fit final model on all dev rows
        lam_g_full = select_ridge_lambda_inner_cv(train_rows, feat_names, "g")
        lam_h_full = select_ridge_lambda_inner_cv(train_rows, feat_names, "h")
        X_all = np.array([[r["feats"][n] for n in feat_names] for r in train_rows], dtype=np.float64)
        w_all = np.array([r["weight"] for r in train_rows], dtype=np.float64)
        mu_all, sd_all, c_g_all, ic_g_all = fit_weighted_ridge(X_all, np.array([r["g"] for r in train_rows]), w_all, lam_g_full)
        _, _, c_h_all, ic_h_all = fit_weighted_ridge(X_all, np.array([r["h"] for r in train_rows]), w_all, lam_h_full)

        if fs_name == "Full-Cov":
            full_cov_predictor_json = {
                "predictor_version": "paper3_ridge_v1",
                "feature_set": fs_name,
                "cache_mode": cache_mode,
                "feature_order": feat_names,
                "scaler_mean": [float(x) for x in mu_all],
                "scaler_scale": [float(x) for x in sd_all],
                "coef_g": [float(x) for x in c_g_all],
                "intercept_g": float(ic_g_all),
                "coef_h": [float(x) for x in c_h_all],
                "intercept_h": float(ic_h_all),
                "ridge_lambda_g": lam_g_full,
                "ridge_lambda_h": lam_h_full,
                "margin_g": round(margin_g, 4),
                "margin_h": round(margin_h, 4),
                "tol": 2.0,
                "penalty": 2.0,
                "dev_best_fixed_alpha": dev_best_fixed_alpha,
            }

        # Export pre-unsealing predictions on external_test (using ONLY features.jsonl!)
        for m in ext_man:
            rid = m["repo_id"]
            cpreds = {}
            for a in NONZERO_ALPHAS:
                fd = build_feature_dict(feat_by_id[rid], cache_mode, a)
                xv = np.array([[fd[n] for n in feat_names]], dtype=np.float64)
                gh = float(predict_ridge(xv, mu_all, sd_all, c_g_all, ic_g_all)[0])
                hh = float(predict_ridge(xv, mu_all, sd_all, c_h_all, ic_h_all)[0])
                cpreds[a] = (gh, hh)

            policies = {}
            for pol_name, allowed, use_m in [
                ("Binary-0.5_Margin", [0.0, 0.5], True),
                ("Binary-1.0_Margin", [0.0, 1.0], True),
                ("Multi-Alpha_Margin", CANDIDATE_ALPHAS, True),
                ("Binary-0.5_Point", [0.0, 0.5], False),
                ("Binary-1.0_Point", [0.0, 1.0], False),
                ("Multi-Alpha_Point", CANDIDATE_ALPHAS, False),
            ]:
                dec, al, rsn = decide_policy(cpreds, allowed, margin_g, margin_h, use_margins=use_m)
                policies[pol_name] = {"decision": dec, "alpha": al, "reason": rsn}

            ext_predictions.append({
                "feature_set": fs_name,
                "repo_id": rid,
                "group_id": m["group_id"],
                "backbone": m["backbone"],
                "task": m["task"],
                "candidate_preds": {str(a): {"g_hat": round(v[0], 3), "h_hat": round(v[1], 3)} for a, v in cpreds.items()},
                "policies": policies,
            })

        # Compute dev OOF policy metrics across all 6 policies (for pre-unsealing primary policy lock!)
        oof_policy_stats: Dict[str, Any] = {}
        dev_grp_to_rids: Dict[str, List[str]] = defaultdict(list)
        for m in dev_man:
            dev_grp_to_rids[m["group_id"]].append(m["repo_id"])
        for pol_name, allowed, use_m in [
            ("Binary-0.5_Margin", [0.0, 0.5], True),
            ("Binary-1.0_Margin", [0.0, 1.0], True),
            ("Multi-Alpha_Margin", CANDIDATE_ALPHAS, True),
            ("Binary-0.5_Point", [0.0, 0.5], False),
            ("Binary-1.0_Point", [0.0, 1.0], False),
            ("Multi-Alpha_Point", CANDIDATE_ALPHAS, False),
        ]:
            gu, gh, gr, ga_abs = [], [], [], []
            for gid, rids in sorted(dev_grp_to_rids.items()):
                us, hs, recs, abss = [], [], [], []
                for rid in rids:
                    dec, al, _ = decide_policy(oof_preds[rid], allowed, margin_g, margin_h, use_margins=use_m)
                    chosen_a = 0.0 if (dec in ("keep", "abstain") or al is None) else float(al)
                    g0, s0 = gt_map[rid][0.0]["gen_avg"], gt_map[rid][0.0]["task_score"]
                    ga, sa = gt_map[rid][chosen_a]["gen_avg"], gt_map[rid][chosen_a]["task_score"]
                    us.append(compute_utility(ga - g0, s0 - sa))
                    hs.append(1.0 if classify_outcome(ga - g0, s0 - sa) == "harmful" else 0.0)
                    recs.append(1.0 if dec == "recommend" else 0.0)
                    abss.append(1.0 if dec == "abstain" else 0.0)
                gu.append(float(np.mean(us)))
                gh.append(float(np.mean(hs)))
                gr.append(float(np.mean(recs)))
                ga_abs.append(float(np.mean(abss)))
            oof_policy_stats[pol_name] = {
                "dev_oof_mean_U": round(float(np.mean(gu)), 3),
                "dev_oof_harmful_rate": round(float(np.mean(gh)), 4),
                "dev_oof_recommend_rate": round(float(np.mean(gr)), 4),
                "dev_oof_abstain_rate": round(float(np.mean(ga_abs)), 4),
            }

        dev_oof_summary[fs_name] = {
            "lam_g": lam_g_full,
            "lam_h": lam_h_full,
            "margin_g_q90": round(margin_g, 3),
            "margin_h_q90": round(margin_h, 3),
            "oof_policies": oof_policy_stats,
        }

    # Pre-registered Primary Policy Selection strictly on `dev` OOF (Full-Cov)
    fc_oof = dev_oof_summary["Full-Cov"]["oof_policies"]
    eligible = [
        (p, st) for p, st in fc_oof.items()
        if st["dev_oof_harmful_rate"] <= 0.10 and st["dev_oof_recommend_rate"] >= 0.20
    ]
    if eligible:
        primary_pol, primary_st = max(eligible, key=lambda kv: kv[1]["dev_oof_mean_U"])
        sel_rule = "highest_dev_oof_U_with_harm<=0.10_and_rec>=0.20"
    else:
        primary_pol, primary_st = max(fc_oof.items(), key=lambda kv: kv[1]["dev_oof_mean_U"])
        sel_rule = "fallback_highest_dev_oof_U_none_met_constraints"

    backbone_best_fixed = {
        "NousResearch/Meta-Llama-3.1-8B-Instruct": 0.1,
        "Qwen/Qwen2.5-7B-Instruct": 0.0,
    }
    primary_lock = {
        "primary_feature_set": "Full-Cov",
        "primary_policy": primary_pol,
        "selection_rule_used": sel_rule,
        "dev_oof_stats": primary_st,
        "all_full_cov_dev_oof": fc_oof,
        "dev_best_fixed_alpha": dev_best_fixed_alpha,
        "backbone_best_fixed_alpha": backbone_best_fixed,
    }
    (res_dir / "primary_policy_lock.json").write_text(json.dumps(primary_lock, indent=2), encoding="utf-8")
    print(f"LOCKED PRIMARY POLICY (from dev OOF only): Full-Cov / {primary_pol} ({sel_rule}) -> {primary_st}", flush=True)

    # Save frozen predictor JSON + SHA-256-locked pre-unsealing external predictions!
    if full_cov_predictor_json is not None:
        (res_dir / "predictor_v1.json").write_text(json.dumps(full_cov_predictor_json, indent=2), encoding="utf-8")

    pred_text = "\n".join(json.dumps(r) for r in ext_predictions) + "\n"
    (res_dir / "predictions.jsonl").write_text(pred_text, encoding="utf-8")
    pred_sha = hashlib.sha256(pred_text.encode("utf-8")).hexdigest()
    (res_dir / "predictions.sha256").write_text(f"{pred_sha}  predictions.jsonl\n", encoding="utf-8")
    (res_dir / "dev_fit_summary.json").write_text(
        json.dumps({
            "dev_best_fixed_alpha": dev_best_fixed_alpha,
            "backbone_best_fixed_alpha": backbone_best_fixed,
            "dev_fixed_U": fixed_u_dev,
            "primary_policy_lock": primary_lock,
            "feature_sets": dev_oof_summary,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"=== PHASE 3 FIT COMPLETE -> predictions.jsonl SHA-256: {pred_sha} ===", flush=True)


if __name__ == "__main__":
    main()
