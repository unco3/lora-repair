"""
Phase 2 Intermediate Summary (`research/paper3/summarize_phase2.py`).
Strictly reads ONLY `dev_gt.jsonl` and line counts of `external_sealed_gt.jsonl`
(NEVER inspects external_test scores!).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from research.paper3.inventory import classify_outcome, compute_utility

CANDIDATE_ALPHAS = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]


def main() -> None:
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    p3_dir = repo_root / "research" / "paper3"
    res_dir = repo_root / "results" / "paper3"

    manifest = [json.loads(l) for l in (p3_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (res_dir / "dev_gt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_path = res_dir / "external_sealed_gt.jsonl"
    ext_lines = sum(1 for l in ext_path.read_text(encoding="utf-8").splitlines() if l.strip()) if ext_path.exists() else 0

    gt = defaultdict(dict)
    for r in dev_rows:
        gt[r["repo_id"]][float(r["alpha"])] = r

    dev_man = [m for m in manifest if m["split"] == "dev"]
    ext_man = [m for m in manifest if m["split"] == "external_test"]

    complete_dev = [m for m in dev_man if len(gt[m["repo_id"]]) == len(CANDIDATE_ALPHAS)]
    groups = defaultdict(list)
    for m in complete_dev:
        groups[m["group_id"]].append(m["repo_id"])

    n_g = len(groups)
    fixed_u = {}
    fixed_harm = {}
    for a in CANDIDATE_ALPHAS:
        gu, gh = [], []
        for gid, rids in groups.items():
            us, hs = [], []
            for rid in rids:
                g0, s0 = gt[rid][0.0]["gen_avg"], gt[rid][0.0]["task_score"]
                ga, sa = gt[rid][a]["gen_avg"], gt[rid][a]["task_score"]
                us.append(compute_utility(ga - g0, s0 - sa))
                hs.append(1.0 if classify_outcome(ga - g0, s0 - sa) == "harmful" else 0.0)
            gu.append(sum(us) / len(us))
            gh.append(sum(hs) / len(hs))
        fixed_u[a] = round(sum(gu) / max(1, n_g), 3)
        fixed_harm[a] = round(sum(gh) / max(1, n_g), 3)

    # Oracles: full 6-cand, binary-0.5, binary-1.0
    def calc_oracle(allowed):
        gu = []
        for gid, rids in groups.items():
            us = []
            for rid in rids:
                g0, s0 = gt[rid][0.0]["gen_avg"], gt[rid][0.0]["task_score"]
                us.append(max(compute_utility(gt[rid][a]["gen_avg"] - g0, s0 - gt[rid][a]["task_score"]) for a in allowed))
            gu.append(sum(us) / len(us))
        return round(sum(gu) / max(1, n_g), 3)

    print("=== PHASE 2 INTERMEDIATE SUMMARY (EXTERNAL TEST STRICTLY SEALED) ===")
    print(f"Manifest dev adapters: {len(dev_man)} (complete 6-alpha: {len(complete_dev)}, independent series: {n_g})")
    print(f"Manifest external_test adapters: {len(ext_man)} | sealed rows written: {ext_lines} / {len(ext_man) * 6}")
    print(f"Dev (200q x 6a) Fixed Mean U:      {fixed_u}")
    print(f"Dev (200q x 6a) Fixed HarmfulRate: {fixed_harm}")
    print(f"Dev Oracle (all 6):    +{calc_oracle(CANDIDATE_ALPHAS):.3f} pt")
    print(f"Dev Oracle (Binary0.5): +{calc_oracle([0.0, 0.5]):.3f} pt")
    print(f"Dev Oracle (Binary1.0): +{calc_oracle([0.0, 1.0]):.3f} pt")


if __name__ == "__main__":
    main()
