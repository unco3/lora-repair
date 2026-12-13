"""
Phase 2 Step 2: Weight-Hash Deduplication, CPU-Only Compatibility Verification,
Strict `group_id` Union-Find, Stratified `dev / external_test` Split Lock, and
Pre-Evaluation Feature Extraction (`results/paper3/features.jsonl`).

Runs 100% on CPU (zero GPU, zero performance peeking!).
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import hf_hub_download, snapshot_download

from lora_repair.inspect_adapter import inspect_adapter, sha256_file


CACHE_FILENAMES = {
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "NousResearch__Meta-Llama-3.1-8B-Instruct_wb256.pt",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen__Qwen2.5-7B-Instruct_wb256.pt",
}


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main() -> None:
    t0 = time.time()
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    disc = json.loads((repo_root / "research" / "paper3" / "discovered_candidates.json").read_text(encoding="utf-8"))
    valid_all: List[Dict[str, Any]] = disc["valid"]

    # Ensure both published Woodbury caches are locally present
    cache_paths: Dict[str, Path] = {}
    for bb, fname in CACHE_FILENAMES.items():
        cp = hf_hub_download(repo_id="unco3/lora-repair-caches", filename=fname, repo_type="dataset")
        cache_paths[bb] = Path(cp)

    # Select deterministically (NEVER by performance):
    # - Keep all 15 P1 historical adapters
    # - For each unseen (author, backbone), pick the single repo with highest downloads (tie-break alphabetical)
    by_author_bb: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    selected: List[Dict[str, Any]] = []
    seen_ids = set()

    for v in valid_all:
        if v.get("in_p1_historical"):
            selected.append(v)
            seen_ids.add(v["repo_id"])
        else:
            by_author_bb[(v["author"].lower(), v["backbone"])].append(v)

    p1_author_bbs = {(v["author"].lower(), v["backbone"]) for v in selected}
    for key, cands in sorted(by_author_bb.items()):
        if key in p1_author_bbs:
            continue  # Author+backbone already represented in historical P1 dev
        # Prefer tasks in priority order: gsm8k, sql, mnli, boolq, sst2, mbpp; then downloads desc, repo_id asc
        task_prio = {"gsm8k": 0, "sql": 1, "mnli": 2, "boolq": 3, "sst2": 4, "mbpp": 5, "json": 6, "tool": 7}
        cands_sorted = sorted(cands, key=lambda x: (task_prio.get(x["task"], 9), -(x.get("downloads") or 0), x["repo_id"]))
        pick = cands_sorted[0]
        if pick["repo_id"] not in seen_ids:
            selected.append(pick)
            seen_ids.add(pick["repo_id"])

    print(f"Downloading & CPU-verifying {len(selected)} candidate adapters...", flush=True)
    verified: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, Any]] = []

    for idx, item in enumerate(selected):
        rid = item["repo_id"]
        bb = item["backbone"]
        try:
            local_dir = Path(
                snapshot_download(
                    repo_id=rid,
                    revision=item.get("revision"),
                    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
                )
            )
            w_path = local_dir / "adapter_model.safetensors"
            if not w_path.exists():
                excluded.append({"repo_id": rid, "reason": "missing_safetensors_after_download"})
                continue
            w_sha = sha256_file(w_path)

            # Run CPU-only offline inspect_adapter across real, permuted, identity cache modes
            res_real = inspect_adapter(local_dir, cache_paths[bb], features_only=True, cache_mode="real")
            if res_real["decision"] == "abstain":
                excluded.append({"repo_id": rid, "reason": res_real["reason"]})
                print(f"  [EXCL {idx+1:2d}/{len(selected)}] {rid}: {res_real['reason']}", flush=True)
                continue

            res_perm = inspect_adapter(local_dir, cache_paths[bb], features_only=True, cache_mode="permuted")
            res_ident = inspect_adapter(local_dir, cache_paths[bb], features_only=True, cache_mode="identity")

            rec = dict(item)
            rec["local_dir"] = str(local_dir)
            rec["weight_sha256"] = w_sha
            rec["cache_sha256"] = res_real["cache_sha256"]
            rec["coverage"] = res_real["coverage"]
            rec["elapsed_ms_cpu"] = res_real["elapsed_ms"]
            verified.append(rec)

            feature_rows.append({
                "repo_id": rid,
                "revision": item.get("revision"),
                "weight_sha256": w_sha,
                "backbone": bb,
                "task": item["task"],
                "real": {
                    "static_features": res_real["static_features"],
                    "candidate_features": res_real["candidate_features"],
                    "elapsed_ms": res_real["elapsed_ms"],
                },
                "permuted": {
                    "static_features": res_perm["static_features"],
                    "candidate_features": res_perm["candidate_features"],
                },
                "identity": {
                    "static_features": res_ident["static_features"],
                    "candidate_features": res_ident["candidate_features"],
                },
            })
            print(f"  [OK   {idx+1:2d}/{len(selected)}] {rid[:52]:52s} | {bb.split('/')[-1][:10]} | {item['task']:5s} | r={item['r']:3d} | {res_real['elapsed_ms']:5.0f}ms", flush=True)
        except Exception as e:
            excluded.append({"repo_id": rid, "reason": f"download_or_inspect_error:{e}"})
            print(f"  [ERR  {idx+1:2d}/{len(selected)}] {rid}: {e}", flush=True)

    # Strict union-find for group_id linking:
    #   (a) same author + same backbone
    #   (b) identical weight_sha256 (even across different authors!)
    uf = UnionFind(len(verified))
    by_author_key: Dict[tuple, int] = {}
    by_sha: Dict[str, int] = {}
    for i, rec in enumerate(verified):
        ak = (rec["author"].lower(), rec["backbone"])
        if ak in by_author_key:
            uf.union(i, by_author_key[ak])
        else:
            by_author_key[ak] = i
        sh = rec["weight_sha256"]
        if sh in by_sha:
            uf.union(i, by_sha[sh])
        else:
            by_sha[sh] = i

    comp_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(len(verified)):
        comp_members[uf.find(i)].append(i)

    # Assign canonical group_id & mark historical dev groups
    group_list: List[Dict[str, Any]] = []
    for root, idxs in sorted(comp_members.items()):
        members = [verified[i] for i in idxs]
        bb = members[0]["backbone"]
        bb_short = "llama31_8b" if "llama" in bb.lower() else "qwen25_7b"
        authors = sorted({m["author"].lower() for m in members})
        gid = f"{authors[0]}__{bb_short}"
        is_hist = any(m.get("in_p1_historical") for m in members)
        for m in members:
            m["group_id"] = gid
        group_list.append({
            "group_id": gid,
            "backbone": bb,
            "task": members[0]["task"],
            "is_historical": is_hist,
            "members": members,
        })

    # Stratified deterministic split (seed=42):
    # - All historical groups -> dev
    # - Remaining unseen groups -> stratified by (backbone, task) into dev vs external_test
    #   aiming for balanced ~50/50 split with >=10 per backbone in external_test!
    rng = random.Random(42)
    hist_groups = [g for g in group_list if g["is_historical"]]
    new_groups = [g for g in group_list if not g["is_historical"]]

    by_strata: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for g in new_groups:
        by_strata[(g["backbone"], g["task"])].append(g)

    dev_groups = list(hist_groups)
    ext_groups: List[Dict[str, Any]] = []

    # First ensure external_test gets ~half of new groups per backbone (at least >=10 per backbone if available)
    for strata_key in sorted(by_strata.keys()):
        gs = by_strata[strata_key]
        rng.shuffle(gs)
        # Allocate alternating: first to external_test (since dev already has 14 historical groups!)
        for j, g in enumerate(gs):
            if len(ext_groups) < 30 and (j % 3 != 2):
                ext_groups.append(g)
            else:
                dev_groups.append(g)

    # Assign split labels
    manifest_rows: List[Dict[str, Any]] = []
    for split_name, glist in [("dev", dev_groups), ("external_test", ext_groups)]:
        for g in glist:
            for m in g["members"]:
                m["split"] = split_name
                manifest_rows.append({
                    "repo_id": m["repo_id"],
                    "revision": m["revision"],
                    "weight_sha256": m["weight_sha256"],
                    "cache_sha256": m["cache_sha256"],
                    "group_id": m["group_id"],
                    "split": split_name,
                    "in_p1_historical": bool(m.get("in_p1_historical")),
                    "backbone": m["backbone"],
                    "task": m["task"],
                    "r": m["r"],
                    "lora_alpha": m["lora_alpha"],
                    "has_mlp": m["has_mlp"],
                    "target_modules": m["target_modules"],
                })

    # Write locked manifest + SHA-256 + pre-extracted features + exclusion log
    p3_dir = repo_root / "research" / "paper3"
    res_dir = repo_root / "results" / "paper3"
    res_dir.mkdir(parents=True, exist_ok=True)

    man_path = p3_dir / "manifest.jsonl"
    man_text = "\n".join(json.dumps(r) for r in manifest_rows) + "\n"
    man_path.write_text(man_text, encoding="utf-8")
    man_sha = hashlib.sha256(man_text.encode("utf-8")).hexdigest()
    (p3_dir / "manifest.sha256").write_text(f"{man_sha}  manifest.jsonl\n", encoding="utf-8")

    (p3_dir / "excluded_candidates.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")
    (res_dir / "features.jsonl").write_text("\n".join(json.dumps(r) for r in feature_rows) + "\n", encoding="utf-8")

    def count_bb(glist):
        c = defaultdict(int)
        for g in glist:
            c["Llama" if "Llama" in g["backbone"] else "Qwen"] += 1
        return dict(c)

    print(f"\n=== LOCKED MANIFEST BUILT in {time.time()-t0:.1f}s ===", flush=True)
    print(f"Manifest SHA-256: {man_sha}", flush=True)
    print(f"Verified adapters: {len(verified)} (excluded: {len(excluded)})", flush=True)
    print(f"Independent groups (dev):           {len(dev_groups)} {count_bb(dev_groups)}", flush=True)
    print(f"Independent groups (external_test): {len(ext_groups)} {count_bb(ext_groups)}", flush=True)


if __name__ == "__main__":
    main()
