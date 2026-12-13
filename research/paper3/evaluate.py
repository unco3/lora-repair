"""
Phase 2 Resumable Ground-Truth Evaluator (`research/paper3/evaluate.py`).

Evaluates locked manifest adapters on:
  - 6 candidate alphas: {0.0, 0.1, 0.5, 1.0, 3.0, 5.0}
  - 200 specialist questions + 200 HotpotQA + 200 MMLU (MMLU[40:240], strictly disjoint from diagnose MMLU[0:40])
  - Greedy decoding (do_sample=False), bfloat16, identical chat template & scorer across all candidates.
  - Strictly seals `external_test` ground truth into `results/paper3/external_sealed_gt.jsonl`
    WITHOUT printing any external_test scores to stdout/logs!
  - Fully resumable by `(run_id, repo_id, alpha)`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util as _ilu
import json
import multiprocessing as mp
import random
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/gen/Documents/2026-12-11/lora-repair-oss")
sys.path.insert(0, "/home/gen/Documents/2026-12-11/umcc-kit")
sys.path.insert(0, "/home/gen/Documents/2026-12-11/zila")

from lora_repair import load_covariance_cache, repair_lora_state_dict
from lora_repair.diagnose import _apply_sd_temporarily, _restore_backup
from lora_repair.repair import load_adapter_weights, read_adapter_config
from umcc_kit.audit import build_chat
from run_phase3_lora_usak import token_f1

_sp1 = _ilu.spec_from_file_location("lr_p1a", "/home/gen/Documents/2026-12-11/lora_repair/run_phase1a_dual_and_controls.py")
_p1a = _ilu.module_from_spec(_sp1); _sp1.loader.exec_module(_p1a)
parse_mc_letter = _p1a.parse_mc_letter

_sp2 = _ilu.spec_from_file_location("lr_p1b", "/home/gen/Documents/2026-12-11/lora_repair/run_phase1b_sql_two_backbones.py")
_p1b = _ilu.module_from_spec(_sp2); _sp2.loader.exec_module(_p1b)
sql_execution_accuracy = _p1b.sql_execution_accuracy

_sp3 = _ilu.spec_from_file_location("lr_p2b", "/home/gen/Documents/2026-12-11/lora_repair/run_phase2b_wild_hf_loras.py")
_p2b = _ilu.module_from_spec(_sp3); _sp3.loader.exec_module(_p2b)
parse_mnli_label, parse_gsm8k_num = _p2b.parse_mnli_label, _p2b.parse_gsm8k_num

_sp4 = _ilu.spec_from_file_location("lr_p5d", "/home/gen/Documents/2026-12-11/lora_repair_v03/bench_public_5domains.py")
_p5d = _ilu.module_from_spec(_sp4); _sp4.loader.exec_module(_p5d)
build_json_extraction_bench, build_tool_calling_bench = _p5d.build_json_extraction_bench, _p5d.build_tool_calling_bench


CANDIDATE_ALPHAS = [0.0, 0.1, 0.5, 1.0, 3.0, 5.0]
CACHE_FILENAMES = {
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "NousResearch__Meta-Llama-3.1-8B-Instruct_wb256.pt",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen__Qwen2.5-7B-Instruct_wb256.pt",
}


def load_benchmarks(n_per_task: int = 200, seed: int = 2026) -> Dict[str, List[Dict[str, Any]]]:
    """Loads strictly disjoint, fixed-seed 200-item evaluation benchmarks."""
    benches: Dict[str, List[Dict[str, Any]]] = {}

    # 1. HotpotQA validation (n=200)
    rng = random.Random(seed)
    ds_hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    idxs = list(range(len(ds_hp))); rng.shuffle(idxs)
    hp_items = []
    for i in idxs:
        ex = ds_hp[i]
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        sup_titles = set(ex["supporting_facts"]["title"])
        ctx_parts = []
        for t, sl in zip(titles, sents):
            if t in sup_titles:
                ctx_parts.append(f"[{t}] " + " ".join(sl))
        ctx = "\n".join(ctx_parts)[:1800]
        if ctx:
            hp_items.append({"id": f"hp_{ex['id']}", "context": ctx, "question": ex["question"].strip(), "answer": ex["answer"].strip()})
        if len(hp_items) >= n_per_task:
            break
    benches["hotpot"] = hp_items

    # 2. MMLU test: [0:40] reserved for diagnose, [40:40+n] for official eval!
    rng = random.Random(seed)
    ds_mm = load_dataset("cais/mmlu", "all", split="test")
    idxs = list(range(len(ds_mm))); rng.shuffle(idxs)
    letters = ["A", "B", "C", "D"]
    mm_items = []
    for i in idxs[40 : 40 + n_per_task]:
        ex = ds_mm[i]
        ch = ex["choices"]
        opts = "\n".join(f"{letters[j]}. {ch[j]}" for j in range(4))
        mm_items.append({
            "id": f"mmlu_{i}",
            "prompt_ctx": f"Subject: {ex['subject']}\n{ex['question'].strip()}\n{opts}",
            "question": "Respond with ONLY the single letter (A, B, C, or D) of the correct answer.",
            "answer": letters[int(ex["answer"])],
        })
    benches["mmlu"] = mm_items

    # 3. GSM8K test (n=200)
    rng = random.Random(seed)
    ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
    idxs = list(range(len(ds_gsm))); rng.shuffle(idxs)
    gsm_items = []
    for i in idxs[:n_per_task]:
        ex = ds_gsm[i]
        m = re.search(r"####\s*(-?[\d,\.]+)", ex["answer"])
        gsm_items.append({"id": f"gsm_{i}", "question": ex["question"].strip(), "answer": m.group(1).replace(",", "").strip() if m else ""})
    benches["gsm8k"] = gsm_items

    # 4. SQL (sql-create-context, n=200)
    rng = random.Random(seed)
    ds_sql = load_dataset("b-mc2/sql-create-context", split="train")
    idxs = list(range(len(ds_sql))); rng.shuffle(idxs)
    sql_items = []
    for i in idxs[:n_per_task]:
        ex = ds_sql[i]
        sql_items.append({
            "id": f"sql_{i}",
            "schema": ex["context"].strip(),
            "context": f"Database Schema:\n{ex['context'].strip()}\n\nWrite ONLY the raw SQL query that answers the question. Do not include markdown or explanations.",
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
        })
    benches["sql"] = sql_items

    # 5. MNLI validation_matched (n=200)
    rng = random.Random(seed)
    ds_mnli = load_dataset("nyu-mll/glue", "mnli", split="validation_matched")
    idxs = list(range(len(ds_mnli))); rng.shuffle(idxs)
    lmap = {0: "entailment", 1: "neutral", 2: "contradiction"}
    benches["mnli"] = [
        {"id": f"mnli_{i}", "premise": ds_mnli[i]["premise"].strip(), "hypothesis": ds_mnli[i]["hypothesis"].strip(), "answer": lmap[int(ds_mnli[i]["label"])]}
        for i in idxs[:n_per_task]
    ]

    # 6. SST-2 validation (n=200)
    rng = random.Random(seed)
    ds_sst = load_dataset("nyu-mll/glue", "sst2", split="validation")
    idxs = list(range(len(ds_sst))); rng.shuffle(idxs)
    benches["sst2"] = [
        {"id": f"sst2_{i}", "sentence": ds_sst[i]["sentence"].strip(), "answer": "positive" if int(ds_sst[i]["label"]) == 1 else "negative"}
        for i in idxs[:n_per_task]
    ]

    # 7. BoolQ validation (n=200)
    rng = random.Random(seed)
    ds_bq = load_dataset("google/boolq", split="validation")
    idxs = list(range(len(ds_bq))); rng.shuffle(idxs)
    benches["boolq"] = [
        {"id": f"boolq_{i}", "passage": ds_bq[i]["passage"].strip()[:1200], "question": ds_bq[i]["question"].strip(), "answer": "yes" if bool(ds_bq[i]["answer"]) else "no"}
        for i in idxs[:n_per_task]
    ]

    # 8. MBPP sanitized test (n=200)
    rng = random.Random(seed)
    ds_mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    idxs = list(range(len(ds_mbpp))); rng.shuffle(idxs)
    benches["mbpp"] = [
        {
            "id": f"mbpp_{ds_mbpp[i]['task_id']}",
            "prompt": ds_mbpp[i]["prompt"].strip(),
            "first_test": ds_mbpp[i]["test_list"][0] if ds_mbpp[i]["test_list"] else "",
            "test_imports": ds_mbpp[i].get("test_imports") or [],
            "test_list": ds_mbpp[i]["test_list"],
        }
        for i in idxs[: min(n_per_task, len(ds_mbpp))]
    ]

    # 9. Synthetic JSON & Tool (for historical dev Qwen adapters)
    benches["json"] = build_json_extraction_bench(n=n_per_task, seed=seed)
    benches["tool"] = build_tool_calling_bench(n=n_per_task, seed=seed)
    return benches


def _exec_py_worker(code: str, tests: List[str], imports: List[str], q: mp.Queue):
    ns: Dict = {}
    try:
        exec(compile("\n".join(imports) + "\n" + code + "\n" + "\n".join(tests), "<mbpp>", "exec"), ns, ns)
        q.put(True)
    except Exception:
        q.put(False)


def eval_mbpp_one(pred: str, test_list: List[str], test_imports: List[str], timeout_sec: float = 2.0) -> Tuple[float, bool]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", pred, re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else pred
    fmt_err = "def " not in code
    q: mp.Queue = mp.Queue()
    p = mp.Process(target=_exec_py_worker, args=(code, test_list, test_imports, q))
    p.start()
    p.join(timeout=timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join()
        return 0.0, fmt_err
    try:
        return (1.0 if (not q.empty() and q.get_nowait()) else 0.0), fmt_err
    except Exception:
        return 0.0, fmt_err


@torch.no_grad()
def batch_gen(llm, tok, prompts: List[str], max_new_tokens: int, batch_size: int = 24) -> List[str]:
    tok.padding_side = "left"
    dev = next(llm.parameters()).device
    outs: List[str] = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        in_len = enc["input_ids"].shape[1]
        gen = llm.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tok.pad_token_id,
        )
        for row in gen:
            outs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
    return outs


def eval_general(llm, tok, benches: Dict) -> Dict[str, Any]:
    hp_items = benches["hotpot"]
    hp_p = [build_chat(tok, x["question"], x["context"]) for x in hp_items]
    hp_out = batch_gen(llm, tok, hp_p, max_new_tokens=20, batch_size=24)
    hp_scores = [round(token_f1(p, x["answer"]), 4) for p, x in zip(hp_out, hp_items)]

    mm_items = benches["mmlu"]
    mm_p = [build_chat(tok, x["question"], x["prompt_ctx"]) for x in mm_items]
    mm_out = batch_gen(llm, tok, mm_p, max_new_tokens=6, batch_size=32)
    mm_parsed = [parse_mc_letter(p) for p in mm_out]
    mm_scores = [1.0 if pl == x["answer"] else 0.0 for pl, x in zip(mm_parsed, mm_items)]
    mm_fmt_err = float(np.mean([1.0 if pl == "" else 0.0 for pl in mm_parsed]))

    hp_mean = float(np.mean(hp_scores)) * 100.0
    mm_mean = float(np.mean(mm_scores)) * 100.0
    return {
        "hotpot": round(hp_mean, 3),
        "mmlu": round(mm_mean, 3),
        "gen_avg": round(0.5 * (hp_mean + mm_mean), 3),
        "mmlu_fmt_err": round(mm_fmt_err, 4),
        "hp_scores": hp_scores,
        "mm_scores": mm_scores,
    }


def eval_specialist(llm, tok, task: str, benches: Dict) -> Dict[str, Any]:
    items = benches[task]
    fmt_errs: List[float] = []
    if task == "gsm8k":
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": "Solve the math problem step by step and end your response with #### <final number>."},
                 {"role": "user", "content": x["question"]}],
                tokenize=False, add_generation_prompt=True,
            ) for x in items
        ]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=256, batch_size=20)
        parsed = [parse_gsm8k_num(p) for p in preds]
        scores = [1.0 if pn == x["answer"] else 0.0 for pn, x in zip(parsed, items)]
        fmt_errs = [1.0 if pn == "" else 0.0 for pn in parsed]
    elif task == "sql":
        prompts = [build_chat(tok, x["question"], x["context"]) for x in items]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=72, batch_size=24)
        scores = [sql_execution_accuracy(x["schema"], x["answer"], p) for p, x in zip(preds, items)]
        fmt_errs = [1.0 if "select" not in p.lower() else 0.0 for p in preds]
    elif task == "mnli":
        prompts = [
            build_chat(tok, "Classify the relationship as ONLY one word: entailment, neutral, or contradiction.", f"Premise: {x['premise']}\nHypothesis: {x['hypothesis']}")
            for x in items
        ]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=8, batch_size=32)
        parsed = [parse_mnli_label(p) for p in preds]
        scores = [1.0 if pl == x["answer"] else 0.0 for pl, x in zip(parsed, items)]
        fmt_errs = [1.0 if pl == "" else 0.0 for pl in parsed]
    elif task == "sst2":
        prompts = [
            build_chat(tok, "Classify the sentiment of the sentence as ONLY one word: positive or negative.", f"Sentence: {x['sentence']}")
            for x in items
        ]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=6, batch_size=32)
        scores = []
        for p, x in zip(preds, items):
            pl = p.lower()
            lbl = "positive" if "positive" in pl else ("negative" if "negative" in pl else "")
            scores.append(1.0 if lbl == x["answer"] else 0.0)
            fmt_errs.append(1.0 if lbl == "" else 0.0)
    elif task == "boolq":
        prompts = [
            build_chat(tok, f"Answer the question with ONLY one word: yes or no.\nQuestion: {x['question']}", f"Passage: {x['passage']}")
            for x in items
        ]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=6, batch_size=32)
        scores = []
        for p, x in zip(preds, items):
            pl = p.lower()
            lbl = "yes" if re.search(r"\byes\b", pl) else ("no" if re.search(r"\bno\b", pl) else "")
            scores.append(1.0 if lbl == x["answer"] else 0.0)
            fmt_errs.append(1.0 if lbl == "" else 0.0)
    elif task == "mbpp":
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": "You are an expert Python programmer. Return ONLY a valid Python code block implementing the requested function."},
                 {"role": "user", "content": f"Write a Python function to solve the following task.\nTask: {x['prompt']}\nExample assertion: {x['first_test']}"}],
                tokenize=False, add_generation_prompt=True,
            ) for x in items
        ]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=200, batch_size=16)
        scores = []
        for p, x in zip(preds, items):
            sc, fe = eval_mbpp_one(p, x["test_list"], x["test_imports"])
            scores.append(sc)
            fmt_errs.append(1.0 if fe else 0.0)
    elif task == "json":
        prompts = [build_chat(tok, f'Extract name, city, role, and years (integer) as a valid JSON object ONLY.\nText: "{x["text"]}"', "") for x in items]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=80, batch_size=24)
        scores = []
        for p, x in zip(preds, items):
            m = re.search(r"\{.*\}", p, re.DOTALL)
            ok = 0.0
            fe = 1.0
            if m:
                try:
                    obj = json.loads(m.group(0))
                    fe = 0.0
                    g = x["gold"]
                    if (str(obj.get("name", "")).lower() == g["name"].lower() and str(obj.get("city", "")).lower() == g["city"].lower()
                            and str(obj.get("role", "")).lower() == g["role"].lower() and int(obj.get("years", -1)) == g["years"]):
                        ok = 1.0
                except Exception:
                    pass
            scores.append(ok); fmt_errs.append(fe)
    elif task == "tool":
        tool_sys = 'Available tools: get_weather(city), get_stock_price(ticker), multiply_numbers(a, b). Return ONLY JSON: {"tool": "<name>", "arg": "<first_arg>"}.'
        prompts = [build_chat(tok, f"{tool_sys}\nRequest: {x['query']}", "") for x in items]
        preds = batch_gen(llm, tok, prompts, max_new_tokens=64, batch_size=24)
        scores = []
        for p, x in zip(preds, items):
            m = re.search(r"\{.*\}", p, re.DOTALL)
            ok = 0.0; fe = 1.0
            if m:
                try:
                    obj = json.loads(m.group(0))
                    fe = 0.0
                    fn_got = str(obj.get("tool", obj.get("name", obj.get("function", "")))).lower()
                    arg_got = str(obj.get("arg", obj.get("arguments", ""))).lower()
                    if x["fn"].lower() in fn_got and str(x["arg_val"]).lower() in arg_got:
                        ok = 1.0
                except Exception:
                    pass
            scores.append(ok); fmt_errs.append(fe)
    else:
        raise ValueError(f"Unsupported task: {task}")

    return {
        "task_score": round(float(np.mean(scores)) * 100.0, 3),
        "fmt_err_rate": round(float(np.mean(fmt_errs)), 4),
        "n_items": len(scores),
        "task_scores": scores,
    }


def load_done_keys(path: Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            done.add((obj["repo_id"], float(obj["alpha"])))
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", choices=("dev", "external_test", "all"))
    parser.add_argument("--n-per-task", type=int, default=200)
    parser.add_argument("--pilot-one", action="store_true", help="Measure 1 dev series (600q x 6 alphas) for GPU timing.")
    args = parser.parse_args()

    t0 = time.time()
    repo_root = Path("/home/gen/Documents/2026-12-11/lora-repair-oss")
    man_rows = [json.loads(l) for l in (repo_root / "research" / "paper3" / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.pilot_one:
        # Pick 1 Llama gsm8k dev adapter (heaviest generation length -> conservative upper-bound GPU timing!)
        pilot_cand = next(r for r in man_rows if r["split"] == "dev" and "Llama" in r["backbone"] and r["task"] == "gsm8k")
        target_rows = [pilot_cand]
        print(f"=== PHASE 2 PILOT-ONE (600q x 6 alphas): {pilot_cand['repo_id']} ===", flush=True)
    else:
        target_rows = [r for r in man_rows if args.split == "all" or r["split"] == args.split]
        print(f"=== PHASE 2 FULL EVALUATION (split={args.split}, n_adapters={len(target_rows)}, n_per_task={args.n_per_task}) ===", flush=True)

    benches = load_benchmarks(n_per_task=args.n_per_task, seed=2026)
    res_dir = repo_root / "results" / "paper3"
    res_dir.mkdir(parents=True, exist_ok=True)
    dev_out = res_dir / "dev_gt.jsonl"
    ext_out = res_dir / "external_sealed_gt.jsonl"
    base_out = res_dir / "base_gt.json"

    done_dev = load_done_keys(dev_out)
    done_ext = load_done_keys(ext_out)
    base_gt = json.loads(base_out.read_text(encoding="utf-8")) if base_out.exists() else {}

    by_bb: Dict[str, List[Dict]] = defaultdict(list)
    for r in target_rows:
        by_bb[r["backbone"]].append(r)

    for bb, rows in by_bb.items():
        print(f"\n--- Loading backbone: {bb} ({len(rows)} adapters) ---", flush=True)
        cpath = hf_hub_download(repo_id="unco3/lora-repair-caches", filename=CACHE_FILENAMES[bb], repo_type="dataset")
        _, wb_covs, _ = load_covariance_cache(cpath)

        tok = AutoTokenizer.from_pretrained(bb)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        llm = AutoModelForCausalLM.from_pretrained(bb, dtype=torch.bfloat16, device_map="cuda:0")
        llm.eval()
        for p in llm.parameters():
            p.requires_grad_(False)
        mod_map = dict(llm.named_modules())

        # Evaluate Base once per backbone x needed tasks
        needed_tasks = sorted({r["task"] for r in rows})
        bb_base = base_gt.get(bb, {"tasks": {}})
        if "gen_avg" not in bb_base:
            tb = time.perf_counter()
            g_b = eval_general(llm, tok, benches)
            bb_base.update({k: v for k, v in g_b.items() if not k.endswith("_scores")})
            bb_base["gen_sec"] = round(time.perf_counter() - tb, 1)
            print(f"  [Base General] HP={bb_base['hotpot']:.2f}% | MMLU={bb_base['mmlu']:.1f}% | Gen={bb_base['gen_avg']:.2f}% ({bb_base['gen_sec']}s)", flush=True)
        for task in needed_tasks:
            if task not in bb_base["tasks"]:
                tb = time.perf_counter()
                s_b = eval_specialist(llm, tok, task, benches)
                bb_base["tasks"][task] = {"task_score": s_b["task_score"], "fmt_err_rate": s_b["fmt_err_rate"], "n_items": s_b["n_items"]}
                base_gt[bb] = bb_base
                base_out.write_text(json.dumps(base_gt, indent=2), encoding="utf-8")
                print(f"  [Base {task:6s}] S={s_b['task_score']:.2f}% | fmt_err={s_b['fmt_err_rate']:.3f} ({time.perf_counter()-tb:.1f}s)", flush=True)
        base_gt[bb] = bb_base
        base_out.write_text(json.dumps(base_gt, indent=2), encoding="utf-8")

        for idx, rec in enumerate(rows):
            rid = rec["repo_id"]
            task = rec["task"]
            is_ext = rec["split"] == "external_test"
            out_file = ext_out if is_ext else dev_out
            done_set = done_ext if is_ext else done_dev

            missing_a = [a for a in CANDIDATE_ALPHAS if (rid, a) not in done_set]
            if not missing_a:
                continue

            ta_start = time.perf_counter()
            local_dir = Path(
                snapshot_download(
                    repo_id=rid,
                    revision=rec.get("revision"),
                    allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
                )
            )
            cfg = read_adapter_config(local_dir)
            sd_orig, *_ = load_adapter_weights(local_dir)

            for a in missing_a:
                tc = time.perf_counter()
                if a == 0.0:
                    sd_use = sd_orig
                else:
                    sd_use, _ = repair_lora_state_dict(sd_orig, wb_covs, alpha=a, device="cpu")
                bkp = _apply_sd_temporarily(mod_map, sd_use, cfg)
                g_res = eval_general(llm, tok, benches)
                s_res = eval_specialist(llm, tok, task, benches)
                _restore_backup(mod_map, bkp)
                elapsed_c = round(time.perf_counter() - tc, 2)
                peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

                entry = {
                    "repo_id": rid,
                    "revision": rec.get("revision"),
                    "group_id": rec["group_id"],
                    "split": rec["split"],
                    "backbone": bb,
                    "task": task,
                    "alpha": a,
                    "hotpot": g_res["hotpot"],
                    "mmlu": g_res["mmlu"],
                    "gen_avg": g_res["gen_avg"],
                    "mmlu_fmt_err": g_res["mmlu_fmt_err"],
                    "task_score": s_res["task_score"],
                    "task_fmt_err": s_res["fmt_err_rate"],
                    "n_task_items": s_res["n_items"],
                    "elapsed_sec": elapsed_c,
                    "peak_vram_gb": peak_vram_gb,
                    "hp_scores": g_res["hp_scores"],
                    "mm_scores": g_res["mm_scores"],
                    "task_scores": s_res["task_scores"],
                }
                with out_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
                done_set.add((rid, a))

                if is_ext:
                    # STRICT SEALING: NEVER print external_test scores to logs!
                    print(f"  [SEALED {idx+1:2d}/{len(rows)}] {rid[:36]:36s} | a={a:3.1f} | {elapsed_c:5.1f}s | VRAM={peak_vram_gb:.1f}GB", flush=True)
                else:
                    print(
                        f"  [DEV    {idx+1:2d}/{len(rows)}] {rid[:36]:36s} | a={a:3.1f} | "
                        f"S={s_res['task_score']:5.1f}% (fe={s_res['fmt_err_rate']:.2f}) | "
                        f"G={g_res['gen_avg']:5.2f}% (HP={g_res['hotpot']:5.2f}, MM={g_res['mmlu']:5.1f}) | {elapsed_c:5.1f}s | VRAM={peak_vram_gb:.1f}GB",
                        flush=True,
                    )

            print(f"  -> Adapter {idx+1}/{len(rows)} finished in {time.perf_counter()-ta_start:.1f}s", flush=True)

        del llm, tok, wb_covs
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== PHASE 2 EVALUATION COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
