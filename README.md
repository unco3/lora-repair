# LoRA Repair

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/unco3/lora-repair/blob/main/examples/lora_repair_quickstart.ipynb)

**Keep what your LoRA learned. Recover what it forgot.**  
*Repair, protect, and merge LoRA adapters — without retraining.*

Post-hoc catastrophic forgetting repair, selective capability protection, and interference-free multi-LoRA merging for existing PEFT LoRA checkpoints.

- **Zero retraining** — closed-form 1-line linear-algebra transform on `lora_A` only
- **Zero original training data** — uses only unlabeled base-model input statistics
- **Zero inference overhead** — rank-preserving, drop-in compatible with PEFT / vLLM / llama.cpp
- **0.09-second CPU repair with a precomputed cache** — trace-preserving low-rank Woodbury approximation (`k=256`) compresses the all-linear cache from 31.2 GB → **416 MB** (75× smaller) with comparable downstream performance
- **Works on third-party Hugging Face LoRAs** — one command from repo ID to repaired checkpoint

---

## Why LoRA Repair?

### 1. Outperforms LoRA Scaling (`WiSE-FT`) by +33 pt Specialist Accuracy at Matched General Quality
On `Llama-3.1-8B-Instruct` (strict Val/Test split, zero target data):

| Method | Specialist (`Triage`) | General (`HotpotQA`) | General (`MMLU`) |
| :--- | :---: | :---: | :---: |
| Frozen Base Model | 0.0% | 77.64% | 75.0% |
| Broken Standard LoRA | 100.0% | 39.44% | 60.0% |
| Isotropic Scaling (`WiSE-FT β=0.25`) | 64.0% | 73.08% | 75.0% |
| **`lora-repair` (`strict`, α=5.0)** | **97.0%** | **73.12%** | **75.0%** |

On **all 7 linear layers (224 modules, 3 seeds)**, `lora-repair` beats `Spectral Unforgetting (DG-Hard)` (`arXiv:2605.20296`) by **+57.63 pt** on HotpotQA (`74.05%` vs `16.43%`) and **+16.25 pt** on MMLU (`75.8%` vs `59.6%`).

### 2. Proven on Real Third-Party Hugging Face LoRAs (Specialist + General Jointly)
Using a precomputed **416 MB trace-preserving Woodbury `k=256` cache** (`0.09s` CPU repair compute, zero target data; `GSM8K n=40`, `SQL_EX n=60`, `HotpotQA n=40`, `MMLU n=60`):

| Public Hugging Face LoRA (`Llama-3.1-8B`) | Method | Specialist Task | `MMLU` (General) | `HotpotQA` (General) |
| :--- | :--- | :---: | :---: | :---: |
| `tianzl66/...MetaMathQA-50K-LoRA-Seed43` | Original LoRA | `GSM8K 82.5%` | 61.7% (`-13.3 pt`) | 85.31% |
| *(Base: GSM8K 75.0%, MMLU 75.0%)* | `WiSE-FT (0.25)` | `GSM8K 80.0%` | 75.0% | 85.12% |
| | **`lora-repair (α=5.0)`** | **`GSM8K 85.0%`** | **`75.0%` (+13.3 pt)** | **85.12%** |
| `junchenfu/code-llama-3-1-8b-text-to-sql` | Original LoRA (`r=256`) | `SQL_EX 71.7%` | 63.3% (`-11.7 pt`) | 83.10% |
| *(Base: SQL 8.3%, MMLU 75.0%)* | `WiSE-FT (0.50)` | `SQL_EX 63.3%` | 71.7% | 83.21% |
| | **`lora-repair (α=1.0)`** | **`SQL_EX 63.3%`** | **`73.3%` (+10.0 pt)** | **83.62%** |

#### Real Before / After Generations (`tianzl66/...MetaMathQA-50K-LoRA-Seed43`)

| Prompt | Base | Original LoRA (Forgetting + Format Bleed) | **`lora-repair` (`strict`, 0.1s CPU)** |
| :--- | :--- | :--- | :--- |
| **MMLU College CS**: Purpose of ARP? *(Gold: D)* | `D` ✅ | `C\n#### 1\nThe answer is: C` ❌ | **`D`** ✅ |
| **MMLU Macroeconomics**: Fed Board term? *(Gold: B)* | `B` ✅ | `A\nThe answer is: A` ❌ | **`B`** ✅ |
| **Specialist Math**: Janet's apples *(Gold: 28)* | `... #### 28` ✅ | `... #### 28 The answer is: 28` ✅ | **`... #### 28`** ✅ |

Across **21 wild third-party HF LoRAs** (`Qwen2.5-7B` & `Llama-3.1-8B`), all 9 adapters exhibiting forgetting (`drop ≤ -1.5 pt`) recovered from `62.29% → 75.10%` (`+12.81 pt` vs `WiSE-FT +8.47 pt` / `DG-Hard +1.86 pt`), including `higokri/RestoreKV-Llama-3.1-8B-Instruct` (`3.4% → 75.9%`).

### 3. Selective Capability Protection (`--protect`) & Multi-LoRA Merging (`merge`)
* **`--protect <prompts.jsonl>`**: Pass unlabeled prompts for any capability you want to preserve (strictly disjoint train/eval splits). On a broken all-linear LoRA (`Triage 100%, Hotpot 24.6%, MMLU 50.0%`), `--protect math.jsonl` boosted `GSM8K` to `80.0%` (`+7.5 pt` over generic Alpaca protection) while keeping `Triage 100%`, whereas `--protect mmlu.jsonl` achieved `Triage 100% / Hotpot 82.6% / MMLU 73.3% / GSM8K 77.5%`.
* **Data-Free Multi-LoRA Merging (`lora-repair merge`)**: Merging 3 tasks (`Triage + Text-to-SQL + HF MNLI`, equal weights, `q/v` layers) without target data reached **74.3% overall** (`ALL = 0.5 × TaskAvg + 0.5 × GenAvg`: `T_Avg 74.4% / Gen 74.2%`), beating `TaskArithmetic` (`66.8%`), `DARE` (`65.0%`), `TIES` (`61.8%`), and `TSV-Polar` (`57.2%`) by **+7.5 to +17.1 pt**.

---

## Quick Start

```bash
git clone https://github.com/unco3/lora-repair.git
cd lora-repair
pip install -e .
```

### 1. One-Command Repair (Local Dir or Hugging Face Repo ID — CPU Only!)
If `--cov-cache` is omitted, `lora-repair` automatically reads `adapter_config.json`, downloads the matching precomputed **~416 MB Woodbury `k=256` cache** from [`unco3/lora-repair-caches`](https://huggingface.co/datasets/unco3/lora-repair-caches) (for `Llama-3.1-8B-Instruct` & `Qwen2.5-7B-Instruct`, or builds one locally for any other base model), and repairs the adapter in **`~0.1s` on CPU** without downloading the base LLM:

```bash
lora-repair repair \
  --adapter tianzl66/Llama-3.1-8B-Instruct-MetaMathQA-50K-LoRA-Seed43 \
  --mode balanced \
  --output ./metamath-repaired
```

### 2. Diagnose Before Repairing (Avoids Hurting Healthy LoRAs)
`lora-repair` is a **selective post-hoc repair tool**, not a universal booster. Run `diagnose` first to preview Base / Original / preset general scores (experimental heuristic recommendation):

```bash
lora-repair diagnose \
  --adapter ./my-lora
```

### 3. Optimize `alpha` on Your Specialist Eval Set
Automatically search `alpha` to maximize general recovery while keeping your score on `--eval-data` `>= 98%` of original (supports `--match-mode exact|numeric|word`, or custom `score_fn` in Python):

```bash
lora-repair optimize \
  --adapter ./my-lora \
  --eval-data ./specialist_eval.jsonl \
  --match-mode exact \
  --min-retention 0.98 \
  --output ./my-lora-opt
```

### 4. Protect a Specific Capability (`--protect`)
```bash
lora-repair repair \
  --adapter ./my-domain-lora \
  --protect ./japanese_or_python_prompts.jsonl \
  --mode balanced \
  --output ./my-domain-lora-protected
```

### 5. Data-Free Multi-LoRA Merging (`covsum` / `fuse`)
```bash
lora-repair merge \
  --adapters ./sql-lora ./triage-lora r-three/lora_baseline_lr3e-4_step400_rank64_glue_mnli \
  --method covsum \
  --alpha 1.0 \
  --output ./merged-lora
```

### 6. Pre-Cache a Base Model Once (Reusable Across All LoRAs)
```bash
# Saves a compact Trace-Preserving Woodbury k=256 cache (~416 MB for Llama-3.1-8B all-linear)
lora-repair cache-cov \
  --base-model NousResearch/Meta-Llama-3.1-8B-Instruct \
  --output llama31_8b_wb256.pt
```

---

## How It Works

For each linear layer $l$, we collect the trace-normalized unlabeled input second-moment (Gram) matrix $\tilde{\Sigma}_{\text{gen}, l} = \mathbb{E}[x_l x_l^\top] / (\mathrm{tr}/d_{\text{in}})$ from the frozen base model once, and compress it into its top-$k$ eigenpairs $(U_k, \Lambda_k)$ plus exact residual tail trace $\tau_{\text{tail}} = (d_{\text{in}} - \sum_{i=1}^k \lambda_i) / (d_{\text{in}} - k)$.

Repairing any LoRA's input projection $A_l$ then reduces to a closed-form Trace-Preserving Woodbury update in $O(r k d_{\text{in}})$ time on CPU:

$$A_l^{\text{repaired}} = A_l \left(I + \alpha \tilde{\Sigma}_{\text{gen}, l}\right)^{-1} \approx \frac{1}{1 + \alpha \tau_{\text{tail}}} \left(A_l - (A_l U_k)\mathrm{diag}\!\left(\frac{\alpha(\lambda_i - \tau_{\text{tail}})}{1 + \alpha\lambda_i}\right) U_k^\top\right)$$

Full research paper (Japanese, v4.0): [paper/LORA_REPAIR_Paper.md](./paper/LORA_REPAIR_Paper.md).  
Reproducible Hugging Face LoRA evaluation script: [examples/eval_wild_hf_lora.py](./examples/eval_wild_hf_lora.py).

## Repository Layout

```text
lora-repair/
├── README.md
├── LICENSE
├── pyproject.toml
├── paper/
│   └── LORA_REPAIR_Paper.md       # Full research paper (v4.0)
├── examples/
│   └── eval_wild_hf_lora.py       # Reproducible HF LoRA benchmark vs DG-Hard / WiSE-FT
├── lora_repair/
│   ├── covariance.py              # Base covariance collection & Trace-Preserving Woodbury cache
│   ├── repair.py                  # CPU <0.1s Woodbury repair & multi-LoRA merging (covsum/fuse)
│   ├── diagnose.py                # Forgetting diagnosis & constrained alpha optimization
│   └── cli.py                     # CLI: cache-cov / repair / diagnose / optimize / merge
└── tests/
    └── test_lora_repair.py        # Identity, contraction, Woodbury accuracy, merge & CLI tests
```

## License

[MIT License](./LICENSE)
