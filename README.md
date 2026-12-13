# LoRA Repair

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/unco3/lora-repair/blob/main/examples/lora_repair_quickstart.ipynb)

**Keep what your LoRA learned. Recover what it forgot.**  
*Repair, protect, and merge LoRA adapters — without retraining.*

Post-hoc catastrophic forgetting repair, custom covariance calibration, and interference-free multi-LoRA merging for existing PEFT LoRA checkpoints.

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

### 2. Proven on Real Third-Party Hugging Face LoRAs (Specialist + General Pareto Curves)
Across **15 public HF LoRAs** (`Llama-3.1-8B` & `Qwen2.5-7B`, full raw JSON in [`results/p1_15_public_pareto.json`](./results/p1_15_public_pareto.json); `GSM8K n=60`, `SQL_EX n=80` with populated synthetic SQLite tables, `HotpotQA n=60`, `MMLU n=80`) using precomputed **416 MB Woodbury `k=256` caches** (`~0.1–1.0s` CPU repair, zero target data), `lora-repair` dominated all three tested `WiSE-FT` points (`β ∈ {0.75, 0.50, 0.25}`) on **all 3/3 functional adapters exhibiting substantial forgetting (`GenAvg ≤ -5 pt`)** — both at a **single fixed setting (`α=0.5` vs `β=0.5`)** and across the measured frontier:

| Public Hugging Face LoRA (`Llama-3.1-8B`) | Method | Specialist Task | `MMLU` (General) | `HotpotQA` (General) | `GenAvg` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `junchenfu/code-llama-3-1-8b-text-to-sql` | Original LoRA | `SQL_EX 71.2%` | 63.7% (`-13.8 pt`) | 79.95% | 71.85% |
| *(r=256, 7 linear; Base: SQL 5.0%, GenAvg 78.68%)* | Fixed `WiSE-FT (β=0.50)` | `SQL_EX 66.2%` | 73.8% | 79.31% | 76.53% |
| | **`lora-repair` Fixed `α=0.5` (1.02s)** | **`SQL_EX 71.2%` (100% kept)** | **`76.2%` (+12.5 pt)** | **79.86%** | **78.06%** |
| `tianzl66/...MetaMathQA-50K-LoRA-Seed43` | Original LoRA | `GSM8K 76.7%` | 62.5% (`-15.0 pt`) | 80.99% | 71.74% |
| *(r=16, 7 linear; Base: GSM8K 75.0%)* | Fixed `WiSE-FT (β=0.50)` | `GSM8K 81.7%` | 71.2% | 80.86% | 76.06% |
| | **`lora-repair` Fixed `α=0.5` (0.13s)** | **`GSM8K 85.0%`** | **`75.0%` (+12.5 pt)** | **80.86%** | **77.93%** |
| `Jongbin-kr/...math_RFT-gold_k10` | Original LoRA | `GSM8K 75.0%` | 68.8% (`-8.7 pt`) | 77.48% | 73.12% |
| *(r=16, 7 linear)* | Fixed `WiSE-FT (β=0.50)` | `GSM8K 78.3%` | 73.8% | 78.19% | 75.97% |
| | **`lora-repair` Fixed `α=0.5` (0.11s)** | **`GSM8K 78.3%`** | **`76.2%` (+7.4 pt)** | **79.86%** | **78.06%** |
| | *(Best sweep `α=3.0`)* | *`GSM8K 81.7%`* | *`76.2%`* | *`79.86%`* | *`78.06%`* |

#### When does LoRA Repair work best?
Across 15 public Hugging Face LoRAs, `lora-repair` showed its strongest advantage on adapters exhibiting substantial general capability degradation. For all three functional adapters with a general-score drop of at least 5 percentage points, the measured `lora-repair` frontier dominated all three tested `WiSE-FT` scaling points. On adapters with little or no forgetting, repair may provide limited benefit or reduce specialist accuracy — we recommend running `lora-repair diagnose` before repair. *(The 5-point drop is an exploratory observation from this benchmark, not a universal cutoff.)*

#### Exploratory Study: Abliterated / Uncensored LoRAs (`OR-Bench-Hard-1K`, `n=100`)
As an exploratory test beyond standard SFT ([`results/abliterated_orbench_study.json`](./results/abliterated_orbench_study.json), regex-based benign non-refusal rate × `HotpotQA/MMLU/GSM8K`):
- `ngxson/LoRA-Qwen2.5-7B-Instruct-abliterated-v3` (`Base` non-refusal `92% → Original 99%`, `Intel 71.31% → 67.24%`): `lora-repair (α=0.5)` retained `95%` non-refusal (~43% of the +7 pt gain above base) while lifting `Intel` to **`74.23%`** (`MMLU 53.8% → 63.7%`, `GSM8K 72.5% → 80.0%`).
- `rayonlabs/...orca_mini_uncensored` (`Qwen2.5-7B`): `WiSE-FT (0.25)` dropped non-refusal `86% → 69%` (`Intel 70.20%`), while `lora-repair (α=1.0)` preserved the original adapter's `86%` non-refusal tendency and recovered `Intel 65.02% → 73.12%` (`GSM8K 62.5% → 75.0%`).
- `reissbaker/llama-3.1-8b-abliterated-lora` (`Base 61% → 100%`, minimal forgetting): `lora-repair (α=0.5)` kept `100%` non-refusal (`Intel 76.82% → 78.29%`), though `WiSE-FT (0.50)` scored higher on `GSM8K` (`85.0%` vs `77.5%`).

#### Real Before / After Generations (`tianzl66/...MetaMathQA-50K-LoRA-Seed43`)

| Prompt | Base | Original LoRA (Forgetting + Format Bleed) | **`lora-repair` (`strict`, 0.1s CPU)** |
| :--- | :--- | :--- | :--- |
| **MMLU College CS**: Purpose of ARP? *(Gold: D)* | `D` ✅ | `C\n#### 1\nThe answer is: C` ❌ | **`D`** ✅ |
| **MMLU Macroeconomics**: Fed Board term? *(Gold: B)* | `B` ✅ | `A\nThe answer is: A` ❌ | **`B`** ✅ |
| **Specialist Math**: Janet's apples *(Gold: 28)* | `... #### 28` ✅ | `... #### 28 The answer is: 28` ✅ | **`... #### 28`** ✅ |

Across **21 wild third-party HF LoRAs** (`Qwen2.5-7B` & `Llama-3.1-8B`), all 9 adapters exhibiting forgetting (`drop ≤ -1.5 pt`) recovered from `62.29% → 75.10%` (`+12.81 pt` vs `WiSE-FT +8.47 pt` / `DG-Hard +1.86 pt`), including `higokri/RestoreKV-Llama-3.1-8B-Instruct` (`3.4% → 75.9%`).

### 3. One Cache per Base Model: Cross-Lingual & Cross-Skill Recovery
A single general-purpose covariance cache built from unlabeled English prompts transfers across languages and coding skills without language-specific or code-specific calibration. On all-linear broken English Triage LoRAs (`7 linear layers`, `α=5.0`, `Woodbury k=256`, `Triage = 100.0%` preserved in all rows):

| Backbone & Capability | `Base` | `Broken LoRA` | `WiSE-FT (0.25)` | **`lora-repair` (English Cache Only)** |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` Japanese `MMMLU` (`n=80`) | 62.5% | 0.0% | 62.5% *(Tri 97.5%)* | **62.5%** (`+62.5 pt`, `p<0.0001`) |
| `Qwen2.5-7B` English `HotpotQA` (`n=60`) | 78.93% | 0.00% | 76.14% | **78.46%** |
| `Llama-3.1-8B` Japanese `MMMLU` (`n=80`) | 53.8% | 48.8% | 55.0% | **55.0%** (`hf128`) / **56.2%** (`alpaca64`) |
| `Llama-3.1-8B` Python `MBPP` exec (`n=60`) | 71.7% | 60.0% | 68.3% | **71.7%** (`+11.7 pt`, `p=0.056`, Base 100%) |
| `Llama-3.1-8B` English `HotpotQA` (`n=60`) | 79.86% | 25.56% | 59.25% | **68.97%** (`hf128`, `+43.42 pt`, `p<0.0001`) |

* **Custom Calibration (`--protect <prompts.jsonl>`, Experimental)**: For standard repair, **use the default general-purpose cache**. In our controlled follow-up (`Llama-3.1-8B`, `α ∈ {0.5, 1.0, 2.0, 5.0}`, both Woodbury and Exact FP32), replacing the default general cache with narrow single-domain prompts (`python`-only or `japanese`-only) did not yield consistent domain-specific gains (`p ≥ 0.26`) and reduced out-of-domain English QA recovery by `-11.8 to -22.9 pt` (`p ≤ 0.0002`, persisting under norm-matched and Exact FP32 controls). If you supply custom `--protect` prompts, consider mixing them with general prompts.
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

### 4. Custom Calibration Prompts (`--protect`, Experimental)
*(Recommended default: omit `--protect` to use the general-purpose cache. Narrow single-domain prompt files can reduce out-of-domain recovery; if needed, mix domain prompts with general instructions.)*
```bash
lora-repair repair \
  --adapter ./my-domain-lora \
  --protect ./custom_calibration_prompts.jsonl \
  --mode balanced \
  --output ./my-domain-lora-custom
```

### 5. Data-Free Multi-LoRA Merging (`joint` / `covsum` / `cov-isoc` / `fuse`)
* `--method joint` *(recommended)*: Closed-form global rank-$r$ minimizer $X^* = [M C^{-1/2}]_r C^{-1/2}$ of $\|X - M\|_F^2 + \alpha\,\mathrm{tr}(X\tilde{\Sigma}X^\top)$.
* `--method covsum` *(default, backward-compatible)*: Repair-then-Compress $[M C^{-1}]_r$ (within `<=0.008%` excess objective of `joint` under Woodbury caches in our evaluated benchmarks).
* `--method cov-isoc`: Covariance filtering + Iso-C singular-value flattening $\mathrm{Polar}_r(M C^{-1})$ (strong candidate for heterogeneous-rank/scale public LoRAs).
* `--method fuse` *(backward-compatible)*: Covariance filtering + per-adapter TSV orthogonalization.

```bash
lora-repair merge \
  --adapters junchenfu/code-llama-3-1-8b-text-to-sql \
             tianzl66/Llama-3.1-8B-Instruct-MetaMathQA-50K-LoRA-Seed43 \
             r-three/lora_baseline_lr3e-4_step400_rank64_glue_mnli \
  --method joint \
  --alpha 1.0 \
  --out-rank 64 \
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

Full research papers (Japanese):
- Paper I (`LORA-REPAIR`, v4.0 + Phase 2C): [paper/LORA_REPAIR_Paper.md](./paper/LORA_REPAIR_Paper.md)
- Paper II (`Covariance-Regularized Multi-LoRA Merging`, v1.1): [paper/LORA_MERGE_Paper.md](./paper/LORA_MERGE_Paper.md) (per-item Phase 3C `EffNormMatch` + Exact McNemar JSON: [results/paper2_phase3c_effnorm.json](./results/paper2_phase3c_effnorm.json))
- Reproducible Hugging Face LoRA evaluation script: [examples/eval_wild_hf_lora.py](./examples/eval_wild_hf_lora.py)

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
