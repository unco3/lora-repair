# When Should We Repair a LoRA? An Empirical Study of the Limits of Inference-Free Adapter Diagnostics

**Version**: Paper III Short Paper v1.2 (Final Release)  
**Repository / Base Commit**: `unco3/lora-repair` (`981a9f48f7dc84cdb4fc1da910606eefb7b3b8f3`, branch `research/paper3`, unpushed)  
**Date**: 2026-12-14

---

## Abstract

Post-hoc covariance-regularized repair (`LORA-REPAIR`, Paper I) restores forgotten general capabilities in fine-tuned LoRA adapters in under one second on CPU without retraining or target data. However, applying repair indiscriminately to healthy public adapters can degrade their acquired specialist skills. This short paper investigates whether a lightweight, inference-free CPU diagnostic—using only adapter weights, `adapter_config.json`, and a precomputed base-model Woodbury ($k=256$) covariance cache—can autonomously decide *when* and *how strongly* to repair an unseen public LoRA adapter without loading the base LLM.

We conduct a pre-registered empirical study across **57 public Hugging Face LoRA adapters (56 independent lineage series; 205,200 greedy generations)** spanning two 7B–8B backbones (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`) and **7 specialist benchmarks overall** (`GSM8K`, `Text-to-SQL`, `MBPP`, `MNLI`, `SST-2`, `JSON`, `Tool-Calling`: 6 in `dev`, 5 in `external_test`), with **26 development series** and **30 strictly sealed external test series** locked via SHA-256 prior to single-shot unsealing. The primary policy **failed to meet our pre-registered acceptance criteria** (conditional on $N_{\text{dev}}=26$ and linear Ridge predictors):

1. **Moderate rank correlation exists, but autonomous intervention fails pre-registered criteria.** On the 30 held-out series, `Full-Cov` achieves out-of-sample Spearman $\rho(\hat{h}, h)=+0.515$ and $\rho(\hat{g}, g)=+0.545$ at $\alpha=0.5$, yet the locked primary policy (`Full-Cov / Binary-0.5_Point`) yields mean utility $U=+1.045\text{ pt}$ ($\Delta U=+0.382\text{ pt}$, 95% CI $[-0.760, +1.864]$ vs `Dev-Best-Fixed α=0.1`), a `20.0%` (`6/30`) overall harmful rate (**`25.0%` (`6/24`) among recommended repairs**), and achieves lower mean utility than both `Backbone-Best-Fixed` (`+1.674 pt`, `3.3%` harmful) and `Weight-Only-SVD` (`+2.193 pt`). Across all 24 conformal-style `*_Margin` policies, the repair recommendation rate was `0.0%` with abstention rates of `70.0–93.3%`.
2. **Post-unsealing exploratory failure analysis identifies the empirical risk boundary.** Stratifying by specialist gain $\Delta S = S(0) - S_{\text{base}}$ and general forgetting $F = G_{\text{base}} - G(0)$, all harmful repairs at $\alpha=0.5$ fall exclusively in **Quadrant B** ($\Delta S>0, F<3$: specialist gained without general forgetting)—`8/12` vs `0/18` outside Quadrant B on `external_test` ($p=8.5\times 10^{-5}$) and `3/10` vs `0/16` on `dev` ($p=0.046$). Grouping by $\Delta S>0$ (Quadrants A+B) yields `8/13 (61.5%)` vs `0/17 (0.0%)` ($p=0.00022$). Grouping by forgetting alone ($F\ge 3$ vs $F<3$) separates beneficial from harmful outcomes (`7/8` beneficial, `0/8` harmful vs `0/22` beneficial, `8/22` harmful; note that `7/8` of $F\ge 3$ are Quadrant C and only `1/8` is Quadrant A). Disjoint 100/100 split-half resampling (1,000 iterations) confirms that risk differences persist on independent question sets, indicating that shared-sample measurement error alone cannot explain the observed asymmetry.
3. **Small weight-space edits can trigger large functional collapse.** In severe collapse cases (`Misalignment-Empirics` GSM8K, $U(0.1)=-30.00\text{ pt}$), even minimal repair ($\alpha=0.1$) reduces squared weight norm $\sum_l \|\Delta W_l\|_F^2$ by `7.6%` (relative weight displacement $\sqrt{\text{sum\_L}/\text{sum\_N}_0} = 18.0\%$) yet eliminates `99.0%` of general-covariance input energy $\sum_l D_l$, coinciding with a `~90%` loss of acquired specialist gain ($R_{\text{gain}}=10.26\%$).

We conclude that inference-free linear diagnostics are not yet reliable enough for autonomous deployment, while our exploratory findings point directly to **Paper IV**: how to protect specialist-bearing directions when they overlap with the base general covariance $\Sigma_{\text{gen}}$.

---

## 1. Introduction, Research Questions, and Related Work

### 1.1 Motivation & Research Questions
Public LoRA adapters on Hugging Face span a wide spectrum from severely degraded ($F>50\text{ pt}$) to healthy specialist adapters. Paper I (`LORA-REPAIR`) showed that a one-line closed-form Wiener filter $A_l' = A_l (I + \alpha \Sigma_{\text{gen},l})^{-1}$ using a 416 MB Woodbury ($k=256$) cache restores general capabilities in `<1 s` on CPU, and Paper II extended this to multi-LoRA merging. However, repairing an adapter without forgetting can erode specialist accuracy. Currently, `lora-repair diagnose` evaluates candidate $\alpha$ values on a held-out general slice (`MMLU[0:40]`), requiring base-LLM GPU inference (~29 GB VRAM, ~23 s/adapter). We test whether an inference-free CPU diagnostic—strictly forbidden from loading the base LLM, using GPU, or reading model cards/author metadata—can decide:
- **RQ1 (Primary)**: Can CPU weight + covariance features reliably decide *whether* to repair an unseen public LoRA ($\{0, 0.5\}$ or $\{0, 1.0\}$)?
- **RQ2 (Secondary)**: Does selecting among $\alpha \in \{0, 0.1, 0.5, 1, 3, 5\}$ outperform binary repair selection?
- **RQ3 (Covariance Added Value)**: Do base-model covariance features outperform weight-only SVD/norm predictors?

### 1.2 Related Work
| Prior Work | Core Contribution | Difference & Control in Paper III |
|---|---|---|
| **W2T** (arXiv:2603.15990) | Removes LoRA basis ambiguity via QR/SVD to predict performance/attributes from weights alone | We predict *counterfactual post-repair deltas* $(g(\alpha), h(\alpha))$ and intervention decisions; `Weight-Only-SVD` serves as a mandatory control |
| **What Predicts Forgetting in LoRA** (arXiv:2612.02912) | Evaluates general-input update energy and K-FAC sensitivity across optimizers; input energy alone weakens with MLP layers | We test diverse public LoRAs from unknown training runs and compare `Full-Cov` vs `No-MLP-Cov` and `D0-Alpha-Only` |
| **Watch Where You Linearize** (arXiv:2611.25000) | Uses receiver-model directional derivatives for merge interference; notes limits of base-only linearization | Focuses on single-adapter post-hoc repair without base-model inference |
| **Spectral Unforgetting** (arXiv:2605.20296) | Training-free spectral weight editing for forgetting recovery | Paper I showed `LORA-REPAIR` outperforms `DG-Hard` on low-rank LoRAs; Paper III studies *when* to invoke repair |
| **Paper I & II** (`unco3/lora-repair`) | `LORA-REPAIR` single-adapter repair, `LORA-MERGE` multi-adapter merging, and GPU `diagnose` | Paper III tests whether GPU `diagnose` can be replaced by CPU-only `inspect` |

---

## 2. Pre-Registered Methodology & Protocol

### 2.1 Ground-Truth Metrics, Outcome Classes, and Auxiliary Utilities
All scores are on a 0–100 scale (differences in pt) across $\alpha \in \{0, 0.1, 0.5, 1, 3, 5\}$:
- **General score**: $G(\alpha) = \frac{1}{2}(\text{HotpotQA Token F1}[0:200] + \text{MMLU Acc}[40:240])$.
- **Specialist score**: $S(\alpha)$ on 200 items of the adapter's native benchmark (7 benchmarks across the 57-adapter corpus: `dev` spans 6 benchmarks [`GSM8K: 11, Text-to-SQL: 12, MBPP: 1, MNLI: 1, JSON: 1, Tool-Calling: 1`]; `external_test` spans 5 benchmarks [`GSM8K: 14, Text-to-SQL: 7, MBPP: 5, MNLI: 3, SST-2: 1`]).
- **Deltas**: general recovery $g(\alpha) = G(\alpha) - G(0)$; specialist harm $h(\alpha) = S(0) - S(\alpha)$ (negative when specialist improves).
- **Pre-registered primary utility**: $U(\alpha) = g(\alpha) - 2\cdot\max(0, h(\alpha) - 2)$, with $U(0) = 0$.
- **Outcome classes**:
  - `Beneficial`: $g(\alpha) \ge 3$ and $h(\alpha) \le 2$
  - `Harmful`: $h(\alpha) > 2$ or $g(\alpha) < -2$
  - `Neutral`: otherwise
- **Exploratory auxiliary balanced utilities (Phase 3C)**: $U_w(\alpha) = w_g g(\alpha) - w_h h(\alpha)$ for $(w_g, w_h) \in \{(0.75, 0.25), (0.50, 0.50), (0.25, 0.75)\}$, where $U_{\text{balanced}} = 0.5 g - 0.5 h$ credits specialist recovery symmetrically.

### 2.2 Corpus, Lineage Grouping, and Pre-Unsealing SHA-256 Lock
From 203 compatible public PEFT LoRAs on Hugging Face, 57 passed CPU structural validation (`inspect_adapter`) and were grouped by connected components of `(author+backbone, checkpoint stem, base-model fork, safetensors SHA-256)` into **56 independent lineage series** (`manifest.jsonl` SHA-256: `962c8f8c...`):
- **`dev`**: 27 adapters → **26 independent series** (14 Llama + 12 Qwen; all 14 historical Paper I series isolated here).
- **`external_test`**: 30 adapters → **30 independent series** (19 Llama + 11 Qwen), strictly sealed in `external_sealed_gt.jsonl`.

All 57 × 6 × 600 = 205,200 greedy `bfloat16` generations (`seed=2026`) completed with 0 errors (`mmlu_fmt_err = 0.0000`, `task_fmt_err = 0.0015`). Prior to single-shot unsealing, 7 files were locked in `results/paper3/pre_unseal_lock.sha256`: `protocol.md`, `fit.py`, `score.py`, `predictor_v1.json`, `primary_policy_lock.json`, `predictions.jsonl`, and `diagnose_external_preds.jsonl`.

### 2.3 CPU Features (`Full-Cov` & 7 Ablations), Ridge Training, and Policy Selection
Using only LoRA factors $(B_l, A_l)$ and the Woodbury ($k=256$) cache $(U_{k,l}, \Lambda_{k,l}, \tau_{\text{tail},l})$ on CPU (warm `675.7 ms`, peak RSS `1.17 GB`, VRAM `0 GB`), `inspect_adapter` computes exact quadratic forms without dense $d\times d$ matrices:
- **Squared Frobenius norm**: $\text{sum\_N}(\alpha) = \sum_l \|\Delta W_l(\alpha)\|_F^2$ (explicitly the **squared** norm).
- **General-covariance input energy**: $\text{sum\_D}(\alpha) = \sum_l \text{tr}(\Delta W_l(\alpha)\Sigma_{\text{gen},l}\Delta W_l(\alpha)^\top)$.
- **Repair displacement energy**: $\text{sum\_L}(\alpha) = \sum_l \|\Delta W_l(\alpha) - \Delta W_l(0)\|_F^2$.
- **Full-Cov feature vector (18 features)**:
  - *Static (12)*: $\log(1+\text{sum\_N}_0)$, $\log(1+\text{sum\_D}_0)$, `D0/N0` (alignment with high-variance general subspace), `mlp_D0_ratio` (MLP share of `sum_D(0)`, distinct from top-eigenspace concentration), `last_third_D0_ratio`, `max_layer_D0_ratio`, `invalid_denom_flag`, `mean_rank`, `n_modules`, `mlp_module_frac`, `mean_top1_svd_frac`, `mean_eff_rank`.
  - *Candidate-specific at $\alpha$ (6)*: $\log(1+\alpha)$, `D_reduction_ratio` $= 1 - \text{sum\_D}(\alpha)/\text{sum\_D}(0)$, `L_over_N0` $= \text{sum\_L}(\alpha)/\text{sum\_N}(0)$, `N_reduction_ratio` $= 1 - \text{sum\_N}(\alpha)/\text{sum\_N}(0)$, `attn_D_reduction_ratio`, `mlp_D_reduction_ratio`.
- **Ablated feature sets (8 total)**: `Full-Cov`, `D0-Alpha-Only`, `D0-Da-Alpha`, `No-MLP-Cov`, `Permuted-Cache`, `Identity-Cache`, `Weight-Only-Basic`, and `Weight-Only-SVD`.
- **Training & Policy Selection**: Separate Ridge regressors for $\hat{g}(\alpha)$ and $\hat{h}(\alpha)$ are fit via 5-fold `GroupKFold` on `dev` (standardization and $\lambda \in \{0.1, 1, 10, 100\}$ selected strictly inside training folds). Six policies are evaluated per feature set: `{Binary-0.5, Binary-1.0, Multi-Alpha}` × `{Point, Margin}`, where `Point` selects $\arg\max_\alpha \hat{U}(\alpha)$ (keeping $\alpha=0$ if $\le 0$) and `Margin` requires 90%-OOF-residual-adjusted $g_{\text{low}} \ge 3$ and $h_{\text{high}} \le 2$ (abstaining to $\alpha=0$ otherwise). Strictly from `dev` OOF predictions prior to unsealing, the single primary policy was locked as **`Full-Cov / Binary-0.5_Point`** (highest `dev` OOF $U=+0.107$ satisfying `harmful <= 10%` [`7.69%`] and `recommend >= 20%` [`80.77%`]).

---

## 3. Pre-Registered Primary Evaluation (`external_test`, 30 Series)

### 3.1 Acceptance Criteria Verdict: `REJECT_PRIMARY_CRITERIA`
| Pre-Registered Criterion (`Full-Cov / Binary-0.5_Point`) | Threshold | External 30 Series | Verdict |
|---|---:|---:|:---:|
| Mean $\Delta U$ vs `Dev-Best-Fixed (α=0.1)` | $\ge +1.0\text{ pt}$ | **`+0.382 pt`** | **FAIL** |
| Series Bootstrap 95% CI lower bound (10,000 resamples) | $> 0$ | **`-0.760 pt`** (`[-0.760, +1.864]`) | **FAIL** |
| Overall harmful rate (harmful among recommended) | $\le 10\%$ | **`20.0%`** (`6/30`, Wilson `[9.5%, 37.3%]`; **`25.0%` [`6/24`] among recommended**) | **FAIL** |
| Repair recommendation rate | $\ge 20\%$ | **`80.0%`** (`24/30`) | PASS |
| Outperforms best `Weight-Only` baseline (`Binary-0.5_Point`) | `Full-Cov > WO` | **`+1.045` vs `+2.193 pt`** | **FAIL** |
| *(Mandatory control)* $\Delta U$ vs `Backbone-Best-Fixed` (`L:0.1 / Q:0.0`) | $> 0$ | **`-0.629 pt`** (`[-3.400, +1.471]`) | **FAIL** |

### 3.2 Main Comparison Table (Including `Drop-Adapter` & Auxiliary Balanced Utility)
| Policy / Baseline | Mean $U$ | Med $U$ | 10% Trim | Drop-Max1 | Worst $U$ | Harm (`n/30`) | $U_{\text{balanced}}$ (50:50) [ex-maulik] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Always-Keep` ($\alpha=0.0$) | `0.000` | `0.00` | `0.00` | `0.000` | `0.00` | `0/30` | `0.000` [`0.000`] |
| `Drop-Adapter` (Frozen Base) | `-2.006` | `+0.01` | `-1.15` | `-4.015` | `-39.46` | `8/30` | `+3.805` [`+1.993`] |
| `Dev-Best-Fixed` ($\alpha=0.1$) | `+0.663` | `+0.43` | **`+1.09`** | `-0.271` | `-30.00` | `4/30` | `+4.081` [`+3.183`] |
| `Repair α=0.5` | `+0.595` | `+0.13` | `+0.71` | `-0.802` | `-32.46` | `8/30` | `+4.906` [`+3.220`] |
| `Repair α=1.0` | `+0.879` | `+0.43` | `+0.69` | `-0.642` | `-29.55` | `6/30` | `+5.356` [`+3.360`] |
| `Backbone-Best-Fixed` (`L:0.1/Q:0.0`) | `+1.674` | `0.00` | `+0.58` | `+0.775` | **`-1.69`** | **`1/30`** | `+3.070` [`+2.138`] |
| **★Primary: `Full-Cov / Binary-0.5_Point`** | **`+1.045`** | `+0.12` | `+0.89` | `-0.336` | `-32.46` | `6/30` | `+5.081` [`+3.401`] |
| `Weight-Only-SVD / Binary-0.5_Point` | `+2.193` | `0.00` | `+1.01` | **`+0.851`** | `-8.23` | `4/30` | **`+5.396`** [`+3.727`] |
| `diagnose` (`MMLU[0:40]`, GPU, 22.7s/ad) | `+2.134` | `0.00` | `+0.49` | `+0.329` | `-10.71` | `2/30` | `+3.408` [`+1.061`] |
| `Full 6-Alpha Oracle` | `+3.439` | `+0.68` | `+1.46` | `+1.679` | `0.00` | `0/30` | `+6.211` [`+3.960`] |

Across all 24 `*_Margin` policies, the repair recommendation rate was **`0.0%`** with abstention rates of `70.0–93.3%` (remaining `6.7–30.0%` classified as `keep`). Across all 48 `(feature_set × policy)` cells, **0/48** achieved a Bootstrap 95% CI lower bound $> 0$ against `Dev-Best-Fixed`.

#### Direct RQ2 Comparison (Binary vs Multi-Alpha Point Policies)
| Feature Set | Policy | Mean $U$ | $\Delta U$ vs Dev-Fixed [95% CI] | $\Delta U$ vs BB-Fixed [95% CI] | Harm (`n/30`) | Worst $U$ |
|---|---|---:|---:|---:|---:|---:|
| `Full-Cov` | `Binary-0.5_Point` *(primary)* | `+1.045` | `+0.382 [-0.76, +1.86]` | `-0.629 [-3.40, +1.47]` | `20.0%` (6) | `-32.46` |
| `Full-Cov` | `Binary-1.0_Point` | `+1.101` | `+0.438 [-1.06, +2.24]` | `-0.573 [-3.29, +1.72]` | `16.7%` (5) | `-29.55` |
| `Full-Cov` | `Multi-Alpha_Point` | `+1.495` | `+0.832 [-0.93, +3.20]` | `-0.179 [-3.11, +2.59]` | `13.3%` (4) | `-30.00` |
| `Weight-Only-SVD` | `Binary-0.5_Point` | `+2.193` | `+1.530 [-0.35, +4.10]` | `+0.518 [-0.60, +1.81]` | `13.3%` (4) | `-8.23` |
| `Weight-Only-SVD` | `Binary-1.0_Point` | `+2.193` | `+1.530 [-0.61, +4.26]` | `+0.519 [-0.96, +2.15]` | `10.0%` (3) | `-9.38` |
| `Weight-Only-SVD` | `Multi-Alpha_Point` | `+2.480` | `+1.817 [-0.60, +4.96]` | `+0.806 [-0.86, +3.03]` | `10.0%` (3) | `-10.71` |

Direct Paired Bootstrap comparisons (10,000 resamples, `seed=42`) between `Multi-Alpha_Point` and binary policies show small positive point estimates whose 95% CIs all cross zero: on `Full-Cov`, `+0.450 pt [-0.705, +1.759]` vs `Binary-0.5_Point` and `+0.394 pt [-0.422, +1.447]` vs `Binary-1.0_Point`; on `Weight-Only-SVD`, `+0.287 pt [-0.856, +1.595]` vs `Binary-0.5_Point` and `+0.287 pt [-0.537, +1.354]` vs `Binary-1.0_Point` (with `Weight-Only-Basic` matching `Weight-Only-SVD` identically). Moreover, `Full-Cov / Multi-Alpha_Point` still trails `Backbone-Best-Fixed` (`-0.179 pt`); thus RQ2 is not established.

### 3.3 Out-of-Sample Rank Correlation & Harmful Detection ($\alpha=0.5$, All 8 Feature Sets)
| Feature Set | Spearman $\rho(\hat{h}, h)$ | Spearman $\rho(\hat{g}, g)$ | Harmful PR-AUC ($\hat{h}$) | Harmful PR-AUC ($-\hat{U}$) | Top-20% Risk Kept + Rest $\alpha=0.5$ ($U$ / Worst) |
|---|---:|---:|---:|---:|---:|
| `Full-Cov` | `+0.5151` | `+0.5448` | **`0.4758`** | `0.3791` | `+1.093` / `-32.46` |
| `D0-Alpha-Only` | `+0.5937` | `+0.5070` | `0.4364` | **`0.4364`** | `+1.027` / `-32.46` |
| `D0-Da-Alpha` | **`+0.5961`** | `+0.4816` | `0.4068` | `0.4217` | `+1.093` / `-32.46` |
| `No-MLP-Cov` | `+0.5191` | `+0.5399` | `0.4205` | `0.3649` | `+1.093` / `-32.46` |
| `Permuted-Cache` | `+0.5625` | `+0.4683` | `0.4103` | `0.3937` | `+1.027` / `-32.46` |
| `Identity-Cache` | `+0.5899` | `+0.4928` | `0.4649` | `0.3651` | `+1.007` / `-32.46` |
| `Weight-Only-Basic` | `+0.5126` | `+0.5448` | `0.3784` | `0.3962` | `+1.131` / `-32.46` |
| `Weight-Only-SVD` | `+0.5144` | **`+0.5711`** | `0.4028` | `0.4154` | `+1.093` / `-32.46` |

*(Base harmful prevalence at $\alpha=0.5$ is `8/30 = 0.267`.)* Moderate rank correlation ($\rho \approx 0.51\text{–}0.60$) is consistently present across all feature sets, but `Full-Cov` shows no clear advantage over `Identity-Cache` or `Weight-Only-SVD`, and top-20% risk filtering fails to catch the `-32.46 pt` worst-case collapse (`max_loss_reduction = 0.0%`).

---

## 4. Post-Unsealing Exploratory Failure Analysis (Phases 3B & 3C)

> *All analyses in §4 are post-unsealing exploratory analyses conducted on the existing 205,200 generations with no new GPU runs, no retraining, and no alteration of the primary verdict.*

### 4.1 Four-Quadrant Risk Structure ($\Delta S$ vs $F$)
Define $\Delta S = S(0) - S_{\text{base}}$ and $F = G_{\text{base}} - G(0)$.

| Quadrant (`external_test`, $n=30$, $\alpha=0.5$) | Specialist Gain ($\Delta S>0$) | General Forgetting ($F\ge 3$) | $n$ (L/Q) | Beneficial | Harmful | Neutral | Mean $U$ (Med) | `diagnose` $U$ | `Full-Cov` $U$ |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **A** (True repair target) | Yes | Yes | 1 (0/1) | `1` | `0` | `0` | `+3.56` (`+3.56`) | `0.00` | `+3.56` |
| **B** (Destruction risk) | Yes | No | 12 (7/5) | `0` | **`8`** | `4` | **`-5.08`** (`-1.38`) | `-1.05` | `-3.98` |
| **C** (Global degradation) | No | Yes | 7 (5/2) | **`6`** | `0` | `1` | **`+10.14`** (`+5.60`) | `+10.86` | `+10.14` |
| **D** (Mild / no-op) | No | No | 10 (7/3) | `0` | `0` | `10` | `+0.43` (`+0.27`) | `+0.05` | `+0.46` |

- **Quadrant B concentration vs $\Delta S>0$ concentration**: All 8 harmful external cases lie in **Quadrant B**: `8/12` vs `0/18` outside Quadrant B (two-sided Fisher $p = 8.5\times 10^{-5}$). Grouping by $\Delta S>0$ (Quadrants A+B) yields `8/13 (61.5%)` vs `0/17 (0.0%)` ($p = 0.00022$). In `dev` ($n=26$), Quadrant A is empty ($n=0$), so Quadrant B and $\Delta S>0$ coincide: `3/10 (30.0%)` vs `0/16 (0.0%)` ($p = 0.046$).
- **Forgetting-only stratification ($F \ge 3$ vs $F < 3$)**: On `external_test`, $F \ge 3$ ($n=8$: A+C) has **`7/8` beneficial, `0/8` harmful** ($U=+9.32$), whereas $F < 3$ ($n=22$: B+D) has **`0/22` beneficial, `8/22` harmful** ($U=-2.58$). On `dev`, $F \ge 3$ ($n=3$) has `3/3` beneficial, `0/3` harmful ($U=+4.74$) vs $F < 3$ ($n=23$) `0/23` beneficial, `3/23` harmful ($U=-1.10$).

### 4.2 Disjoint Split-Half Verification (100/100 Items × 1,000 Iterations)
Because $S(0)$ enters both $\Delta S$ and $h$, and $G(0)$ enters both $F$ and $g$, we randomly split the 200 items into disjoint 100/100 halves (A/B swapped, 1,000 iterations = 2,000 half-evaluations; not treated as independent samples for p-values):
- **$\Delta S$ split-half (`Split A -> ΔS`, `Split B -> h, g, U, harmful`)**:
  - `external_test`: Harmful rate median **`41.7%`** `[p05–p95: 25.0–61.5%]` for $\Delta S_{\text{split}}>0$ vs **`6.7%`** `[0.0–18.8%]` for $\Delta S_{\text{split}}\le 0$; median risk difference **`+34.9 pt`** (`99.5%` $>0$); mean $h$ and $U$ direction `100.0%` consistent.
  - `dev`: Harmful rate median **`36.4%`** vs **`6.2%`**; median risk difference **`+31.9 pt`** (`99.9%` $>0$); mean $h$ and $U$ direction `100.0%` consistent.
- **$F$ split-half (`Split A -> F`, `Split B -> g, h, U, beneficial, harmful`)**:
  - `external_test`: $F_{\text{split}}\ge 3$ achieves median beneficial rate **`75.0%`** `[35.0–100%]`, harmful **`0.0%`** `[0.0–23.5%]`, $U = \mathbf{+9.40\text{ pt}}$ `[+1.98, +16.39]` vs $F_{\text{split}}<3$ beneficial **`5.3%`**, harmful **`29.2%`**, $U = \mathbf{-2.37\text{ pt}}$ (`99.55%` of splits $U_{F\ge 3} > U_{F<3}$).
  - `dev`: $F_{\text{split}}\ge 3$ median beneficial **`50.0%`**, harmful **`0.0%`**, $U = +2.89\text{ pt}$ vs $F_{\text{split}}<3$ beneficial **`7.1%`**, harmful **`20.0%`**, $U = -1.11\text{ pt}$ (`94.6%` of splits $U_{F\ge 3} > U_{F<3}$).

**Interpretation**: Even on disjoint question sets, both risk differences persist, showing that shared-sample measurement error alone cannot explain the observed patterns (while noting that at the population-mean level, identities such as $h = \Delta S - (S(\alpha)-S_{\text{base}})$ still structurally link gain and harm).

### 4.3 Backbone Confounding, Outlier Sensitivity, and `Drop-Adapter` in Quadrant C
1. **Backbone stratification**: The sign reversal between $\Delta S \le 0$ and $\Delta S > 0$ holds *within both backbones*—on $\Delta S \le 0$, both Llama (`+5.21`, 0/12 harmful) and Qwen (`+2.56`, 0/5 harmful) gain from repair; on $\Delta S > 0$, both Llama (`-0.86`, 4/7 harmful) and Qwen (`-8.57`, 4/6 harmful) lose—showing that the $\Delta S$-dependent sign flip is not an artifact of backbone composition. Conversely, the overall backbone-level contrast (`Llama +2.97` vs `Qwen -3.51` at $\alpha=0.5$) was heavily amplified by corpus composition (`Llama` 63% in $\Delta S\le 0$ vs `Qwen` 55% in $\Delta S>0$) alongside deeper collapse magnitudes on Qwen.
2. **Outlier sensitivity**: Excluding the single extreme outlier `maulikp163` (`diagnose +54.46`), `diagnose` drops from `+2.134` to `+0.329` (below `Weight-Only-SVD +0.851` and `Backbone-Best-Fixed +0.775`; 10% trimmed mean `+0.487`). Thus `diagnose` is a strong empirical baseline for rescuing severe forgetting and bounding worst-case loss, but its overall superiority is not established once the top outlier is removed.
3. **`Drop-Adapter` vs Repair in Quadrant C**: On external Quadrant C ($n=7$), `Drop-Adapter` achieves higher primary utility (`+12.47` vs `Repair α=0.5..5.0`: `+10.14` to `+12.16`). However, `Repair α=1.0` surpasses Base on specialist accuracy in **`4/7` adapters** (mean $S - S_{\text{base}} = +4.36\text{ pt}$; `3/6` and `+0.92 pt` ex-`maulikp163`, `0/7` dominated by Base) and `α=3.0` strictly Pareto-dominates Base on both specialist and general scores in `2/7` adapters. Under balanced utilities ($25:75, 50:50, 75:25$), `Repair α=0.5–5.0` exceeds `Drop-Adapter` on both all 30 and 29 ex-`maulikp163` series. This indicates that *seemingly broken LoRAs can still retain useful specialist capability that complete adapter removal discards*—though on `dev` Quadrant C ($n=3$), `0/3` beat Base on specialist, so we do not claim universal recovery.

### 4.4 Observed Mechanism of Specialist Collapse (Facts vs Hypotheses)
- **Observed facts**:
  - `Misalignment-Empirics/jayesh_qwen2.5-7b-it_mathematical-dpo-lora` (Qwen, GSM8K, Quadrant B, $\Delta S=+19.5, F=+0.2$): `sum_N(0)=16.84`, `sum_D(0)=379.18` (`D0/N0=22.51`), `mlp_D0_ratio=89.95%`. At $\alpha=0.1$, `sum_N` drops `7.6%` and relative weight displacement $\sqrt{\text{sum\_L}(0.1)/\text{sum\_N}(0)} = \sqrt{0.0324} = \mathbf{18.0\%}$, whereas `sum_D` drops `99.0%` (`379.18 → 3.69`) and GSM8K drops `83.0% → 65.5%` ($R_{\text{gain}}=10.26\%, U=-30.00$).
  - `lbernick/Qwen2.5-7B-Instruct-gsm8k-length_penalty-grpo` (Qwen, GSM8K, Quadrant B, $\Delta S=+9.5, F=+0.1$): `sum_N(0)=0.58`, `sum_D(0)=1.58`, `mlp_D0_ratio=89.45%`. At $\alpha=0.1$, `sum_N` drops `4.9%` and relative weight displacement $\sqrt{\text{sum\_L}(0.1)/\text{sum\_N}(0)} = \sqrt{0.0083} = \mathbf{9.1\%}$, yet `sum_D` drops `92.5%` and GSM8K drops `73.0% → 64.5%` ($R_{\text{gain}}=10.53\%, U=-12.97$).
  - Both repositories are explicitly math/GSM8K-aligned (ruling out benchmark mismatch). Conversely, 4 of 17 $\Delta S\le 0$ external repos show potential domain/task mismatch, which may partly confound the `0%` harmful rate in $\Delta S\le 0$.
- **Working hypothesis (not causal proof)**: `mlp_D0_ratio` reflects MLP vs Attention energy share, whereas the `92.5–99.0%` drop in `sum_D` alongside a `4.9–7.6%` drop in `sum_N` at $\alpha=0.1$ indicates concentration along the high-eigenvalue subspace of $\Sigma_{\text{gen}}$. We hypothesize that when specialist-bearing updates overlap with this high-variance general subspace, a $\Sigma_{\text{gen}}$-only filter cannot separate specialist skill from interference. Although both worst cases are DPO/GRPO adapters, our observational sample cannot establish algorithm-specific causality.

---

## 5. Reproducibility Audit & Limitations

- **Dev harmful-rate audit (`13.46%` vs `11.54%`)**: `dev` has 27 adapters across 26 series because `r-three__llama31_8b` contains two adapters (`glue_mnli`: `harmful`; `gsm8k`: `neutral`). Adapter-first classification then series-averaging (`fit.py` / `score.py`) gives `3.5/26 = 13.46%`; series-averaging $(g, h)$ first then classifying (Phase 3B table) gives `3/26 = 11.54%`. On `external_test`, all 30 series have 1 adapter/series, so both orders are identical.
- **Limitations**: Negative primary results are conditional on $N_{\text{dev}}=26$ and linear Ridge models; two 7B–8B backbones and greedy 200-item benchmarks were used; all §4 analyses are post-unsealing exploratory findings.

---

## 6. Conclusion & Bridge to Paper IV

We do not merge inference-free CPU auto-recommendation into `lora-repair` `main`, retaining `inspect_adapter` as a research diagnostic and keeping execution-based `diagnose` as the practical entry point. Across our research series—**Paper I** (repairing forgotten LoRAs), **Paper II** (multi-LoRA interference suppression), and **Paper III** (when to repair and what breaks)—our exploratory findings motivate a clear hypothesis-driven target for **Paper IV**: *if specialist collapse arises when specialist updates overlap with $\Sigma_{\text{gen}}$, how can we obtain or estimate specialist-protection information to remove interference while preserving acquired skills?*
