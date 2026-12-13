# Paper III Experimental Protocol (Locked Pre-Evaluation)

- **Base Commit**: `981a9f48f7dc84cdb4fc1da910606eefb7b3b8f3` (branch `research/paper3`)
- **Working Title**: *Predicting When to Repair Public LoRA Adapters Without Running the Base Model*
- **Cost Boundary at Decision Time**: CPU only, LoRA safetensors + `adapter_config.json`, precomputed `woodbury_v1` cache (SHA-256 verified), and lightweight JSON predictor. Strictly forbidden at prediction time: loading base LLM weights, GPU inference, network calls, training history, model cards, author/repo/task names, or measured scores. `base_model_id` is used ONLY for cache selection and stratified reporting.

## 0. Research Questions (Updated Post-Phase 0)
- **RQ1 (Primary)**: Can we identify *which* public LoRAs should be repaired vs kept untouched, purely on CPU without loading the base LLM? (Phase 0 showed `Binary {0, 0.5}` captures 95.9% of full 5-candidate Oracle utility: `+2.114` vs `+2.204`.)
- **RQ2 (Secondary)**: Does optimizing repair strength $\alpha \in \{0, 0.1, 0.5, 1, 3, 5\}$ provide additional utility beyond binary repair selection?
- **RQ3 (Added Value)**: Do base-model covariance features outperform weight-only SVD/norm predictors?

## 1. Ground-Truth Definitions (All Scores on 0–100 Scale, Diffs in pt)
- **Candidate grid**: $\alpha \in \{0, 0.1, 0.5, 1, 3, 5\}$ (all 6 candidates measured in Phase 2).
- **Mandatory Policy Comparisons**: `Always-Keep` ($\alpha=0$), `Dev-Best-Fixed` ($\alpha=0.1$ on full dev), `Backbone-Best-Fixed` (Llama: $\alpha=0.1$, Qwen: $\alpha=0.0$, locked from dev before unsealing; selected inside each training fold during dev CV), `Binary-0.5` ($\{0, 0.5\}$), `Binary-1.0` ($\{0, 1.0\}$), `Multi-Alpha` ($\{0, 0.1, 0.5, 1, 3, 5\}$), both `Margin` (90% OOF quantile, $g_{\text{low}}\ge 3, h_{\text{high}}\le 2$) and `Point` variants, 8 feature sets, execution-based `diagnose` (`MMLU[0:40]`), and `Oracle`.
- **Pre-Unsealing Primary Policy Selection Rule**: Among the 6 `Full-Cov` policies, select ONE primary policy strictly from `dev` 5-fold GroupKFold OOF predictions: highest `dev` OOF mean $U$ subject to `harmful_rate <= 0.10` and `recommend_rate >= 0.20` (if none satisfy both, highest `dev` OOF mean $U$). Selecting the best of 48 `(feature_set × policy)` conditions on `external_test` is strictly prohibited.
- **Auxiliary / Exploratory Metrics**: Oracle Gap Recovery $(U_{\text{pred}} - U_{\text{fixed}}) / (U_{\text{oracle}} - U_{\text{fixed}})$, per-backbone (`Llama` / `Qwen`) mean $U$ / harmful rate / recommend rate, $\Delta U$ vs `Backbone-Best-Fixed`, Spearman $\rho$ of $\hat{h}(0.5)$ vs $h(0.5)$, harmful-case PR-AUC at $\alpha=0.5$, mean $U$ when keeping top-20% predicted-risk series unrepaired, and worst-case loss reduction rate.
- **General score**: $G(\alpha) = \frac{1}{2}(\text{HotpotQA Token F1} + \text{MMLU Accuracy})$.
- **Specialist score**: $S(\alpha)$ on the adapter's native specialist benchmark.
- **Forgetting**: $F = G_{\text{base}} - G(0)$ (exploratory warning flag $F \ge 5\text{ pt}$, not claimed as universal).
- **General recovery**: $g(\alpha) = G(\alpha) - G(0)$.
- **Specialist harm**: $h(\alpha) = S(0) - S(\alpha)$ (negative if specialist improves).
- **Outcome classes**:
  - **Beneficial**: $g \ge 3$ and $h \le 2$
  - **Harmful**: $h > 2$ or $g < -2$
  - **Neutral**: otherwise
- **Primary Utility**:
  $$U(\alpha) = g(\alpha) - 2 \cdot \max(0, h(\alpha) - 2), \qquad U(0) = 0$$
- **Oracle & Regret** (evaluation only): $\text{Oracle}_i = \max_{\alpha} U_i(\alpha)$, $\text{Regret}_i(\hat{\alpha}) = \text{Oracle}_i - U_i(\hat{\alpha})$. Also report constrained max $g(\alpha)$ subject to $h(\alpha) \le 2$.
- **Sensitivity Grid**: tolerance $\in \{0, 2, 5\}\text{ pt}$, penalty $\in \{1, 2, 5\}$. Acquired gain retention $R_{\text{gain}}$ reported only for the subset with $S(0) - S_{\text{base}} \ge 5\text{ pt}$.

## 2. Grouping & Split Rules
- `group_id` links adapters sharing: (a) author + backbone, (b) training-run checkpoint prefixes/stems, (c) common lineage / `base_model_name_or_path` forks, OR (d) identical safetensors weight SHA-256 hash (via union-find connected components).
- Multiple adapters within a `group_id` are averaged equally so each independent series has total weight 1.
- All Phase 0 historical adapters (14 series) are strictly **development-only** and excluded from the held-out external test set.
- Target: $\ge 30$ independent series in `dev` and $\ge 30$ independent series in `external_test` ($\ge 10$ per backbone in `external_test`).
- `external_test` ground truth is **strictly sealed** in `results/paper3/external_sealed_gt.jsonl` until Phase 3 predictor training & prediction export are finalized and SHA-256 hashed.
- Development uses 5-fold `GroupKFold`; all scaling, Ridge $\lambda \in \{0.1, 1, 10, 100\}$, and safety margins are fit strictly inside training folds.

## 3. Acceptance / Decision Criteria (External Held-Out Series)
- **Adopt**:
  - Mean $\Delta U$ (Proposed − Dev-Best Fixed $\alpha$) $\ge +1.0\text{ pt}$
  - Series-level 10,000-resample Bootstrap 95% CI lower bound $> 0$
  - Overall harmful rate $\le 10\%$ (provisional operational threshold, locked pre-evaluation)
  - Repair recommendation rate $\ge 20\%$
  - Always report worst-case single-series loss and bottom-10% mean utility alongside mean $\Delta U$
  - Outperforms best weight-only baseline to claim covariance-cache added value.
- **Limited Adopt**: Binary $\{0, 0.5\}$ or $\{0, 1.0\}$ harmful-repair avoidance or $F$-ranking triage only.
- **Reject**: Fixed $\alpha$ or weight-only baseline suffices, near-100% abstention, or severe reversal on one backbone.
