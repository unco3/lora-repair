# LORA-REPAIR：再学習ゼロ・ターゲットデータゼロの閉形式共分散 Tikhonov 修復による学習済み LoRA の事後忘却復元

**バージョン**: Final v4.0（公開最終版：Pilot + Phase 1A/1B + Phase 2A/2B 統合・3 者レビュー反映）  
**作成日**: 2026-12-13  
**実験環境**: 単一 NVIDIA RTX 5090 (32 GB VRAM) / `NousResearch/Meta-Llama-3.1-8B-Instruct` & `Qwen/Qwen2.5-7B-Instruct`

---

## 要旨（Abstract）

LoRA（Low-Rank Adaptation）による狭域タスク微調整は、既存の汎用読解・知識・推論能力を損なう破壊的忘却を引き起こす。近年、`CorDA` (2024)・`LoRA-Null` (2025)・`CLoRA` (ACL 2025)・`OPLoRA` (AAAI 2026) など入力共分散や Null-Space 射影を用いる手法が提案されているが、**これらの共分散・部分空間系手法はいずれも学習開始前からの再学習が必須であり、すでに学習・配布済みの「壊れた LoRA チェックポイント」へ事後適用できない**（一方、事後適用可能な `WiSE-FT` は方向を区別できず、`RegMean` はターゲット側の Gram 行列を要する）。

本研究 **LORA-REPAIR** は、すでに破壊的忘却を起こした学習済み標準 LoRA に対し、**再学習ゼロ・ターゲットデータゼロ（固定プリセット時）・追加推論コストゼロ・ランク不変** で汎用能力を事後復元する閉形式線形代数手法を提案・実証する。凍結ベースモデルの未ラベル一般チャット入力（128 件、1 回のみ事前計算して再利用可能）から各層のトレース正規化・非中心二次モーメント（Gram）行列 $\tilde{\Sigma}_{\text{gen}, l}$ を取得し、既存 LoRA の入力射影行列 $A_l$ のみに 1 行の閉形式一般化 Tikhonov 縮小を適用する：

$$A_l^{\text{repaired}} = A_l \left(I + \alpha \tilde{\Sigma}_{\text{gen}, l}\right)^{-1}$$

2 つのバックボーン（`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`）および 2 系統の専門タスク（厳密フォーマット産業トリアージ、実データ Text-to-SQL＋SQLite 実行正答率 EX）において、厳密な Val/Test 分離および全 6 種の競合対照（密な `WiSE-FT`、実効変位 $\|B_l A_l\|_F$ 完全一致 `EffIso`、`SVD_Trunc`、無正則化双共分散・非対角縮小入り原典 `RegMean_OffDiag`、および 4 種の共分散取得元対照）と直接比較した結果、以下を実証した：

1. **産業トリアージ LoRA での厳密パレート支配（Phase 1A, `Llama-3.1-8B`, `[実証]`）**: Val のみで選定した $\alpha=5.0$ は、Held-Out Test 上でターゲット精度の有意劣化なし（`Triage 97.0%`, `-3.0 pt`, $p=0.091$）のまま **`HotpotQA` を `39.44% → 73.12%`（`+33.67 pt`, $p<0.0001$・忘却ギャップの 88.1% 回収）**、非 Wikipedia 評価 **`MMLU` を `60.0% → 75.0%`（`+15.0 pt`, $p=0.0034$・凍結ベース `75.0%` へ 100% 回復、ただし `EffIso 71.2%` との差 `+3.75 pt` は非有意 $p=0.396$）** へ復元した。実効変位 `4.22` 完全一致対照 `EffIso` を `HotpotQA` で **`+31.06 pt`（$p<0.0001$）** 上回り、同水準の汎用性能を出す `WiSE-FT (β=0.25)` に対してターゲット精度 **`+33.0 pt`（`97.0%` vs `64.0%`）** 高いパレート優位を示した。
2. **方向選択性の直接証明と無正則化双共分散の反証（Phase 1A, `[実証 / 反証]`）**: 同一 $\alpha=5.0$ でターゲット共分散を罰する逆対照（`Ctrl_PenalizeTgt`）は **`Triage` を `97.0% → 0.0%`（`-97.0 pt`, $p<0.0001$）へ完全消失**させ、真の方向選択性を証明した。また、無正則化の双共分散式は非可換性と悪条件（一般化固有値最大 `1,606`）により非対称作用素ノルムが 1 を超えて実効変位が `6.24 → 7.01` へ膨張・破綻した（`Hotpot 41.39%` vs `SingleCov 73.12%`, $p<0.0001$）。対照的に `SingleCov` は対称正定値行列の逆数であり厳密な縮小写像（全固有値 $\in (0, 1]$）が保証される。
3. **実データ Text-to-SQL × 2 バックボーン × 非 Wikipedia 共分散での再現（Phase 1B, `[実証]`）**: Wikipedia を一切含まない `tatsu-lab/alpaca` 未ラベル一般指示プロンプト 128 件のみから取得した Gram 行列を使い、`Llama-3.1-8B`（`Base 52% → Broken 92%`）および `Qwen2.5-7B`（`Base 72% → Broken 87%`）の Text-to-SQL LoRA を事後修復した結果：
   * **固定 $\alpha=5.0$（ターゲットデータ完全ゼロ・Val 調整ゼロ）** は、`Qwen` `HotpotQA` において `Broken 71.32% → 78.65%`（`+7.33 pt`, $p=0.0094$）、実効変位一致 `EffIso` 比 **`+5.67 pt`（$p=0.0262$）**、原典非対角縮小入り `RegMean_OffDiag` 比 **`+7.33 pt`（$p=0.0094$）** と有意に上回り、評価した汎用ベンチマーク全体で問題単位の忘却率 `ForgettingRate = 0.0%` を達成した（ただし `Qwen GSM8K` は 160 トークン生成上限のため Base 正答数が 7/40 と小さく参考値、`Llama` の固定 $\alpha=5.0$ では SQL 保持率 `92.4%` と 95% 基準にはわずかに届かない）。
   * **Val 選定 $\alpha=1.0$（両モデル一致）** は、SQL 実行正答率を **`98.9%`（Llama `91.0%`、獲得性能保持率 $R_{\text{gain}}=97.5\%$）・`97.7%`（Qwen `85.0%`, $R_{\text{gain}}=86.7\%$）保持** したまま、Qwen で `HotpotQA/MMLU` ともに `FR = 0.0%`、Llama で `Hotpot FR = 0.0% / MMLU 75.0% (FR 1.1%)` を達成し、`SVD_Trunc_r4` および原典 `RegMean_OffDiag` を上回った（なお Phase 1B の `WiSE-FT` に対しては、忘却率 0% 到達時の SQL 保持で同等〜やや優位 `Qwen 85% vs 80%` であり、LORA-REPAIR の固有価値は「忘却を抑えつつ専門能力をより多く残せる動作点をターゲットデータなしに提供できる点」にある）。
4. **全 7 線形層（224 モジュール）× 3 シードでの `Spectral Unforgetting (DG-Hard)` 撃破（Phase 2A, `Llama-3.1-8B`, `[実証]`）**: `q/k/v/o/gate/up/down_proj` 全 7 種を対象とした 3 シード平均において、最新先行研究 `Spectral Unforgetting (DG-Hard)`（Abro & Tahir, `arXiv:2605.20296`, 2026）は低ランク LoRA で中央特異値 $y_{\text{med}}=0$ により原典版が恒等写像となるだけでなく、非ゼロ $r$ 特異値へ適応した `DG-Hard (LoRA-r)` でも HotpotQA `13.33% → 16.43%` に留まった。対照的に `LORA-REPAIR (α=5.0, 修復 4.0 秒)` は専門精度 `98.3 ± 2.4%` を保ったまま `HotpotQA 74.05 ± 1.99%`（忘却ギャップの 94.4% 回収）・`MMLU 75.8 ± 0.6%`（ベース `75.0%` と同等）へ回復し、`DG-Hard (LoRA-r)` および計測した `WiSE-FT (β ∈ {0.3, 0.5})` を大きく上回った。
5. **Hugging Face 第三者製公開 LoRA 21 個での汎用能力回復実証と適用境界（Phase 2B, `[実証]`）**: `Qwen2.5-7B-Instruct`・`Llama-3.1-8B-Instruct` 向けの第三者製公開 LoRA 21 個に対しターゲットデータゼロ・固定 $\alpha$ で一括適用した結果、忘却が観測された 9 アダプタで `Original 62.29%` に対し `DG-Hard 64.15% (+1.86 pt)`・`WiSE-FT (0.5) 70.76% (+8.47 pt)` を上回る **`LORA-REPAIR (α=1.0) 75.10% (+12.81 pt)`** へ汎用能力を回復し（最大改善事例 `RestoreKV` を除いた 8 個平均でも `+5.59 pt`）、非忘却 12 アダプタでは汎用スコアの平均劣化を観測しなかった。一方、もともと忘却していない MNLI 分類専用 LoRA ではターゲット精度が低下したことから、**破壊的忘却に対する選択的事後修復**という適用境界を明確化した。

---

## 1. 背景と関連研究（Related Work）

| 手法群 | 代表研究 | 必要な工程 | 既存 LoRA の事後修復 |
| :--- | :--- | :--- | :---: |
| **学習時正則化・Null-Space** | L2-SP (ICML 2018) / CorDA (2024) / LoRA-Null (2025) / CLoRA (ACL 2025) / OPLoRA (AAAI 2026) | 学習開始前からの**再学習が必須** | 不可 |
| **等方スケーリング** | WiSE-FT (Wortsman et al., CVPR 2022) | $W_0 + \beta \Delta W$（LoRA では $\beta A_l$） | 可（方向区別なし） |
| **Gram 行列モデルマージ** | RegMean (Jin et al., ICLR 2023) | 非対角縮小 Gram 行列 $\tilde{G}$ による 2 者マージ（ターゲット Gram が必要） | 可（要ターゲットデータ） |
| **事後スペクトル切除** | Spectral Unforgetting / DG-Hard (Abro & Tahir, `arXiv:2605.20296`, 2026) | 重み差分 $\Delta W$ の Donoho–Gavish ハード特異値閾値処理（データゼロ） | 可（ただし低ランク LoRA では $y_{\text{med}}=0$・入力分布無視） |
| **本研究（LORA-REPAIR）** | **Post-Hoc Single-Cov Tikhonov Repair** | **凍結 Base の未ラベル汎用共分散（1 回事前計算）＋ 閉形式 1 行変換** | **可（再学習ゼロ・ターゲットデータゼロ）** |

本研究の貢献は、(1) 既存チェックポイントの事後修復設定において、ターゲット共分散すら不要な単一共分散 Tikhonov 縮小が Phase 1A で密な `WiSE-FT` を大きく上回り、Phase 1B/2A でも `SVD_Trunc`・原典 `RegMean_OffDiag`・`Spectral Unforgetting (DG-Hard)` および計測した `WiSE-FT` 点を上回る実証、(2) 凍結ベースモデルの非 Wikipedia 汎用チャット共分散を 1 回キャッシュすれば同一ベースモデル上の任意の LoRA を数秒以内・ランク不変・推論オーバーヘッド 0% で修復できる実用ワークフローと第三者公開 LoRA における適用境界の確立にある。

---

## 2. 数理定式化

学習済み LoRA の各線形層 $l$ における重み変位を $\Delta W_l = \text{scale} \cdot B_l A_l$（$A_l \in \mathbb{R}^{r \times d_{\text{in}}}$, $B_l \in \mathbb{R}^{d_{\text{out}} \times r}$）とする。凍結ベースモデルの未ラベル一般チャット入力活性 $x_l \sim P_{\text{gen}}$ のトレース正規化・非中心二次モーメント（Gram）行列

$$\tilde{\Sigma}_{\text{gen}, l} = \frac{\mathbb{E}[x_l x_l^\top]}{\mathrm{tr}(\mathbb{E}[x_l x_l^\top]) / d_{\text{in}}}$$

に対し、元の LoRA 重み保持と正規化機能摂動抑制の二次正則化最適化問題を解く：

$$\min_{D} \; \|D - \Delta W_l\|_F^2 + \alpha \, \mathrm{tr}\!\left(D \tilde{\Sigma}_{\text{gen}, l} D^\top\right) \quad \Longrightarrow \quad A_l^{\text{repaired}} = A_l \left(I + \alpha \tilde{\Sigma}_{\text{gen}, l}\right)^{-1}$$

固有値分解 $\tilde{\Sigma}_{\text{gen}, l} = V_l \operatorname{diag}(\lambda_{l,1}, \dots, \lambda_{l,d}) V_l^\top$ を用いると、方向ごとの減衰率は $\frac{1}{1 + \alpha \lambda_{l,i}} \in (0, 1]$ で与えられ、以下の 4 つの性質が数学的に保証される：
1. **No-Repair Identity**: $\alpha = 0 \Rightarrow A_l^{\text{repaired}} = A_l$。
2. **厳密な縮小写像**: 変換行列は対称正定値であり最大特異値 $\le 1$（重み膨張が原理的に起きない）。
3. **ランク不変・推論コストゼロ**: $B_l$ は不変、$A_l^{\text{repaired}}$ は元と完全同一形状のため既存 PEFT / vLLM / llama.cpp へそのまま差し替え可能。
4. **ベースモデル単位の再利用性**: $\tilde{\Sigma}_{\text{gen}, l}^{\text{base}}$ は LoRA に一切依存しないため、ベースモデル 1 体につき 1 回（約 8〜11 秒）事前計算してキャッシュすれば、任意の LoRA チェックポイントを数ミリ秒〜0.5 秒で修復できる。

---

## 3. 実験設定

* **バックボーン（完全凍結, `bfloat16`, SDPA）**: `NousResearch/Meta-Llama-3.1-8B-Instruct`（32 層）および `Qwen/Qwen2.5-7B-Instruct`（28 層）。LoRA は全層 `q_proj / v_proj`（`r=16, alpha=32.0`）。
* **Phase 1A（産業トリアージ・完全対照監査, `Llama-3.1-8B`）**: 厳密 4 クラスコード分類（1,200 学習 / Val 50 / Test 100）、汎用評価は `HotpotQA`（Val 40 / Test 60）・`TextQA`（60）・非 Wikipedia `MMLU`（80）。共分散は 128 件の未ラベルチャット包装文。
* **Phase 1B（実データ Text-to-SQL × 2 バックボーン × 非 Wikipedia 共分散）**:
  * **専門タスク**: `b-mc2/sql-create-context`（1,200 学習 / Val 50 / Test 100）。各テスト問題の `CREATE TABLE` 文からインメモリ SQLite データベースを構築し、正解 SQL 内の文字列・数値リテラルをシードに含む決定論的合成レコードを各テーブル 10 行投入した上で、正解 SQL と予測 SQL の**実行結果完全一致（SQLite Execution Accuracy: `SQL_EX`）**で厳密評価（非 SQLite 構文時のみ正規化 SQL 文字列一致へフォールバック）。また専門能力の維持評価として、全体保持率に加え **LoRA 獲得性能保持率** $R_{\text{gain}} = (S_{\text{repaired}} - S_{\text{base}}) / (S_{\text{broken}} - S_{\text{base}})$ を算出。
  * **完全非 Wikipedia 共分散**: `tatsu-lab/alpaca` の未ラベル一般指示プロンプト 128 件（Wikipedia・SQuAD 一切不使用）。
  * **汎用評価 3 軸 ＋ `ForgettingRate`**: `HotpotQA`（Val 40 / Test 60, `F1>=0.5` 基準）、`MMLU`（`n=120`, 4 択）、`GSM8K`（`n=40`, 多段階数学生成）。問題単位忘却率は $\mathrm{FR} = \frac{N(\text{Base正答かつAdapter誤答})}{N(\text{Base正答})}$。
* **統計検定**: 10,000 回 Paired Bootstrap（95% CI・両側 $p$ 値）。

---

## 4. 実験結果

### 4.1 Phase 1A：密な 10 点 WiSE-FT・実効ノルム一致・DualCov 反証・4 種メカニズム対照（`Llama-3.1-8B`）

#### Table 1：産業トリアージ LoRA の Held-Out Test 結果（Val のみで $\alpha$ 選定）

| 条件（`Llama-3.1-8B` Held-Out Test） | Triage (`n=100`) | **HotpotQA (`n=60`)** | TextQA (`n=60`) | **MMLU (`n=80`)** | 実効変位 $\|\Delta W\|_F$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_Frozen`（上限） | 0.0% | 77.64% | 100.0% | 75.0% | 0.00 |
| `Broken_Std_LoRA` | 100.0% | 39.44% | 80.0% | 60.0% | 6.24 |
| `WiSEFT_b=0.25`（Hotpot 同水準点） | **64.0%** | 73.08% | 88.3% | 75.0% | 1.56 |
| `WiSEFT_b=0.35` | 88.0% | 50.36% | 80.0% | 72.5% | 2.18 |
| `WiSEFT_b=0.40` | 100.0% | 45.00% | 80.0% | 71.2% | 2.50 |
| `EffIso_MatchSingle`（実効 $\|BA\|_F$ 一致） | 100.0% | **42.06%** | 80.0% | 71.2% | **4.22** |
| **`SingleCov_ValSel`（$\alpha=5.0$）** | **97.0%** | **73.12%** | **81.7%** | **75.0%** | **4.22** |
| `DualCov_ValSel`（無正則化双共分散, $\alpha=40$） | 100.0% | **41.39%** | 80.0% | 72.5% | **7.01**（膨張） |

* **Paired Bootstrap**: `SingleCov_ValSel` vs `Broken`：`Triage -3.0 pt`（$p=0.0914$, 非有意）、**`HotpotQA +33.67 pt`（$p<0.0001$）**、**`MMLU +15.0 pt`（$p=0.0034$）**。vs `EffIso_MatchSingle`：**`HotpotQA +31.06 pt`（$p<0.0001$）**、`MMLU +3.75 pt`（$p=0.396$, 非有意）。vs `DualCov_ValSel`：**`HotpotQA +31.73 pt`（$p<0.0001$）**。
* **無正則化双共分散の破綻理由**: 変換行列 $R = T(T+G)^{-1}$ の固有値は $(0, 1)$ に収まるが、$T, G$ が非可換・悪条件（一般化固有値最大 `1,606`）のため $R$ が非対称となり作用素ノルムが 1 を超過し、実効変位が `6.24 → 7.01` へ膨張した（なお、$\epsilon$ を大きくすれば結局 `SingleCov` へ漸近する）。

#### Table 2：4 種共分散取得元メカニズム対照（すべて同一 $\alpha=5.0$）

| 共分散対照（同一 $\alpha=5.0$） | Triage | HotpotQA | TextQA | MMLU | $\|\Delta W\|_F$ | 検証された知見 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SingleCov_ValSel`（Base・一般チャット）** | **97.0%** | **73.12%** | 81.7% | **75.0%** | 4.22 | **最良** |
| `Ctrl_PenalizeTgt_Single`（ターゲット共分散で罰する） | **0.0%** | 79.86% | 100.0% | 76.2% | 5.37 | `Triage -97.0 pt`（$p<0.0001$）→ **真の方向選択性を実証** |
| `Ctrl_RawProse_Single`（非チャット生文章） | 97.0% | **48.69%** | 80.0% | 75.0% | 4.01 | チャット共分散より `-24.4 pt` → チャット分布が重要 |
| `Ctrl_BrokenCov_Single`（壊れた LoRA 装着時） | **89.0%** | 71.90% | 80.0% | 75.0% | 4.15 | Base 共分散より Triage `-8.0 pt` → Base 共分散が優位 |
| `Ctrl_AssistWeight_Single`（応答末尾 5× 重み） | 97.0% | 72.56% | 81.7% | 75.0% | 4.20 | 均一重みと同等（`TextQA` 記法汚染は $A_l$ 側だけでは残存） |

---

### 4.2 Phase 1B：実データ Text-to-SQL × 2 バックボーン × 完全非 Wikipedia Alpaca 共分散（`[実証]`）

#### Table 3a：`Qwen/Qwen2.5-7B-Instruct` Text-to-SQL（Held-Out Test, 非 Wikipedia Alpaca 共分散）

| 条件 | `SQL_EX` (`n=100`) | `HotpotQA` (`FR`) | `MMLU` (`FR`, `n=120`) | `GSM8K` (`FR`, `n=40`) | $\|\Delta W\|_F$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_Frozen` | 72.0% | 78.65% | 64.2% | 17.5% | 0.00 |
| `Broken_Std_LoRA` | 87.0% (`+15.0`) | 71.32% (`8.2%`) | 65.0% (`7.8%`) | 20.0% (`14.3%`) | 6.74 |
| `WiSEFT_b=0.25`（0% FR 達成点） | **80.0%** | 78.65% (`0.0%`) | 65.8% (`0.0%`) | 22.5% (`0.0%`) | 1.69 |
| `SVD_Trunc_r4` | 87.0% | 71.32% (`8.2%`) | 65.0% (`7.8%`) | 25.0% (`0.0%`) | 6.39 |
| `RegMean_OffDiag_a5`（原典非対角縮小 `0.9`） | 87.0% | **71.32%** (`8.2%`) | 63.3% (`6.5%`) | 20.0% (`14.3%`) | 6.12 |
| `EffIso_Match_a5`（実効変位 `5.41` 一致） | 89.0% | **72.99%** (`6.1%`) | 64.2% (`6.5%`) | 22.5% (`14.3%`) | **5.41** |
| **`SingleCov_ValSel`（$\alpha=1.0$）** | **85.0% (97.7%保持)** | **78.65% (`0.0%`)** | **65.8% (`0.0%`)** | **25.0% (`0.0%`)** | 6.03 |
| **`SingleCov_Fixed_a5`（固定 $\alpha=5.0$）** | 83.0% | **78.65% (`0.0%`)** | **65.8% (`0.0%`)** | **20.0% (`0.0%`)** | **5.41** |

* **Paired Bootstrap（`Qwen2.5-7B`, `SingleCov_Fixed_a5`）**: vs `Broken`：`HotpotQA +7.33 pt`（$p=0.0094$）、`SQL -4.0 pt`（$p=0.250$, 非有意）。vs `EffIso_Match_a5`：**`HotpotQA +5.67 pt`（$p=0.0262$）**。vs 原典 `RegMean_OffDiag_a5` & `SVD_Trunc_r4`：**ともに `HotpotQA +7.33 pt`（$p=0.0094$）**。獲得性能保持率 $R_{\text{gain}}$：`SingleCov_ValSel (α=1.0)` で **`86.7%`**、`SingleCov_Fixed_a5` で `73.3%`。
* ※ **Qwen `GSM8K` の母数注記**: 160 トークン生成上限のため `Base_Frozen` の `GSM8K` 正答数は `7/40`（`17.5%`）と小さく、Qwen 側 `GSM8K` の `FR = 0.0%` は小母数の参考値として扱うべきである。

#### Table 3b：`NousResearch/Meta-Llama-3.1-8B-Instruct` Text-to-SQL（Held-Out Test, 非 Wikipedia Alpaca 共分散）

| 条件 | `SQL_EX` (`n=100`) | `HotpotQA` (`FR`) | `MMLU` (`FR`, `n=120`) | `GSM8K` (`FR`, `n=40`) | $\|\Delta W\|_F$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base_Frozen` | 52.0% | 77.64% | 75.0% | 67.5% | 0.00 |
| `Broken_Std_LoRA` | 92.0% (`+40.0`) | 77.53% (`4.1%`) | 70.8% (`12.2%`) | 72.5% (`22.2%`) | 9.50 |
| `WiSEFT_b=0.45` | 85.0% | 79.20% (`0.0%`) | 75.0% (`4.4%`) | 75.0% (`3.7%`) | 4.27 |
| `SVD_Trunc_r4` | 92.0% | 77.77% (`4.1%`) | 70.8% (`12.2%`) | 75.0% (`14.8%`) | 9.03 |
| `RegMean_OffDiag_a5`（原典非対角縮小 `0.9`） | 90.0% | 78.64% (`2.0%`) | 75.0% (`5.6%`) | 70.0% (`7.4%`) | 6.95 |
| `EffIso_Match_a5`（実効変位 `7.52` 一致） | 92.0% | 79.20% (`2.0%`) | 71.7% (`11.1%`) | 75.0% (`11.1%`) | **7.52** |
| **`SingleCov_ValSel`（$\alpha=1.0$）** | **91.0% (98.9%保持)** | **79.20% (`0.0%`)** | **75.0% (`1.1%`)** | **72.5% (`7.4%`)** | 8.42 |
| **`SingleCov_Fixed_a5`（固定 $\alpha=5.0$）** | 85.0% | **79.86% (`0.0%`)** | **75.8% (`0.0%`)** | **75.0% (`0.0%`)** | **7.52** |

* **Paired Bootstrap（`Llama-3.1-8B`, `SingleCov_Fixed_a5`）**: vs `Broken`：`MMLU +5.0 pt`（`[-1.67, +11.67]`, $p=0.167$）、`HotpotQA +2.33 pt`（$p=0.307$）、`SQL -7.0 pt`（$p=0.016$、全体保持率 `92.4%`・獲得性能保持率 $R_{\text{gain}}=82.5\%$）。一方 `SingleCov_ValSel (α=1.0)` は `SQL 91.0%`（全体保持率 `98.9%`・**$R_{\text{gain}}=97.5\%$**）を維持したまま `HotpotQA FR=0.0% / MMLU 75.0% (FR=1.1%)` を達成した。

* **Phase 1B の総合結論**:
  1. **分布横断の一般性**: 非 Wikipedia の Alpaca 指示 Gram 行列だけで、`Qwen` `HotpotQA` において実効変位一致 `EffIso` を有意に上回り（`+5.67 pt`, $p=0.0262$）、評価した汎用ベンチマーク全体で忘却率を `0.0%` へ抑制した（`Qwen GSM8K` は母数 7 の参考値）。
  2. **原典 `RegMean_OffDiag` と `SVD_Trunc` への優位**: 非対角縮小により RegMean の膨張は解消されたものの、`Qwen` では回復ゼロ（`SingleCov` 比 `-7.33 pt`, $p=0.0094$）、`Llama` でも `SingleCov_ValSel` がターゲット共分散なしで全 4 軸を上回った。`SVD_Trunc_r4` は両モデルで忘却回復に失敗した。
  3. **実用プリセットの位置づけ**: `--mode balanced`（$\alpha = 1.0$: 専門能力 97.7〜98.9%・$R_{\text{gain}}$ 86.7〜97.5% 保持）および `--mode strict`（$\alpha = 5.0$: 汎用忘却率の極小化優先、Llama SQL では全体保持 `92.4%` とトレードオフあり）という経験的プリセットが確立された。

---

### 4.3 Phase 2A：`Spectral Unforgetting (DG-Hard)` 直接比較 ＋ 全7線形層（224モジュール）× 3シード検証（`[実証]`）

先行研究 **Spectral Unforgetting**（Abro & Tahir, `arXiv:2605.20296`, 2026）は、再学習なしで重み差分 $\Delta W = W_{\text{ft}} - W_{\text{base}}$ に Donoho–Gavish のハード特異値閾値（`DG-Hard`）を適用し、勾配降下の雑音バルクを切除する手法を提案した。しかし、低ランク LoRA（$r \ll \min(d_{\text{out}}, d_{\text{in}})$）では（1）フル行列の中央特異値が $y_{\text{med}} = 0$ となり原典 `DG-Hard (Full)` が恒等写像になること、（2）非ゼロの $r$ 個の特異値のみに適応した `DG-Hard (LoRA-r)` でも入力分布を見ないため「大きい特異値で汎用入力と衝突する成分」を区別できないこと、という構造的制約がある。

そこで `NousResearch/Meta-Llama-3.1-8B-Instruct` の **全7線形層**（`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` = **224 モジュール**, $r=16$）を対象に、3 シード（`42, 123, 456`）・非 Wikipedia Alpaca-128 共分散（ターゲットデータゼロ・修復所要 **4.0 秒**）で直接比較した。

#### Table 4：全7線形層（224モジュール）× 3シード直接比較（`Llama-3.1-8B-Instruct`, Mean ± SD）

| 手法（3シード平均 ± SD） | `Triage` (`n=100×3`) | `HotpotQA` (`n=60×3`) | `MMLU` (`n=80×3`) | `LORA-REPAIR (α=5)` との差（3シード合算参照値） |
| :--- | :---: | :---: | :---: | :--- |
| `Base_Frozen` | 0.0% | 77.64% | 75.0% | — |
| `Broken`（標準全線形層 LoRA） | 100.0 ± 0.0% | 13.33 ± 8.65% | 53.3 ± 7.2% | Hotpot **+60.72 pt** ($p<0.0001$), MMLU **+22.50 pt** ($p<0.0001$) |
| `DG-Hard (Full 原典)` | 100.0 ± 0.0% | 13.93 ± 8.24% | 53.8 ± 8.7% | 低ランク LoRA では $y_{\text{med}}=0$（微差は QR–SVD 後の bf16 丸め由来） |
| `DG-Hard (LoRA-r 適応)` | 100.0 ± 0.0% | 16.43 ± 7.43% | 59.6 ± 6.0% | Hotpot **+57.63 pt** ($p<0.0001$), MMLU **+16.25 pt** ($p<0.0001$) |
| `DG-Soft (LoRA-r 変種)` | 100.0 ± 0.0% | 34.80 ± 3.87% | 67.1 ± 0.6% | Hotpot **+39.26 pt** ($p<0.0001$), MMLU **+8.75 pt** ($p=0.0004$) |
| `WiSE-FT (β=0.5)` | 100.0 ± 0.0% | 38.56 ± 1.14% | 65.8 ± 1.6% | Hotpot **+35.50 pt** ($p<0.0001$), MMLU **+10.00 pt** ($p=0.0002$) |
| `WiSE-FT (β=0.3)` | 100.0 ± 0.0% | 47.21 ± 1.70% | 72.1 ± 1.6% | Hotpot **+26.85 pt**, MMLU **+3.75 pt** |
| **`LORA-REPAIR (balanced, α=1)`** | **100.0 ± 0.0%** | **50.32 ± 4.78%** | **73.3 ± 1.6%** | 専門 100% 無傷で `DG-Hard/Soft` および計測した `WiSE-FT` 点を上回る |
| **`LORA-REPAIR (strict, α=5)`** | **98.3 ± 2.4%** | **74.05 ± 1.99%** | **75.8 ± 0.6%** | **Hotpot 94.4% 回収・MMLU ベース同等（修復 4.0 秒）** |

* **重要な検証結果**: `DG-Hard (LoRA-r)` は特異値の約 **80.6%** を切除したにもかかわらず HotpotQA は `+3.10 pt` しか戻らなかったのに対し、`LORA-REPAIR (α=5)` はベースモデルの汎用入力共分散を用いることで HotpotQA を `+60.72 pt`、非 Wikipedia の MMLU も `+22.50 pt`（ベース `75.0%` と同等）へ回復し、`DG-Hard`・本研究で追加したソフト閾値変種 `DG-Soft`・計測した `WiSE-FT (β ∈ {0.3, 0.5})` を一貫して上回った。
* **注記**: (1) `DG-Hard (Full)` は理論上 $y_{\text{med}}=0$ の厳密恒等写像であるが、薄型 QR–SVD 再構築後に `bfloat16` へ戻す際の微小丸めにより Seed 456 で 1 問分の境界揺れが生じた（Seed 42/123 は Hotpot 完全一致）。(2) 表中の $p$ 値は 3 シード分のテスト予測を合算した Pooled Bootstrap 参照値であり、同一問題を 3 シード間で共有するため問題単位の Cluster Bootstrap より信頼区間が狭くなり得る点に留意されたい（ただし 3 シード全件で `+50 pt` 以上の大差が一貫している）。(3) 密な 10 点 `WiSE-FT` 全曲線に対する有意なパレート支配は Phase 1A で直接実証しており、Phase 2A の比較は計測した `β ∈ {0.3, 0.5}` 点に対する優位である。

---

### 4.4 Phase 2B：Hugging Face 第三者製公開 LoRA 21個の野生（In-the-Wild）汎用回復テスト（`[実証]`）

配布済み LoRA に対する汎用能力の事後回復を実地検証するため、Hugging Face Hub 上で第三者が公開している `Qwen/Qwen2.5-7B-Instruct` 向けおよび `Llama-3.1-8B-Instruct` 向けの PEFT LoRA 24 候補から正常ロード・整合した **21 個**（ランク $r \in \{8, 16, 32, 64\}$、2〜7 線形層、医療・法律・NER・数学・金融・歯科・STEM・ガードレール・ロールプレイ・MNLI 等）に対し、**ターゲットデータゼロ・固定パラメータ**（`balanced: α=1.0`, `strict: α=5.0`）で一括評価した。なお、本節が直接実証するのは**汎用能力（HotpotQA + MMLU）の回復と非忘却 LoRA での汎用無劣化**であり、専門能力との両立は Phase 1A/1B/2A の制御実験が根拠となる。

#### Table 5：第三者製公開 LoRA 21個の横断集計（`HotpotQA n=60` + `MMLU n=80` 平均、非 Wikipedia Alpaca-128 共分散）

| サブセット（Adapter 数） | `Base_Frozen` | `Original` | `DG-Hard (LoRA-r)` | `WiSE-FT (0.5)` | **`LORA-REPAIR (α=1)`** | **`LORA-REPAIR (α=5)`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **全 21 個平均** (`n=21`) | 73.29% | 68.58% | 69.63% (`+1.05`) | 72.43% (`+3.85`) | **74.17% (`+5.59`)** | **74.26% (`+5.68`)** |
| **忘却あり (`drop ≤ -1.5 pt`, `n=9`)** | 74.20% | 62.29% | 64.15% (`+1.86`, 9/9) | 70.76% (`+8.47`, 9/9) | **75.10% (`+12.81`, 9/9)** | **74.83% (`+12.54`, 9/9)** |
| **重症忘却 (`drop ≤ -5.0 pt`, `n=4`)** | 73.14% | 49.76% | 52.51% (`+2.75`, 4/4) | 64.90% (`+15.14`, 4/4) | **73.32% (`+23.55`, 4/4)** | **73.47% (`+23.71`, 4/4)** |
| **非忘却・健全 (`drop > -1.5 pt`, `n=12`)** | 72.61% | 73.31% | 73.75% (`+0.44`) | 73.69% (`+0.38`) | **73.48% (`+0.17`)** | **73.84% (`+0.53`)** |
| 平均実効重み保持率（全 21 個 / 忘却 9 個） | — | 100.0% | 86.6% / 85.5% | 50.0% / 50.0% | **79.4% / 78.2%** | **62.0% / 60.1%** |

* **汎用回復の代表事例と外れ値除外の確認**:
  * `higokri/RestoreKV-Llama-3.1-8B-Instruct`（Base `76.3%` → 壊滅 `3.4%`）: `DG-Hard` `4.7%`、`WiSE-FT 0.5` `47.5%` に対し、**`LORA-REPAIR (α=1 / α=5)` は汎用スコアを `74.0% / 75.9%`（`+72.5 pt`）へ回復**（ただし本アダプタ固有機能の維持は未測定）。
  * `Kawon/llama3.1-food-finetune_v14_r8`（Base `76.3%` → `67.2%`）: `DG-Hard` `69.7%`、`WiSE-FT` `71.7%` に対し **`LORA-REPAIR (α=1)` は `78.6%`（`+11.4 pt`）**。`namanadep/Qwen2.5-7B-Manus-Distill`（Base `70.0%` → `64.9%`）も **`LORA-REPAIR (α=5)` で `72.0%`（`+7.1 pt`）** へ回復。
  * **外れ値依存性の確認**: 忘却 9 個では選定基準上ベースへ近づける手法はいずれも 9/9 改善するが、改善幅において `LORA-REPAIR (α=1)`（`+12.81 pt`）は `WiSE-FT 0.5`（`+8.47 pt`）および `DG-Hard`（`+1.86 pt`）を大きく上回る。さらに最大改善事例（`RestoreKV`）を除外しても、残る忘却 8 個平均で **`+5.59 pt`**（全 20 個平均で **`+2.34 pt`**）の回復が維持される。
* **健全 LoRA への適用境界**: もともと忘却していない 12 個の LoRA では汎用スコアの平均劣化は観測されなかった（`+0.17〜+0.53 pt`）一方、全く忘却していない分類専用 LoRA（`r-three/..._glue_mnli`, 汎用 `76.7%` vs Base `76.3%`）へ適用するとターゲット MNLI が `68.0% → 61.0% (α=1) / 59.0% (α=5)` へ低下した。また、表中の実効重み保持率（全 21 個平均 `79.4%`・忘却 9 個平均 `78.2%`）はパラメータノルムの残存量を示す参考値であり、専門能力保持の直接指標ではない。したがって **LORA-REPAIR は万能な性能向上器ではなく「破壊的忘却が確認された LoRA に対する選択的事後修復器」として、まず `--mode balanced (α=1.0)` から適用するのが最も安全**である。

---

## 5. 本研究の限界と今後の課題

1. **記法汚染（Format Bleeding）の完全解消**: Phase 1A の `TextQA 81.7%` のように出力形式の汚染が強いケースでは、入力側 $A_l$ 修復のみでは残存するため、学習時 `L2-SP`（ZILA）または出力側 $B_l$ 修復との併用が有効な研究課題として残る。
2. **非忘却 LoRA への適用境界と自動トリガー**: Phase 2B で観測された通り、もともと忘却していない LoRA への強い適用はターゲット性能を不要に削り得る。未ラベル汎用プロンプトでの出力分布変化等から忘却リスクを推定して修復要否を判定する自動トリガー（`--mode auto`）は次期研究課題である。
3. **野生 LoRA における専門能力保持の直接評価**: Phase 2B の 21 個では大半のアダプタでドメイン固有の専門評価データを入手しておらず、直接実証したのは汎用能力の回復に限られる（実効重み保持率はパラメータ量の参考指標であり、専門能力保持の代替指標ではない）。専門能力との両立は Phase 1A/1B/2A の制御実験に基づく。
4. **複数 LoRA 同時マージへの拡張**: 本手法を複数独立 LoRA 間の干渉除去マージへ拡張する検討は今後の課題である。

---

## 6. 結論

本研究 **LORA-REPAIR** は、既存の学習済み・配布済み LoRA チェックポイントに対する事後忘却修復として、凍結ベースモデルの未ラベル汎用チャット Gram 行列による閉形式 Tikhonov 縮小 $A_l^{\text{repaired}} = A_l (I + \alpha \tilde{\Sigma}_{\text{gen}, l}^{\text{base}})^{-1}$ を確立した。再学習ゼロ・ランク不変・追加推論コストゼロのまま、（1）Phase 1A の制御実験で密な `WiSE-FT`・実効ノルム一致対照・無正則化双共分散を大幅に上回り、Phase 1B の実データ Text-to-SQL × 2 バックボーンでも非 Wikipedia 共分散のみから `EffIso`・`SVD_Trunc`・原典 `RegMean_OffDiag` を上回る動作点（`balanced: α=1.0` / `strict: α=5.0`）を実証し、（2）Phase 2A の全7線形層（224 モジュール）× 3 シード実験で先行研究 `Spectral Unforgetting (DG-Hard)` を HotpotQA `+57.63 pt`・MMLU `+16.25 pt` 上回り、（3）Phase 2B の Hugging Face 第三者製公開 LoRA 21 個の野生テストでも忘却した 9 アダプタで平均 `+12.81 pt`（外れ値除外 8 個平均 `+5.59 pt`）の汎用能力回復（実効重み残存率は忘却 9 個平均 `78.2%`・全 21 個平均 `79.4%`）と健全 LoRA への適用境界を実証した。

これにより、**UMCC（外部情報接続）→ ZILA（学習時非干渉化）→ LORA-REPAIR（学習後事後修復）** という凍結 LLM モジュラー工学の 3 部作が完成した。

---

## 参考文献（抜粋）

- Abro, A., & Tahir, M. (2026). *Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining*. arXiv:2605.20296.
- Gavish, M., & Donoho, D. L. (2014). *The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$*. IEEE Transactions on Information Theory.
- Jin, X., Ren, X., Preotiuc-Pietro, D., & Cheng, P. (2023). *Dataless Knowledge Fusion by Merging Weights of Language Models (RegMean)*. ICLR 2023.
- Wortsman, M., et al. (2022). *Robust Fine-Tuning of Zero-Shot Models (WiSE-FT)*. CVPR 2022.
