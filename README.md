# `lora-repair`

**すでに学習済み・配布済みの LoRA（PEFT）チェックポイントが起こす破壊的忘却を、再学習ゼロ・ターゲットデータゼロ・追加推論コストゼロで事後修復する CLI / Python ライブラリ**および研究論文リポジトリです。

- **研究論文（全文）**: [paper/LORA_REPAIR_Paper.md](./paper/LORA_REPAIR_Paper.md)
- **関連リポジトリ（UMCC / ZILA）**: [`unco3/umcc-kit`](https://github.com/unco3/umcc-kit)

---

## 解決する課題と手法

LoRA で専門タスク（Text-to-SQL、厳密フォーマット分類など）を微調整すると、ベース LLM が持っていた汎用 QA・知識（MMLU）・数学推論（GSM8K）が劣化します。既存の共分散・Null-Space 手法（CorDA / LoRA-Null / OPLoRA 等）はすべて**学習前からの再学習**が必須ですが、`lora-repair` はすでに手元にある壊れた LoRA の入力射影行列 $A_l$ のみを閉形式で書き換えます：

$$A_l^{\text{repaired}} = A_l \left(I + \alpha \tilde{\Sigma}_{\text{gen}, l}^{\text{base}}\right)^{-1}$$

* **再学習ゼロ・ターゲットデータゼロ**: 凍結ベースモデルの未ラベル一般チャット入力（128 件）から事前計算した正規化共分散 $\tilde{\Sigma}_{\text{gen}, l}^{\text{base}}$ のみを使用します。
* **ベースモデルごとに 1 回キャッシュ → 任意の LoRA を 1 秒未満で修復**: 共分散キャッシュ `.pt` を一度作れば、同一ベースモデル上のどの LoRA でもベースモデルを読み込まずに修復できます。
* **ランク不変・推論オーバーヘッド 0%**: `adapter_model.safetensors` / `adapter_config.json` の形式・ランクを一切変えないため、PEFT / vLLM / llama.cpp へそのまま差し替えられます。
* **厳密な縮小写像**: 変換行列 $(I + \alpha \tilde{\Sigma})^{-1}$ は対称正定値で全固有値が $(0, 1]$ に収まるため、$\alpha = 0$ で厳密に元の LoRA に一致し、重み膨張が原理的に起きません。

---

## 実証結果サマリー

完全凍結の `Llama-3.1-8B-Instruct` および `Qwen2.5-7B-Instruct` 上で、厳密な Val/Test 分離および非 Wikipedia の `tatsu-lab/alpaca` 共分散を用いて検証しました（詳細は [paper/LORA_REPAIR_Paper.md](./paper/LORA_REPAIR_Paper.md)）。

### 1. 実データ Text-to-SQL LoRA（SQLite 実行正答率 EX × 非 Wikipedia Alpaca 共分散）

| バックボーン | 条件 | SQL 実行 EX | HotpotQA (`FR`) | MMLU (`FR`) | GSM8K (`FR`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B` | `Base_Frozen` | 72.0% | 78.65% | 64.2% | 17.5% |
| `Qwen2.5-7B` | `Broken_Std_LoRA` | 87.0% | 71.32% (`8.2%`) | 65.0% (`7.8%`) | 20.0% (`14.3%`) |
| `Qwen2.5-7B` | `RegMean_OffDiag`（原典対照） | 87.0% | 71.32% (`8.2%`) | 63.3% (`6.5%`) | 20.0% (`14.3%`) |
| `Qwen2.5-7B` | `EffIso`（実効 $\|BA\|_F$ 一致） | 89.0% | 72.99% (`6.1%`) | 64.2% (`6.5%`) | 22.5% (`14.3%`) |
| **`Qwen2.5-7B`** | **`lora-repair --mode balanced` (`α=1.0`)** | **85.0%** | **78.65% (`0.0%`)** | **65.8% (`0.0%`)** | **25.0% (`0.0%`)** |
| **`Qwen2.5-7B`** | **`lora-repair --mode strict` (`α=5.0`)** | 83.0% | **78.65% (`0.0%`)** | **65.8% (`0.0%`)** | **20.0% (`0.0%`)** |
| `Llama-3.1-8B` | `Base_Frozen` | 52.0% | 77.64% | 75.0% | 67.5% |
| `Llama-3.1-8B` | `Broken_Std_LoRA` | 92.0% | 77.53% (`4.1%`) | 70.8% (`12.2%`) | 72.5% (`22.2%`) |
| `Llama-3.1-8B` | `EffIso`（実効 $\|BA\|_F$ 一致） | 92.0% | 79.20% (`2.0%`) | 71.7% (`11.1%`) | 75.0% (`11.1%`) |
| **`Llama-3.1-8B`** | **`lora-repair --mode balanced` (`α=1.0`)** | **91.0%** | **79.20% (`0.0%`)** | **75.0% (`1.1%`)** | **72.5% (`7.4%`)** |
| **`Llama-3.1-8B`** | **`lora-repair --mode strict` (`α=5.0`)** | 85.0% | **79.86% (`0.0%`)** | **75.8% (`0.0%`)** | **75.0% (`0.0%`)** |

※ `Qwen2.5-7B` の `GSM8K` は 160 トークン生成上限のため Base 正答数が 7/40 と小さく参考値です。`balanced (α=1.0)`・`strict (α=5.0)` は実験から得られた経験的プリセットです（他に `identity (α=0.0)`・`light (α=0.1)`・任意の `--alpha` を指定可能）。また、32 層・4096 次元の FP32 共分散キャッシュは対象モジュール数に応じて約 2〜4 GiB になります。

### 2. 厳密フォーマット産業トリアージ LoRA（`Llama-3.1-8B`, 深刻な `-38.2 pt` 忘却）
* `Broken_Std_LoRA`: `Triage 100.0%`, `HotpotQA 39.44%`, `MMLU 60.0%`
* **`lora-repair` (`α=5.0`)**: **`Triage 97.0%`**（有意劣化なし $p=0.091$）、**`HotpotQA 73.12%`（`+33.67 pt`, $p<0.0001$）**、**`MMLU 75.0%`（`+15.0 pt`, $p=0.0034$・ベースへ 100% 回復）**
* 実効変位 `4.22` 完全一致対照 `EffIso` を `HotpotQA` で **`+31.06 pt`（$p<0.0001$）**、同水準汎用性能の `WiSE-FT (β=0.25)` をターゲット精度で **`+33.0 pt`** 上回りました。

---

## クイックスタート

```bash
pip install -e .

# 1. ベースモデルの汎用チャット共分散を 1 回だけ事前計算してキャッシュ（約 10 秒）
lora-repair cache-cov \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --target-modules q_proj,k_proj,v_proj,o_proj \
  --output qwen25_7b_cov.pt

# 2. 既存の PEFT LoRA チェックポイントを 1 秒未満で事後修復（再学習ゼロ・ベースモデル読込不要）
lora-repair repair \
  --cov-cache qwen25_7b_cov.pt \
  --adapter ./my-sql-lora \
  --mode balanced \
  --output ./my-sql-lora-repaired

# より強い忘却ゼロ化が必要な場合は --mode strict（alpha=5.0）または --alpha で調整
lora-repair repair \
  --cov-cache qwen25_7b_cov.pt \
  --adapter ./my-sql-lora \
  --mode strict \
  --output ./my-sql-lora-strict
```

### Python API

```python
from lora_repair import load_covariance_cache, repair_peft_adapter

_, covs, _ = load_covariance_cache("qwen25_7b_cov.pt")
manifest = repair_peft_adapter(
    adapter_dir="./my-sql-lora",
    output_dir="./my-sql-lora-repaired",
    covariances=covs,
    mode="balanced",  # "balanced" (alpha=1.0) or "strict" (alpha=5.0)
)
print(manifest)
```

---

## ディレクトリ構成

```text
lora-repair/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── paper/
│   └── LORA_REPAIR_Paper.md       # 研究論文（Pilot + Phase 1A + Phase 1B 統合版）
├── lora_repair/
│   ├── __init__.py
│   ├── covariance.py              # 凍結ベースモデルの正規化入力共分散の収集・キャッシュ
│   ├── repair.py                  # 閉形式 Tikhonov 事後修復エンジン（PEFT safetensors / bin 対応）
│   └── cli.py                     # `lora-repair` CLI（cache-cov / repair）
└── tests/
    └── test_lora_repair.py        # 恒等性・縮小性・PEFT チェックポイント往復テスト
```

## ライセンス

[MIT License](./LICENSE)
