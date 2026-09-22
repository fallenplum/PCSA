# Full-NoLoRA 严格消融实验 Prompt

你现在位于 **PCSA / BatteryLife 主线仓库**。本阶段只做一个问题：

> **在当前正式主模型 `Moirai-MoE + Battery-LoRA + Full PCSA` 中，Battery-LoRA 是否真的带来独立、稳定的性能增益？**

这不是新模型搜索，也不是调参实验。必须做 **严格 matched ablation**：除了是否存在 Battery-LoRA 之外，其余所有实验因素保持完全一致。

---

## 0. 当前正式主线与本阶段定位

当前正式主模型：

```text
Early cycles (K=100)
    ↓
Moirai-MoE backbone
    ↓
Battery-LoRA continued pretraining
    ↓
Frozen upstream representations h_t
    ↓
Full PCSA
    ↓
Full SOH trajectory prediction: cycle 101 → EOL
```

正式 Full PCSA 结构保持不变：

```text
h_t
 ↓
128-d projection
 ↓
current / first-cycle-difference / previous-cycle-difference tokens
 + learnable cycle position
 ↓
11-D multi-scale degradation state
 + 12-D visible-prefix degradation pattern
 ↓
degradation-conditioned Transformer
 ↓
learned stage pyramid [1, 4, 8]
 ↓
fusion
 ↓
dual-coordinate trajectory decoder
    ├─ absolute-SOH branch
    ├─ SOH_K-relative branch
    └─ learned gate
 ↓
future SOH trajectory
```

**禁止使用旧版 GRU residual adapter。**

本阶段实验只比较：

```text
Full:
Moirai-MoE + Battery-LoRA + Full PCSA

Full-NoLoRA:
Frozen original Moirai-MoE + Full PCSA
```

唯一实验变量：

```text
Battery-LoRA = ON / OFF
```

---

# 1. 核心科学问题

需要回答：

\[
\Delta_{\text{LoRA}}
=
\mathrm{MAPE}_{\text{NoLoRA}}
-
\mathrm{MAPE}_{\text{Full}}
\]

如果 \(\Delta_{\text{LoRA}}>0\)，说明 Battery-LoRA 对最终轨迹预测有正贡献。


**本阶段不允许修改 PCSA、不允许新增模块、不允许额外调参。**

---

# 2. 实验协议必须锁死

## 2.1 数据任务

使用当前正式 Li 主实验协议：

```text
Chemistry/domain: Li-ion
Evaluation: 10-dataset Leave-One-Dataset-Out (LODO)
Observation window: K = 100 cycles
Prediction horizon: cycle 101 → EOL
Primary metric: dataset-equal macro MAPE
```

必须使用当前正式 10 个 Li dataset，**不得增删数据集**。

每一个 fold：

```text
held-out dataset = Test
其余 9 datasets = Source
```

外层 held-out dataset 的全部测试电池只能用于最终测试。

---

## 2.2 数据划分

必须复用 Full 模型正式实验的：

- dataset list
- fold definition
- train/validation/test split
- cell IDs
- preprocessing
- normalization
- target construction
- EOL definition
- valid horizon mask
- random seed

**禁止重新随机划分。**

归一化：

```text
fit only on Train
apply to Validation / Test
```

不得利用 held-out dataset 的统计量。

---

## 2.3 本轮先只跑 screening seed

为了先判断 LoRA 是否有必要保留，本轮只运行：

```text
seed = 42
```

即：

```text
10 LODO folds × 1 seed
```

不要现在直接跑：

```text
{42, 2024, 3407}
```

如果 seed=42 的严格 paired screening 表明 LoRA 有明确贡献，后续再扩展到 3 seeds。

---

# 3. Full-NoLoRA 的精确定义

这是本实验最重要的部分。

## 3.1 Full 组

直接使用当前正式 Full 协议：

```text
Moirai-MoE base
    ↓
Q/V Battery-LoRA
    ↓
battery-specific continued pretraining
    ↓
freeze upstream
    ↓
train Full PCSA
```

Battery-LoRA 正式配置：

```text
target modules: Attention Q / V projections only
rank r = 8
alpha = 16
base Moirai parameters frozen
```

LoRA continued-pretraining objective：

### Task A — masked curve reconstruction

每圈 patch/token 后随机 mask：

```text
mask ratio = 0.30
```

学习恢复被 mask 的 \(x_t\)。

### Task B — physical-state increment prediction

预测相邻循环：

\[
\Delta p_t
=
\Delta[\mathrm{SOH},\mathrm{CE},\mathrm{EE}]
\]

总损失：

\[
L_{\text{LoRA}}
=
L_{\text{rec}}
+
0.2L_{\text{vel}}
\]

正式训练设置：

```text
epochs = 3
batch size = 256
mask ratio = 0.3
```

如果当前仓库已有 seed=42、10 folds 的正式 Full checkpoint / representation / prediction，
优先直接复用，避免无意义重跑。

但必须首先审计这些结果是否与本次 NoLoRA 使用的是 **完全相同 split 和 protocol**。

---

## 3.2 Full-NoLoRA 组

Full-NoLoRA 必须定义为：

```text
original pretrained Moirai-MoE
    ↓
NO Battery-LoRA
NO battery-specific continued pretraining
    ↓
freeze original Moirai-MoE
    ↓
extract upstream representations
    ↓
same Full PCSA
    ↓
same trajectory prediction
```

因此：

```text
LoRA modules: absent / disabled
LoRA CPT: skipped
Moirai base: frozen
PCSA: trainable
trajectory decoder: trainable
```

注意：

**不能把 NoLoRA 做成随机初始化 Moirai。**

**不能把 NoLoRA 做成全量 fine-tuning Moirai。**

**不能把 NoLoRA 做成“不训练 PCSA”。**

**不能把 NoLoRA 改成 generic decoder。**

它必须是：

> **原始 frozen Moirai-MoE representation + 与 Full 完全相同的 Full PCSA。**

---

# 4. 严格 matched-control 要求

下面所有项目 Full 与 Full-NoLoRA 必须一致：

| 项目 | Full | Full-NoLoRA |
|---|---|---|
| 10 Li datasets | same | same |
| LODO folds | same | same |
| K | 100 | 100 |
| split | same | same |
| seed | 42 | 42 |
| normalization | same | same |
| PCSA architecture | same | same |
| PCSA initialization rule | same | same |
| optimizer | same | same |
| learning rate | same | same |
| batch size | same | same |
| epochs | same | same |
| scheduler | same | same |
| early stopping | same | same |
| checkpoint criterion | same | same |
| prediction horizon | 101:EOL | 101:EOL |
| loss mask | same | same |
| MAPE implementation | same | same |
| EOL handling | same | same |

唯一不同：

```text
Full        → Battery-LoRA ON
Full-NoLoRA → Battery-LoRA OFF
```

若发现任何其他变量不同，**先修复 protocol，不要继续跑实验。**

---

# 5. PCSA 必须保持正式版本

禁止使用旧实现或简化版本。

至少自动核验以下组件存在：

```text
hidden_dim = 128

temporal/degradation-conditioned transformer:
    layers = 2
    heads = 4

visible-prefix pattern summary:
    dim = 12

multi-scale state:
    dim = 11

stage pyramid:
    bins = [1, 4, 8]

trajectory anchors:
    128

decoder:
    absolute coordinate branch
    + SOH_K-relative branch
    + learned mixing gate
```

内部允许最大 horizon：

```text
5000
```

但 loss / metric 只能对真实有效区间：

```text
cycle K+1 → EOL
```

进行 mask。

不得把 padding 部分计入 loss 或 metric。

---

# 6. 代码审计优先于训练

开始训练前先完成以下审计。

## 6.1 找出当前正式 Full 的实际代码入口

检查：

- training script
- config
- dataset loader
- fold generator
- Moirai feature extractor
- LoRA injection
- LoRA CPT trainer
- PCSA trainer
- evaluator
- result aggregation scripts

不要凭文件名猜测。

需要沿调用链确认正式结果究竟使用了哪些配置。

---

## 6.2 建立 experiment manifest

在运行任何模型之前输出：

```text
reports/no_lora_audit/experiment_manifest.json
```

至少记录：

```json
{
  "experiment": "full_vs_full_nolora_seed42",
  "K": 100,
  "seed": 42,
  "datasets": [],
  "folds": {},
  "full_checkpoint_source": "",
  "full_nolora_backbone": "",
  "pcsa_config": {},
  "optimizer": {},
  "normalization": "",
  "metric_definition": "",
  "eol_definition": "",
  "prediction_window": "101:EOL",
  "git_commit": ""
}
```

---

# 7. 防止数据泄漏

每个 LODO fold 都必须检查：

### A. held-out dataset 泄漏

NoLoRA 不涉及 LoRA CPT，但 PCSA 的训练仍只能使用 source datasets。

held-out dataset：

```text
不得参与 PCSA training
不得参与 validation
不得参与 normalization fitting
不得参与 checkpoint selection
```

---

### B. Full LoRA 的 fold-specific 原则

如果需要重跑 Full：

Battery-LoRA continued pretraining 也必须是 fold-specific：

```text
source 9 datasets → LoRA CPT
held-out dataset → completely unseen
```

禁止先使用 10 datasets 统一 LoRA 预训练后再做 LODO。

---

### C. preprocessing leakage

所有统计量必须 fit on train。

包括但不限于：

- mean/std
- min/max
- normalization constants
- feature statistics
- trajectory scaling

---

# 8. 参数量审计

虽然 Full 与 Full-NoLoRA 的差异天然包含 LoRA trainable parameters，
仍需要明确记录：

```text
Moirai total params
Moirai frozen params
LoRA trainable params
PCSA trainable params
total trainable params
```

分别对两组输出。

这里 **不要人为给 NoLoRA 增加补偿层**。

本实验的目标是回答：

> 去掉 Battery-LoRA 本身会发生什么。

不是做 parameter-matched architecture benchmark。

---

# 9. 训练流程

对于每个 held-out dataset：

## Step 1 — 加载完全相同 split

```text
source_train
source_val
heldout_test
```

---

## Step 2 — 构建 Full-NoLoRA upstream

加载与 Full 相同版本的原始 pretrained Moirai-MoE：

```text
load original pretrained Moirai-MoE
freeze ALL backbone parameters
DO NOT inject LoRA
DO NOT load LoRA checkpoint
DO NOT run LoRA CPT
```

验证：

```python
assert num_lora_modules == 0
assert all(not p.requires_grad for p in moirai.parameters())
```

如果工程结构必须创建 LoRA module 才能走 pipeline，
则必须证明其输出严格等价于原始 Moirai，例如：

```text
LoRA delta = 0
```

但首选方案是完全不注入 LoRA。

---

## Step 3 — 提取 NoLoRA representations

对 source train / source val / held-out test 提取 upstream representations。

必须与 Full 的 feature extraction 在以下方面一致：

- input variables
- cycle alignment
- patching
- resampling
- token pooling
- layer selection
- output dimension
- missing-value handling
- dtype
- K=100

差别只能来自：

```text
Moirai representation 是否经过 Battery-LoRA adaptation
```

保存 fold-specific cache，避免重复提取。

建议目录：

```text
artifacts/no_lora/seed42/<heldout_dataset>/features/
```

必须写 metadata：

```text
backbone checkpoint hash
LoRA = false
K
dataset
fold
seed
feature shape
cell IDs
```

---

## Step 4 — 从头训练同一个 Full PCSA

NoLoRA 不能复用 Full PCSA checkpoint。

原因：

Full PCSA 是在 LoRA-adapted representation 上训练的，
NoLoRA 必须让同结构 PCSA 在 raw frozen Moirai representation 上重新学习。

所以：

```text
Full:
LoRA features → train PCSA

Full-NoLoRA:
raw Moirai features → train NEW PCSA
```

但 PCSA：

```text
architecture identical
hyperparameters identical
seed identical
training epochs identical
checkpoint criterion identical
```

---

## Step 5 — held-out test 只评估一次

使用 validation 选择最佳 checkpoint。

确认 checkpoint 后：

```text
open held-out test once
```

输出：

```text
cell-level predictions
cell-level MAPE
dataset-level MAPE
```

---

# 10. 结果指标

## 10.1 Primary

### dataset-equal macro MAPE

10 个 held-out dataset 等权：

\[
\mathrm{MacroMAPE}
=
\frac{1}{10}
\sum_{d=1}^{10}
\mathrm{MAPE}_d
\]

这是本阶段首要判据。

---

## 10.2 Dataset-level paired delta

每个 dataset：

\[
\Delta_d
=
\mathrm{MAPE}_{NoLoRA,d}
-
\mathrm{MAPE}_{Full,d}
\]

定义：

```text
Δ_d > 0 → LoRA improves
Δ_d < 0 → LoRA hurts
```

输出：

```text
# datasets improved by LoRA
# datasets worsened by LoRA
median Δ
mean Δ
worst negative-transfer dataset
largest positive-gain dataset
```

---

## 10.3 Relative improvement

\[
RI_d
=
\frac{
MAPE_{NoLoRA,d}-MAPE_{Full,d}
}{
MAPE_{NoLoRA,d}
}
\times 100\%
\]

macro 同样计算。

---

## 10.4 Secondary metrics

如果正式 pipeline 已经稳定输出：

```text
RMSE
MASE
R²
```

则同步保存。

但禁止为了本阶段临时改变这些指标定义。

---

# 11. Representation diagnostics

为了判断 LoRA 是否真的改变了 battery-relevant representation，
在不影响主实验的前提下做轻量诊断。

每个 fold 从相同 cell/cycle 采样 paired feature：

```text
h_raw
h_lora
```

计算：

### 11.1 cosine drift

\[
1-\cos(h_{raw},h_{lora})
\]

### 11.2 feature norm ratio

\[
\frac{\|h_{lora}\|_2}{\|h_{raw}\|_2}
\]

### 11.3 optional linear probe

仅在已有 probe 工具时运行：

```text
h → ΔSOH / CE / EE / future trajectory summary
```

目的不是增加论文结果，而是帮助解释：

> LoRA 是否让 representation 更贴近 degradation dynamics。

不要为此构造复杂的新实验。

---

# 12. 必须生成的结果文件

建议输出：

```text
results/no_lora_seed42/
├── manifest.json
├── per_dataset_results.csv
├── per_cell_results.csv
├── macro_summary.json
├── paired_deltas.csv
├── parameter_audit.json
├── leakage_audit.json
├── representation_diagnostics.csv
├── checkpoints/
└── logs/
```

---

## per_dataset_results.csv

至少：

```text
dataset
fold
seed
full_mape
nolora_mape
delta_mape
relative_improvement_pct
full_rmse
nolora_rmse
n_test_cells
```

---

## macro_summary.json

至少：

```json
{
  "seed": 42,
  "K": 100,
  "n_datasets": 10,
  "full_macro_mape": null,
  "nolora_macro_mape": null,
  "delta_macro_mape": null,
  "relative_improvement_pct": null,
  "lora_better_dataset_count": null,
  "lora_worse_dataset_count": null
}
```

---

# 13. 必须生成可读报告

输出：

```text
reports/NO_LORA_SEED42_REPORT.md
```

报告固定结构如下。

---

## 1. Executive summary

用 5–10 行直接回答：

```text
Battery-LoRA 是否带来可观测增益？
macro MAPE 改善多少？
10 个 dataset 中多少个改善？
是否出现明显负迁移？
是否值得扩展到 3 seeds？
```

不得夸大结论。

---

## 2. Protocol audit

明确确认：

```text
same K
same folds
same seed
same PCSA
same optimizer
same metric
same held-out policy
only LoRA differs
```

如果不成立，报告标记：

```text
INVALID COMPARISON
```

不要给科学结论。

---

## 3. Main result table

格式：

| Dataset | Full | Full-NoLoRA | Δ(NoLoRA-Full) | LoRA effect |
|---|---:|---:|---:|---|
| ... | ... | ... | ... | + / - |

最后：

```text
Macro
```

---

## 4. Dataset-wise analysis

指出：

- strongest LoRA gain
- weakest LoRA gain
- negative-transfer datasets
- 是否与 dataset heterogeneity / size 有明显关系

这里只做数据支持的描述，不要无证据解释。

---

## 5. Representation diagnostics

汇报：

```text
cosine drift
norm ratio
optional probe
```

判断 LoRA 是否只是轻微参数扰动，还是产生了明显 feature adaptation。


# 14. 禁止事项

本阶段严禁：

- 修改 PCSA architecture
- 改 K
- 改 10-dataset LODO
- 改 seed
- 改 optimizer
- 改 LR
- 改 batch size
- 改 loss
- 改 checkpoint criterion
- 改 normalization
- 换 Moirai checkpoint
- 加 GRU residual
- 加新的 Transformer head
- 给 NoLoRA 单独调参
- 给 Full 单独调参
- 用 held-out test 选模型
- 重复打开 test 集调试
- 为获得“更好看”的结果删除困难 dataset
- 用 test 结果反向修改任何训练超参数

---
