# B6 Experiment Prompt
## Dual-Space Adaptive Decoder (DSAD)
### 先验证 B0 与 B5 的 per-battery complementarity 是否可从 prefix 预测，再决定是否建立自适应双分支解码器

你正在 `fallenplum/PCSA` 仓库中继续当前电池 SOH future-trajectory forecasting 研究。

当前正式主基线：

```text
B0 = Minimal-REL-TRUE
Frozen original Moirai
Battery-adapter OFF
LoRA OFF
K = 100
formal paper metric = 3.430013% dataset-macro per-battery MAPE
```

已有研究结论：

```text
B1-RDE:
    UNSUPPORTED

B2 latent-regime / prototype:
    INCONCLUSIVE

B3 HCQD:
    UNSUPPORTED

B4:
    future residual target 明显低维
    但 frozen reconstruction-optimal basis 不能稳定超过 B0

B5:
    Predictability-Aligned Functional Subspace 的机制假设成立
    P1 相对 unsupervised B4 subspace 明显改善
    但 B5 作为 B0 replacement decoder 未能稳定超过 B0
```

B5 最关键的新发现不是“B5 整体更强”，而是：

> **B0 flexible trajectory decoder 与 B5 structured functional decoder 在不同 battery 上存在明显互补性。**

因此 B6 不再让 B5 替代 B0，而是验证：

\[
\boxed{
\text{能否只根据前100圈和两分支自身的推理信息，
判断当前 battery 应更信 B0 还是 B5？}
}
\]

只有当这种 branch preference 能被 prefix 预测时，才允许构造 adaptive dual-space decoder。

---

# 0. B6 的核心假设

定义：

```text
Flexible branch F = B0
Structured branch S = B5
```

得到两条 future residual：

\[
\hat r_F(\tau),\qquad \hat r_S(\tau).
\]

B6 学习 battery-specific gate：

\[
\alpha_b\in[0,1]
\]

最终：

\[
\boxed{
\hat r_b(\tau)
=
(1-\alpha_b)\hat r_F(\tau)
+
\alpha_b\hat r_S(\tau)
}
\]

\[
\boxed{
\hat{SOH}_{K+\tau}
=
SOH_K+\hat r_b(\tau)
}
\]

其中：

```text
alpha -> 0 : 更信 B0 flexible decoder
alpha -> 1 : 更信 B5 structured decoder
```

研究问题不是“ensemble 能不能碰巧涨点”，而是：

\[
\boxed{
\text{branch complementarity 是否具有可预测结构？}
}
\]

---

# 1. 研究边界

保持：

```text
K = 100
Frozen original Moirai
No LoRA
No battery adapter
现有数据
现有 LODO protocol
现有 SOH anchor
```

禁止新增：

```text
temperature
electrode material
electrolyte
manufacturer
C-rate
protocol ID
dataset ID
chemistry label
任何额外 aging-condition metadata
```

禁止加入：

```text
B1 RDE
B2 prototype/routing
B3 query decoder
domain adversarial loss
new external data
```

B6 的唯一新机制：

```text
prefix-conditioned dual-decoder mixing gate
```

---

# 2. 首先修正 development metric 口径

在开始 B6 前，必须完成一个 metric harmonization audit。

原因：

B5 的 P1 使用了 battery-equal MAPE；
B5 P2 报告主表部分使用了旧 validation aggregate。

B6 以后所有主判据统一使用与正式 paper metric 同结构的 development metric：

```text
per-battery future MAPE
-> battery mean within current validation set
-> equal fold mean across development configurations
```

不得再用 point-weighted / valid-point-weighted aggregate 作为 gate 主指标。

输出：

```text
audit/B6_METRIC_HARMONIZATION.md
audit/B6_METRIC_HARMONIZATION.json
```

必须重新从 per-battery predictions 或重新 inference 得到：

```text
B0 battery-equal MAPE
B4 battery-equal MAPE
B5 battery-equal MAPE
```

对：

```text
HUST
ISU_ILCC
RWTH
MATR
```

全部重算。

若历史 summary 与 paper-style metric 不同，只保留历史值作为 diagnostic。

正式 outer 基准仍锁定：

```text
B0 = 3.430013%
```

---

# 3. B5 structured branch 的定义锁死

B6 不允许重新调 B5。

Structured branch 使用 B5 P2 已经定义的：

```text
rank = 8
64 cubic B-spline control points
predictability-aligned functional basis
same B5 coefficient head
same B5 loss
same two deterministic initializations
```

为了避免 post-hoc 挑选初始化：

```text
S branch prediction = B5 init1/init2 prediction average
```

即 B5 ensemble。

如果计算资源限制必须用单初始化：

```text
只能固定 init1_b4_projection
```

并且必须在任何 B6 validation 结果被查看之前写入：

```text
B6_STRUCTURED_BRANCH_LOCK.json
```

默认优先使用官方 B5 ensemble。

---

# 4. 阶段划分

```text
P0:
    protocol / metric / leakage audit

P1:
    complementarity + oracle headroom audit
    不训练 gate
    可使用 source-validation future label 做 post-hoc oracle diagnostic
    outer test sealed

P2:
    gate predictability experiment
    gate 只能从 source-train cross-fitted branch errors 学习
    在 4-fold source-validation 上评估
    outer test sealed

P2B:
    fixed B6 在另外 6 个 development configurations 上确认
    outer test sealed

P3:
    formal 10-fold × 3-seed outer evaluation
    只有 P2 + P2B 都通过才执行
```

---

# 5. P0 audit

必须检查：

1. B0 branch source code/checkpoint 与当前 Minimal-REL-TRUE 一致；
2. B5 branch 与 `codex/b5-pafsd` 锁定实现一致；
3. 两个 branch 使用相同 K=100 prefix；
4. 两个 branch 使用相同 SOH_K anchor；
5. B6 mix 的是 residual，不重复加 anchor；
6. outer test 在 P0/P1/P2/P2B 不 materialize；
7. gate input 不包含未来 SOH、future mask length、EOL；
8. gate training label 只从 source-train cross-fitted future errors构造；
9. validation future label 不参与 gate training；
10. dataset ID 不进入 gate；
11. paper-style battery-equal development metric 已统一；
12. strict deterministic mode；
13. formal metric 与 `3.430013%` 一致。

输出：

```text
audit/B6_DSAD_P0.md
audit/B6_DSAD_P0.json
```

任一失败则停止。

---

# 6. P1：Complementarity / Oracle Headroom Audit

使用：

```text
HUST
ISU_ILCC
RWTH
MATR
seed=2024
K=100
```

使用已经训练好的 matched B0/B5 development models 重新 inference source-validation，保存完整 trajectory predictions：

```text
pred_B0[b,t]
pred_B5[b,t]
target[b,t]
mask[b,t]
```

不得只依赖 summary MAPE。

---

# 7. P1-A：Hard branch-selection oracle

每个 validation battery 计算：

\[
e_F(b)=MAPE(\hat y_F,y)
\]

\[
e_S(b)=MAPE(\hat y_S,y).
\]

定义 oracle hard selector：

\[
e_{hard}^*(b)=\min(e_F(b),e_S(b)).
\]

报告：

```text
B0 battery-equal MAPE
B5 battery-equal MAPE
Oracle-Hard battery-equal MAPE
B5 wins battery count
B0 wins battery count
```

该 oracle 使用 validation future labels：

```text
POST_HOC_ORACLE_ONLY
NOT DEPLOYABLE
```

---

# 8. P1-B：Per-battery convex oracle

对每个 battery：

\[
\hat r_\alpha
=
(1-\alpha)\hat r_F+\alpha\hat r_S.
\]

## 8.1 MSE-optimal alpha

用 valid future points 求：

\[
\alpha_b^{MSE}
=
\operatorname{clip}_{[0,1]}
\frac{
\langle r-\hat r_F,\hat r_S-\hat r_F\rangle
}{
\|\hat r_S-\hat r_F\|_2^2+\epsilon
}.
\]

固定：

```text
epsilon = 1e-8
```

## 8.2 MAPE-optimal alpha（仅 oracle diagnostic）

固定 grid：

```text
alpha_grid = {0.00,0.01,...,1.00}
```

选最小 per-battery MAPE。

不得把 validation MAPE-optimal alpha 用于训练 gate。

报告：

```text
Oracle-Convex-MSE
Oracle-Convex-MAPE
```

两个上界。

---

# 9. P1-C：Global scalar mixture control

为了确认是否真的需要 adaptive gate，计算：

\[
\hat r=(1-\alpha)\hat r_F+\alpha\hat r_S
\]

但 \(\alpha\) 是全体 battery 共用的 scalar。

重要：

```text
global alpha 只能从 source-train cross-fitted predictions 得到
不能在 source-validation 上选
```

固定 source-train 搜索：

```text
alpha_grid = 0.00:0.05:1.00
```

目标：

```text
source-train OOF battery-equal MAPE
```

然后把该 alpha 冻结应用 validation。

记为：

```text
GLOBAL-MIX
```

---

# 10. P1 complementarity gate

只有同时满足以下条件，才允许 P2：

### Gate A：oracle headroom 足够

```text
Oracle-Hard 相对 B0 macro gain >= +0.15 pp
```

或：

```text
Oracle-Convex-MAPE 相对 B0 macro gain >= +0.20 pp
```

满足其中之一。

### Gate B：两分支确实互补

至少 3/4 folds：

```text
B5 wins fraction >= 0.25
B5 wins fraction <= 0.75
```

避免“其实只是某一分支全面更强”。

### Gate C：adaptive oracle 优于 global scalar

```text
Oracle-Convex-MAPE
相对 GLOBAL-MIX
macro gain >= +0.08 pp
```

说明 battery-specific mixing 有潜在价值。

如果 P1 不通过：

```text
B6 COMPLEMENTARITY = UNSUPPORTED
STOP
```

不要训练 gate。

---

# 11. P2：Gate Predictability

P1 通过后才执行。

关键原则：

> gate 绝对不能从 validation battery 的 future error 学习。

所以必须在 source-train 内生成严格 OOF branch predictions。

---

# 12. Source-train 3-fold cross-fitting

对每个 development outer configuration 的 source-train batteries：

固定：

```text
inner_folds = 3
hash_seed = 20261001
unit = battery
```

每个 battery 只能出现在一个 inner-heldout fold。

不得按 cycle 随机切。

推荐：

```text
deterministic hash(battery canonical id) % 3
```

如果 battery canonical ID 不稳定，使用当前 locked battery index + dataset identifier 仅用于划分，不作为 gate input。

---

# 13. 每个 inner fold 训练什么

在 inner-train：

```text
train B0 branch
train B5 structured branch
```

然后只预测 inner-heldout batteries。

最终每个 source-train battery 都得到：

```text
OOF B0 trajectory
OOF B5 trajectory
OOF B0 prefix embedding
OOF B5 coefficients
```

严格禁止用“模型训练过该 battery 后的 in-sample prediction”生成 gate label。

---

# 14. Cross-fit 计算量控制

默认：

```text
3 inner folds
```

B5 structured branch 按官方 ensemble 会有两初始化。

即每 development configuration 最多：

```text
3 × (1 B0 + 2 B5 init) = 9 fits
```

四 configurations：

```text
36 fits
```

所有 Moirai features 已缓存，不重新跑 foundation model。

记录：

```text
wall time
GPU time
peak VRAM
```

---

# 15. Gate supervision target

对每个 source-train battery 的 OOF predictions 计算：

\[
\alpha_b^*
=
\alpha_b^{MSE}
\]

使用前述闭式公式。

这是 gate 的唯一监督目标。

允许额外构造 hard label 仅用于诊断：

```text
z_b = 1 if B5 MAPE < B0 MAPE else 0
```

但主 gate 不做 hard classification，而预测连续：

\[
\hat\alpha_b\in[0,1].
\]

---

# 16. Gate input

Gate 输入只能来自推理时可获得的信息。

固定：

## 16.1 B0 prefix representation

\[
h_b^{B0}\in\mathbb R^{128}
\]

取：

```text
B0 2-layer Transformer
-> masked mean
-> before trajectory head
```

## 16.2 B5 coefficient prediction

使用 structured branch 的两个初始化 coefficient average：

\[
c_b^{B5}\in\mathbb R^8.
\]

## 16.3 Branch disagreement summaries

从两条 predicted residual trajectory 计算，不需要真实标签：

```text
D1 = mean absolute(B5-B0) over valid fixed horizon positions
D2 = RMS(B5-B0)
D3 = max absolute(B5-B0)
D4 = difference in predicted final fixed-horizon residual
D5 = difference in early-third average residual
D6 = difference in middle-third average residual
D7 = difference in late-third average residual
D8 = cosine similarity of the two residual trajectories
```

注意：

这些 summary 的计算不得使用 battery 的真实 EOL。

统一在固定：

```text
Hmax=5000
```

坐标上计算。

如果必须 mask，只能使用模型协议中推理时已知的固定 output support，不允许使用真实 future valid length。

Gate input：

\[
x_b=
[h_b^{B0},c_b^{B5},D_1,\ldots,D_8].
\]

维度：

```text
128 + 8 + 8 = 144
```

---

# 17. Gate architecture

固定一个极小模型：

```text
LayerNorm(144)
Linear(144 -> 32)
GELU
Dropout(0.10)
Linear(32 -> 1)
Sigmoid
```

输出：

\[
\hat\alpha_b\in[0,1].
\]

参数量应约几千，不允许变大。

禁止：

```text
Transformer gate
MoE router
dataset embedding
metadata encoder
prototype lookup
```

---

# 18. Gate loss

主损失：

\[
\mathcal L_\alpha
=
\frac1N\sum_b
(\hat\alpha_b-\alpha_b^*)^2.
\]

附加非常轻的 shrinkage：

\[
\mathcal L
=
\mathcal L_\alpha
+
10^{-4}
\|\theta_g\|_2^2.
\]

固定：

```text
optimizer = AdamW
lr = 1e-3
weight_decay = 1e-4
epochs = 200
early stopping = source-train crossfit heldout meta-split only
```

为避免 gate 又使用 source-validation 做 early stopping：

将 OOF gate dataset 再固定 hash 成：

```text
80% gate-train
20% gate-meta-val
seed = 20261001
```

source-validation 完全不参与 gate fit / early stopping。

---

# 19. P2 validation inference

对当前 development fold：

1. 用完整 source-train 训练正式 B0；
2. 用完整 source-train 训练正式 B5 structured branch；
3. gate 已由 source-train OOF data 训练；
4. 对 source-validation：
   - 获取 B0 prediction；
   - 获取 B5 prediction；
   - 构造 gate features；
   - 得到 \(\hat\alpha_b\)；
   - 输出：

\[
\hat r_{B6}
=
(1-\hat\alpha_b)\hat r_{B0}
+
\hat\alpha_b\hat r_{B5}.
\]

不得用 validation label 改 alpha。

---

# 20. P2 必须比较的模型

```text
B0
B5
SIMPLE-AVG        alpha=0.5
GLOBAL-MIX        alpha from source-train OOF
B6-GATED          predicted alpha
ORACLE-HARD       diagnostic only
ORACLE-CONVEX     diagnostic only
```

全部使用 paper-style per-battery metric。

---

# 21. Gate predictability diagnostics

validation future labels只在预测完成后用于评价。

报告：

### alpha regression

\[
MAE(\hat\alpha,\alpha^{MSE})
\]

\[
Spearman(\hat\alpha,\alpha^{MSE})
\]

### branch-choice classification diagnostic

定义：

```text
B5 better = 1
B0 better = 0
```

用 `alpha_hat` 作为 score，报告：

```text
ROC-AUC
balanced accuracy at threshold 0.5
```

这些不是主论文指标，只验证 gate 是否真的识别 branch preference。

---

# 22. P2 Primary Gate

B6 必须同时满足：

```text
B0 - B6 macro battery-equal MAPE >= +0.08 pp
B6 improves vs B0 on >=3/4 folds
hard mean(HUST,ISU_ILCC) does not regress
no fold regresses by >0.15 pp
```

同时：

```text
B6 beats GLOBAL-MIX by >= +0.04 pp macro
```

说明不是固定 ensemble weight 就够。

还必须满足：

```text
B6 recovers >=30% of Oracle-Convex-MAPE gain over B0
```

定义：

\[
Recovery
=
\frac{
MAPE_{B0}-MAPE_{B6}
}{
MAPE_{B0}-MAPE_{Oracle}
}.
\]

如果 denominator <= 0，则该 fold 不用于 recovery，需明确报告。

---

# 23. P2 Mechanism Gate

至少满足其一：

```text
alpha Spearman >= 0.25 macro
```

或：

```text
branch-choice ROC-AUC >= 0.65 macro
```

如果性能碰巧提高，但 gate 完全不能预测 branch preference：

```text
MECHANISM_UNSUPPORTED
```

不得包装成 adaptive routing 机制。

---

# 24. P2 状态

只有 Primary Gate + Mechanism Gate 都通过：

```text
B6_P2 = PASS
```

否则：

```text
B6 = UNSUPPORTED
STOP
```

禁止通过调整：

```text
gate hidden dim
alpha loss
inner fold count
disagreement features
threshold
```

来追结果。

---

# 25. P2B：六个新 development configurations

为减少连续使用 HUST/ISU/RWTH/MATR 带来的 research overfitting：

P2 PASS 后，把 architecture、gate features、training procedure 完全冻结。

在：

```text
CALCE
MICH
SNL
Stanford_2
Tongji
UL_PUR
```

上只使用：

```text
source train
source validation
seed=2024
```

重复同一 protocol。

outer held-out test 仍 sealed。

---

# 26. P2B Gate

合并 10 个 development configurations：

```text
B6 vs B0 macro battery-equal gain >= +0.06 pp
>=7/10 configurations improve
hard-4 development mean does not regress
worst single-config regression <=0.20 pp
B6 beats GLOBAL-MIX macro >= +0.03 pp
```

若失败：

```text
B6 = INCONCLUSIVE / UNSUPPORTED
STOP
```

若通过：

```text
freeze code
freeze gate
freeze branch definitions
write configs/B6_DSAD_ARCHITECTURE_LOCK.json
```

之后才允许 P3。

---

# 27. P3：Formal outer evaluation

只有 P2 + P2B 都 PASS 才执行。

正式：

```text
10 LODO folds
seeds = {42,2024,3407}
```

每个 outer cell 的所有组件只能使用：

```text
source train
source validation
```

outer held-out dataset 在 validation lock 前不可访问。

正式测试只执行一次。

---

# 28. P3 metric

使用锁定 paper metric：

\[
MAPE_{b,s}
=
\frac{1}{T_b-K}
\sum_{t=K+1}^{T_b}
\left|
\frac{\hat y_{b,s,t}-y_{b,t}}{y_{b,t}}
\right|\times100.
\]

聚合：

```text
3 seeds average within battery
-> battery mean within dataset
-> equal-weight dataset macro
```

正式 B0：

```text
3.430013%
```

报告：

\[
\Delta_{B6}
=
3.430013-MAPE_{B6}.
\]

---

# 29. Formal interpretation

```text
STRONG:
    B6 improves >= +0.20 pp
    >=7/10 datasets improve
    hard-4 mean does not regress
    paired hierarchical bootstrap 95% CI excludes 0

PROMISING:
    +0.10 <= gain < +0.20 pp
    >=6/10 datasets improve
    no major hard-domain regression

WEAK / INCONCLUSIVE:
    0 < gain < +0.10 pp
    or gains concentrated in <=2 datasets

UNSUPPORTED:
    gain <= 0
```

hard-4：

```text
HUST
ISU_ILCC
SNL
Stanford_2
```

---

# 30. Hierarchical paired bootstrap

如果 paired per-battery predictions 可用：

```text
10,000 repeats
dataset -> battery
```

seed 已先在 battery 内平均。

报告：

```text
paired macro delta
95% CI
P(delta>0)
```

---

# 31. 参数和成本

必须报告：

```text
B0 params
B5 params
gate params
total inference params
trainable params
source-train crossfit cost
training wall time
inference latency
peak VRAM
```

B6 不允许通过巨大额外模型换微小收益。

Gate 必须：

```text
< 10k trainable parameters
```

---

# 32. 必须输出的分析

## 32.1 Per-battery complementarity

输出：

```text
battery_id
B0 MAPE
B5 MAPE
B6 MAPE
oracle hard MAPE
oracle convex MAPE
alpha_star
alpha_hat
B5_better
```

## 32.2 Gate behavior

检查：

```text
alpha distribution
alpha vs branch error delta
alpha vs B0/B5 disagreement
alpha vs B5 coefficient norms
```

## 32.3 Failure analysis

分别分析：

```text
B6 correct routing
B6 wrong routing
B0 strongly better
B5 strongly better
branches nearly tied
```

不要用 dataset ID 训练，但可以 post-hoc 按 dataset 着色分析。

---

# 33. Required plots

P1：

1. B0 vs B5 per-battery error scatter；
2. B5-win fraction per fold；
3. B0 / B5 / Oracle-Hard / Oracle-Convex；
4. distribution of oracle alpha。

P2：

5. alpha_hat vs alpha_star；
6. gate ROC curve；
7. B0 / B5 / GLOBAL-MIX / B6 / Oracle validation MAPE；
8. per-battery B0-B6 delta；
9. branch disagreement vs gate alpha；
10. representative trajectory mixtures。

P2B/P3 若开启：

11. per-configuration/dataset gains；
12. hierarchical bootstrap；
13. horizon-wise error。

图不得参与模型选择。

---

# 34. Required files

```text
src/analysis/b6_complementarity/
    oracle_mixture.py
    metric_harmonization.py
    crossfit.py
    gate_features.py

src/models/b6_dsad/
    __init__.py
    gate.py
    model.py

scripts/
    audit_b6_p0.py
    run_b6_complementarity_p1.py
    run_b6_gate_p2.py
    run_b6_confirmatory_p2b.py
    run_b6_outer_p3.py
    finalize_b6.py

audit/
    B6_METRIC_HARMONIZATION.md
    B6_METRIC_HARMONIZATION.json
    B6_DSAD_P0.md
    B6_DSAD_P0.json

results/
    b6_complementarity/
    b6_gate_dev/
    b6_confirmatory_dev/
    b6_formal/

report/
    B6_COMPLEMENTARITY_REPORT.md
    B6_GATE_DEV_REPORT.md
    B6_CONFIRMATORY_REPORT.md
    B6_FORMAL_REPORT.md

configs/
    B6_STRUCTURED_BRANCH_LOCK.json
    B6_DSAD_ARCHITECTURE_LOCK.json
```

---

# 35. Final report 必须回答

1. B0 与 B5 在 per-battery 层面是否真的互补？
2. Oracle hard selection 有多少 headroom？
3. Oracle convex mixing 有多少 headroom？
4. adaptive oracle 是否明显优于 global fixed mixture？
5. branch preference 是否能只从 prefix/model-internal features 预测？
6. learned gate 的 alpha 与 oracle alpha 相关程度多少？
7. B6 是否超过 B0？
8. B6 是否超过 B5？
9. B6 是否超过 GLOBAL-MIX？
10. B6 捕获了多少 oracle headroom？
11. improvement 是否在 hard domains 上成立？
12. P2B 六个新 configurations 是否复现？
13. 若 P3 开启，formal macro MAPE 是多少？
14. 相对 3.430013% 的绝对/相对 improvement 是多少？
15. “dual-space adaptive decoding” 是否得到机制与性能双重支持？

---

# 36. 禁止事项

严禁：

- 用 validation/test future error 训练 gate；
- 用 validation/test oracle alpha 当 gate label；
- 用 in-sample branch predictions 生成 source-train gate label；
- 使用真实 EOL / remaining horizon 做 gate feature；
- 使用 dataset ID 做 gate feature；
- 看 validation 后修改 gate architecture；
- 看 P2 结果后调 disagreement features；
- 看 outer 结果后调 alpha；
- 根据每个 fold 手工选 B0 或 B5；
- 事后挑 B5 init1/init2；
- 新增 metadata；
- 加新 backbone；
- 改 B0/B5 branch architecture；
- 用 point-weighted metric 代替 paper-style per-battery metric；
- 用旧 `3.987%` 替代正式 `3.430013%`。

---

# 37. Research principle

B6 不是为了做普通 ensemble。

它要验证的是：

\[
\boxed{
\text{flexible high-capacity trajectory decoder}
}
\]

与：

\[
\boxed{
\text{structured predictability-aligned functional decoder}
}
\]

是否对应不同 battery 的不同预测需求。

如果 branch preference 无法从 prefix 预测：

```text
停止 adaptive dual-decoder route
```

即使 oracle selection 很强，也不能把 oracle headroom 当成可部署贡献。

只有：

```text
真实 complementarity
+
prefix-predictable branch preference
+
B6 > GLOBAL-MIX
+
B6 > B0
+
新6-fold development confirmation
```

同时成立，才允许把 Dual-Space Adaptive Decoder 发展成最终 battery-specific architecture。
