# B2 Latent Degradation Regime Discoverability Audit
## 在不增加任何额外电池元数据的前提下，验证“前100圈表征是否包含可跨数据集迁移的未来退化模式信息”

你正在 `fallenplum/PCSA` 仓库中继续当前电池退化轨迹预测研究。

本阶段**不是直接发明新网络**，而是先验证下一代网络最关键的科学前提：

> **仅利用现有任务定义中的前 K=100 圈观测，Frozen Moirai + 当前 Minimal-REL-TRUE 表征是否已经包含能够区分不同 latent degradation regimes、并预测未来 residual trajectory 的信息？**

如果该前提成立，下一步再设计：

```text
latent degradation prototypes / regime-conditioned experts / regime-adaptive forecasting
```

如果该前提不成立，则停止“latent regime routing / prototype expert”方向，不再继续堆模块。

---

# 0. 已锁定研究边界

本阶段严格保持现有任务定义。

## 0.1 禁止加入任何新的显式元数据

不得给模型加入：

```text
temperature
cathode material
anode material
electrolyte
manufacturer
cell format
nominal capacity metadata
charge protocol ID
discharge protocol ID
formation protocol
dataset ID
chemistry label
C-rate metadata
任何手工整理的 aging-condition table
```

这些信息可以在**分析阶段作为标签用于解释结果**，前提是仓库中已经存在且无需新增数据；但不得作为模型输入、聚类输入、routing 输入或 prototype construction 输入。

本阶段的核心问题是：

```text
模型能否仅从现有早期观测中自行推断 latent degradation regime？
```

---

# 1. 当前正式 B0 基线

锁定：

```text
Minimal-REL-TRUE
Frozen original Moirai
Battery-adapter OFF
LoRA OFF
K = 100
```

当前正式 Li 10-dataset LODO paper metric：

```text
dataset-macro K=100 per-battery MAPE = 3.430013%
```

文件：

```text
results/pcsa_minimal_rel_true_no_lora_formal/
```

指标定义必须保持：

```text
per-battery future MAPE on [100:eol)
-> average 3 downstream seeds within battery
-> battery mean within held-out dataset
-> equal-weight mean over 10 datasets
```

旧的：

```text
3.98725%
```

只能作为 point-weighted diagnostic，不能再作为论文主指标。

---

# 2. 当前研究事实

B0 已经在部分 held-out datasets 表现很强：

```text
RWTH      ~1.33%
Tongji    ~1.83%
MATR      ~2.45%
MICH      ~2.48%
```

但部分 held-out datasets 仍明显困难：

```text
HUST       ~7.56%
ISU_ILCC   ~5.85%
Stanford_2 ~4.92%
SNL        ~3.76%
```

B1-RDE（prefix normalization + relative latent dynamics）已经是负结果，因此：

```text
不要继承 B1
不要继续调 B1 的 scale / gate / normalization
不要把 domain difference 一律视为 nuisance 并强行抹除
```

新的 hypothesis 是：

> 不同电池间的差异中，有一部分是有用的 degradation-regime information。  
> 下一代模型不应该简单消除这种差异，而应该从前100圈观测中识别这种差异，并据此选择/组合未来退化动力学。

---

# 3. 本阶段核心假设

对每个 battery \(b\)，令：

\[
z_{b,1:K} = \mathrm{Moirai}(x_{b,1:K}),
\qquad K=100.
\]

B0 temporal encoder 得到：

\[
h_{b,1:K},
\]

masked mean 得到 battery-level prefix representation：

\[
e_b = \mathrm{MeanPool}(h_{b,1:K}).
\]

未来 residual trajectory 定义为：

\[
r_b(\tau)
=
SOH_{b,K+\tau} - SOH_{b,K}.
\]

要验证：

\[
\boxed{
\|e_i-e_j\| \text{ 越小}
\quad\Longrightarrow\quad
r_i(\tau), r_j(\tau) \text{ 越相似}
}
\]

并且这种关系不仅存在于同 dataset 内，还应当存在于：

\[
\boxed{
dataset_i \neq dataset_j
}
\]

的 battery pair 之间。

如果成立，则说明：

```text
dataset identity != degradation regime
```

而 prefix representation 中存在可跨 dataset 重用的 latent degradation structure。

---

# 4. 关键原则：Outer test 不参与机制发现

本阶段是 architecture-direction audit。

禁止使用：

```text
outer-test labels
outer-test future SOH
outer-test residual trajectory
outer-test clustering
outer-test nearest-neighbor selection
outer-test hyperparameter selection
```

来决定下一步模型结构。

历史 outer-test 数字已经存在，但本阶段所有 regime-discovery 结论必须来自：

```text
source train / source validation
```

未来如果本阶段通过，再单独锁定新模型，然后做正式 outer evaluation。

---

# 5. 使用哪些 representation

至少审计以下三个固定 representation，不进行 representation 超参搜索。

## R0: Raw SOH prefix baseline

只使用前100圈 SOH：

\[
s_b =
[SOH_{b,1},...,SOH_{b,100}]
\]

标准化方式：

```text
subtract SOH_K
```

即：

\[
s'_b(t)=SOH_{b,t}-SOH_{b,K}.
\]

不得使用未来信息。

## R1: Frozen Moirai mean representation

从现有 No-LoRA frozen Moirai cache 读取：

\[
z_{b,1:100}
\]

直接 masked mean：

\[
e_b^{Moirai}
=
\frac{1}{K}\sum_{t=1}^K z_{b,t}.
\]

允许训练集 PCA 降到：

```text
128 dimensions
```

但 PCA 必须：

```text
fit on source-train only
transform source-val
```

不得 fit on validation。

## R2: B0 pre-decoder representation

优先使用当前 Minimal-REL-TRUE seed2024 source-side best checkpoint。

提取：

```text
after:
LayerNorm + Linear + GELU
2-layer Transformer
masked mean pooling

before:
anchor trajectory MLP
```

即：

\[
e_b^{B0}\in\mathbb{R}^{128}.
\]

这是最重要的 representation。

要求：

```text
checkpoint selected only by source validation
outer test never used
```

如果某 outer fold 缺少可直接复用的 source-side checkpoint，则允许重新训练 seed2024 B0，但只用于 representation extraction，不做 outer test。

---

# 6. 未来轨迹统一表示

不同 battery 剩余寿命不同，不能直接比较原始长度。

对每个 battery 的未来 residual trajectory：

\[
r_b(\tau)=SOH_{K+\tau}-SOH_K
\]

重采样到统一 normalized future-life coordinate：

\[
u \in [0,1].
\]

固定：

```text
L = 64
```

得到：

\[
\tilde r_b \in \mathbb{R}^{64}.
\]

要求：

- 仅用于 source-train/source-val 分析；
- resampling 采用确定性线性插值；
- 不改变原始 SOH 值；
- 不做每条轨迹单独 z-score；
- 保留真实 residual amplitude；
- 可另外计算 shape-only 版本，但只能作为辅助诊断。

同时提取几个只用于解释的 trajectory descriptors：

```text
remaining_horizon_length
end_residual = SOH_EOL - SOH_K
early_future_slope
mid_future_slope
late_future_slope
global_curvature
monotonicity_fraction
recovery_fraction
```

这些 descriptors 不能作为模型输入。

---

# 7. Audit A：Embedding distance 是否对应未来 trajectory distance

对 source-validation query battery \(q\)：

1. 仅在 source-train battery 中搜索邻居；
2. 计算 representation distance；
3. 计算 future residual trajectory distance。

Representation distance：

```text
cosine distance
```

Future trajectory distance：

\[
D_{traj}(i,j)
=
\frac{1}{64}
\|\tilde r_i-\tilde r_j\|_1.
\]

同时报告 L2 作为辅助。

分别计算：

```text
ALL-PAIR
WITHIN-DATASET PAIR
CROSS-DATASET PAIR
```

最重要的是：

```text
CROSS-DATASET PAIR
```

计算每个 fold 的：

```text
Spearman rho(
    embedding_distance,
    future_trajectory_distance
)
```

输出：

```text
R0 raw-SOH
R1 Moirai
R2 B0
```

三者结果。

---

# 8. Audit B：Cross-dataset nearest-neighbor retrieval

这是本阶段最关键的验证。

对每一个 source-validation battery \(q\)：

## 8.1 仅允许跨 dataset 邻居

候选 train batteries 必须满足：

\[
dataset(n) \neq dataset(q).
\]

禁止使用同 dataset battery。

测试：

```text
k = 1
k = 3
k = 5
```

k 只作为诊断，不选择最佳 k 作为最终模型。

## 8.2 Future-shape retrieval quality

对 query 的 top-k cross-dataset nearest neighbors，计算：

\[
D^{NN}_{traj}(q)
=
\frac1k\sum_{n\in NN_k(q)}
D_{traj}(q,n).
\]

对照：

```text
random cross-dataset neighbors
```

随机基线重复：

```text
100 times
```

得到：

\[
D^{random}_{traj}(q).
\]

计算：

\[
Improvement_{retrieval}
=
1-
\frac{D^{NN}_{traj}}
{D^{random}_{traj}}.
\]

如果明显 > 0，说明 prefix embedding 的跨 dataset 邻居确实拥有更相似的未来退化轨迹。

---

# 9. Audit C：Non-parametric future trajectory prediction

进一步做一个**纯诊断 kNN forecaster**。

它不是最终模型，不进行参数学习。

对于 validation query battery \(q\)，使用跨 dataset top-k neighbors 的真实 train future residual trajectories：

\[
\hat r_q(u)
=
\sum_{n\in NN_k(q)}
w_n \tilde r_n(u)
\]

权重：

\[
w_n
=
\frac{\exp(-d(e_q,e_n)/\tau)}
{\sum_j \exp(-d(e_q,e_j)/\tau)}.
\]

固定：

```text
tau = median training neighbor distance
```

tau 只能从 source-train 距离得到。

最终恢复：

\[
\hat{SOH}_q(u)
=
SOH_{q,K}
+
\hat r_q(u).
\]

为了与真实周期序列比较，将 64 点预测插值回 query battery 的真实 future horizon。

计算：

```text
per-battery K=100 future MAPE
dataset mean
equal-dataset macro
```

注意：

这是 source-validation diagnostic，不是 outer result。

---

# 10. kNN 诊断基线

至少比较：

```text
KNN-R0:
raw SOH prefix representation

KNN-R1:
frozen Moirai mean representation

KNN-R2:
B0 pre-decoder representation

GLOBAL-MEAN:
source-train future residual trajectories的全局均值模板

RANDOM-KNN:
随机跨dataset邻居平均

B0-PARAMETRIC:
当前 Minimal-REL-TRUE 在同一 source-validation split 上的正式预测
```

重要：

KNN 的目的不是打败 B0，而是回答：

```text
prefix embedding 邻近性是否具有未来退化预测意义？
```

---

# 11. Audit D：Unsupervised latent regime clustering

只在 source-train representation 上聚类。

固定：

```text
K_cluster = 4
K_cluster = 8
```

两者都报告，不挑最好看的一个。

算法：

```text
KMeans
n_init = 50
random_state = 20260930
```

输入分别测试：

```text
R1 Moirai
R2 B0
```

validation battery 只能：

```text
assign to nearest train-fitted centroid
```

不得把 validation 一起重新聚类。

---

# 12. Cluster 是否真的对应 degradation regime

对每个 cluster，计算：

```text
future residual mean trajectory
future residual std trajectory
remaining horizon distribution
end residual distribution
early/mid/late future slope
curvature
```

核心量：

\[
WithinClusterDispersion
=
\mathbb{E}
[
D_{traj}(i,j)
\mid c_i=c_j
].
\]

与随机等大小 partition 比较：

```text
1000 random partitions
```

报告：

\[
DispersionRatio
=
\frac{WithinClusterDispersion}
{RandomDispersion}.
\]

如果：

\[
DispersionRatio < 1
\]

说明 cluster 中的电池未来退化更相似。

---

# 13. Cluster 不能只等于 dataset ID

dataset ID 仅用于解释，不得作为输入。

报告：

```text
NMI(cluster, dataset)
ARI(cluster, dataset)
cluster dataset entropy
每个 cluster 包含多少 distinct datasets
```

不要机械要求 NMI 必须很低。

正确解释：

```text
高 NMI:
representation 可能主要在编码 dataset identity，需要谨慎

中等 NMI + 低 trajectory dispersion:
可能同时包含 dataset structure 和可用 degradation regime

低 NMI + 低 trajectory dispersion:
最支持 cross-dataset latent regime hypothesis
```

尤其输出每个 cluster 的 dataset composition。

---

# 14. Audit E：跨 dataset regime mixing

对每一个 validation battery：

取：

```text
top-10 nearest source-train batteries
```

计算：

```text
distinct source datasets among top10
cross-dataset neighbor fraction
neighbor future trajectory distance
```

将 validation batteries 分成：

```text
well-supported:
top-k neighbors的future trajectory distance低

poorly-supported:
top-k neighbors的future trajectory distance高
```

检查 poorly-supported batteries 是否也是 B0 validation error 较高的 batteries。

计算：

\[
corr(
B0\ per\ battery\ MAPE,
nearest\ source\ trajectory\ distance
)
\]

以及：

\[
corr(
B0\ per\ battery\ MAPE,
embedding\ nearest\ distance
).
\]

这一步直接验证：

> B0 失败是否与“prefix representation 在 source knowledge 中找不到相似 regime”有关。

---

# 15. Audit F：Hard-case analysis

在 source-validation 层面定义：

```text
top 10% highest B0 per-battery MAPE
```

和：

```text
bottom 10% lowest B0 per-battery MAPE
```

比较：

```text
nearest embedding distance
cross-dataset nearest trajectory distance
cluster size
cluster future dispersion
neighbor diversity
```

不要使用 outer-test battery 来定义 hard/easy case。

目标是验证：

```text
高误差 battery 是否处在 representation support 的稀疏区域，
或者其 nearest regimes 本身未来轨迹高度不一致。
```

---

# 16. Fold protocol

优先使用全部 10 个 canonical LODO outer folds，但所有分析仅在：

```text
source train + source validation
```

上进行。

每个 outer fold：

```text
outer held-out dataset完全不参与本阶段分析
```

对每个 fold：

```text
train representations -> fit PCA / cluster / distance scale / tau
validation representations -> evaluate
```

然后做：

```text
equal-fold macro
```

不要把同一 battery 在不同 outer fold 中的重复 appearance 当作独立统计样本做显著性检验。

如果处理重复 battery 很麻烦，允许先做：

```text
4 representative folds:
HUST
ISU_ILCC
RWTH
MATR
```

作为 P1 screening。

若 P1 信号明确，再扩展到 10 folds。

---

# 17. 两阶段执行

## P0：implementation audit

先检查：

- representation extraction位置正确；
- B0 embedding确实来自 decoder之前；
- no metadata leakage；
- no outer-test access；
- future trajectory仅用于source train/val分析；
- PCA只fit train；
- KMeans只fit train；
- kNN neighbors只来自train；
- cross-dataset kNN严格排除query dataset；
- 所有 normalization/tau 只由train计算；
- deterministic rerun一致。

输出：

```text
audit/LATENT_REGIME_P0.md
audit/LATENT_REGIME_P0.json
```

## P1：4-fold screening

先跑：

```text
HUST
ISU_ILCC
RWTH
MATR
```

只做：

```text
R0
R1
R2
Audit A
Audit B
Audit C
Audit D
Audit E
```

不做任何新模型训练，除非缺少 B0 source-side seed2024 checkpoint。

输出：

```text
report/LATENT_REGIME_P1_REPORT.md
results/latent_regime_p1/
```

---

# 18. P1 成功判据

本阶段不是追求所有指标都完美，而是判断“latent-regime-conditioned architecture”是否值得继续。

下面三类证据中至少满足 2 类，才进入 P2：

## Gate 1：Cross-dataset retrieval

B0 embedding R2：

```text
cross-dataset NN future-trajectory distance
```

相对 random cross-dataset neighbors 至少降低：

```text
15%
```

且 4 folds 中至少：

```text
3/4 positive
```

## Gate 2：Embedding-future geometry

R2 的 cross-dataset：

```text
Spearman |rho| >= 0.20
```

且方向正确：

```text
embedding越近 -> future trajectory越近
```

至少 3/4 folds 成立。

## Gate 3：kNN predictive value

R2 cross-dataset kNN anchored forecaster 相对：

```text
GLOBAL-MEAN residual template
```

在 4-fold source-validation macro 上至少提升：

```text
0.15 MAPE pp
```

且不应只由单一 fold 贡献。

如果三类 gate 全部失败：

```text
STOP
LATENT_REGIME_HYPOTHESIS = UNSUPPORTED
```

不要继续做 prototype/expert network。

---

# 19. P2：10-fold confirmatory audit

仅当 P1 通过。

扩展到全部 10 folds。

需要输出：

```text
per-fold
macro
median
bootstrap CI
positive fold count
```

对 retrieval improvement、distance correlation、kNN gain 做：

```text
10,000 fold-level bootstrap
```

注意 fold 数只有10，CI只作为描述性不确定性，不夸大统计意义。

---

# 20. 最终状态判定

## STRONG

同时满足：

```text
cross-dataset retrieval improvement >= 20%
embedding-future rho >= 0.25
R2 kNN beats global mean >= 0.20 pp
>= 7/10 folds方向一致
```

解释：

```text
现有 prefix representation 中存在稳定、可跨 dataset 重用的 latent degradation regimes
```

下一阶段可以进入：

```text
prototype bank / regime-conditioned expert architecture
```

## PROMISING

至少两个主要信号成立，但强度中等。

下一阶段允许设计一个非常小的：

```text
prototype-conditioned residual head
```

先做 development screening。

## INCONCLUSIVE

只有单一指标成立，或者收益高度集中在少数 folds。

不要直接发明复杂 expert network。

## UNSUPPORTED

跨 dataset 邻居未来并不更相似，或者 B0 embedding 对 future regime 没有稳定关系。

停止 latent-regime route。

---

# 21. 如果通过，下一阶段架构只能从最小版本开始

本阶段不实现下一代网络。

但最终报告最后必须给出基于证据的建议：

如果 latent regime hypothesis 成立，下一阶段只允许先做：

```text
Frozen Moirai
-> current B0 temporal encoder
-> prototype similarity
-> small regime-conditioned residual modulation
-> same SOH anchor decoder
```

禁止一上来实现：

```text
large MoE
many experts
domain adversarial loss
metadata encoder
LLM condition encoder
dataset-specific experts
复杂 memory bank
多辅助损失
```

所有新模块必须围绕本阶段验证出的 representation geometry 设计。

---

# 22. Required outputs

```text
src/analysis/latent_regime/
    extract_embeddings.py
    trajectory_geometry.py
    cross_dataset_knn.py
    cluster_audit.py

scripts/
    run_latent_regime_p1.py
    run_latent_regime_p2.py
    finalize_latent_regime_audit.py

audit/
    LATENT_REGIME_P0.md
    LATENT_REGIME_P0.json

results/
    latent_regime_p1/
    latent_regime_p2/

report/
    LATENT_REGIME_P1_REPORT.md
    LATENT_REGIME_FINAL_REPORT.md
```

CSV/JSON 至少包含：

```text
per_battery_embedding.csv
per_battery_future_descriptors.csv
per_fold_distance_correlations.csv
per_fold_cross_dataset_knn.csv
cluster_composition.csv
cluster_future_dispersion.csv
hard_case_analysis.csv
FINAL_SUMMARY.json
```

---

# 23. Required plots

只生成诊断图，不做论文美化。

至少：

1. `PCA/UMAP of B0 prefix embeddings`
   - 点颜色按 cluster
   - 点形状或边框按 dataset
   - 用于观察 cluster 是否简单等于 dataset

2. `Cluster mean future residual trajectories`
   - 每个 cluster 一条 mean + uncertainty band

3. `Embedding distance vs future trajectory distance`
   - cross-dataset pairs
   - 报 Spearman rho

4. `Nearest-neighbor future trajectories`
   - 随机选若干 validation query
   - 画 query GT future residual
   - top-3 cross-dataset neighbor futures
   - kNN averaged prediction

5. `B0 error vs source-support distance`
   - 看高误差 battery 是否处在 support gap

图仅用于审计，不得通过看图后手动改 cluster K、距离函数或模型结构。

---

# 24. 最终报告必须回答的 10 个问题

1. B0 pre-decoder embedding 是否比 raw-SOH prefix 更能反映 future residual similarity？
2. B0 embedding 是否比 raw Moirai mean 更强？
3. 跨 dataset nearest neighbors 是否真的拥有更相似的未来退化轨迹？
4. 这种关系在多少 folds 上稳定？
5. latent clusters 是否只是 dataset ID 的替代品？
6. cluster 内 future residual dispersion 是否显著低于随机 partition？
7. cross-dataset kNN 是否具有实际 trajectory prediction value？
8. B0 高误差 battery 是否对应 representation support 缺失？
9. 是否存在多个 dataset 共享同一 degradation regime 的证据？
10. 基于证据，下一阶段是否值得做 prototype/regime-conditioned architecture？

最后必须给出：

```text
STRONG
PROMISING
INCONCLUSIVE
UNSUPPORTED
```

之一。

---

# 25. 禁止事项

禁止：

- 新增任何显式电池 metadata；
- 使用 outer-test future labels 做机制发现；
- 使用 dataset ID 作为模型输入；
- 把 dataset 直接当 degradation regime；
- 在 audit 中训练复杂新网络；
- 根据 outer结果调 cluster 数；
- 根据某个 fold结果修改距离函数；
- 把未来 trajectory descriptors 喂给 representation encoder；
- 把未来 trajectory cluster label 当输入；
- 对 B1-RDE 做继续修补；
- 改变 K=100；
- 改变现有 LODO split；
- 改变 SOH anchor 任务定义。

---

# 26. Research principle

本阶段要回答的不是：

```text
哪个数据集和哪个数据集更像？
```

而是：

\[
\boxed{
\text{仅看前100圈观测，模型能否识别与未来退化轨迹相关、并且跨dataset复用的 latent regime？}
}
\]

如果答案是 yes，下一代网络应当：

```text
识别差异 -> 根据 latent regime 自适应预测
```

而不是：

```text
消除差异 -> 强行把所有 battery 对齐
```

如果答案是 no，则不要继续 prototype / expert / routing 路线。
