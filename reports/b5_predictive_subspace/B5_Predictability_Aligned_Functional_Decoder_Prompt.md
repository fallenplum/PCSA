# B5 Experiment Prompt
## Predictability-Aligned Functional Subspace Decoder (PAFSD)
### 从“方差最大的未来模式”转向“前100圈真正能够预测的未来模式”

你正在 `fallenplum/PCSA` 仓库中继续当前电池 SOH future-trajectory forecasting 研究。

当前正式强基线：

```text
B0 = Minimal-REL-TRUE
Frozen original Moirai
Battery-adapter OFF
LoRA OFF
K = 100
formal paper metric = 3.430013% dataset-macro MAPE
```

已有机制审计：

```text
B1-RDE   -> UNSUPPORTED
B2 latent-regime/prototype -> INCONCLUSIVE
B3-HCQD  -> UNSUPPORTED

B4 Target Geometry:
    future residual target 确实高度低维
    rank5 validation EVR ≈ 0.9515
    rank8 validation EVR ≈ 0.9658
    normalized-life rank5 EVR ≈ 0.9762
    rank8 oracle reconstruction MAPE ≈ 0.3542%

B4-LRFD:
    frozen unsupervised rank8 basis
    -> only 2/4 folds improve
    -> macro gain vs B0 = +0.021658 pp
    -> UNSUPPORTED
```

B4 还暴露出一个关键事实：

```text
不同 low-rank coefficients 的 prefix predictability 极不均衡。
```

尤其第 2 个 coefficient 在 4 folds 上都稳定可预测：

```text
Pearson ≈ 0.51~0.64
Spearman ≈ 0.53~0.65
```

但其余多数 coefficient 相关性弱、接近 0，甚至为负。

因此 B5 验证新的核心假设：

> **Reconstruction-optimal target basis（例如 PCA/unsupervised low-rank basis）不一定是 forecasting-optimal basis。**
>
> 未来轨迹的 target coordinates 应该由“前100圈 prefix representation 对哪些未来方向可预测”共同决定，而不是只按 future trajectory variance 排序。

核心：

\[
\boxed{
\text{variance-optimal future subspace}
\neq
\text{predictability-optimal future subspace}
}
\]

B5 要学习一个：

\[
\boxed{
\text{Predictability-Aligned Functional Subspace}
}
\]

使低维 future basis 同时满足：

1. 能表示真实 future residual trajectory；
2. 能从 prefix representation 预测其 coordinates；
3. 不依赖任何额外 metadata；
4. 不使用 validation/test future labels 构造部署模型。

---

# 0. 研究边界锁死

保持现有任务：

```text
K = 100
输入 = 当前 protocol 已有的前100圈观测
输出 = cycle 101 到 EOL 的 future SOH trajectory
SOH_K = 可观测 anchor
Hmax = 5000
```

禁止加入：

```text
temperature
electrode material
electrolyte
manufacturer
C-rate
charge/discharge protocol ID
dataset ID
chemistry label
任何 aging-condition metadata
```

禁止继承：

```text
B1 RDE
B2 prototypes / routing / experts
B3 HCQD
Battery-LoRA
domain adversarial loss
```

Frozen Moirai 保持不变。

---

# 1. B5 与 B4 的根本区别

B4 先从 future targets 独立学习：

\[
R \approx C\Phi
\]

其中 \(\Phi\) 只优化 reconstruction。

然后再训练：

\[
h_{\text{prefix}}\rightarrow \hat C.
\]

这存在 mismatch：

```text
最能解释 future variance 的方向
未必是最能从 prefix 预测的方向。
```

B5 直接优化：

\[
\hat r_b(\tau)
=
\mu(\tau)
+
f_\theta(h_b)^\top\Phi(\tau)
\]

其中：

- \(h_b\)：B0 pooled prefix representation；
- \(f_\theta\)：low-dimensional coefficient predictor；
- \(\Phi\)：trainable functional basis；
- \(\mu\)：source-train mean residual；
- coefficient predictor 与 basis 在 source-train 上通过 trajectory prediction loss 联合学习。

因此 basis 不再是 reconstruction-only basis，而是：

```text
predictability-aligned basis
```

---

# 2. 一个非常重要的数学限制

不要只在 B4 rank8 basis 内做 rotation。

原因：

若：

\[
\Phi' = Q\Phi
\]

其中 \(Q\) 可逆/正交，那么一个足够灵活的 coefficient head 可以同时学习：

\[
c' = Q^{-T}c.
\]

纯 rotation 不改变可表达子空间，也不会真正解决 B4 的问题。

因此 B5 必须允许：

\[
\boxed{
\text{rank8 output subspace 本身发生改变}
}
\]

而不仅是重新排列/旋转 B4 的 8 个 basis vectors。

---

# 3. 阶段划分

```text
P0: implementation + leakage audit

P1: Predictability-Aligned Subspace Audit
    固定 B0 prefix embeddings
    source-train only
    比较 unsupervised B4 basis vs supervised predictive subspace

P2: End-to-end B5 development screening
    4 folds × seed2024
    outer test sealed

P2B: pre-outer confirmatory development
    其余 6 folds × seed2024
    只有 P2 通过才运行
    防止连续在同4个 development folds 上研究性过拟合

P3: formal 10-fold × 3-seed outer evaluation
    只有 P2 + P2B 都通过后才运行
```

---

# 4. P0 audit

必须检查：

1. B5 使用原始 No-LoRA frozen Moirai cache；
2. B5 prefix encoder 与 B0 完全一致；
3. masked mean pooling 与 B0 完全一致；
4. SOH anchor 无 off-by-one；
5. residual target 从 cycle K+1 开始；
6. validation/test future labels 不进入 predictive basis training；
7. outer test 在 P1/P2/P2B 完全 sealed；
8. trainable basis 使用 absolute future offset，不使用 true EOL；
9. output shape `[batch,5000]`；
10. trajectory mask 与 B0 相同；
11. basis rank 固定为 8；
12. basis parameterization 不只是 B4 rank8 basis 的 8×8 rotation；
13. strict deterministic mode 生效；
14. masked loss reduction 用 float32；
15. paper metric 与正式 `3.430013%` 口径一致。

输出：

```text
audit/B5_PAFSD_P0.md
audit/B5_PAFSD_P0.json
```

任一项失败则停止。

---

# 5. P1：Predictability-Aligned Subspace Audit

## 5.1 folds

使用：

```text
HUST
ISU_ILCC
RWTH
MATR
```

固定：

```text
seed = 2024
K = 100
```

只使用各 fold 的：

```text
source-train
source-validation
```

outer test 不可访问。

---

# 6. Prefix representation

复用匹配的 B0 development checkpoint。

提取 source-train 和 source-validation 的：

```text
after B0 2-layer Transformer
after B0 masked mean pooling
before trajectory head
```

得到：

\[
h_b\in\mathbb R^{128}.
\]

如果缺少 checkpoint，可按原 B0 protocol 重训 seed2024，但：

```text
checkpoint selection only by source validation K=100
outer test remains sealed
```

P1 之后 B0 embedding extractor 冻结。

---

# 7. P1-A：Unsupervised baseline

复用 B4 的：

```text
rank8 source-train-only low-rank basis
```

记为：

\[
\Phi_{\text{PCA-like}}.
\]

为了公平，不直接使用 B4 的 nonlinear coefficient head。

在 source-train 上训练固定形式的线性/ridge coefficient predictor：

\[
\hat c = Wh+b.
\]

固定 ridge：

```text
lambda = 1e-3
```

得到：

\[
\hat r = \mu + \hat c^\top\Phi_{\text{PCA-like}}.
\]

评估 source-validation K=100 MAPE。

记为：

```text
P1-U = UnsupervisedBasis + LinearPredictor
```

---

# 8. P1-B：Predictive low-rank factorization

学习：

\[
W\in\mathbb R^{128\times 8}
\]

和：

\[
\Phi\in\mathbb R^{8\times5000}
\]

使：

\[
\hat r_b
=
\mu
+
(h_bW+b)^\top\Phi.
\]

只用 source-train。

优化：

\[
\mathcal L_{pred}
=
\frac{
\sum_{b,\tau}
M_{b,\tau}
[r_b(\tau)-\hat r_b(\tau)]^2
}{
\sum_{b,\tau}M_{b,\tau}
}.
\]

加：

### Basis orthogonality

\[
\mathcal L_{orth}
=
\left\|
\Phi\Phi^\top-I
\right\|_F^2.
\]

### Basis smoothness

\[
\mathcal L_{smooth}
=
\sum_j
\|\Delta^2\phi_j\|_2^2.
\]

总损失：

\[
\mathcal L
=
\mathcal L_{pred}
+
10^{-3}\mathcal L_{orth}
+
10^{-4}\mathcal L_{smooth}
+
10^{-4}\|W\|_F^2.
\]

此处 rank 固定：

```text
R = 8
```

不得 sweep。

---

# 9. Basis parameterization

B5 不要直接让每个 \(\phi_j\) 有 5000 个完全自由参数。

采用固定 cubic B-spline/Fourier-smooth parameterization 二选一，优先 cubic B-spline：

```text
basis_control_points = 64
rank = 8
```

即：

\[
\phi_j(\tau)
=
\sum_{m=1}^{64}a_{jm}B_m(\tau).
\]

这里 \(B_m(\tau)\) 是固定 absolute-horizon spline basis。

优点：

```text
不使用 true EOL
自然平滑
参数少
允许输出子空间偏离 B4 PCA basis
```

禁止根据 validation 改 control-point 数量。

---

# 10. P1-B 初始化

为了避免把提升归因于随机初始化，固定做两种训练初始化，但不是超参筛选：

```text
Init-1: project B4 rank8 basis into 64-control-point spline space
Init-2: deterministic small orthogonal random spline coefficients
```

两者都必须报告。

最终 P1 评价使用：

```text
two-init mean
```

不得挑表现更好的初始化作为模型。

如果两种初始化差异 >0.20 pp，则标记：

```text
OPTIMIZATION_UNSTABLE
```

并停止 P2。

---

# 11. P1 评价

比较：

```text
P1-U:
B4 unsupervised rank8 basis + linear coefficient predictor

P1-P:
predictability-aligned rank8 subspace + same linear coefficient predictor form
```

注意 P1-P 中 W 与 basis 联合 source-train 优化。

source-validation 上报告：

```text
per-battery K100 MAPE
fold mean
4-fold macro
MAE
RMSE
```

还要报告：

```text
B4 basis vs predictive basis principal angles
subspace projection distance
basis smoothness
```

用于证明 B5 不只是原 basis rotation。

---

# 12. P1 Gate

进入 P2 必须全部满足：

```text
P1-P beats P1-U by >= 0.10 MAPE pp macro
P1-P improves >= 3/4 folds
no fold regresses by >0.15 pp
two-init difference <= 0.20 pp
```

同时至少满足一个表示证据：

```text
largest principal angle between B4 and predictive subspace >= 10 degrees
OR
projection-matrix Frobenius distance >= 0.20
```

如果 predictive subspace 与 B4 子空间几乎相同，则结论为：

```text
NO_MEANINGFUL_SUBSPACE_REALIGNMENT
```

停止，不进入 P2。

---

# 13. P2：End-to-End B5 PAFSD

只有 P1 PASS 后执行。

B5 architecture：

```text
Frozen original Moirai
-> B0 LayerNorm + Linear(1152->128) + GELU
-> B0 cycle-position embedding
-> B0 2-layer pre-norm Transformer
-> B0 masked mean
-> coefficient head
-> trainable smooth rank8 functional basis
-> SOH_K + residual trajectory
```

---

# 14. Coefficient head

保持和 B4 一致，避免新增变量：

```text
Linear(128 -> 64)
GELU
Dropout(0.2)
Linear(64 -> 8)
```

---

# 15. Trainable functional basis

使用：

```text
rank = 8
64 cubic B-spline control points per basis
absolute future offset only
```

source-train mean residual：

```text
mu_train[tau]
```

作为 frozen buffer。

预测：

\[
\hat r_b(\tau)
=
\mu_{train}(\tau)
+
\sum_{j=1}^{8}
\hat c_{b,j}\phi_j(\tau).
\]

最终：

\[
\boxed{
\hat{SOH}_{K+\tau}
=
SOH_K+\hat r_b(\tau)
}
\]

---

# 16. P2 训练目标

主损失完全沿用 B0 masked trajectory MSE：

\[
\mathcal L_{traj}.
\]

附加：

\[
\mathcal L
=
\mathcal L_{traj}
+
10^{-3}\mathcal L_{orth}
+
10^{-4}\mathcal L_{smooth}.
\]

不要增加：

```text
coefficient oracle loss
future-label coefficient supervision
contrastive loss
domain loss
auxiliary classification
```

---

# 17. Basis initialization

P2 使用 P1 中已规定的两种初始化，各自训练一次：

```text
Init-1: B4-basis projected spline init
Init-2: deterministic orthogonal random init
```

P2 的 fold result 定义为：

```text
两种 init 的 prediction ensemble average
```

而不是挑最好的一种。

这样避免 initialization selection bias。

如果不希望 ensemble 增加正式模型复杂度，则允许用：

```text
two-init mean metric 仅作为稳定性判定，
最终 architecture lock 固定 Init-1
```

但必须在 architecture lock 前决定，不能看 outer test 后决定。

优先推荐：

```text
最终模型固定 Init-1
Init-2 仅稳定性审计
```

---

# 18. P2 matched development

四 folds：

```text
HUST
ISU_ILCC
RWTH
MATR
```

seed：

```text
2024
```

比较：

```text
B0 = Minimal-REL-TRUE
B4 = frozen unsupervised LRFD
B5 = predictability-aligned functional decoder
```

B0/B4 已有 matched development 数字时直接复用。

训练设置：

```text
batch_size = 512
AdamW
lr = 5e-4
weight_decay = 0.01
epochs = 40
patience = 15
dropout = 0.2
AMP = on
strict deterministic = true
selection = validation context_100_mape_percent
```

禁止 hyperparameter sweep。

---

# 19. P2 success gate

Primary comparison 是 B5 vs B0。

必须全部满足：

```text
B0-B5 macro delta >= +0.10 pp
B5 improves >= 3/4 folds vs B0
hard_delta(HUST,ISU_ILCC) >= 0
neither RWTH nor MATR regresses by >0.15 pp
```

Secondary comparison：

```text
B5 beats B4-LRFD macro by >= +0.05 pp
B5 beats B4 on >=3/4 folds
```

若 primary 或 secondary 任一失败：

```text
B5 = UNSUPPORTED
STOP
do not open outer test
```

不得修改 rank、spline knots、loss weight。

---

# 20. P2 diagnostics

每 fold 保存：

```text
basis functions
basis principal angles vs B4
basis subspace distance
coefficient distributions
basis contribution norm
coefficient sensitivity
per-horizon error
per-battery MAPE
```

为了直接验证 B4 的失败机制，还要计算：

对 source-validation battery 的 oracle coefficients，仅用于 diagnostic：

```text
predicted-vs-oracle Pearson/Spearman per coefficient
```

但 B5 basis 是新 basis，所以 oracle coefficients 必须针对 B5 train-fitted basis 单独求解。

不得用于 training。

重点回答：

```text
B5 是否使多个 coefficient 都变得更可预测，
而不是仍然只有单个 coefficient 有信号？
```

---

# 21. P2B：pre-outer confirmatory development

由于 B1/B2/B3/B4 已多次使用同一组 4-fold development screening，为降低 research overfitting 风险：

只有 P2 PASS 后，必须在另外 6 个 LODO configurations 上做一次确认：

```text
CALCE
MICH
SNL
Stanford_2
Tongji
UL_PUR
```

仍然：

```text
seed=2024
source train/validation only
outer test sealed
```

不允许修改任何 architecture/hyperparameter。

---

# 22. P2B Gate

合并全部 10 development configurations：

```text
B5 vs B0 macro delta >= +0.08 pp
>=7/10 configurations improve
worst single-config regression <=0.20 pp
hard-4 development mean does not regress
```

如果失败：

```text
B5 = INCONCLUSIVE/UNSUPPORTED
STOP
do not open outer test
```

如果通过：

```text
freeze source code
freeze config
freeze basis parameterization
freeze all loss weights
write B5_ARCHITECTURE_LOCK.json
```

之后才能进入 P3。

---

# 23. P3：Formal 10-fold × 3-seed outer evaluation

仅 P2 + P2B 都 PASS 后执行：

```text
10 LODO folds × seeds {42,2024,3407}
= 30 B5 fits
```

每 fold/seed：

1. source-train only；
2. source-validation only for checkpoint selection；
3. basis 与 coefficient predictor jointly trained only under training protocol；
4. write VALIDATION_LOCK；
5. freeze checkpoint；
6. outer test evaluate once；
7. 不得根据 outer result 重跑。

---

# 24. Formal metric

使用正式 paper metric：

\[
MAPE_{b,s}
=
\frac{1}{T_b-K}
\sum_{t=K+1}^{T_b}
\left|
\frac{\hat y_{b,s,t}-y_{b,t}}
{y_{b,t}}
\right|\times100.
\]

聚合：

```text
seed average within battery
-> battery mean within held-out dataset
-> equal-dataset macro
```

正式 B0：

```text
3.430013%
```

报告：

\[
\Delta_{B5}
=
3.430013-MAPE_{B5}
\]

以及 relative reduction。

旧 `3.987%` point-weighted diagnostic 禁止作为主比较。

---

# 25. Formal interpretation

```text
STRONG:
    B5 improves >= +0.20 pp vs 3.430013
    >=7/10 datasets improve
    hard-4 mean does not regress
    paired hierarchical bootstrap 95% CI excludes 0

PROMISING:
    +0.10 <= gain < +0.20 pp
    >=6/10 datasets improve
    no major hard-domain regression

WEAK/INCONCLUSIVE:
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

# 26. Formal paired bootstrap

若 B0/B5 paired per-battery outputs 可用：

```text
10,000-repeat hierarchical paired bootstrap
dataset -> battery
```

seed 已先在 battery 内平均。

报告：

```text
paired delta
95% CI
P(delta>0)
```

---

# 27. 参数和效率

报告：

```text
B0 trainable params
B4 trainable params
B5 trainable params
basis parameter count
training time
inference time
peak VRAM
```

B5 仍需保持小模型。

目标：

```text
B5 trainable params <= 0.55M
```

若超过，不允许加宽 encoder/head，只能简化 basis parameterization。

---

# 28. Required plots

P1：

1. B4 vs predictive-basis validation MAPE；
2. principal angles between subspaces；
3. B4 basis vs predictive basis functions；
4. predictive basis smoothness；
5. per-fold subspace distance。

P2：

6. B0/B4/B5 per-fold MAPE；
7. B5 predicted-vs-oracle coefficient correlations；
8. basis functions after training；
9. coefficient distributions；
10. per-horizon error；
11. representative reconstructed future trajectories。

P3 若开启：

12. formal per-dataset MAPE；
13. paired per-battery delta；
14. B0 vs B5 trajectory examples；
15. bootstrap delta distribution。

图不得参与模型选择。

---

# 29. Required outputs

```text
src/analysis/predictive_subspace/
    predictive_factorization.py
    subspace_metrics.py
    spline_basis.py

src/models/b5_pafsd/
    __init__.py
    model.py
    functional_basis.py

scripts/
    audit_b5_p0.py
    run_b5_predictive_subspace_p1.py
    run_b5_dev_p2.py
    run_b5_confirmatory_dev_p2b.py
    run_b5_outer_p3.py
    finalize_b5.py

audit/
    B5_PAFSD_P0.md
    B5_PAFSD_P0.json

results/
    b5_predictive_subspace/
    b5_pafsd_dev/
    b5_pafsd_confirmatory_dev/
    b5_pafsd_formal/

report/
    B5_PREDICTIVE_SUBSPACE_REPORT.md
    B5_PAFSD_DEV_REPORT.md
    B5_PAFSD_CONFIRMATORY_REPORT.md
    B5_PAFSD_FORMAL_REPORT.md

configs/
    B5_ARCHITECTURE_LOCK.json
```

---

# 30. Final report 必须回答

1. B4 的 reconstruction-optimal subspace 与 B5 predictability-aligned subspace 是否真正不同？
2. B5 subspace 是否在相同 linear predictor 下比 B4 basis 更容易从 prefix 预测？
3. 这种提升在多少 folds 稳定？
4. B5 是否使多个 latent coefficients 变得可预测，而不是只有 coefficient #2？
5. B5 是否超过 B4-LRFD？
6. B5 是否超过 B0？
7. hard domains 是否得到改善？
8. repeated-development confirmation（P2B）是否仍成立？
9. B5 参数/运行时间相对 B0 是否合理？
10. 若进入 P3，formal MAPE 是多少？
11. 相对 3.430013% 的 absolute/relative improvement 是多少？
12. 是否足以把“predictability-aligned degradation coordinates”作为最终网络核心创新？

---

# 31. 禁止事项

严禁：

- outer-test future label 参与 basis/subspace learning；
- validation future label 参与 predictive basis training；
- true EOL 作为部署 coordinate；
- rank sweep；
- spline-control-point sweep；
- orth/smooth loss weight sweep；
- 看 validation 后换 rank；
- 看 outer 后改 architecture；
- 只在 B4 rank8 basis 内做 rotation 并称为新 subspace；
- 使用 oracle coefficients 监督训练；
- 加 B1/B2/B3；
- 加额外 battery metadata；
- 改 Frozen Moirai；
- 加 LoRA；
- 修改 B0 encoder width/depth；
- 用旧 3.987% 替代正式 3.430013%。

---

# 32. Research principle

B5 不是“把 B4 basis 改成可训练”这么简单。

它验证的是：

\[
\boxed{
\text{未来轨迹最重要的方向，不一定是未来方差最大的方向；}
}
\]

真正需要的是：

\[
\boxed{
\text{从早期 prefix 最可识别、同时仍能表达未来轨迹的 degradation coordinates。}
}
\]

只有当：

```text
predictability-aligned subspace
>
unsupervised low-rank subspace
```

并且：

```text
B5 > B4
B5 > B0
```

都成立时，才能把这一机制发展为最终 battery-specific architecture 的核心。
