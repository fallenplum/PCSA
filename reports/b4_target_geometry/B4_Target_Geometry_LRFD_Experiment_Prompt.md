# B4 Prompt — Future Residual Target Geometry + Low-Rank Functional Decoder (LRFD)

你正在 `fallenplum/PCSA` 仓库中继续当前电池退化轨迹预测研究。

当前正式强基线锁定为：

```text
B0 = Minimal-REL-TRUE
Frozen original Moirai
Battery-adapter OFF
LoRA OFF
K = 100
paper metric = 3.430013% dataset-macro MAPE
```

已完成方向审计：

```text
B1-RDE -> UNSUPPORTED
B2 latent-regime/prototype -> INCONCLUSIVE，不进入 prototype/expert/routing
B3 HCQD -> UNSUPPORTED，0/4 development folds improve，macro delta=-0.156640 pp
```

因此 B4 不再增加 encoder、attention、routing 或额外 metadata。

本阶段只验证一个新的独立假设：

> SOH_K anchor 去除了绝对健康状态自由度以后，future residual trajectory 可能位于一个很低维的函数子空间。当前 B0 预测 128 个 trajectory anchors 可能过参数化；更合理的 decoder 可能只需要预测少量 latent degradation coefficients，再由 source-train 学到的 basis 重建整条未来轨迹。

定义：

\[
r_b(\tau)=SOH_{b,K+\tau}-SOH_{b,K}.
\]

假设：

\[
\boxed{
r_b(\tau)\approx \mu(\tau)+\sum_{j=1}^{R}c_{b,j}\phi_j(\tau),\qquad R\ll128
}
\]

B4 必须先验证 target geometry，再决定是否训练低秩 decoder。

---

## 0. 硬边界

保持现有任务：

```text
K=100
输入 = 当前 protocol 已有的前100圈观测
输出 = cycle 101 到 EOL 的 future SOH trajectory
SOH_K = 合法可观测 anchor
```

不得增加：

```text
temperature
electrode materials
electrolyte
manufacturer
cell type
nominal capacity metadata
C-rate
charge/discharge protocol ID
dataset ID
chemistry label
任何 aging-condition metadata
```

不得继承：

```text
B1 RDE
B2 prototype/router/expert
B3 HCQD
Battery-LoRA
domain adversarial loss
```

---

# 1. 阶段划分

```text
P0: implementation/leakage audit

P1: Future Residual Target Geometry Audit
    只使用 source train / source validation
    不训练新预测网络
    outer test 完全 sealed

P2: Low-Rank Functional Decoder development screening
    仅 P1 通过后执行
    4 folds × seed2024
    outer test 仍 sealed

P3: Formal 10-fold × 3-seed outer evaluation
    仅 P2 通过后执行
```

不要跨 gate。

---

# 2. P1/P2 folds

固定：

```text
HUST
ISU_ILCC
RWTH
MATR
```

固定：

```text
seed=2024
```

basis 只能由对应 fold 的 source-train future targets 拟合。

source-validation 只用于评估。

outer held-out test 不得 materialize。

---

# 3. Future residual matrix

对每个 battery：

\[
r_b(\tau)=SOH_{b,K+\tau}-SOH_{b,K},
\qquad \tau=1,\ldots,T_b-K.
\]

固定与 B0 相同：

```text
Hmax = 5000
```

构造：

```text
R[b,tau] = residual target
M[b,tau] = valid future mask
```

禁止：

```text
把 zero padding 当真实 residual
EOL 后 forward-fill
使用 validation/test horizon statistics 拟合 basis
```

所有 target-geometry loss 必须显式 mask。

---

# 4. P1-A：Masked Low-Rank Factorization

只用 source-train 拟合：

\[
\hat r_i(\tau)
=
\mu(\tau)+\sum_{j=1}^{R}c_{ij}\phi_j(\tau).
\]

固定 rank set：

```text
RANKS = [1,2,3,5,8,16,32]
```

不得看到 validation 后修改 rank set。

目标：

\[
\mathcal L
=
\frac{
\sum_{i,\tau}M_{i,\tau}
[r_i(\tau)-\mu(\tau)-c_i^\top\phi(\tau)]^2
}{
\sum_{i,\tau}M_{i,\tau}
}
+
10^{-4}\|C\|_F^2
+
10^{-4}\sum_j\|\Delta^2\phi_j\|_2^2.
\]

允许 deterministic weighted ALS 或 deterministic gradient optimization。

要求：

```text
source-train only
fixed seed
deterministic
basis scale normalized
```

建议每个 basis vector 在 train valid support 上 unit L2 norm。

---

# 5. Validation oracle reconstruction：只用于 target-space capacity

对 source-validation battery，保持 train-fitted `mu, Phi` 冻结。

允许使用完整 validation future residual 仅为 geometry diagnostic，拟合 oracle coefficients：

\[
c_b^*
=
\arg\min_c
\sum_{\tau:M_{b,\tau}=1}
[r_b(\tau)-\mu(\tau)-c^\top\phi(\tau)]^2
+10^{-6}\|c\|_2^2.
\]

然后：

\[
\hat r_b^{oracle}=\mu+\Phi^\top c_b^*.
\]

必须明确标记：

```text
ORACLE_TARGET_SPACE_ONLY
VALIDATION_FUTURE_LABELS_USED_FOR_COEFFICIENT_FIT
NOT A DEPLOYMENT MODEL
```

不得把 oracle coefficient 当模型输入或正式预测结果。

---

# 6. P1-A 指标

对每个 rank 报告：

### Masked EVR

\[
EVR_R = 1-\frac{SSE_R}{SSE_\mu}.
\]

报告：

```text
train weighted EVR
validation weighted EVR
validation per-battery-equal EVR
```

### Oracle SOH reconstruction MAPE

恢复：

\[
\hat{SOH}_{K+\tau}=SOH_K+\hat r(\tau).
\]

计算：

```text
per-battery future MAPE
source-validation mean
```

同时报告：

```text
residual MAE
residual RMSE
```

---

# 7. P1-B：Normalized-life shape audit（descriptive only）

目的：区分 trajectory shape complexity 与 remaining-horizon variation。

把每条 source train/val future residual 重采样到：

```text
64 points on u in [0,1]
```

这里允许使用真实 EOL，但必须显式标记：

```text
DESCRIPTIVE_ONLY_TRUE_EOL_USED
```

绝对禁止把这个 normalized-life coordinate 用于后续部署 decoder。

只在 source-train fit PCA。

固定：

```text
ranks=[1,2,3,5,8,16]
```

报告：

```text
train cumulative EVR
validation reconstruction EVR
rank for 90%
rank for 95%
rank for 98%
```

---

# 8. P1-C：Generic smooth-function controls

需要判断 low-rank basis 是否只是“SOH 很平滑”的平凡结果。

在 validation target space 做 oracle reconstruction：

```text
C0: residual = 0
C1: linear polynomial in absolute future offset
C2: quadratic polynomial
C3: cubic polynomial
```

C1-C3 的 coefficients 可以用 validation full future 做 oracle least squares，但必须标记为 target-space capacity control。

比较：

```text
MAPE
MAE
RMSE
```

关键问题：

```text
learned rank5/rank8 basis 是否明显优于 quadratic/cubic generic smooth curves？
```

---

# 9. P1-D：Deployment-valid SOH-only sanity controls

为了判断任务是否只是 SOH prefix 很容易外推，加入不训练、只用 prefix 的控制：

```text
S0 Persistence:
    y_hat = SOH_K

S1 Recent Linear:
    last 20 observed SOH points 做 OLS
    向未来 absolute cycle offset 外推

S2 Recent Quadratic:
    last 50 observed SOH points做二次拟合
    向未来外推
```

要求：

```text
只用 t<=K
不使用未来 labels
不使用真实 EOL
不做 test-aware clipping
```

如果外推爆炸，直接报告真实失败。

这些不是 P1 唯一 gate，但要回答“任务是不是简单外推就够”。

---

# 10. P1-E：Coefficient structure

对 train coefficients 和 validation oracle coefficients 报告：

```text
mean/std
pairwise correlation
covariance effective rank
coefficient histograms
```

检查是否：

```text
rank8 实际只有1-2个 coefficient 在变化
```

dataset label 只能用于 post-hoc coloring，不得用于任何 predictor。

---

# 11. P1 Gate

至少通过 3/5 才进入 P2。

### Gate A — rank8 low-dimensionality

```text
4-fold macro validation rank8 EVR >= 0.97
>=3/4 folds rank8 EVR >= 0.95
```

### Gate B — rank8 capacity sufficient

```text
rank8 oracle reconstruction MAPE <= 0.75% macro
4/4 folds <= 1.0%
```

注意这是 representation capacity，不是 predictive performance。

### Gate C — low rank already enough

满足其一：

```text
rank5 validation EVR >= 0.93 macro
```

或：

```text
rank8 - rank5 EVR gain <= 0.04
```

### Gate D — learned basis is not just generic polynomial

```text
rank8 oracle RMSE 至少比 cubic oracle RMSE 低 15% macro
```

否则标记：

```text
LOW_DIMENSIONAL_BUT_NOT_BATTERY_SPECIFIC
```

### Gate E — normalized-life shape low-dimensional

```text
rank5 validation EVR >= 0.95 macro
```

此 gate 为辅助，因为使用 true EOL。

状态：

```text
>=3/5: TARGET_GEOMETRY=SUPPORTED -> P2
2/5:   INCONCLUSIVE -> STOP
<=1/5: UNSUPPORTED -> STOP
```

不得事后降低 gate。

---

# 12. P2：Low-Rank Functional Decoder (LRFD)

仅 P1 SUPPORTED 后执行。

P2 只改变 B0 trajectory head。

完整结构：

```text
Frozen original Moirai
-> B0 projection
-> B0 2-layer Transformer
-> B0 masked mean pooling
-> coefficient head
-> frozen source-train low-rank basis
-> SOH_K + reconstructed residual trajectory
```

---

# 13. P2 固定 rank

B4-v1 固定：

```text
R = 8
```

禁止：

```text
rank sweep
validation-selected rank
outer-selected rank
```

---

# 14. Basis protocol

每个 fold：

```text
fit mu[5000], Phi[8,5000]
ONLY on source-train future residuals
```

然后：

```text
freeze mu and Phi
```

validation/test 未来标签不得参与 basis fit。

不同 downstream seeds 共用该 fold 的同一个 basis。

保存：

```text
basis.npy
mean_residual.npy
basis_fit_manifest.json
basis_sha256
```

basis 在 B4-v1 不 joint fine-tune。

---

# 15. Coefficient predictor

B0 pooled prefix representation：

\[
h_b\in\mathbb R^{128}.
\]

head：

```text
Linear(128 -> 64)
GELU
Dropout(0.2)
Linear(64 -> 8)
```

得到：

\[
\hat c_b\in\mathbb R^8.
\]

重建：

\[
\hat r_b(\tau)
=
\mu(\tau)+
\sum_{j=1}^{8}\hat c_{b,j}\phi_j(\tau).
\]

最后：

\[
\boxed{
\hat{SOH}_{K+\tau}=SOH_K+\hat r_b(\tau)
}
\]

---

# 16. P2 Loss

训练时直接用重建后的 trajectory 和 B0 完全相同的 masked trajectory loss。

禁止用 oracle coefficients 作为 supervised labels。

必须是：

```text
prefix
-> predicted coefficients
-> frozen basis
-> reconstructed trajectory
-> same masked trajectory loss
```

---

# 17. Mean-basis control

增加一个无需训练的 control：

```text
B4-MEAN:
c_hat = 0
trajectory = SOH_K + mu_train(tau)
```

用于确认 B4 不是只依赖 source-train mean residual prior。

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
B0 = existing matched Minimal-REL-TRUE
B4 = LRFD rank8
```

如果现有 B0 development 结果完全匹配，可复用。

训练配置完全复用 B0：

```text
batch_size=512
AdamW
lr=5e-4
weight_decay=0.01
epochs=40
patience=15
dropout=0.2
AMP=on
strict deterministic=true
selection=val context_100_mape_percent
```

不得 sweep。

---

# 19. P2 Gate

每 fold：

\[
\Delta_d=MAPE_{B0,d}^{val}-MAPE_{B4,d}^{val}.
\]

要求全部：

```text
macro_delta_4fold >= +0.10 pp
positive_folds >= 3/4
hard_delta(HUST,ISU_ILCC) >= 0
neither RWTH nor MATR regresses by >0.20 pp
B4 beats B4-MEAN on all 4 folds
```

若失败：

```text
B4-LRFD=UNSUPPORTED
STOP
do not open outer test
do not tune rank
do not jointly learn basis
```

若通过：

```text
freeze architecture/config/basis protocol
write architecture lock
proceed to P3
```

---

# 20. P2 diagnostics

保存：

```text
predicted coefficient distribution
oracle coefficient distribution
coefficient-wise predicted-vs-oracle Pearson/Spearman
basis contribution norm
per-battery validation MAPE
per-horizon error
```

检查：

```text
是否有 coefficient 永远接近0
是否 coefficient predictor 退化成 mean prior
prefix 是否真的能预测主要 latent coordinates
```

---

# 21. P3：Formal 10-fold × 3-seed outer evaluation

仅 P2 PASS 后执行：

```text
10 folds × seeds {42,2024,3407}
= 30 B4 fits
```

每 fold：

1. basis 只 fit source-train；
2. basis frozen；
3. 每 seed 训练 coefficient predictor；
4. checkpoint only by validation K=100；
5. write validation lock；
6. outer test evaluate once；
7. 不得根据 outer result 改 rank/architecture。

---

# 22. Formal metric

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
seed average within battery
-> battery mean within dataset
-> equal-dataset macro
```

正式 B0：

```text
3.430013%
```

比较：

\[
\Delta_{B4}=3.430013-MAPE_{B4}.
\]

relative reduction：

\[
RR=
\frac{3.430013-MAPE_{B4}}{3.430013}\times100\%.
\]

旧 `3.987%` point-weighted diagnostic 不得作为主结果。

---

# 23. P3 Interpretation

```text
STRONG:
    improvement >= +0.20 pp
    >=7/10 datasets improve
    hard-4 mean does not regress
    paired hierarchical bootstrap CI excludes 0

PROMISING:
    +0.10 <= improvement < +0.20 pp
    >=6/10 datasets improve
    no major hard-domain regression

WEAK/INCONCLUSIVE:
    0 < improvement < +0.10 pp
    or gains concentrated in <=2 datasets

UNSUPPORTED:
    improvement <= 0
```

hard-4：

```text
HUST
ISU_ILCC
SNL
Stanford_2
```

---

# 24. Bootstrap

若 paired B0/B4 per-battery predictions 可用：

```text
10,000-repeat hierarchical paired bootstrap
dataset -> battery
```

seed 已先在 battery 内平均。

报告：

```text
paired mean delta
95% CI
P(delta > 0)
```

---

# 25. 参数与复杂度

报告：

```text
B0 trainable params
B4 trainable params
basis buffer size
training time
inference time
peak VRAM
```

basis 是：

```text
source-train learned + frozen buffer
```

必须明确。

---

# 26. Required plots

P1：

1. cumulative EVR vs rank；
2. oracle reconstruction MAPE vs rank；
3. representative true vs rank1/3/5/8/16 reconstruction；
4. learned basis functions；
5. rank8 vs linear/quadratic/cubic oracle；
6. normalized-life PCA EVR；
7. persistence/recent-linear/recent-quadratic sanity controls。

P2：

8. B0 vs B4 validation per-battery MAPE；
9. predicted vs oracle coefficient scatter；
10. coefficient distributions；
11. B4-MEAN vs B4 coefficient-conditioned prediction。

P3 若开启：

12. per-dataset B0 vs B4；
13. paired per-battery delta；
14. representative outer trajectories；
15. horizon-wise MAPE。

---

# 27. P0 audit

必须检查：

1. residual 从 physical cycle K+1 开始；
2. SOH_K 无 off-by-one；
3. padding 不进入 factorization；
4. validation 不参与 basis fit；
5. outer test 不进入 P1/P2；
6. normalized-life 分析标记 true-EOL descriptive only；
7. P2 absolute-offset basis 不使用真实 EOL coordinate；
8. basis fitting deterministic；
9. B4 encoder 与 B0 `max_abs_error=0`；
10. B4 pooling 与 B0 相同；
11. 只替换 trajectory head；
12. basis frozen；
13. coefficient head output exactly rank8；
14. output shape `[batch,5000]`；
15. loss mask 与 B0 相同；
16. metric 与正式 `3.430013%` 口径一致。

输出：

```text
audit/B4_TARGET_GEOMETRY_P0.md
audit/B4_TARGET_GEOMETRY_P0.json
```

---

# 28. 建议输出结构

```text
src/analysis/target_geometry/
    masked_factorization.py
    normalized_life_pca.py
    polynomial_controls.py
    geometry_metrics.py

src/models/b4_lrfd/
    __init__.py
    model.py
    basis.py

scripts/
    audit_b4_target_geometry_p0.py
    run_b4_target_geometry_p1.py
    run_b4_lrfd_dev.py
    run_b4_lrfd_outer.py
    finalize_b4.py

results/
    b4_target_geometry/
    b4_lrfd_dev/
    b4_lrfd_formal/

report/
    B4_TARGET_GEOMETRY_REPORT.md
    B4_LRFD_DEV_REPORT.md
    B4_LRFD_FORMAL_REPORT.md

configs/
    B4_LRFD_ARCHITECTURE_LOCK.json
```

---

# 29. Final report 必须回答

1. SOH anchor 后的 future residual 需要多少维解释 90/95/98% variance？
2. 这种低维性在 absolute future offset 下是否成立？
3. normalized-life 下是否更低维？
4. rank5/rank8 是否足够？
5. learned basis 是否显著优于 quadratic/cubic generic smooth functions？
6. persistence / recent linear / recent quadratic 距离 B0 多远？
7. “任务太简单”是否成立，还是只说明 target geometry 低维？
8. prefix representation 能否预测这些 low-rank coefficients？
9. B4-LRFD 是否真正超过 B0 128-anchor head？
10. B4 gain 是否来自 coefficient inference，而不是 mean residual prior？
11. 若进入 P3，B4 formal paper MAPE 是多少？
12. 相对 3.430013% 的 absolute/relative improvement 是多少？
13. hard domains 是否稳定改善？
14. 是否值得把 low-dimensional degradation coordinates 作为最终新网络核心？

---

# 30. 禁止事项

严禁：

- outer-test future trajectory 参与 PCA/basis；
- validation future 参与 basis fit；
- 真实 EOL 用于部署 decoder coordinate；
- normalized-life true-EOL basis 用于正式预测；
- validation-selected rank；
- outer-selected rank；
- joint fine-tune basis in B4-v1；
- 加 B1/B2/B3 模块；
- 加额外 battery metadata；
- 改 Frozen Moirai；
- 加 LoRA；
- 改 B0 encoder；
- 根据 outer result 修 architecture；
- 把 oracle reconstruction 当 predictive result；
- 隐藏 target-space audit 使用未来 labels 的事实；
- 用旧 `3.987%` 替代正式 `3.430013%`。

---

# 31. Research principle

B4 不是为了“再换一个 decoder”。

它要回答：

\[
\boxed{
\text{SOH anchor 之后，未来电池退化轨迹是否本质上只需要少量 latent coordinates？}
}
\]

如果 target geometry 不低维：

```text
停止 low-rank trajectory route
```

如果 target geometry 低维但 prefix 预测不了 coefficients：

```text
结论 = target is low-dimensional, inference remains hard
不要包装成预测创新
```

只有：

```text
target geometry low-dimensional
+
prefix can predict coefficients
+
B4-LRFD beats B0
```

三件事同时成立，才允许把它发展成下一代 battery-specific architecture 的核心。
