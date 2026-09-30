# B3 Experiment Prompt
## Horizon-Conditioned Future Query Decoder (HCQD)

你正在 `fallenplum/PCSA` 仓库中继续当前电池退化轨迹预测研究。

当前正式强基线锁定为：

```text
Minimal-REL-TRUE
Frozen original Moirai
Battery-adapter OFF
LoRA OFF
K = 100
paper metric = 3.430013% dataset-macro MAPE
```

B1-RDE 已失败；B2 latent-regime audit 为 INCONCLUSIVE。两者都不得继承。

本阶段只验证一个独立假设：

> 当前 Frozen Moirai + 2-layer Transformer 已经能得到较强 prefix representation；主要瓶颈可能在 decoder。B0 将全部 100 个 prefix token 先 mean-pool 成一个 128D vector，再一次性生成整条未来 residual trajectory；B3 改为让不同 future-horizon query 分别对完整 prefix memory 做 cross-attention，再预测对应未来 residual。

核心问题：

\[
\boxed{
\text{Future-horizon-conditioned decoding}
\stackrel{?}{>}
\text{global mean pooling + one-shot trajectory decoding}
}
\]

如果 B3 失败，停止该 decoder 路线，不继续堆叠更复杂 decoder。
如果 B3 成功，则把它作为下一代完整网络中第一个被独立验证的 architecture mechanism。

---

# 0. 研究边界锁死

不得改变现有任务定义，不得加入额外数据或显式元数据。

禁止新增：

```text
temperature
cathode/anode material
electrolyte
manufacturer
cell format
nominal capacity metadata
charge/discharge protocol ID
C-rate metadata
chemistry label
dataset ID
任何 aging-condition metadata
任何未来信息
```

模型仍只使用当前 protocol 中已有的前 K=100 圈观测。

---

# 1. B0 基线

B0：

```text
Frozen original Moirai cycle features
-> LayerNorm + Linear(1152 -> 128) + GELU
-> visible-cycle positional embedding
-> 2-layer pre-norm Transformer
-> masked mean pooling
-> trajectory anchor MLP
-> 128 residual anchors
-> deterministic interpolation to max horizon
-> SOH_K + residual trajectory
```

正式 outer-test 主指标：

```text
3.430013%
```

主指标计算：

```text
per-battery K=100 future MAPE
-> average 3 seeds within battery
-> mean batteries within held-out dataset
-> equal-weight mean over 10 held-out datasets
```

B3 必须与 B0 使用完全相同的：

```text
data split
K=100
frozen Moirai cache
train/val/test isolation
optimizer family
selection metric
SOH anchor
trajectory mask
loss
deterministic execution
outer evaluation metric
```

---

# 2. B3 只允许改变 decoder

B3 的 prefix encoder 必须和 B0 完全一致。

即：

\[
z_{1:100}
\rightarrow
h_{1:100}
\]

的全部计算保持不变。

禁止修改：

```text
Moirai features
token projection
hidden_dim
Transformer depth
attention heads
encoder positional embedding
encoder dropout
encoder FFN
```

B3 只能替换：

```text
masked mean pooling + one-shot anchor MLP
```

为：

```text
Horizon-Conditioned Future Query Decoder
```

这样 B3 vs B0 才是严格 decoder attribution。

---

# 3. B3 核心结构

命名：

```text
HCQD = Horizon-Conditioned Query Decoder
```

完整流程：

```text
Frozen Moirai
-> B0 token projection
-> B0 2-layer Transformer
-> prefix memory H[1:K]
-> 128 fixed future-horizon queries
-> cross-attention: future queries attend to prefix memory
-> shared scalar residual head per query
-> 128 residual anchors
-> same deterministic interpolation as B0
-> SOH_K + residual future trajectory
```

---

# 4. Prefix memory

复用 B0 encoder 得到：

\[
H=[h_1,\dots,h_K],
\qquad
h_t\in\mathbb R^{128},
\quad K=100.
\]

不要做：

```text
mean pooling
max pooling
CLS pooling
dataset pooling
prototype pooling
```

完整 token memory 必须保留给 future query 使用。

Padding/invalid token 继续使用现有 visible mask。

---

# 5. Future-horizon query

## 5.1 Query 数量

严格复用 B0：

```text
anchor_count = 128
```

即：

\[
M=128.
\]

不做 query-count sweep。

## 5.2 Horizon 坐标禁止使用真实 EOL

这是关键防泄漏规则。

Query \(q_j\) 必须对应 B0 当前 deterministic interpolation 所使用的第 \(j\) 个固定 future anchor position。

首先读取 B0 现有 anchor/interpolation 实现，获得固定：

\[
\Delta t_j,\qquad j=1,\dots,128.
\]

这些坐标只能依赖：

```text
固定 max_horizon
anchor index
absolute future offset from K
```

不得依赖：

```text
真实 EOL
battery remaining life
target valid length
未来 SOH
未来 mask 的终止位置
```

尤其禁止：

\[
u_j = \frac{\Delta t_j}{T_b-K}.
\]

允许：

\[
u_j = \frac{\Delta t_j}{H_{max}},
\]

其中 \(H_{max}\) 是固定的全局最大预测 horizon。

---

# 6. Query embedding

B3-v1 使用 deterministic horizon encoding + small projection，不使用完全自由的 learned query table。

对每个固定未来位置 \(u_j\in[0,1]\)，构造 Fourier encoding：

\[
p(u_j)
=
[
\sin(2^0\pi u_j),\cos(2^0\pi u_j),
\dots,
\sin(2^{L-1}\pi u_j),\cos(2^{L-1}\pi u_j)
].
\]

固定：

```text
num_frequencies = 16
fourier_dim = 32
```

然后：

\[
q_j^{(0)}
=
W_q p(u_j)+b_q
\in\mathbb R^{128}.
\]

允许：

```text
LayerNorm
GELU
```

禁止：

```text
learnable query table [128,128]
dataset-conditioned query
battery-metadata-conditioned query
future-label-conditioned query
```

---

# 7. Horizon-to-prefix cross-attention

对：

\[
Q\in\mathbb R^{128\times128}
\]

和：

\[
H\in\mathbb R^{100\times128}
\]

使用一个标准 pre-norm cross-attention block：

\[
\tilde Q
=
Q+
\mathrm{MHA}
(
\mathrm{LN}(Q),
\mathrm{LN}(H),
\mathrm{LN}(H)
).
\]

设置：

```text
hidden_dim = 128
num_heads = 4
dropout = 0.2
cross_attention_layers = 1
```

再使用 FFN：

\[
Q'
=
\tilde Q
+
FFN(\mathrm{LN}(\tilde Q))
\]

其中：

```text
FFN dim = 256
activation = GELU
dropout = 0.2
```

只允许 1 个 cross-attention decoder block。

---

# 8. B3-v1 禁止加入 query self-attention

禁止：

```text
query-query self-attention
autoregressive decoder
causal future decoder
future token recurrence
GRU/LSTM decoder
trajectory memory
prototype memory
MoE
router
```

本阶段只验证：

\[
\boxed{
\text{future query -> prefix cross-attention}
}
\]

是否优于：

\[
\boxed{
\text{mean pool -> one-shot MLP}
}
\]

---

# 9. Residual anchor head

每个 future query 输出一个 residual scalar：

\[
\hat r_j
=
f_{\theta}(q'_j).
\]

使用 shared head：

```text
Linear(128 -> 64)
GELU
Dropout(0.2)
Linear(64 -> 1)
```

所有 128 个 horizon 共用同一套 scalar head。

得到：

\[
\hat{\mathbf r}_{anchor}
\in\mathbb R^{128}.
\]

随后必须复用 B0 完全相同的 deterministic interpolation：

```text
128 anchors -> full fixed max horizon
```

不得修改 interpolation 方法。

---

# 10. SOH anchor 不变

最终：

\[
\boxed{
\hat{SOH}_{K+\tau}
=
SOH_K
+
\hat r_\tau
}
\]

SOH anchor 不是 B3 novelty。

B3 唯一新增机制：

\[
\boxed{
\text{Horizon-conditioned query cross-attention decoder}
}
\]

---

# 11. 参数预算

统计：

```text
B0 trainable params
B3 trainable params
delta params
```

B0 当前约：

```text
0.494M
```

B3 要求：

```text
trainable params <= 0.75M
```

超出时必须简化 HCQD，不得提高 encoder width/depth。

---

# 12. 计算量约束

必须保持：

```text
128 future queries × 100 prefix tokens
```

禁止：

```text
5000 future queries × 100 prefix tokens
```

仍采用：

```text
128 query anchors
-> deterministic interpolation
-> full trajectory
```

---

# 13. P0：结构与泄漏审计

训练前检查：

1. B3 encoder 与 B0 完全一致。
2. B3 只替换 mean-pool/trajectory-head。
3. Future query 不读取真实 EOL。
4. Future query 不读取 target valid length。
5. Query coordinate 只由固定 absolute horizon position 生成。
6. 修改 future target/mask end 不改变 forward output。
7. 修改 prefix 外未来 feature 不改变 prediction。
8. Cross-attention key padding mask 正确。
9. Invalid prefix tokens 不参与 attention。
10. 128 anchor positions 与 B0 interpolation anchor positions 完全一致。
11. B3 输出 shape 与 B0 完全一致。
12. Anchor 是最后一个 visible observed SOH。
13. 参数量 <=0.75M。
14. strict deterministic repeat 完全一致。
15. masked loss reduction 使用 float32。
16. development 阶段 outer test 完全不可访问。

输出：

```text
audit/B3_HCQD_P0.md
audit/B3_HCQD_P0.json
```

任何一项失败则停止。

---

# 14. P1：4-fold matched development screening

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

模型：

```text
B0 = Minimal-REL-TRUE No-LoRA
B3 = Minimal-REL-TRUE + HCQD
```

总计：

```text
4 folds × 2 models × 1 seed = 8 fits
```

如果已有完全匹配的 B0 development result，可以复用，但必须确认：

```text
same feature cache
same split
same metric
same seed
same training protocol
```

否则重跑 B0。

---

# 15. P1 训练设置

默认完全复用 B0：

```text
batch_size = 512
optimizer = AdamW
learning_rate = 5e-4
weight_decay = 0.01
epochs = 40
patience = 15
hidden_dim = 128
encoder_layers = 2
encoder_heads = 4
dropout = 0.2
anchor_count = 128
AMP = on
strict deterministic = true
selection metric = validation context_100_mape_percent
```

禁止 hyperparameter sweep。

若发生实现/数值 bug，只允许修 bug，不允许调参追结果。

---

# 16. P1 成功门槛

每 fold：

\[
\Delta_d
=
MAPE_{B0,d}^{val}
-
MAPE_{B3,d}^{val}.
\]

正数代表 B3 更好。

统计：

```text
macro_delta_4fold
positive_folds
hard_delta = mean(HUST, ISU_ILCC)
easy_delta = mean(RWTH, MATR)
```

B3 必须同时满足：

```text
macro_delta_4fold >= +0.10 pp
positive_folds >= 3/4
hard_delta >= 0.00 pp
neither RWTH nor MATR regresses by >0.20 pp
```

若失败：

```text
B3 = UNSUPPORTED
STOP
Do not open outer test
Do not add query self-attention
Do not tune query count
Do not tune decoder depth
```

若通过：

```text
freeze architecture
freeze config
write architecture lock
proceed to P2
```

输出：

```text
results/b3_hcqd_dev/
report/B3_HCQD_DEV_REPORT.md
configs/B3_HCQD_ARCHITECTURE_LOCK.json
```

---

# 17. Decoder diagnostics

每个 B3 fold 保存：

```text
attention_entropy_per_query
mean_attention_entropy
attention_mass_first25_cycles
attention_mass_middle50_cycles
attention_mass_last25_cycles
query_output_norm
cross_attention_output_norm
```

按 horizon 分组：

```text
short horizon anchors: first 1/3
mid horizon anchors: middle 1/3
long horizon anchors: last 1/3
```

报告：

```text
short/mid/long mean attention entropy
short/mid/long attention mass on last 25 prefix cycles
```

这些仅做诊断，不参与 architecture 修改。

---

# 18. Attention sanity checks

检查：

1. Future queries 是否产生几乎完全相同的 attention distribution。
2. 是否 collapse 到单个 prefix token。
3. 是否全部 query 只关注最后一个 cycle。
4. short/mid/long query 是否有可测差异。
5. query outputs 的 pairwise cosine similarity 是否接近 1。

定义 warning：

```text
QUERY_COLLAPSE:
mean pairwise cosine(query_outputs) > 0.98

ATTN_COLLAPSE:
mean normalized entropy < 0.10

UNIFORM_ATTN:
mean normalized entropy > 0.95
```

这些是 warning，不是自动失败条件。

---

# 19. P1 通过后才允许做的最小 attribution

只允许两个辅助变体：

```text
A0 = B0 mean-pool decoder
A1 = horizon query + pooled global context, NO cross-attention
A2 = full B3 HCQD
```

A1：

```text
B0 mean-pooled context repeated to 128 horizons
+ horizon embedding
+ shared scalar head
```

目的：

区分增益来自：

```text
horizon-conditioned output parameterization
```

还是来自：

```text
query-to-prefix cross-attention
```

禁止更多 ablation。

---

# 20. P2：正式 10-fold × 3-seed outer evaluation

仅当 P1 PASS 后运行：

```text
10 LODO folds × seeds {42, 2024, 3407}
= 30 B3 fits
```

Folds：

```text
CALCE
HUST
ISU_ILCC
MATR
MICH
RWTH
SNL
Stanford_2
Tongji
UL_PUR
```

每个 cell：

1. train on train split；
2. checkpoint only by validation K=100；
3. write VALIDATION_LOCK；
4. freeze checkpoint SHA；
5. outer test evaluate once；
6. save per-battery predictions/metrics；
7. never rerun after seeing test result。

---

# 21. 正式主指标

使用修正后的 paper metric：

对 battery \(b\)、seed \(s\)：

\[
MAPE_{b,s}
=
\frac{1}{T_b-K}
\sum_{t=K+1}^{T_b}
\left|
\frac{\hat y_{b,s,t}-y_{b,t}}
{y_{b,t}}
\right|
\times100.
\]

随后：

```text
3 seeds average within battery
-> battery mean within held-out dataset
-> equal-dataset macro
```

正式 B0：

\[
\boxed{MAPE_{B0}=3.430013\%}
\]

计算：

\[
\Delta_{B3}
=
3.430013-MAPE_{B3}
\]

以及：

\[
RR
=
\frac{3.430013-MAPE_{B3}}{3.430013}
\times100\%.
\]

旧的 `3.987%` point-weighted 数字不得作为主比较。

---

# 22. Formal interpretation

## STRONG

```text
B3 macro improvement >= +0.20 pp
>= 7/10 datasets improve
hard-4 mean does not regress
hierarchical paired bootstrap CI excludes 0
```

## PROMISING

```text
+0.10 <= improvement < +0.20 pp
>= 6/10 datasets improve
no major hard-domain regression
```

## WEAK / INCONCLUSIVE

```text
0 < improvement < +0.10 pp
or gains concentrated in <=2 datasets
```

## UNSUPPORTED

```text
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

# 23. Bootstrap

如果 B0/B3 有 paired per-battery outputs：

```text
10,000-repeat hierarchical paired bootstrap
```

层级：

```text
dataset
-> battery
```

seed 先在 battery 内平均，不得把 3 seeds 当独立 battery。

报告：

```text
mean paired delta
95% CI
P(delta > 0)
```

---

# 24. Formal per-dataset table

输出：

```text
Dataset
B0 MAPE
B3 MAPE
B0-B3 delta
relative change
B3 seed std
```

重点看：

```text
HUST
ISU_ILCC
SNL
Stanford_2
```

也要确认 easy domains 未明显被破坏：

```text
RWTH
Tongji
UL_PUR
MATR
```

---

# 25. Required plots

开发阶段：

1. short/mid/long horizon attention over 100 prefix cycles；
2. attention entropy vs future horizon；
3. query-output cosine similarity matrix；
4. B0 vs B3 validation per-battery MAPE scatter。

正式阶段若开启 P2：

5. B0 vs B3 per-dataset MAPE；
6. paired per-battery delta distribution；
7. representative future trajectories；
8. horizon-wise error curve。

图只用于解释，不参与选择。

---

# 26. Runtime

记录：

```text
seconds/epoch
minutes/fit
peak VRAM
P1 wall time
P2 wall time
```

并与 B0 比：

```text
training time ratio
inference time ratio
parameter ratio
```

---

# 27. 建议代码结构

```text
src/models/b3_hcqd/
    __init__.py
    model.py
    decoder.py

scripts/
    audit_b3_hcqd.py
    run_b3_hcqd_dev.py
    run_b3_hcqd_outer.py
    finalize_b3_hcqd.py

tests/
    test_b3_hcqd.py

audit/
    B3_HCQD_P0.md
    B3_HCQD_P0.json

configs/
    B3_HCQD_ARCHITECTURE_LOCK.json

results/
    b3_hcqd_dev/
    b3_hcqd_formal/

report/
    B3_HCQD_DEV_REPORT.md
    B3_HCQD_ATTRIBUTION_REPORT.md
    B3_HCQD_FORMAL_REPORT.md
```

---

# 28. Final report 必须回答

1. B3 是否在 matched development 上击败 B0？
2. 改善是否来自 hard folds，而不是牺牲 easy folds？
3. Future queries 是否学习到不同的 prefix attention？
4. 是否发生 query collapse / attention collapse？
5. horizon-conditioned output 本身是否有效？
6. cross-attention 是否比 pooled global context 更有效？
7. B3 增加多少参数和运行时间？
8. 若进入 formal outer test，B3 paper metric 是多少？
9. 与 B0 `3.430013%` 的绝对/相对提升是多少？
10. B3 是否值得成为下一代完整电池网络的第一个核心 decoder mechanism？

最后输出：

```text
STRONG
PROMISING
INCONCLUSIVE
UNSUPPORTED
```

---

# 29. 禁止事项

严禁：

- 使用真实 EOL 构造 future query；
- 使用 target valid length 构造 horizon coordinate；
- 增加额外 battery metadata；
- 改 Frozen Moirai；
- 加 LoRA；
- 修改 B0 encoder；
- 加 B1-RDE；
- 加 B2 prototype/regime routing；
- 加 domain ID；
- 加 future-query self-attention；
- 增加 decoder depth sweep；
- 增加 query-count sweep；
- 根据 outer-test 结果调 architecture；
- 把 SOH anchor 重新包装成 B3 novelty；
- 用旧 `3.987%` point-weighted diagnostic 替代正式 `3.430013%` paper metric。

---

# 30. Research principle

当前已经知道：

```text
B1: 改 representation -> 负结果
B2: latent-neighbor/prototype -> 证据不足
B0: simple encoder + SOH anchor 已经很强
```

因此 B3 只验证：

\[
\boxed{
\text{是否需要让“不同未来时刻”从 prefix memory 中读取不同的信息？}
}
\]

若该机制不能在严格 matched comparison 中超过 B0，就停止 future-query decoder 方向。

若能稳定超过 B0，它才是目前为止第一个真正独立于 SOH anchor、值得进入完整新网络的架构组件。
