# MAGNet MLDG 论文与代码级复核

**审计目的**：在固定 SADT 上开始任何 MLDG 训练前，确认 MAGNet 的元训练域定义、消融收益、实现路径和适用条件。本文只审计文献与代码，不启动新的 forecasting 训练。

## 1. 审计对象与证据版本

| 对象 | 版本/链接 | 用途 |
|---|---|---|
| MAGNet 论文 | [Energy Storage Materials, DOI 10.1016/j.ensm.2024.103725](https://doi.org/10.1016/j.ensm.2024.103725) | 方法、数据划分、消融叙述 |
| 可读论文版本 | [Research Square PDF](https://assets-eu.researchsquare.com/files/rs-3939012/v1_covered_b123889a-bb0e-4832-81df-4dc3c23b8d91.pdf) | 公式和页码级核对 |
| 官方代码 | [Ruifeng-Tan/MAGNet](https://github.com/Ruifeng-Tan/MAGNet) | 运行器、数据域标识和训练实现 |
| 代码固定提交 | [`aafb90c551d20748251a35fd51a34eae2539aaca`](https://github.com/Ruifeng-Tan/MAGNet/commit/aafb90c551d20748251a35fd51a34eae2539aaca) | 避免跟随默认分支漂移 |
| MLDG 原论文 | [Li et al., AAAI 2018](https://arxiv.org/abs/1710.03463) | 原始算法定义 |
| MLDG 官方示例 | [HAHA-DL/MLDG](https://github.com/HAHA-DL/MLDG) | 原始代码约束和调参说明 |

代码证据使用固定提交中的文件：

- 训练入口：[`run_meta_weighted_NCA.py`](https://github.com/Ruifeng-Tan/MAGNet/blob/aafb90c551d20748251a35fd51a34eae2539aaca/run_meta_weighted_NCA.py)。
- MLDG 主循环：[`exp/exp_main.py#L231-L481`](https://github.com/Ruifeng-Tan/MAGNet/blob/aafb90c551d20748251a35fd51a34eae2539aaca/exp/exp_main.py#L231-L481)。
- 域 ID 构造：[`data_provider/data_loader.py#L127-L145`](https://github.com/Ruifeng-Tan/MAGNet/blob/aafb90c551d20748251a35fd51a34eae2539aaca/data_provider/data_loader.py#L127-L145)。
- 官方消融原始数值：[`fig4/ablation_data`](https://github.com/Ruifeng-Tan/MAGNet/tree/aafb90c551d20748251a34eae2539aaca/fig4/ablation_data)。

## 2. 第一性原理：MLDG 到底优化什么

给定当前参数 \(\Theta\)，每个训练步骤把源域拆为 meta-train \(\bar{S}\) 和虚拟 meta-test \(\breve{S}\)：

\[
F(\Theta)=\frac{1}{|\bar S|}\sum_{d\in\bar S}L_d(\Theta),\qquad
\Theta'=\Theta-\alpha\nabla_\Theta F(\Theta),
\]
\[
G(\Theta')=\frac{1}{|\breve S|}\sum_{d\in\breve S}L_d(\Theta'),
\qquad \min_\Theta F(\Theta)+\beta G(\Theta').
\]

关键不是把若干域的 loss 相加，而是要求“改善 meta-train 的一步更新”也改善虚拟 meta-test。原 MLDG 论文明确把它定义为在每个 mini-batch 内模拟 train/test domain shift；其目标是让源域更新方向对虚拟测试域也有效。[原论文摘要与方法](https://arxiv.org/abs/1710.03463)

这带来两个可区分的机制：

1. **风险重加权**：meta-train/meta-test 的域均值可能已经改变 ERM 的有效权重。
2. **元优化**：\(G(\Theta-\alpha\nabla F)\) 的二阶项约束更新方向。

因此必须有 \(\alpha=0\) 或等价的“无内更新、同样域拆分”的控制组，否则不能把增益归因于 MLDG 本身。

## 3. MAGNet 论文中的元域定义

MAGNet 论文把**运行条件**视为 domain。论文数据描述为：NCA 58 cells、5 conditions；LFP 124 cells、68 fast-charging conditions。NCA 将 25 °C-1C 作为小样本 target condition，其余条件为 source；LFP 将 16 个短寿命 conditions 作为 target，52 个 conditions 作为 source，再拆成 40 个训练 conditions 和 12 个 validation conditions。论文还明确说每个 operational condition 被当作一个 domain（PDF p.8，约 L291-L319）。

这与我们的 LODO 任务不是同一层级：我们的 outer target 是完整 dataset/domain，可能同时包含 chemistry、lab、protocol 和 label scale 的变化；MAGNet 的主要设置是在同一类数据与化学体系中，对运行条件进行跨条件泛化。

## 4. 官方实现的真实拆分方式

### 4.1 域 ID 不是直接从 batch 中推断的电池 ID

官方 `data_loader.py` 在 NCA 中按 `file.split('#')[0]` 识别 condition，并将同一 condition 的 cells 写入相同的 `df['file']`；Nature Energy 数据按 policy 映射；UofM 则按文件逐个分配 ID。也就是说，NCA/LFP 的 `file` 实际是 condition/policy 域 ID，而非单个 battery ID。这一点与论文的 condition-level domain 定义一致，但依赖数据集分支，不能概括成“所有文件都是 domain”。

### 4.2 拆分发生在每个 minibatch 内

`train_meta_pre_clustering_parallel_new_robust` 的核心逻辑是：

```text
domains = unique(cell_file_id_of_current_batch)
V = max(1, int(len(domains) * val_ratio))
meta_test_ids = random.sample(domains, V)
meta_train_ids = domains - meta_test_ids
```

随后对 meta-train 域逐域计算 loss，对 clone model 做一次可微 inner update，再在 meta-test 域计算更新后的 loss；最终外层目标是 `total_trn_loss + meta_beta * total_test_loss`。代码使用 `autograd.grad(create_graph=True)` 和 `maml_update`，因此确实实现了论文 Eq. (7) 的二阶可微路径，而不是只做静态 domain mean。

但它有三个需要在 SADT 中明确记录的工程含义：

1. **域划分是 batch-local、随机的**，同一个 source condition 在不同 batch 可能被分到不同侧。
2. **每步域数取决于随机 DataLoader batch**；代码没有显式保证 batch 至少包含两个域，单域 batch 时无法形成有意义的 meta-train/meta-test 对。
3. 数据加载仍是 sample/window 级混合；并没有 domain-uniform sampler。域均值 loss 只能纠正“当前 batch 中出现的域”的权重，不能保证每个 source domain 在训练过程中的 exposure 相同。

## 5. 论文报告的消融收益（alpha-accuracy）

官方仓库 `fig4/ablation_data/*.csv` 提供的数值如下。这里 alpha-accuracy 越高越好；表中的 pp 是绝对差，不是百分比点的 MAPE。

| cell | Overall | Target | Source | NCM unseen | LFP unseen |
|---|---:|---:|---:|---:|---:|
| MAGNet | 0.963801 | 0.979795 | 0.959802 | 0.880248 | 0.900090 |
| w/o MLDG | 0.877487 | 0.567618 | 0.954953 | 0.838223 | 0.846184 |
| w/o TDDG | 0.947362 | 0.968997 | 0.941953 | 0.840555 | 0.828521 |
| w/o Both | 0.894946 | 0.653867 | 0.955217 | 0.839793 | 0.861283 |

MAGNet 相对各消融的绝对增益：

| 对照 | Overall | Target | Source | NCM unseen | LFP unseen |
|---|---:|---:|---:|---:|---:|
| w/o MLDG | +0.086314 | **+0.412177** | +0.004849 | +0.042026 | +0.053906 |
| w/o TDDG | +0.016439 | +0.010798 | +0.017849 | +0.039693 | +0.071569 |
| w/o Both | +0.068855 | **+0.325928** | +0.004586 | +0.040456 | +0.038807 |

论文的解释是：NCA 中 MLDG 对小样本 target condition 的贡献很大，而 source 域收益很小；LFP 中 MLDG 与 TDDG 都更重要，因为 68 个 conditions 中多数只有一到两个 cells（PDF p.14，约 L524-L550）。这个解释与数值方向一致，但不能直接当作严格因果结论，见下一节。

## 6. 消融是否是严格 matched 的？结论：不是

这是本次代码级复核最重要的结果。官方发布的结果配置显示，至少 NCA 的 MAGNet 与 w/o MLDG 不是只删除一个训练机制：

| 配置项 | MAGNet | w/o MLDG（官方结果目录） |
|---|---|---|
| `e_layers` | 1 | 1 |
| `d_ff` | 2 | **4** |
| learning rate | `1e-6`（外层）/ `0.005`（meta） | **0.005** |
| loss | `awmse` + TDDG | **`amse`** |
| `auxiliary_gamma` | 0.25 | **0.05** |
| patience | 3（runner 默认） | **6** |
| meta_train | true | **false** |

因此 `MAGNet - w/o MLDG` 的 +0.086314 Overall、+0.412177 Target 是**论文报告的组合配置差异**，不是在同一 backbone、同一预算、同一优化器轨迹下单独移除 MLDG 的净效应。w/o TDDG 的目录也使用了不同的 encoder depth/loss 配置。论文的文字是“removing MLDG or/and TDDG”，但公开 artifact 不能支持“严格一因素消融”的表述。

另一个限制是 runner 固定 `set_seed(2021)`，README 和结果目录没有给出多 seed 的 MLDG 消融矩阵；公开 CSV 也没有置信区间。故上述数字应标为**单配置、单结果汇总**，不应外推成我们 SADT 上的预期提升。

## 7. 适用条件与失败风险

### 支持 MLDG 的条件

1. **源域数足够且有可重复的域标签**：每个 inner step 要有至少两个、最好多个 source domains；域应代表部署时可能出现的变化。
2. **任务和输入空间一致**：原 MLDG 假设各域共享任务/标签空间，仅统计量不同。[原论文定义](https://homepages.inf.ed.ac.uk/thospeda/papers/li2017metaDG.pdf)
3. **source domains 对 target 有覆盖性**：虚拟拆分必须能模拟真实 target shift。若 target 是完全不同 chemistry/lab 的 dataset，condition-level random split 可能不是有效代理。
4. **严格 source-only 选择**：真实 target 不参与训练、调参或 checkpoint 选择。
5. **计算预算可比**：二阶 inner update 增加梯度图和显存，不能拿较少 ERM steps 与更多 MLDG forward/backward 直接比较。

### 主要风险

- MLDG 的收益可能只是域均值重加权或额外优化预算；没有 \(\alpha=0\) 控制就无法区分。
- DomainBed 的严格复现实证发现，统一网络、调参和 model-selection 后 ERM 在平均 DG 性能上可以超过专门 DG 方法，说明 MLDG 不是普适增益。[Gulrajani & Lopez-Paz, ICLR 2021](https://openreview.net/pdf?id=lQdXeXDoWtI)
- MLDG 原论文本身的 PACS 消融显示 \(\alpha=0\)（仅将 train/validation loss 相加）接近 Deep-All，而真正的内更新才带来额外收益；这正是 SADT 必须保留的控制。[MLDG 原论文表 2 与分析](https://arxiv.org/abs/1710.03463)
- Fish 的后续工作把跨域梯度内积匹配作为更轻量的一阶近似；Fishr 则匹配域级梯度方差。它们提示“梯度冲突”是可审计对象，但各自实验也不是电池 trajectory 任务的直接证据。[Fish](https://openreview.net/pdf?id=vDwBW49HmO)，[Fishr](https://proceedings.mlr.press/v162/rame22a.html)

## 8. 对固定 SADT 的决定

### 本轮决定

**现在不启动训练。** 证据足以说明 MLDG 机制与 SADT 的问题方向相关，但不足以把 MAGNet 的提升数值移植到 SADT。先锁定一个 optimization-matched protocol，再运行一次小规模、可停止的严格对照。

### 建议的最小严格对照（通过审计后再运行）

固定 SADT 当前最强 K=100 direct anchored backbone，外层 LODO 的 source domains 为唯一可用域集合：

| cell | 内层机制 | 目的 |
|---|---|---|
| E0 | sample ERM，原始 prediction loss | reproduction gate |
| E1 | 同一 batch、同一 domain split，但 \(\alpha=0\)；只加 meta-train/meta-test 域均值项 | 分离“风险重加权” |
| E2 | 真 MLDG：\(\alpha>0\)、可微 clone、同一 optimizer/epochs/step exposure | 测试元优化净效应 |
| E3 | domain-uniform ERM（可选） | 与 sample dominance 区分 |

每个 cell 必须预注册并记录：

- 相同初始化、数据索引、batch size、epoch/optimizer/learning-rate schedule、checkpoint selection 和 seed；
- source-only inner split；outer target 完全封存；
- 每步出现的 domain 数、meta-train/meta-test IDs、每域样本量与 loss；
- ERM 与 MLDG 的 forward/backward 次数、显存峰值和 wall-clock；
- outer LODO 每域 MAPE、macro mean、worst-domain risk，而非只报 pooled mean；
- \(\alpha=0\) 与 \(\alpha>0\) 的差值，避免把 batch 内 domain mean 当成 MLDG 增益。

**停止规则**：如果 E2 相对 E1 在预注册 outer folds 上没有稳定改善，或只改善一个 target 而恶化 worst-domain risk，则停止继续增加 Fishr/MMD/DANN 等机制；若 E2 只在大 source-domain 数的 folds 有效，则把“域数量/域覆盖性”作为适用条件而不是宣称普适提升。

## 9. 优势、劣势与置信度

**优势**：MLDG 不增加推理参数；在训练时直接模拟 source-to-unseen domain shift；与当前 SADT backbone 解耦，适合做机制级归因。

**劣势/风险**：二阶计算昂贵；对 domain 定义、source 域数量和 target 覆盖性敏感；MAGNet 公开消融存在配置混杂，且没有多 seed 严格净效应证据。

**置信度评级**：

- “MAGNet 代码实现了可微 inner update + meta-test objective”：**高**。
- “论文报告中 MLDG 对 NCA 小样本 target 很重要”：**中高**，数值与论文解释一致，但非严格 matched。
- “MLDG 会在我们的 LODO-SADT 上带来正增益”：**低**，必须由 E0–E2 实验验证。

## 10. 复核结论

MAGNet 提供的是**值得测试的优化机制假设**，不是可直接复制的最终模型。其最可借鉴的部分是：用 source-domain 内部虚拟 held-out 域约束更新方向，并用 \(\alpha=0\) 识别风险重加权混杂。其最需要修正的部分是：在 SADT 上必须采用严格 matched backbone/预算/选择协议，并显式记录 batch-local 域拆分，否则无法解释任何收益来源。


