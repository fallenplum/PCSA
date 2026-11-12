# 源域梯度与模拟未见来源诊断

## 完成范围

新增`diagnostics.py`及八项合成验收。没有读取新target、私有标签、真实模型或真实梯度，没有执行优化器更新。本文件说明纯数学诊断入口，真实实验完成状态须由后续运行回执认证。

原F0的`parameter_groups.py`以依赖注入方式复用。100,525个参数按原坐标完整覆盖，Content为8,512、Selection为812，其余五组保持原定义。参数组描述的是参数归属，共享Embedding和归一化的R/N信息依赖仍然交叉。

## API与输入合同

`analyze_context(gradient_batches, client_weights, groups_module, context=...)`接收至少四批源客户端任务梯度。每批采用`client → parameter_name → Tensor`的结构。批内全部客户端必须齐全，权重严格为有限正数且和为1，全部参数名称和形状必须与原布局一致。context必须登记source_only、辅助K40及dropout_disabled，target_data_reads为0。

`collect_eval_gradients(model, client_indices, gradient_fn, sampling_seed=...)`提供可选采样包装器。它固定四个独立有放回batch32，调用`gradient_fn(model, client, indices, auxiliary_cutoff=40)`，返回梯度副本与支持记录。回调需要显式支持eval模式，旧F0中无条件`model.train()`的目标函数无法直接作为该回调。

包装器关闭dropout，检查回调未重开train模式，并核验全部参数和buffer的前后哈希。结束后恢复逐module原训练标志并清空诊断梯度。它保留监督反传所需计算图，不使用optimizer。采样身份由sampling_seed、client和batch序号决定，可在模型臂之间共用相同索引。

`heldout_alignment(heldout_gradient_batches, train_gradient_batches, client_weights, groups_module, context=...)`接收同一参数点的模拟未见source及训练client梯度。两组source必须互斥，四个batch序号对应。它将每个未见source分别与训练客户端的加权平均梯度比较，未见source的梯度不加入模型训练或聚合。

当前父任务计划采用MICH、HUST、SNL、Stanford_2作为四个source内部模拟未见来源。该划分、梯度采样和代码身份需由父任务执行锁确认。

## 范数与抵消量

所有计算转到CPU FP64。对组g保留每客户端梯度范数、加权平均梯度范数、加权范数和及二阶矩。

\[
\bar g=\sum_k\alpha_k g_k,
\qquad
E_2=\sum_k\alpha_k\|g_k\|^2.
\]

\[
\|\bar g\|^2=
\sum_k\alpha_k^2\|g_k\|^2+
2\sum_{i<j}\alpha_i\alpha_j\langle g_i,g_j\rangle.
\]

逐上下文核验该精确分解。方向cosine、负向cross energy、客户端权重与范数分别保留。诊断输出的`cancellation_fraction`为

\[
1-\frac{\|\bar g\|}{\sum_k\alpha_k\|g_k\|}.
\]

`jensen_energy_fraction`为\(\|\bar g\|^2/E_2\)。两者分母为零时记录缺失。加权方差为\(E_2-\|\bar g\|^2\)。这些量回答不同问题，报告不能把cosine当作实际抵消幅度。

四批采样给出每客户端平均梯度、总样本方差、均值方差估计、noise-to-squared-mean及批间cosine。四次有放回抽样仍然复用既有电池，小客户端结果不提供新电池总体不确定性的保证。

## 二十个匹配随机分组

固定种子为2026111300至2026111319。每个布局复用旧F0的完整投影行和depthwise通道重分规则，保持逐张量Content/Selection参数数目，以及卷积weight和bias对应关系。dt_bias保持Selection。

Shared-local、history、state-condition、anchor、future的坐标逐项相同。代码核对这五组的恒等性，只对Content和Selection生成随机超额比较。

每组保留语义cosine、二十个随机分组的批均值、分组间SD、四个batch的配对超额与其样本SD。超过语义值的随机分组比例仅作描述，无推断p值。

模拟未见source的主要关联特征取

\[
x_s=\operatorname{Cos}(g^{Selection}_s,\bar g^{Selection}_{train})
-\frac1{20}\sum_r
\operatorname{Cos}(g^{random(r)}_s,\bar g^{random(r)}_{train}).
\]

输出位于`result['sources'][source]['semantic_random_affinity_contrasts']['selection']`。主要字段为`mean_affinity_excess`、`batch_affinity_excesses`及`batch_affinity_excess_sample_SD`。需要保留逐批及全部随机分组信息。

## source误差关联

`source_risk_association(records)`接收已配对的source-only记录。默认x键为`selection_excess_cosine`，y键为`federation_penalty_mape_pp`，y应由该模拟未见来源的FedAvg减匹配CENTRAL-SGD风险产生。各记录必须带seed、pseudo_unseen_source和source_only标志。

先在每个seed及每个pseudo-unseen来源内平均重叠outer-fold上下文，再对四个来源计算Spearman和删一source相关。全部原上下文数量与合并记录保留。共享训练数据造成的依赖仍然存在，没有将其当独立样本计算p值。删一后少于三个来源时相关记缺失。

当前方向假设是x越高，联邦化损失越小。相关支持预测关系，无法建立梯度冲突导致误差的因果关系。

## F1工程门

父任务在正式执行锁前决定以下筛查阈值。当前实现按父任务指示给出默认值。

| 条件 | 默认门槛 |
| --- | --- |
| 可重复性 | 至少两个seed，每seed至少三个source-fold上下文 |
| 强联邦问题 | 相对强集中基线的source模拟未见域差距至少0.2个百分点 |
| 路由差异 | Selection超匹配随机均值严格大于0.05且大于两倍四批超额SD |
| 来源重复 | 上述差距与路由条件在至少2/3相同fold成立，并跨seed重复 |
| 泛化关联 | 每seed四来源Spearman不高于−0.5，全部删一source相关小于0 |
| 通用解释 | 必要支持fold在匹配FedProx与SCAFFOLD下均仍有至少0.2个百分点差距 |

`f1_gate`的每条记录按(seed, source_context)唯一，其中source_context对应预登记outer fold。`strong_federated_gap_mape_pp`须来自父任务已固定的强集中/联邦比较，不能用目标表现挑选；关联中的FedAvg−CENTRAL-SGD定义独立保留。

所有条件必须在同一组至少2/3fold上联合成立，且这些fold在两个seed中重复。每个必要支持fold必须有新协议下的两种通用对照。未训练的通用对照记缺失，旧F0结果无法填补该条件。

返回值仅为源域技术筛查决定。通过门槛不能自动授权训练F1，也不产生独立目标泛化保证。

## 优势与局限

优势是补齐范数、精确能量、采样扰动和随机分组分布，可以判断旧cosine差异是否对应真实加权更新抵消，并将同一结构指标关联到source模拟未见域误差。

局限包括四批采样较少、二十随机分组较少、四个模拟未见来源的相关检验能力有限、重叠outer source池的依赖，以及语义分组仍非R/N信息的完全互斥拆分。默认数值门槛是预登记研究决策标准，不能作为显著性阈值或普遍科学定律。

## 验收

八项合成检查通过。涵盖精确加权能量、零范数、非法权重/非有限值、四批二十布局、eval模式与模型状态、重叠来源相关、F1缺失/噪声/通用解释/跨seed与联合来源保护，以及模拟未见source对加权训练梯度的精确对齐。QA记录绑定代码、测试和原布局依赖SHA。
