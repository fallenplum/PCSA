# Mamba–Flow 公平确认：冻结前实现澄清

本文件说明任务书与实际代码的对应关系，不代表12个正式训练已经完成。正式身份、调试消耗和完成数量以新 LOCK、验收与执行台账为准。旧 EPO 不晋级、旧8个适配结果和原目标名单均保留。

## 1. 必须纠正的输出尺度文字

任务书第4节称“B0原输出native”，与指定版本的实际实现不符。

`scripts/signal_only_4lodo_epo/model.py::LearnedInterceptFlow.forward` 直接返回 `anchor + correction` 和学习截距，没有 `0.8+0.2*x` 的 native 转换。原 `scripts/signal_only_4lodo_epo/train.py` 将这些 `queries/anchor` 直接与 `target_encoded/anchor_label_encoded` 计算 MSE。原 `metrics.score` 才以 FP32 `native=.8+.2*encoded` 转换后评分。

因此，三种本轮模型的既有前向都返回 encoded。新的公共目标直接计算：

`sum(mask_q * error_q_encoded^2)/count(mask_q) + sum(mask_a * error_a_encoded^2)/count(mask_a)`。

两项权重均1，分母分别为整个有效batch的合法支持数。B0不额外执行 `(output-.8)/.2`，否则会错误地重复编码。没有通过修改B0的前向函数来迎合任务书中的错误文字，也没有用真实起点输入恢复锚定。native误差0.02对应encoded误差0.1，两项各产生0.01的encoded MSE；它们的和对应25倍两项native MSE的和。这项数值恒等与真实生产loss的反向梯度均由合成测试验证。

掩码必须在减法/平方前清洗无支持的标签与预测值，而不是只在 `NaN^2` 之后乘0。全缺失起点项为可微零，不删除电池，也不移除其未来监督。空支持、NaN和微批完整分母的检查不使用真实电池或优化器更新。

## 2. 原模型、初值及部署输入不改变

`scripts/mamba_flow_fair_confirmation/models.py` 直接返回原B0和原两个VIQ适配模型，不新增参数或包裹网络层。仅添加不进入state_dict的Python字符串 `fair_arm`，以标识新训练协议。三方法都从各自原seed42构建，state字典名称、参数/缓冲值与独立构建的原模型逐项对齐，初始SHA保存。

| FAIR名称 | 原方法 | 预测与起点语义 | 保留精度/训练差异 |
|---|---|---|---|
| B0-FAIR | 原B0层级Mamba与pooled Flow | `queries`、`anchor`均encoded；学习截距实际加到未来函数 | 原FP32前向；AdamW lr3e-4、wd.01、梯度裁剪1 |
| CPTransformer-VIQ-FAIR | 原CPTransformer-VIQ适配 | 完整5000行Direct Head，n100为第99行独立输出；固定128Query插值主评分 | 原FP16 autocast/GradScaler；lr5e-5、wd.01、dropout.2、无实际clip |
| BatteryMFormer-VIQ-FAIR | 原BatteryMFormer-VIQ适配 | 原Direct Head、双视图和可学习memory保持；n100也是独立行 | 原FP16 autocast/GradScaler；lr1.5e-4、wd0、dropout.1、无实际clip；保留source辅助 |

原adapter内的配置字典仍含旧训练协议的描述字段。新build metadata把它明确标为 `inherited_adapter_configuration_reference`，不作为新batch、预算或loss的来源；实际新配置独立resolve并进入LOCK。不能把旧字典中的native起点描述当成本轮实际loss。

部署前向只接收同一规范化记录局部VIQ与point_mask。B0原有 `query_cycles/return_context` 等可选参数不含标签或元数据，本轮只用预登记坐标；它不需要旧path token输入。CP/BMF仍按旧适配使用常量空辅助槽，不读取真实SOH、温度、工况、材料、ID或未来长度。原未主监督输出行仍不参与主评分；不因其存在改头、换Flow或补密集主监督。

## 3. 成功更新、验证与早停口径

所有方法有效batch32，每epoch独立shuffle，同一seed/epoch使用同一电池顺序；尾batch保留真实数量，不重复样本补齐。微批只改变内存调度，各项分母始终取整个有效batch的支持。相同成功更新上限不意味着相同sample presentations、FLOPs、随机轨迹或收敛程度；这些数量分别登记。

4000是成功optimizer更新上限，AMP溢出跳过只是尝试，不推进每100成功更新的验证时钟。初始模型不参与best选择；第一次候选来自update100。改善须严格超过1e-12，否则保留更早候选。

任务“至少1500次成功更新后才允许早停；随后10次连续验证无改善”的冻结解释为：update1500完成完整验证后，patience计数置0；update1600起计后续连续不改善验证，最早在update2500触发patience10。best候选仍保留update100以来的最优模型，不能把update1500以前更好的模型抹去。达到4000成功更新即结束并保留上限约束，不在看到目标成绩后改变口径。

每次source验证保留Query预测、全程/固定窗口native风险、未加权及加权loss分项、支持分母、样本/成功更新/AMP尝试与跳过计数。全部12个source选择与身份封存后才做新增目标评分，单个fold结束不提前查看新增目标风险以修改剩余训练。

## 4. BatteryMFormer辅助的实际含义

保留上一轮已经登记的适配实现：source-train专属 `100*recovery_sum/recovery_count + 10*alignment_sum/alignment_count`。恢复项分母为有效batch合法dense点总数；对齐项分母为有合法未来支持的电池数。输入合法标签只在部署预测之后的独立训练辅助函数中使用，验证/目标不调用该辅助、不写入任何目标检索库。

这遵循本任务的“原登记辅助”要求，但不等于原论文所有实现细节。原论文式(27)恢复损失先对每块电池按其有效长度归一，再在电池间平均；本轮已登记代码采用合法点加权，二者在长度不等时不同。本轮不临时改变它，也不声称原论文完整协议复现。[BatteryMFormer原文，式(25)–(32)](https://arxiv.org/html/2605.27044v2#S3.SS3)

## 5. 原始文献定位与研究边界

[BatteryMFormer原文](https://arxiv.org/html/2605.27044v2)明确使用老化条件先验、双视图和Top-2可学习退化pattern memory；官方条目对应[KDD2026，DOI10.1145/3770855.3818948](https://doi.org/10.1145/3770855.3818948)，代码链接指向[作者官方仓库](https://github.com/Ruifeng-Tan/BatteryMFormer)。本轮信息限制更严格，是既有VIQ-only适配的受控确认，不能把适配后的差异称为对原论文全部信息设置的反证。

[N-BEATS原文，第3节](https://arxiv.org/html/1905.10437v4#S3)已经以预测系数和基函数组合构造输出，包含可学习基和固定函数形式。普通共享预测函数或基展开本身不是本轮新的原创主张；本轮也没有新增这类网络。

本次尝试直接Google Search URL，但工具返回不可访问；上述论文身份与机制只依据实际可访问的arXiv原文和论文所链官方代码，不将不可访问搜索写成已成功检索，也不把第三方聚合结果当主要依据。

优势是明确修复已有公共起点相对权重和成功更新上限差异，并保留原结构与负结果。风险是原预测头、参数量、方法特有辅助、FP32/AMP、学习率、正则和裁剪仍不同；单seed、重复source验证ID和历史曝光目标也仍限制推断。即使平均优势保留，能够支持的只是这些端到端方法在本协议下的受控比较；不能独立确认Mamba递推、Flow Head或某一电池物理状态是唯一原因，更不能保证CCF录用。源码与目标尺度判断置信度高，真实胜负与机制分解须等待正式工件。
