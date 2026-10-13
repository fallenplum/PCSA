# N35 公平性与归因边界

## 预注册和事后诊断

P1/P2候选、任务、seeds、门槛、模型、训练与核心源码均由N35_DUAL_AXIS_LOCK.json冻结；208次forecaster拟合完成后没有修改其结构或参数。L5的P1晋级意味着它通过注册的SADT/TCN/temporal-MLP结构门槛，不意味着已经通过同结构SOH-only、cycle-shuffle、patch-misalignment等所有物理信息必要性控制；本轮不能由此确认H-I/H-P。

P3_COMPLETION按“原固定P3列表 ∪ P1晋级cells”补齐训练后诊断，没有根据P2分数增加候选。P3_INTERVAL_RATE明确修正诊断标签的物理区间定义，不修改冻结单点τ指标、原probe或主预测MAPE。两者只拟合源训练的Ridge，不训练forecaster、不改变门禁。脚本和输出SHA、全部future标签仅作probe监督的边界随COMPLETE.json保留。

## 匹配程度

- 共有四层history Transformer、LayerNorm、位置和direct head的初始tensor逐hash相同；基础模型创建时相同seed；源训练scaler及每epoch顺序相同，独立审计已检查。
- 同构TCN输入乱序、位置控制共享局部初始tensor。不同TCN/MLP/Attention构造对RNG的消费不同，后续新readout/physical projection不承诺逐tensor相同；相同seed和共有主模型不能升级为新增模块也完全配对。
- L0/kernel1将5个系数求和成pointwise算子；所有系数有梯度但函数自由度小于实TemporalConv。active_params是被触达参数tensor的numel，不是可识别自由度。
- 基础模型遗留的query/absolute/semantic模块为保持历史初始化而保留，未进入forward；因此total与active不同。严格对照按active计算，并同时报告total。
- torch.profiler FLOPs只是supported-operator计数，Conv1d和native fused Transformer可能遗漏。相似参数量不证明等FLOPs/等优化动力学。

## 统计与数据

- 8个nested tasks只有6个不同inner目标域：ISU_ILCC、MATR、Stanford_2、Tongji、HUST、CALCE；同目标不同outer并非独立新域。保持原冻结8-task均值，探索task-bootstrap不能作独立8-domain置信证明。
- P1与P2任务数及seeds同时不同，不用两组原始均值推断纯seed效应。每seed、每task和逐battery记录均保留。
- 原单点τ指标使用100+τ，实际gap=τ+1。原rate_tau探针是该单点delta/τ的nominal rate；真正区间mean loss rate补充按99+τ计算并单独存放。
- P2 gate文件的bootstrap_scope说明继承了“四任务”固定文字；其实际计算输入是8个task均值（源代码compare可复核），数值不受影响。本报告依实际样本数量解释，不静默改冻结工件。
- N14读取NPZ内存数组后，再在Dataset/scaler/model前剔除outer/test/inner；不声称操作系统层从未读取outer标签。推理只用合法历史、固定queries与本电池anchor。
- 本轮全部是source-internal development，不能和已暴露N30 outer结果拼榜。缺少新独立域，也没有通过本轮encoder确认门槛。

## 缺失与复现

真实SOC/phase轴未经证实，物理对齐支线BLOCKED；BatteryMFormer本地PDF未找到，只复核本地代码。双视角已有先行工作，不据此写原创叙事。无native draw.io CLI，仅验证可编辑XML结构，Matplotlib图另作实际视觉检查。

恢复测试验证224条manifest与指标/selected state hash完全不变，无新增拟合、无重复inner forecasting评分。保留P3所需24个真实selected weights；删除其余184个未再使用的N35权重，仅保留指标及SHA并记录清理ledger，不删除raw或历史正式指标。
