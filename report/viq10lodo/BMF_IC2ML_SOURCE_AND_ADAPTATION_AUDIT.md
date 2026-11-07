# BatteryMFormer与IC2ML官方来源及VIQ-only迁移验收

日期为2026-11-08。当前状态为合成输入工程验收通过。本文件涉及的新增正式训练为0次，优化器更新为0次，目标域数据读取为0次。

## 认证来源

| 项目 | BatteryMFormer | IC2ML |
|---|---|---|
| 原作者仓库 | Ruifeng-Tan/BatteryMFormer | terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning |
| 固定提交 | febe174032ad4861fa057b9af23f5bcee8a8fb77 | f4175d842c90df61a5e007e0cdf7340e66a157fc |
| 提交UTC时间 | 2026-06-19T03:21:47Z | 2025-11-17T09:07:27Z |
| 论文 | BatteryMFormer, arXiv2605.27044, KDD2026 | Unified battery health prognostics via intra- and inter-cycle enhanced machine learning, Journal of Power Sources666,239148 |
| 新协议下名称 | BatteryMFormer-VIQ任务适配 | IC2ML-VIQ任务适配 |

BatteryMFormer官方论文使用V/I/Q/SOC、SOH历史、循环效率描述符及工况文本条件。其原生划分覆盖工况互斥等设置，本轮沿用冻结的锂离子十来源LODO及合法标签支持。IC2ML原作者仓库面向恒流充电电压区间内的容量增量，联合预测历史容量、未来轨迹与RUL。[BatteryMFormer论文](https://arxiv.org/abs/2605.27044) [BatteryMFormer固定源码](https://github.com/Ruifeng-Tan/BatteryMFormer/tree/febe174032ad4861fa057b9af23f5bcee8a8fb77) [IC2ML论文](https://doi.org/10.1016/j.jpowsour.2025.239148) [IC2ML固定源码](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/tree/f4175d842c90df61a5e007e0cdf7340e66a157fc)

历史本地BatteryMFormer副本含保存source tokens与trajectory-only训练分支，字节及AST均与本轮固定官方版本有差异。BatteryMFormer仓库收录的IC2ML也经过维度与接口改写。本轮IC2ML认证使用原作者独立仓库。

官方原始文件保存在忽略提交的私有cache。运行时先逐文件核验SHA256，再从原文件提取所需class AST执行，避开未使用的reformer等依赖。来源文件字节保持原样。公开脚本记录固定URL、提交及预期哈希，完整原始源码沿用私有归档。当前下载到的仓库树/README没有列出LICENSE文件。

## 部署输入与共同输出

两种适配器部署forward均只接收标准化VIQ和布尔point mask。形状为B×100×2×150×3，phase0、phase1各自150个储存点，按固定顺序展平成B×100×3×300。

输入先按mask清理，受支持位置出现NaN或Inf时立即报错。cutoff后的记录通过mask隔离。SOH、未来标签、寿命、元数据与数据集身份仅能由独立source辅助监督接口处理。

主输出为128个已登记future query与单独预测anchor。最终层均为无约束Linear，支持真实SOH单位的主损失与原生辅助损失。runner负责显式归档到共同encoded坐标及稠密插值评分。源验证checkpoint统一按native MAPE选择。

两种模型的SOH目标采用native真实SOH单位。IC2ML原代码的history/future目标为放电容量除以1000，单位为Ah。本轮以native SOH替换容量目标，属于登记的任务迁移。官方RUL返回记录偏移除以100，本轮保持RUL以100个提供记录偏移为一个单位。RUL事件阈值、截止事件规则与可观察支持由主执行锁固定。RUL仅使用冻结合法source标签可证明的事件。未观察到事件的样本保留电池、屏蔽该辅助项。

## BatteryMFormer适配

| 部分 | 原生定义 | 本轮固定变更 |
|---|---|---|
| 双视角曲线编码 | 时间视角与SOC patch视角 | 保留两条共享原模型编码路径，SOC通道替换为每相位0至1储存坐标，缺失点为0 |
| 条件 | 工况文本embedding1024维 | 全电池共享可训练128维无条件向量，初值为原embedding bias，不含身份输入 |
| 循环描述符 | 历史SOH、CE、EE | 删除SOH列，保留两个由当前记录物理VIQ计算的phase比值 |
| 曲线采样 | 官方SOC重采样 | 复用冻结150点/相位及原mask |
| decoder与memory | 条件注意力、learned queries、TopK memory、门控读出 | 保留官方实现 |
| 未来输出 | 5000维Linear | 128维Linear，另加512至1 anchor头 |
| source teacher | 5000维未来轨迹编码与重建、memory alignment | 使用128个共同query目标和合法mask，保持原teacher、恢复与对齐机制 |
| life辅助 | Quickstart权重0 | 删除无效life head |

两个记录描述符由冻结source scaler恢复物理VIQ后计算。容量比为phase1最大Q除以phase0最大Q。能量比为phase1与phase0相邻双有效点的Σ|平均V·ΔQ|之比。分母不大于1e-8或缺失所需相位时该特征为0。正式记录使用phase名称。

官方EE使用V·|I|对原时间戳积分，当前冻结输入没有原时间戳。VdQ是本轮登记的储存点能量代理，其误差受Q定义、采样和点间缺失影响。输入Q采用原物理量，中心化后的Q先逆变换。

原官方source teacher保留权重recovery100、alignment10。teacher标签先按合法mask清理，恢复项输出sum/count，对齐项仅计有query支持的source样本。部署预测计算在teacher调用之前已完成。训练专用函数在eval模式下拒绝调用。[官方模型](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py) [官方数据处理](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/data_provider/data_loader_soh_optimized.py)

## IC2ML适配

| 部分 | 原生定义 | 本轮固定变更 |
|---|---|---|
| record输入 | 10个容量增量 | 同记录完整3×300 VIQ值，第一层10至128改为900至128 |
| context | 默认10条滑动历史 | 固定100条前缀槽，source输入也限制为前100条提供记录 |
| CNN输入 | 单通道context×10图像 | 3通道100×300 VIQ储存图，首Inception输入1改为3 |
| intra、inter、CNN结构 | MLP、自注意力、两层Inception | hidden256、原2head attention、原Inception宽度64/128均保留 |
| trajectory输出 | 默认50 | 128个query，单独256至1 anchor头 |
| history SOH | 每record预测 | 保留，监督mask与实际输入record支持取交集 |
| RUL | 原CNN与cross-attention分支 | 保留，使用可证明的合法source事件监督 |
| norm2 | 构造但未调用 | 删除512个闲置参数 |

原作者代码的trajectory直接由context features生成。CNN经过cross-attention后仅送RUL分支。cross-attention内部q、k、v各只有1个token，因此softmax恒为1，Q/K投影梯度为0。该图的131,584个Q/K参数仍按原图保留并披露，value投影与CNN能够由RUL监督学习。历史SOH辅助与未来轨迹共享intra编码器。[官方IC2ML模型](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/models/IC2ML.py)

官方原生损失为future MSE＋history SOH MSE＋0.5 RUL MSE。本轮主future与anchor损失由共同runner计算，适配器另外返回history与RUL的sum/count和固定权重。输出与辅助标签单位须在执行锁中逐项写明。RUL支撑比例以及其CNN分支参与训练的比例应进入最终报告。

## 固定强配置与预算依据

| 项目 | BatteryMFormer | IC2ML |
|---|---|---|
| 配置来源 | 官方Li-ion seed2024 Quickstart | 原作者run.py与实际exp训练循环 |
| d_model或hidden | 128 | 256 |
| 层/头 | intra MLP2层、decoder4层、8heads | 2head intercycle attention、原2级Inception |
| memory | k_dim512、slots64、TopK2 | 原结构 |
| dropout | 0.2 | 官方位置/attention0.1、RUL0.2 |
| 优化器 | AdamW | Adam |
| 学习率 | 1.5e-4 | 1e-4 |
| weight decay | 0 | Adam官方默认0 |
| global batch | 官方2卡各128，登记256 | 128 |
| epoch上限 | 300 | 2000 |
| patience | 30 | 100 |
| scheduler | constant，warmup5 | 记录的官方训练循环未调用学习率调整 |

BatteryMFormer Quickstart配置来源于原论文已调过的Li-ion seed2024行，原仓库另给出逐fold的TPE结果。此处预先固定同一Quickstart配置用于全部新LODO任务，保持选择身份透明。预算、loss和参数量与SR不同，最终报告应分别列总更新、label访问、峰值显存和耗时。[官方训练脚本](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/train_eval_scripts/train_BattMFormer.sh) [官方逐fold配置说明](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/assets/per_fold_hyperparameters.md) [IC2ML实际训练循环](https://github.com/terencetaothucb/IC2ML-Unified-battery-health-prognostics-via-intra-and-inter-cycle-enhanced-machine-learning/blob/f4175d842c90df61a5e007e0cdf7340e66a157fc/exp/exp_forecasting.py)

## 工程验收与准确参数量

| 模型 | 总参数 | 可训练参数 | 新增anchor参数 |
|---|---:|---:|---:|
| BatteryMFormer-VIQ | 2,581,234 | 2,581,234 | 513 |
| IC2ML-VIQ | 7,415,907 | 7,415,907 | 257 |

八项合成验收通过，覆盖固定128维head、部署签名、无效NaN与前缀隔离、全缺失输入、source辅助合法mask、实际输出与辅助梯度、IC原图零梯度、eval拒绝标签辅助、状态恢复与分批一致性。未执行optimizer.step。

第一次测试错误地要求在只有51条主输出监督时128行均有梯度。测试修正为128行合成主监督与51条独立辅助支持，第二轮通过7项。增加恢复及分批检查后最终8项全部通过。失败与修正记入验收JSON。

合成梯度验收证明结构路径存在。真实每fold的各query监督覆盖仍由统一数据锁统计，远端无source标签支持的head行需要在最终报告单列。

## 优势与风险

优势是官方主体经固定提交认证，全部部署输入遵守共同VIQ前缀，保留有合法source标签支持的原生辅助任务。独立source辅助接口和完整batch分母支持显式核验标签访问与microbatch等价性。

风险集中在任务迁移。BatteryMFormer失去原工况文本、真实SOC与SOH输入，能量特征采用当前VIQ可计算的代理。IC2ML从局部电压容量增量扩展为全VIQ、上下文从10扩到100、RUL事件可能存在删失，且原cross-attention有单token退化。所有这些差异应与指标一起保留。模型参数规模与SR相差明显，训练预算也按各自官方上限固定。

对代码来源、原生图依赖和合成验收的置信度为高。对新协议下预测效果的判断需等待封存后训练与统一评分。
