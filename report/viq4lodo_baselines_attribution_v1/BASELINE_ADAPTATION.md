# 严格 VIQ 基线接口适配说明

状态：正式训练前的实现与合成验收说明。它不代表训练已经完成，不包含目标成绩。本文件只说明 CPTransformer-VIQ 与 BatteryMFormer-VIQ；旧 EPO 不晋级结论保持原样。

## 实际依据和信息边界

依据基底提交 `27d8ad057d5b92a10103f96ea3d6f48a2609e4ee` 中的 `configs/baselines.json`、`scripts/run_paper_cell.py:baseline_command`、`baselines/BatteryMFormer/run_main.py` 及两个 vendor 模型的实际实现。执行使用新适配器 `scripts/viq4lodo_baselines_attribution/adapters.py`，不修改 vendor 或旧 EPO 实验代码。这是已有仓库实现的同信息适配，不能称为原论文全部条件的完整复现。

部署函数的完整输入签名只有 `forward(raw, point_mask)`。`raw` 为每折原 scaler 标准化后的 `[N,100,2,150,3]`，`point_mask` 为同形状去掉通道维的布尔支持。点支持之外用 `torch.where` 置零；NaN 不能通过 `NaN*0` 进入模型。两个相位按原存储次序连接成300点，再转为 `[N,100,3,300]`。不重新重采样，不把存储坐标称为真实 SOC 或工况。

取数层不加载 SOH 历史、cycle_features、额定容量、条件、未来有效长度或数据集身份。标签只由 runner 用于监督/评分，不能作为预测函数的参数。所有 source-train/scaler/划分身份由本轮新 LOCK 绑定上一轮工件。

## CPTransformer-VIQ

保留原900→128曲线嵌入、6层128→256→128残差 MLP、固定位置编码、1层4头 Transformer encoder、最终 LayerNorm、100×128展平及12800→5000原轨迹线性输出头。原 `seq_len=1`，因此有效记录槽是100个；不能把类内注释的 `seq_len=100` 当最终配置。

删除与当前曲线路径完全无关的 `soh_embed`、`soh_output_projection` 和从未调用的 decomposition，避免把未使用的 SOH 分支算成比较容量。最终注册参数 **64,650,120**。不新增起点头：原第99列就是提供记录100的预测。

曲线无效记录继续按原注意力 key mask 处理；部分无效点在进入原线性投影前置零。全缺失输入时只启用一个常量占位 key，防止全 `-inf` softmax 产生 NaN。该占位不伪装成真实观测，也不依赖任何标签。

## BatteryMFormer-VIQ

保留原100条记录的1200→128曲线嵌入和2层残差 MLP、30个储存区间 patch 的卷积与跨记录 MLP、固定位置编码、8个可学习 query、4层8头 decoder、Top-2/64-slot/512维可学习 memory、门控融合及512→5000原轨迹输出头。最终注册参数 **24,422,162**。

不可用接口按形状创建固定零常量：1024维条件向量、三个手工特征输入槽（SOH与两项 cycle feature）、第四个曲线输入通道。它们不由原缓存字段计算，不含缺失标签模式。零输入后的投影 bias 可学习，相关输入权重可能没有梯度，不能称全部注册参数都活跃。第四通道始终是零，不能称真实 SOC。保留原共享投影和 decoder 结构，不以新的 Mamba/Flow 头取代。

原 patch token 的 key 支持被改为从相应 VIQ 观察点确定，避免把完全缺失的储存区间标为有效观测；并采用同样的全缺失常量 key 防 NaN。在全部点受支持、常量辅助接口相同的合成输入下，新适配器与原 vendor `forward` 的5000点预测逐位一致。

原 `life_predictor` 因冻结配置的 `lambda_life_loss=0` 且原总目标不使用它而删除；不增加寿命标签监督。原 `M_val` 是 torch 随机初始化并联合训练的参数，不是由验证/目标未来构造的检索库。

## 坐标、主监督与评分

原输出列 `n-1` 对应提供记录 `n`，保留5000个输出。合成索引测试覆盖 n=100、128个固定 query 和5000点边界。主未来损失只取原128个 query 坐标的 encoded masked MSE。公共起点监督取原第99列，并按任务书使用 native MSE、合法起点 mask 和权重1。

旧编码关系为 `native=0.2*encoded+0.8`，故新的起点项等于0.04倍 encoded 起点 MSE；旧 EPO 训练的起点项是 encoded MSE 权重1。该差异按新任务书显式的 native 要求保留并冻结，不能声称与旧 EPO 完全同目标的单模块消融。

**关键的输出支持说明：** 5000坐标 Direct Head 的不同输出行是独立参数。128个未来 query 加 n=100 只给129行潜在主任务监督；另外4871行没有该损失的梯度。CPTransformer 的 AdamW 权重衰减仍可能改变这些行，不能称其数值永久不变。合成梯度测试实核了这一支持，而不是仅根据代码推测。

因此，主选模与主评分沿用旧 EPO 的固定128-query线性插值重建，既不评价未主监督输出行，也不额外增加 dense 主监督。原5000点 Direct Head、其计算和 raw_direct 预测均保留并单独存档；主评分函数不是完整原论文的原生 dense 输出协议。这一解释在正式训练前确定，不根据 source 或目标结果选择。不能把此适配称为“完整 native 头的 dense 监督复现”。

CP 原直接输出头中62,353,671个参数、BMF 原直接输出头中2,498,823个参数属于上述无主损失梯度的行。总注册参数与旧 Mamba 的约13万参数不匹配；本轮比较同部署信息下端到端方法，而不是参数匹配的架构因果消融。实际每个 query 的有效监督支持仍取决于对应 source-train 标签 mask，不能把129行称为每折都充分训练的输出。

## BatteryMFormer 原训练期辅助

预测先只从 VIQ 计算完成；随后仅 source-train 可调用 `training_auxiliary(result,target_encoded,loss_mask)`。该函数在 eval 模式报错。验证与目标不调用它、不传未来标签、不更新 memory。合法 source 未来目标以原5000点 encoded 形式输入原 trajectory encoder；不合法或未观测位置先按布尔 mask 填零。没有用旧不合法标签值填充这个分支。

保留原两项：归一化 trajectory embedding 的 masked reconstruction MSE（权重100）；memory readout 与同一 source target embedding 的余弦 alignment（权重10）。没有增加 life loss、teacher forcing 或新物理损失。原 recovery 是 dense 辅助监督，与主128-query MSE是不同项，应在训练台账分别记录。该额外 source 监督属于方法自有训练信息，需随与普通 Mamba 的比较披露。

函数返回 `recovery_sum/recovery_count` 与 `alignment_sum/alignment_count`。微批累积时，前者除以整个有效 batch 的合法 dense 目标点数，后者除以整个有效 batch 中有合法未来支持的样本数，之后乘100/10；不能将不同支持数微批的均值直接平均。全缺失辅助目标产生零损失；不会把无支持样本加入 alignment 分母。

## 冻结配置与预算

| 项目 | CPTransformer-VIQ | BatteryMFormer-VIQ |
|---|---:|---:|
| 新fit上限 | 4折×seed42=4 | 4折×seed42=4 |
| epoch上限 / patience | 250 / 50 | 300 / 30 |
| 有效batch | 512 | 128 |
| learning rate | 0.00005 | 0.00015 |
| weight decay | 0.01 | 0 |
| dropout | 0.2 | 0.1 |
| lr schedule | constant | constant |
| optimizer | AdamW | AdamW |

BatteryMFormer dropout 来自原 runner 参数缺省0.1；stride 来自 `baseline_command` 显式的 `kernel_size=10`。原命令声明 gradient clipping 参数，但所核验的训练循环没有调用 clipping；本轮继承实际无 clipping，不把命令文字当作实际操作。原 `--use_amp` 对应的 AMP/GradScaler 与成功更新计数由正式 runner 冻结和记录。microbatch只解决资源限制，不能改变上述有效batch或损失分母。

8个source选模全部结束并封存后才能统一计算新增目标成绩。P0已暴露目标的零训练诊断不能决定本配置、输出协议、超参或模型选择。不得自动续训、扩种子、联合微调或追加模型。

## 合成验收与解释边界

`tests/test_viq4lodo_adapters.py`首轮22项通过，19.66秒；之后补充FP16空辅助项不溢出检查，最终完整验收数量及用时以SYNTHETIC_ACCEPTANCE为准。适配器单测仅随机/构造数据、0次优化器更新；独立GPU合成性能验证可能有优化器更新，须在调试台账单列，不能借本句称全部合成验证都零更新。覆盖：坐标映射、配置来源、部署签名、相同权重原模型输出一致、缺失值污染不影响、全缺失有限、合法输入改变输出、主路径和memory梯度、129行主监督支持、辅助标签mask与梯度、微批分母可加性、eval辅助拒绝和FP16空项稳定性。

优势是信息路径清楚、原核心架构保留、既有工件和固定 query 可复用。风险是大模型/有效更新数/辅助监督不匹配、单种子、四个历史暴露困难来源；合成通过只证明接口和数值实现，不能证明模型贡献、跨域收益或物理退化状态的可识别性。
