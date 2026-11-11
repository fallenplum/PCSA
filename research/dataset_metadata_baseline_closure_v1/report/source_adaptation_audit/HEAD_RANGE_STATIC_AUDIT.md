# 预测头范围与source标签兼容性审查

**静态核查确认SambaMixer的主SOH预测及anchor保留最终Sigmoid。RUL-Mamba的Sigmoid位于内部SE门控，其主预测末端为线性层。** 真实20个source上下文已完成范围统计，结果见SOURCE_HEAD_RANGE_REPORT_ZH.md。

## 模型范围

当前完整三种子集合有11个已认证竞争模型，加上正在统一数值复算的SambaMixer，共12个。CPTransformer的旧两种子结果单列。SR-111采用与Vanilla相同的Flow输出结构，作为主模型参照。

下表描述架构事先规定的数值区间。给定checkpoint及其可达表征集合的紧确输出范围需要额外求解，当前未作该项证明。

| 模型 | 主预测与anchor的末端路径 | 固定区间审查 | 证据代号及行号 |
|---|---|---|---|
| Mamba3-Flow | 继承PM16的anchor加decoder变化量，随后做原encoded到native仿射变换 | 无固定的[0,1]输出限制 | official_mamba_adapter 124–125，flow_core 99、101、176 |
| Vanilla-Mamba2-Flow | 原PM16解析Flow与线性末端anchor/decoder | 无固定的[0,1]输出限制 | flow_core 99、101、176，pooled_flow 131、163 |
| BatteryMFormer-VIQ | memory条件化表征进入线性output_extrapolation，anchor另用线性投影 | 内部门控Sigmoid保留，主输出无固定[0,1]限制 | BMF_core 296、310，BMF_IC_wrapper 176、238 |
| IC2ML-VIQ | trajectory_predictor最后为Linear，anchor为独立Linear | 无固定的[0,1]输出限制 | IC2ML_core 115–119，BMF_IC_wrapper 278、299 |
| iTransformer-VIQ | 原classification projection替换为129行Linear，直接返回 | 无固定的[0,1]输出限制 | patch_it_adapter 173、184，itransformer_core 59 |
| MambaSL-VIQ | 官方out_layer为Linear，直接返回logit或其时间池化/加权和 | 无固定的[0,1]输出限制，Softmax仅生成token权重 | MambaSL_core 84–95、111–115、132–161、170–174，official_mamba_adapter 67、84 |
| CPMLP-VIQ | head_output接收ReLU表征，最后为Linear | 无固定的[0,1]输出限制 | cpmlp_core 46、69 |
| S-Mamba-VIQ | 官方projector的129行输出对variable tokens求均值 | 无固定的[0,1]输出限制 | S_Mamba_Samba_adapter 140 |
| RUL-Mamba-VIQ | 官方proj替换为129行Linear，直接拆成anchor与query | 内部AttentionSE2D的Sigmoid保留，主输出无固定[0,1]限制 | RUL_core 99、124、141–143，RUL_adapter 309、320–321 |
| PatchTST-VIQ | 原classification projection替换为129行Linear，直接返回 | 无固定的[0,1]输出限制 | patch_it_adapter 173、184，patch_core 125 |
| TimeMixerPP-VIQ | 各scale的Linear原生SOH读出取均值 | 无固定的[0,1]输出限制，TimeV2保留这一路径 | Time_adapter 163–164、196–197 |
| SambaMixer-VIQ | 原LinearHead的末端Linear扩为129行，最终Sigmoid保留 | 有限数学输出属于(0,1)，闭包为[0,1] | S_Mamba_Samba_adapter 28、169–170，Samba_head 33–36、60 |

所有证据文件的实际工作区相对路径、逐文件SHA及原行号保存在HEAD_RANGE_STATIC_EVIDENCE.json。SambaMixer的FP64参考推理保留该末端Sigmoid。后续128-query到dense的线性插值与端点保持均不会突破其闭包。

## source-only统计

运行head_range_source_only.py，固定十折的train和val，共20个上下文。加载前拒绝其他role，核验原source角色回执、576电池十来源manifest、原划分、scaler及query身份，并检查source身份与heldout身份无交集。脚本不构造模型或调用预测、反向和optimizer。

原标签先按FP32执行0.8加0.2乘encoded，之后用FP64累加统计。query与anchor直接复用原native.source_arrays的标签和mask。统计覆盖原合法loss支持、K100未来dense支持、128个query、anchor，以及原source选模的dense score支持。

分别报告native标签高于1和低于0的数量、比例、最小值、最大值及受影响电池数。每个source上下文保留point-weighted、cell-equal及source-domain-equal统计，按来源分层。上下文在十折之间重复使用电池，其支持数表示当前上下文的监督量。

## 下界定义与解释

对合法native标签y，区间距离为max(0,−y,y−1)。其均值给出[0,1]范围内任意预测的MAE下界，均方给出MSE下界。MAPE采用原native标签大于0.01的支持，累加100乘区间距离除以标签。

该计算允许每个时距独立取最优值，因此忽略query插值、跨时距耦合与模型表征约束。它是保守误差下界。投影只用于统计，源标签及网络保持原身份。

**若source全部标签均在[0,1]，可排除该source支持上的直接范围冲突。若存在越界，只能量化这部分不可达误差。** 给定source结论对历史target误差的解释仍受域迁移限制。RUL-Mamba当前主预测头未发现同类固定范围约束。

## 有限验收

7项纯CPU合成检查通过，包含source role拒绝、与原FP32 native helper逐位一致、masked NaN处理、解析下界、point/cell/domain聚合差别、全缺失支持，以及原metrics.score的source选模指标复演。本地合成验收读取真实source与target数组的次数为0，模型forward、反向和optimizer更新均为0。验收回执为HEAD_RANGE_SYNTHETIC_ACCEPTANCE.json。随后服务器正式统计完成20个source上下文，target及网络调用继续为0。

MambaSL完整官方源码已由父任务取回并核验SHA为1cb2068ebbd17c184299df293d2d489d5cdb1ddacb3e9927d09c5d3bf8f0c90f。full、last、avg、max及gating分支均沿Linear logit读出，gating的Softmax权重乘在logit上。两个正常返回分支均保留该out。这里确认其最终预测没有固定[0,1]范围限制。

## 优势与限制

- 优势来自复用实际native标签解码与合法支持，零训练统计同时给出选模口径及逐电池风险聚合。
- 限制包括固定区间下界的乐观可达假设、source上下文重复及对原合法标签支持的依赖。

架构末端激活、真实source标签冲突及其保守下界的置信度高。该检查保持零新增模型训练，结论范围见真实source结果报告。
