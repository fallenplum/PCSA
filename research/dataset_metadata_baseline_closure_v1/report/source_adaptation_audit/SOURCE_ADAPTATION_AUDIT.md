# 源域任务适配与训练充分性审计

## 范围与证据

本审计读取当前修复阶段210份真实 source 训练历史，其中170份新训练历史来自 E 盘归档，40份2024复用历史按恢复路径清单定位。210份历史的 SHA256 均与相应 fit receipt 一致。累计提取10,797条 epoch 记录，保存 query MSE、anchor MSE、验证 point-weighted MAPE、选中位置和成功更新数。此次新增真实数据训练为0，目标逐电池数组读取为0。

历史目标域指标仅用于说明审计触发背景和既有模型清单。训练充分性与后续优化协议的判断依据为 source 记录。

主要证据包括 SOURCE_HISTORY_SUMMARY.json、SOURCE_AGGREGATE.csv、SOURCE_EPOCH_CURVES.csv、SOURCE_VALIDATION_SUPPORT.json 和 SOURCE_QUERY_SUPPORT.json。模型代码来自 `_baseline_validity_repair_v1/private/final_server_public/scripts/viq10lodo_extension/` 和当前认证官方模型目录。所审四旧结构 adapter 与 portable 副本的 SHA256 完全一致。

## 输出尺度、监督和 mask

当前修复代码将 encoded SOH 通过 `0.8 + 0.2 * encoded` 转为 native SOH，再构造 query 和 anchor 监督。预测 IO 通过 `(native - 0.8) / 0.2` 转回归档坐标，评分器在既定边界解码。当前所审路径未发现旧 supplemental 阶段的重复 native/encoded 变换。相关实现位于 `scripts/viq10lodo_baseline_repair/train_native.py` 第60、64、71、73行，以及 `io.py` 第12至15行。

四臂及独立 RUL MSE 引擎的目标为完整 effective batch 上的合法 query MSE 加合法 anchor MSE，两项权重各1。每项分母单独计数，microbatch累加沿用完整 batch 分母。它不等价于把129项输出一并平均，也不等价于原论文所有原生损失。RUL正式任务按用户确认使用独立 `rul_train_native.py` 第101至108行的 MSE，通用训练文件残留的 RUL SMAPE 分支不属于该正式入口。

部署输入均由允许的 VIQ 和 point mask 构造。无效值先用 `torch.where` 清理。PatchTST/CPMLP 使用固定每相位150点拼接后的每记录三通道曲线。S-Mamba、TimeMixer++、RUL使用每记录900个VIQ值及300个支持标记。后者提供了显式支持标记，前者的官方接口只接受记录级mask，实际网络使用信息的方式存在差异。真实SOH、温度、化学体系、数据来源身份及未来支持没有作为部署输入。

原上游phase mask采用静态容量阈值的既有披露继续保留。当前输入坐标是前100条provided-record，原始记录编号与物理循环的映射另由父任务的数据合同审计处理，此处不将它改称已认证的前100个物理循环。

## 各模型的适配检查

| 模型 | 实际输入与读出 | 归一化边界 | 判断 |
|---|---|---|---|
| PatchTST-VIQ | 每电池三条长度30,000的曲线通道，patch长度/步长150，201个patch，官方encoder及129行线性SOH头 | 官方classification路径按电池、按通道做实例标准化，SOH头直接输出native SOH | 源码路径与锁定任务适配一致，尚无单位或轴交换错误证据。BatchNorm及高维flatten头的优化敏感性有source证据 |
| CPMLP-VIQ | 原圈内/圈间残差MLP，32维最终状态接129行SOH头 | 保留冻结source通道scaler，无额外RevIN逆变换 | 源域仍在持续学习，100 epoch硬截断证据明确 |
| S-Mamba-VIQ | 官方inverted-variable Mamba-1，对1200个变量token建模，官方projector输出129维后跨变量取均值 | 原每变量跨100记录的实例标准化保留，VIQ量纲的输出反标准化由SOH任务头替换 | 未发现Mamba-2替换或轴颠倒。10 epoch预算截断证据明确。变量均值读出属于已登记任务适配 |
| TimeMixerPP-VIQ | 100记录时轴、1200输入通道，共享卷积下采样，官方MixerBlocks及三尺度独立SOH头平均 | 各尺度原Normalize执行输入标准化，SOH头不使用VIQ的逆归一化 | 不是唯一官方SOH训练预算。512 batch在本队列下每epoch仅1至2次更新，当前早停过早 |
| RUL-Mamba-VIQ-adapted | 官方FAN/VarEncoder/Mamba/GRN，将单变量16记录原任务改为1200变量100记录，再接129行SOH头 | 不引入需要历史SOH的target normalizer | task adaptation跨度较大。source已拟合良好，现有证据不支持将其问题统一归因为训练不足 |

PatchTST原classification并没有对预测SOH执行VIQ均值/方差逆变换。TimeMixer++的原任务预测VIQ等同变量未来序列，当前任务输出SOH。因此直接将输入VIQ的RevIN统计加回SOH输出会引入量纲错误。恢复该逆变换不属于合法的工程修复。相关源码为认证 `models/PatchTST.py` 第84至125行和 `timemixerpp.py` 第143至197行。

实例标准化可能移除跨电池绝对水平信息，这是具体参数化的确定性性质。当前审计不能由此认定该信息就是差结果的全部原因，也不将添加新的幅值分支作为既有官方baseline的隐式修复。

## Source曲线给出的判断

下表为30个任务单元的中位数。成功更新范围保留全部任务。

| 模型 | 成功更新范围及中位数 | 选中更新中位数 | 首/末train query MSE | 末train anchor MSE | 选中source point MAPE | 截断/停止证据 |
|---|---|---:|---|---:|---:|---|
| CPMLP | 1300–1700，中位1500 | 1500 | 0.89543 / 0.03310 | 0.000419 | 10.4246% | 30/30达到100 epoch，29/30最后epoch仍选中 |
| S-Mamba | 104–170，中位150 | 150 | 0.41299 / 0.01635 | 0.002162 | 9.9752% | 29/30达到10 epoch，28/30最后epoch选中 |
| TimeMixer++ | 6–74，中位6 | 1 | 0.97739 / 0.33787 | 0.246112 | 36.2900% | 每epoch1–2更新，选中epoch中位1，总epoch中位6 |
| PatchTST | 154–320，中位209 | 132.5 | 121.52136 / 1.11614 | 0.340594 | 34.6957% | 首epoch源验证MAPE中位661.35%，末epoch45.06%，没有达到100 epoch上限 |
| RUL-Mamba | 1320–5310，中位3177 | 2607 | 1.18650 / 0.00106 | 0.000383 | 2.2098% | 30/30按patience结束，无200 epoch截断 |
| iTransformer | 112–630，中位444.5 | 404 | 0.45447 / 0.00221 | 0.001055 | 3.7978% | 30/30按patience结束，无100 epoch截断 |

CPMLP和S-Mamba存在预算上限截断，置信度高。TimeMixer++的有效优化步数很少，现协议不足以支撑“已充分训练的强TimeMixer++”表述，置信度高。PatchTST源训练与验证均明显失稳，置信度高。将其唯一归因于学习率、head初始化、BatchNorm或dropout中的某一项，置信度低，当前没有单因素干预证据。

RUL和iTransformer的source拟合已达到较低风险。继续加预算能够解决域外差异的判断缺乏source依据。RUL原任务与当前1200维VIQ适配存在输入与输出任务跨度，这一边界应单独保留。

## 选模支持的范围

冻结source池始终有其余九个来源。实际full验证评分在CALCE和UL_PUR折覆盖8个来源，其余八折覆盖7个来源。full评分两大来源占点数51.9%至64.5%，通常为ISU_ILCC与Stanford_2。

tail窗口在HUST折仅有ISU_ILCC，在ISU_ILCC折仅有HUST，其余八折仅有这两个来源。由此形成的point-weighted source选模不能被解释为已经验证九个source的远端表现。此次不重抽划分，也不修改点权。

128个固定query存在监督边界。ISU_ILCC折的source-train有47行完全无直接合法query监督，最大受支持query为3187。source-validation有74行无支持，最大受支持query为2145。其余九折的train各有3行无支持，最大受支持query为4884，validation各有38行无支持，最大受支持query为3534。

这些native基线的独立129行线性头中，无支持query行没有该坐标的直接监督，但共享encoder参数仍可更新。Flow使用共享轨迹函数，具有不同的外推参数化。统一优化预算保留原head，不能消除这项结构与监督差异。上述编号沿用provided-record坐标。

## 已授权的最小后续执行

本轮没有找到需要修改SOH单位、添加VIQ逆归一化或更换官方骨干的明确bug。依据source曲线，父任务已确定对CPMLP、S-Mamba、TimeMixer++和PatchTST执行一轮统一源域任务优化，共四臂、十折、三种子120次。旧原生预算结果完整保留。

新协议固定AdamW、学习率3e-4、weight decay 0.01、FP32、有效batch32、梯度裁剪1、无scheduler、最多4000成功更新。每100步验证，1500步及之前重置耐心，2500步后允许10次无改善早停，update0不参与选模。保留原模型、输出头、输入、source标签、划分和认证未训练参数。保留原microbatch，CPMLP/PatchTST为16、S-Mamba为2、TimeMixer++为1，避免额外改变PatchTST的BatchNorm批统计。

新包位于 `scripts/viq10lodo_source_adaptation/`，按独立身份封存。数据入口只允许train和val。全部120个source选模和独立复算封存后，再开放独立target评分。RUL和iTransformer本轮不新增训练。

优势为直接排除明显的源域优化不足与过早停止，同时保留官方核心、既有输入和标签合同。局限为多项优化设置作为一个固定适配协议共同改变，无法单独归因其中某个设置，且不能修复监督域覆盖不足或无支持远端query。新预算结论仍属于已暴露来源下的条件比较。

## 工程验收状态

新六核心文件编译通过。CPU合成验证了120单元清单、早停边界、原生损失完整batch分母，以及micro1和micro5之间1.19e-7的梯度累加误差。

工程保存策略经父任务更正为每100成功逻辑更新保存完整model、optimizer和RNG，每步只写原子小JSON账本。此前的逐步full-gradient intent方案因写入放大被撤回。恢复时保留checkpoint之后的已执行及不确定记录，移动到私有discarded_intervals，再恢复checkpoint RNG、epoch和cursor重算。回执分别登记逻辑更新、已知物理成功步骤、丢弃步骤、重算步骤和无法确认的PENDING物理步骤。

修订后CPU测试含Dropout与BatchNorm，checkpoint后两次已知成功和一次PENDING记录被保留，同RNG重算后模型逐位一致，且验证了恢复移动事务中断后的幂等续接。完整toy训练入口还验证了clean与中断恢复两条路径最终模型逐位一致，以及新PRIVATE下的预测归档。上述toy测试不属于真实source训练，真实source调试更新为0。

实际GPU弃用调试、120正式训练和新评分尚待父任务执行。此报告不将准备和合成测试写成正式结果。

## 官方来源

PatchTST与CPMLP采用固定BatteryLife实现，S-Mamba采用S-D-Mamba作者实现，TimeMixer++与RUL采用各自作者仓库并保留显式任务适配说明。[BatteryLife固定版本](https://github.com/Ruifeng-Tan/BatteryLife/tree/3b17bb53202e10711deae0448c91f84144bb3dd9)、[S-Mamba作者仓库](https://github.com/wzhwzhwzh0921/S-D-Mamba)、[RUL-Mamba固定版本](https://github.com/USTC-AI4EEE/RUL-Mamba/tree/54d21ba8fc22dadbee9e709e6065f36214f02918)
