# 训练、摘要 Ridge 与评分的独立工程核对

日期：2026-10-30。结论：**所列版本通过独立CPU合成代数与复用防护检查**。没有真实电池fit、神经训练、优化器更新或target访问。合成Ridge正常方程检查与正式训练台账分开，不充当任何研究结果。

## 被核对版本

| 文件 | SHA256 |
|---|---|
| `scripts/signal_only_4lodo_epo/train.py` | `6596ae9411f5fbf19840eb8da041ba6a960db05a9c5d88ca044df1819d88afc5` |
| `scripts/signal_only_4lodo_epo/metrics.py` | `1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc` |
| `scripts/signal_only_4lodo_epo/features.py` | `4e2d65472081152a66d9cdb9eda4408214c19e05beac21a3cb2eaabf57f7af5e` |
| `scripts/signal_only_4lodo_epo/ridge.py` | `784b55a0db66a5a38b291e90a1b1801a27a22ba45bf127c688a55f7b6df4fadd` |

任何后续实现修改均需按新哈希复核，不把本表用于字节已改变的版本。

## 监督与指标

future loss只取128个固定query中有冻结合法容量支持的位置；标签先按mask安全替换后计算。source起点辅助仅容量状态1有效。有效batch的future支持分母与anchor支持分母分别固定，微批只分解求和，不按各微批重新取均值。独立7样本合成例中，future支持519、anchor支持3，整batch和2/3/2微批的损失梯度最大差为0。

冻结前以合成显存检查确定microbatch16、有效batch32。输入切片按最后有效path token位置删除纯尾padding；不假设mask内必然没有洞，也不删掉洞后的有效token。该数值与运行时改动后，独立代数和完整档案复用防护已按上表train哈希刷新。

数据顺序由seed、epoch和固定常数组合生成，独立于模型dropout消耗的RNG。正常训练保存每个有效batch完成后的model、optimizer、RNG和游标；重入可继续尚未验证的同一epoch。完整epoch保存历史、选模状态与stale计数。已有BEGIN却没有可验证恢复状态时停止，不悄悄从头开启同一单元。实际异常、硬件中断及恢复次数仍须由正式台账记录；本审查没有模拟所有设备故障或证明任意磁盘故障下事务完整性。

评分先按继承公式执行FP32的native转换，再用FP64累计。独立不等样本数/不等支持数例，手算source macro MAPE为2.5393254932%，point MAPE为2.7005797242%，均与代码匹配至1e-12。它们本来就不相等。新神经与Ridge统一以K100 source-validation point MAPE选择，主报告和资源门槛保留电池→来源等权macro；原六基线的K1..100默认上下文差异另见 `BASELINE_SELECTION_AUDIT.md`。

## 摘要与 Ridge

RAW摘要为4历史块×2相位×15存储区间的VIQ均值360维，加支持比例120维；不读取SOH或M。路径摘要固定为1920维长度加权描述符、120维几何bin覆盖、128维静态run均值和8维静态覆盖，共2176维。两者都仅是输入X和支持的确定性函数，但不是相同特征维数或同函数类。

摘要scaler只fit对应source-train。训练常量列在验证和部署时置零，防止未见列被随机或数值系数放大。独立常量列例在验证值变成1e11、−1e9时仍严格为零；没有fit验证分布。

Ridge在每个监督支持pattern上中心化X/y，求带L2惩罚斜率与不惩罚截距；n=1取该监督值的常数；无监督query只由已拟合query函数在固定坐标上插值并作边界常数外推。它不读真实SOH100，不用真实寿命归一化查询。9个alpha与128query的合成支持pattern检查，相对独立primal正常方程的系数最大差为4.87e-11。

所有alpha都只在source训练拟合、source验证选择。Ridge本身没有神经模型的辅助起点头/损失，因而与神经比较是同部署输入下的方法比较，不是只改变单个局部算子的归因。B0–B4才是共享神经监督和预测头的结构对照。

## 持久化与隔离

曾发现Ridge完整receipt复用只认证系数，没有认证保存的验证档案；已修复为同时检查两项SHA。系数已完成而评分尚未完成时，还核对缓存scaler及query支持数，避免拿另一预处理上下文的系数继续评分。独立合成档案测试将任何真实fit/模型构造设为立即失败，完整单元仍可零fit复用；篡改Ridge或神经验证档案后均被拒绝。

`make_tensors`只传raw、point_mask、path_features和path_mask；metadata、domain、ID、标签、EOL和未来有效长度未传给forward。Ridge也通过明确feature白名单，不从标签构造输入。保留domain与ID用于划分、source汇总和本地逐电池核对，并不等同于部署输入。

target标签读取和target评分仍必须由完整source封存闸门约束。这里核对的是各组件，不替代最终driver对20个首轮、8个Ridge及条件式24个确认单元的精确清单、receipt哈希和source封存验收。全部source选模封存之前，不得打开目标性能来补超参数或改变本轮结构。

## 置信度与风险

分母、指标聚合、线性解与所列恢复防护：置信度高，既有解析检查也有独立合成数值。实际数据来源、上游隐藏别名、长时训练稳定性、选中checkpoint真实重放与四域预测增益：本文件没有建立这些结论。点加权选模对长支持样本的偏重和严格VIQ-only学习截距的困难都应保留为可观察风险。
