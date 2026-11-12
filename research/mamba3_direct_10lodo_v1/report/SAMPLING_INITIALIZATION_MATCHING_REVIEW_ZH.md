# Mamba3 Direct实际采样与共同初始化补充核验

核验日期为2026-11-12。该补充仅读既有source执行账本和未训练初始化，不新增训练、模型前向或target访问。

## 共同初始化的实物核验

读取原Mamba3-Flow与新Direct各三个未训练checkpoint，共六份。原模型完整state与原认证初值SHA一致，新模型完整state与登记初值SHA一致。移除旧未来头与新Direct头后，每个种子的共同54项state逐tensor按位相等。

54项包含51个参数tensor及3个持久buffer，分别为`record_position`、`query_records`和`frontend.patch_position`。锁定官方Mamba3类源码的SHA为`930c3dfa04dea8444b1c9ee8b6ac9cbbc7ef4992dc5ae1f4c83051ef953eca33c`，该类未声明额外`register_buffer`。当前共同state的名称集合、dtype、形状和值均一致。

| Seed | 共同state SHA256 | 共同buffer SHA256 |
|---|---|---|
| 31415 | e30a2c7b0ecd9cf8d6170f2e6714994281b47636ab21895d9d3e0083c9d72193 | 200dc251a860e889dcce4a0b9e4d80e2f17f83267194f871aadccec6f75a1721 |
| 2024 | 363966fb70f5cc8a94203ae358ea25fef59d3e25f4c5efe0f81f57990a252d1c | 02a4187c71938f4f82ce8260e6ac6c814115f0b49046caffb0ccacbe126f9e96 |
| 1234 | 3d010792125cf506a6d6fd8e3f943d2abff0ae3cf8c45e3c655a71c17dd52bdd | 200dc251a860e889dcce4a0b9e4d80e2f17f83267194f871aadccec6f75a1721 |

相等关系针对同一seed的两种模型。不同seed之间的完整state或buffer无需相等。构造工厂只接收arm和seed，未将fold加入共同初始化，所以同seed的十折复用同一份登记初值。

## Batch与辅助cutoff的实际逐步核验

在本次归档快照中，有4对新Direct source账本已完成E盘SHA认证。读取其原始COMMIT JSON，与原Mamba3-Flow同fold、同seed的已认证source压缩账本逐步比较。原压缩包重新计算SHA，新账本逐step成员也校验size及SHA。

| Fold | Seed | 原Flow成功更新 | Direct成功更新 | 两者共有更新 | Batch及cutoff匹配 |
|---|---:|---:|---:|---:|---|
| ISU_ILCC | 31415 | 3100 | 4000 | 3100 | 全部一致 |
| MATR | 31415 | 3300 | 2700 | 2700 | 全部一致 |
| SNL | 31415 | 4000 | 3500 | 3500 | 全部一致 |
| Tongji | 31415 | 3300 | 2700 | 2700 | 全部一致 |
| 合计 |  |  |  | 12000 | 12000/12000一致 |

每步共比较17个字段，包括实际`batch_indices_sha256`、epoch、下一epoch/cursor、样本数、成功update、主/辅助query分母、主/辅助anchor分母、辅助cutoff、microbatch次数及梯度有限状态。共有12000个更新上的全部字段一致。

该结果是实际执行账本的逐步配对。当前实测覆盖4/30对，其余26对尚未在本补充中完成逐条归档比较。长于共同更新区间的一侧训练尾段保留各自结果。两种模型的source早停和选中checkpoint由各自验证曲线决定，实际训练总更新数已经不同。

## 随机种子及tag作用范围

Batch排列使用原函数

\[
\operatorname{permutation}\bigl(N;\operatorname{SeedSequence}[seed,epoch,20261030]\bigr).
\]

其中N是对应fold的source-train电池数。Arm、模型名称、任务名称和fold字符串均未加入batch seed。Fold通过有序source队列和N决定实际电池身份。

辅助cutoff由成功update按40、60、80轮换，无随机抽取。对第u个成功更新，cutoff取`[40,60,80][(u-1)%3]`。该规则与已比较的12000条真实记录一致。

新增arm特有tag`pcsa_official_mamba3_direct_v1_residual_128`只用于隔离CPU上下文中的Direct头初始化。共同Mamba3编码器继续使用原历史初始化tag，Direct头的tag未进入batch采样或cutoff规则。正式训练种子在构造完成后设置。

在冻结有序source队列和同fold/seed的条件下，可以由该确定性采样函数推导两臂共同更新区间的batch索引相同。已核验的4对12000条实际记录与该推导一致。逐步dropout mask、底层GPU算子执行和整条优化参数轨迹没有由本次账本比较逐项认证。

## 可写结论与限定

**同seed的全部共同初始state及上述3个buffer已通过实物逐tensor核验。已完成归档的4对source实际共有12000个更新，其batch、aux cutoff和监督分母逐步一致。**

“共同初始化、登记的采样/辅助前缀顺序和相同训练上限”具有明确证据。参数量、预测头函数约束、训练后的共同参数、实际早停更新数及选中checkpoint仍各不相同。当前证据尚未完成全部30对执行账本的逐条核查。

本补充对三seed共同初始化实物相等和4对实际记录匹配的置信度高。其余26对的全量实际执行一致性，需要相应账本覆盖后确认。原数据身份与物理循环边界继续沿用既有合同。

## 公开重建范围补记

初次75份静态依赖闭包覆盖了实际导入源码。执行锁另守卫7份原官方实验管理/训练文件，最初公开重建目录没有包含这些文件。服务器执行目录具有原文件，本问题影响初版公开包的完整锁复验范围。

该包装缺口已修复。7个原文件按原字节补入，当前82份Python源码覆盖全部28份执行锁代码SHA，实际90文件重建验收通过。4项包装回归包含对缺少锁守卫代码及遗漏公开artifact的拒绝检查。该修复已纳入提交`4f3d2a8`，科学训练源码和执行锁均保持原身份。初次83文件烟测与修复后的完整锁集合验收分别保留其覆盖范围。

## 产物与访问范围

数值依据为`SAMPLING_INITIALIZATION_MATCHING_REVIEW.json`。本补充读取6份未训练初始化及source COMMIT账本，没有打开selected checkpoint、预测或标签数组，没有调用optimizer或完整网络。

核验脚本`review_sampling_and_initialization.py`包含本地私有归档定位，作为私有复核工具保存。公开使用上述聚合JSON与本说明。
