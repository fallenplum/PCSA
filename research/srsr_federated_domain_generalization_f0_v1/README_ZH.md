# SRSR 联邦域泛化 F0

当前本地可见状态为 **COMPLETE**。

已可见正式source回执15/15，target评价回执15/15，pilot回执27。运行端进展可能晚于本地同步快照。合成QA用于工程验收，正式完成由15份source训练及15份target评价和最终评分记录共同认证。

运行快照记录的pilot完成数为27，正式完成数为15。正式预算包含15个policy-fold单元、39个神经模型实例，其中LOCAL每折保留九份独立模型。

本轮固定UL_PUR、RWTH、ISU_ILCC三折和seed2024，五种优化策略，预计69120份client batch梯度当量、55680次optimizer更新。当前属于历史曝光来源上的有限可行性检查。

## 代码恢复

在本仓库中运行`python research/srsr_federated_domain_generalization_f0_v1/materialize_code.py --destination <PROJECT_ROOT>`。工具先校验全部源码SHA与现有目标冲突，再恢复旧176份依赖和本轮15份Python文件。私有数据、scaler、初始化权重与逐电池工件通过独立授权归档提供。

代码位于`code/scripts/srsr_fdg_f0_v1/`，旧依赖位于相邻`research/srsr_representation_head_mechanism_v1/code/`。`CODE_MANIFEST.json`绑定代码SHA，`PRIVATE_OR_PUBLIC_MANIFEST.json`保留公开文件的原始来源SHA和脱敏身份。JSON脱敏副本的SHA可以不同于原执行工件，原SHA单独保存。

## 锁外source诊断执行修订

原锁内诊断把tag种子作为local_step传入，造成probe1／probe2的辅助前缀分别为K80／K40，small complete／LOO分别为K80／K60。该问题在第一个真实source诊断前发现。有限执行修订将所有source梯度probe固定为K40，使用原登记batch和已选参数状态。dropout种子随修订后的step调整，within及LOO比较仍包含dropout扰动。191份训练依赖由原SHA认证。

4个锁外工具位于`code/post_lock_analysis/`，其source与公开原字节SHA单独登记在`POST_LOCK_ANALYSIS_MANIFEST.json`。恢复工具将已就绪的脚本安装到`PROJECT_ROOT/analysis/srsr_federated_domain_generalization_f0_v1/`。缺失源文件明确登记pending，其工具就绪和执行结果须分别核实。当前分析工具清单状态为`POST_LOCK_ANALYSIS_SOURCES_AVAILABLE`。

在恢复后的PROJECT_ROOT内按以下顺序执行。

```text
python -m scripts.srsr_fdg_f0_v1.controller --gpus <GPU_INDICES> --slots-per-gpu 2
python analysis/srsr_federated_domain_generalization_f0_v1/source_matched_gradient_revision.py --root <PROJECT_ROOT>
python analysis/srsr_federated_domain_generalization_f0_v1/summarize_source_conflicts.py --root <PROJECT_ROOT>
python -m scripts.srsr_fdg_f0_v1.evaluate
python analysis/srsr_federated_domain_generalization_f0_v1/analyze_local_only.py --root <PROJECT_ROOT>
python analysis/srsr_federated_domain_generalization_f0_v1/evaluate_historical_central.py --root <PROJECT_ROOT>
```

此顺序采用登记的锁外修订入口。source诊断修订证据由`results/SOURCE_DIAGNOSTIC_EXECUTION_REVISION.json`记录。LOCAL个体分析在原主评价完成后进行，保持ensemble选定轮次及九个成员，不另选最佳target成员。源文件可用和合成QA不代表这些真实分析已经完成。

主CENTRAL采用匹配SGD。历史集中AdamW SR-111另列3个secondary参照，复用各折既有认证source-selected模型，新增训练与选模均为0。其source与test统一复算须在本轮全部15个target评价后执行，采用本轮相同RMSE聚合法。主正式矩阵保持15个policy-fold单元、39个神经模型实例，历史3模型单独并列，训练预算保持原值。

## 输入与证据范围

输入沿用前100条provided records的VIQ与mask，自参考仅使用前20条。物理循环映射尚未认证。来源作为client分组，温度、材料、真实SOH与未来寿命均不进入部署模型。已有数据曝光和单种子范围见`report/PROTOCOL_ZH.md`。

公开聚合结果和source来源级梯度诊断保存在`results/`。checkpoint、逐电池标签、预测、mask与真实私人绝对路径留在私有归档。普通统计量聚合没有形成差分隐私或安全聚合保证。
