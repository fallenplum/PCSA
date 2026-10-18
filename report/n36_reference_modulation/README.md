# 早期参考条件化差分调制：完成，候选不晋级

日期：2026-10-19。分支：`codex/n36-reference-conditioned-modulation`。状态：`COMPLETE_STOP_NO_PROMOTION`。

**归因边界补充：**本轮尚未区分参考摘要在给定SOH后的额外信息、域差异线索和调制对原差分表示的扰动；本轮未开展参考错配诊断，上一轮delta错配不能替代。详见[归因边界补充](ATTRIBUTION_BOUNDARY_ADDENDUM.md)。

**32次正式训练、32次inner评估全部完成；当前结果不支持推荐的乘性参考交互。** A/B/C/D等四域、等两种子的全轨迹MAPE分别为2.806249%、2.784341%、3.275912%、3.296739%。D比A恶化0.490490个百分点；关键同输入、同参数、同初值比较D/C也未形成稳定收益：seed42收益-0.164504pp，seed3407为+0.122851pp，均值-0.020827pp。

D/A只有127/415块电池在先平均两种子配对差后改善；D/C为161/415。D/A两种子平均的MATR和Stanford水平MSE、残余MSE均恶化，不能写为成功补回绝对水平。也不能写所有电池、种子或时距都恶化：Tongji的D/A两个种子有利；MATR/seed3407的D/A总MSE有利而MAPE仍较差；两域的长记录窗口还有局部有利结果。完整反例和支持见结果表及独立复核。

B/A的总体MAPE收益仅0.021907pp，种子方向相反，且RMSE、τ400方向不利。本轮不晋级B，也不把微小总体收益解释为稳定的SOH条件化机制。

## 实际执行与中断记录

| 项目 | 数量 |
|---|---:|
| 正式fit完成 / 失败 / 未启动 | 32 / 0 / 0 |
| 正式fit尝试 | 32，每单元1次 |
| inner完成 / outer评估 | 32 / 0 |
| 成功优化更新 / step尝试 | 14682 / 14684 |
| AMP跳步 / 丢弃或重放尝试 | 2 / 0 |
| 真实数据调试更新 / 人工张量更新 | 0 / 3 |

一次启动前检查因新缓存日志未被Git忽略而停止，当时尚未启动任何fit；仅补充`.gitignore`，提交`945ea170`早于首个正式source结果。未修改冻结模型或数据合同。原始日志留本地。

第18个source单元完成后，原PCSA分支推送返回128，控制器停止。捕获日志未保留该次Git的具体stderr，不能确定具体网络或认证原因。同一地址重试成功，未换账户或路径。中断状态提交`d8496be1`、恢复状态提交`18b3c201`仅修改RUN_STATUS；恢复时只核验并跳过完成收据。账本证明没有重复fit或优化重放。该事件是发布中断，不计为模型训练失败；两种失败明确分开。

32个source选模屏障提交为`08947ea8da80e7050df5e59cc2028cb40cf11188`；提交树没有inner收据，随后才统一评估inner。首批完整结果提交`725326fa0c76f2692f37ebe34d2a85b9278760a4`。追加工程审计和独立复核保存在同一分支。

## 模块确有学习，但不支持当前结构收益

A的8个新训练选中状态哈希及source-validation MAPE全部精确复现旧R3。B/C/D各新增4040个参数；C/D初值与输入严格匹配。

24个B/C/D中，144个新增参数tensor均有限且相对初值改变；24个回投影从零变为非零。条件MLP与降维投影在第一个epoch第二个batch已出现有限正梯度。B参考45列的AdamW一、二阶矩均为零，后8个SOH列非零；参考列的微小参数变化只按权重衰减解释。负结果不能归咎于整个新增模块一直处于零状态，但这不能证明学到了有用参考信息，或没有扰动原差分表示。

优势是本轮直接实施了同输入、同初值的加/乘比较，完整保存了负结果、逐电池支持及训练身份。局限是B有效容量不完全匹配，当前45维参考摘要、rank8及优化条件只覆盖一个具体结构；不能据此断言早期参考无信息或所有乘性交互都无效。重复开发域和旧加工L的上游血缘风险仍存在，共同风险不假定抵消。

数字与执行核验置信度高；真实前缀部署、电化学因果和跨数据合同泛化未建立。本轮停止，不启动额外种子、修复数据、放大网络、outer或严格前缀第二阶段。

## 交付入口

- [完整中文结果报告](RESULTS_REPORT.md)
- [独立执行及结果复核](INDEPENDENT_REVIEW.md)
- [冻结实验协议](EXPERIMENT_PROTOCOL.md)
- [独立指标复算与支持核验](../../results/n36_reference_modulation/RECOMPUTATION.json)
- [最终交付核验与文件哈希](../../results/n36_reference_modulation/DELIVERY_RECEIPT.json)
- [条件参数学习审计](../../results/n36_reference_modulation/CONDITION_PARAMETER_LEARNING_AUDIT.json)
- [A重训与旧R3的身份匹配](../../results/n36_reference_modulation/BASELINE_A_RETRAIN_PARITY.json)
- [四臂域×种子结果](../../results/n36_reference_modulation/ARM_DOMAIN_SEED_METRICS.csv)
- [五项比较](../../results/n36_reference_modulation/FIVE_COMPARISONS_OVERALL.json)

完整checkpoint、逐电池预测/标签/mask、训练历史、原scaler及条件scaler均保存在本地忽略目录`.cache/n36_reference_modulation/`。远端只保存代码、协议、哈希、聚合结果与脱敏记录。
