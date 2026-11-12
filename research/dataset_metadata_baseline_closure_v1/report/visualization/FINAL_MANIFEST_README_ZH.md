# 最终统一评分接入

`prepare_final_manifest.py`只读取JSON元数据并计算文件SHA，不解压NPZ成员。源协议封存和数值矩阵通过后，生成供原`run_visualization.py`使用的私有manifest。

## 固定矩阵

- 复用240个历史单元，包括SR-111、Mamba3-Flow、Vanilla-Mamba2-Flow、BatteryMFormer、IC2ML、MambaSL、iTransformer、RUL-Mamba各30个。
- 120个新source适配单元完整替换CPMLP、S-Mamba、PatchTST、TimeMixer++原native-budget单元，不能在两套结果中选较好者。旧120个单元连同SR参考保存于独立历史比较manifest。
- Samba只有统一FP64规则下全部30个单元完成、有限且全矩阵资格成立时进入榜单。明确数值失败时整臂排除，完整候选仍可评分360个单元。IN_PROGRESS或仅29个完成会拒绝最终组装。
- 主候选池最多13模型、390单元。强五baseline依旧由十域等权全轨迹MAPE排序选取。

旧manifest另有未完整覆盖的CPTransformer-VIQ，仅seed2024具备10个单元，seed31415与1234各缺10个单元的评价回执或预测归档，共20项历史缺失。其状态为`PENDING_MISSING_ARTIFACTS`，未注册进本轮13模型完整候选池，也不进入强五。最终manifest的`pending_artifacts=[]`描述本轮已登记候选的组装状态，历史CPTransformer缺失继续在报告和私有路径记录中保留。

## 元数据输入

`--metadata-root`指定项目结构镜像，至少包含以下相对路径。

```text
report/viq_only_10lodo_source_adaptation_v1/EXPERIMENT_LOCK.json
report/viq_only_10lodo_time_batched_v2/EXPERIMENT_LOCK.json
report/viq_only_10lodo_merged_source_adaptation_v2/EXPERIMENT_LOCK.json
results/viq_only_10lodo_merged_source_adaptation_v2/ALL_SOURCE_SELECTIONS_SEALED.json
results/<V1或TimeV2>/fits/<unit>.json
results/<V1或TimeV2>/source_replay_receipts/<unit>.json
results/<V1或TimeV2>/evaluation_receipts/<unit>.json
```

Samba可通过`--samba-public-root`独立指定，要求`EXECUTION_LOCK.json`、`ALL_SOURCE_SELECTIONS_SEALED.json`、`MERGED_TARGET_GATE_ADAPTER.json`、`MATRIX_METADATA.json`及全部source/target回执。它的原`TARGET_COMPLETE`回执保持原schema，评分入口显式核验其身份。

`--adaptation-evaluations-root`和`--samba-evaluations-root`均指向包含`<unit>/target.npz`的私有目录。历史manifest与输出manifest包含私有工件路径，应保留在E盘私有交付目录。

## 调用顺序

用以下参数调用`prepare_final_manifest.py`。

```text
--existing-manifest <已认证旧完整候选manifest>
--metadata-root <最终项目结构元数据镜像>
--adaptation-evaluations-root <120个新适配评价目录>
--samba-public-root <Samba最终公开元数据目录>
--samba-evaluations-root <Samba私有评价目录>
--samba-certificate-output <私有Samba完整矩阵数值证书JSON>
--output <私有最终manifest.json>
--historical-budget-output <私有旧预算比较manifest.json>
```

随后将最终manifest传给原`run_visualization.py`。该步骤才会读取预测、标签、mask，独立核验576电池、十折三种子、scaler与合法支持，重新确定强五并输出公开聚合与私有轨迹。

原runner自动生成域等权主结果，以及新增的`GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv/.json`。电池等权先平均同电池三个seed风险，再跨有合法支持的电池等权。`mean_cell_RMSE`与`sqrt_mean_cell_MSE`分列。`DOMAIN_VS_BATTERY_EQUAL_COMPARISON.csv`与中文敏感性报告保留两种权重下的方向差异。

向runner传入`--cell-metadata <私有CELL_METADATA_PRIVATE.json>`时，同一次运行会在`metadata_strata/`输出温度、材料与额定容量精确离散分组的风险、配对增益和改善比例。当前强五从此次统一排序读取，逐电池三seed风险先平均。n<2组抑制全部风险、增益及改善计数，仅保留支持与元信息；域内无变异标明无法区分该因素。跨域表保留来源、材料与工况的混杂声明，逐电池连接结果写入私有目录。分层表完成后自动运行独立算术与隐私QA。

## 原生预算与source修订前后对照

最终评分完成后，在任务工作目录运行以下命令。

```text
python -B visualization/compare_source_adaptation_budgets.py --old-root visualization/existing_validated --new-root visualization/final_validated --output-root visualization/source_adaptation_budget_comparison
```

该入口只读取四份已发布聚合CSV，比较CPMLP、S-Mamba、PatchTST与TimeMixer++。输出逐域逐seed、逐域三seed平均、逐seed域/电池等权、总体域等权与总体电池等权的五张匹配表，固定六窗口与MAE、RMSE、MAPE，完整保留old、new、new−old与改善方向。RMSE取原mean-cell风险，电池等权CSV明确读取`mean_cell_RMSE`，不替换为`sqrt_mean_cell_MSE`。

组键、三个种子的合法支持、各域电池数、域数与合法点数必须一致；各级聚合同时从逐域逐seed表重构，否则报错。聚合计数校验与最终数组链的电池/label/mask/scaler认证分别保留。协议共同改变若干优化设置，TimeV2还改变训练batch周期选择，前后差值的解释范围为整套已登记修订。

旧预算比较manifest仅有SR与四个旧baseline，供身份和历史记录使用。此CSV入口完成前后对照，完整强五可视化继续使用最终主manifest。

旧表自比可令`--old-root`与`--new-root`都指向`visualization/existing_validated`。输出状态为`PASS_SELF_COMPARISON_NO_NEW_RESULTS`，所有差值应为零。该验收与未来真实新结果分开保存。私有`run_final_scoring.ps1`已在最终图表QA之后接入该对照步骤。

## 验收

`test_final_manifest.py`构建390个合成元数据单元，强制禁止`numpy.load`，覆盖完整身份闭环、旧预算替换、源门禁、selected错配、Time适配器错配、Samba不完整矩阵、授权与验收区分及数值失败整臂排除。`test_battery_equal.py`核验电池权重和RMSE定义。测试不使用真实电池数据或optimizer更新。
