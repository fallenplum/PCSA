# P1-B4 最后一轮架构探索与冻结决策报告

## 执行状态

本轮基于 `codex/eo-ddssm-p1b4-0` 执行。覆盖审计、前置验收、12 个正式 source 训练、source 选模封存和 source-train 内部严格支持外评价均已完成。

- 正式训练单元：12/12 完成，失败 0，未启动 0
- 成功更新总数：36,100
- 目标域读取：0
- source-val 读取：0
- target checkpoint、target 标签和未来有效长度均未读取
- 评价对象：source-train 内部 eval 电池，历史研发暴露，不是盲测
- 运行设备：本机 RTX 4060。服务器 `59.174.162.173:10021` 在执行期间端口不可达，因此未使用服务器

## 覆盖统计修复

旧版 `P1B4_LONG_LIFE_COVERAGE.csv` 的分域汇总把字典键数当成电池数，造成 `train_all` 和 `source_val_exposed` 汇总异常。独立复算改为使用 `domains` 数组长度，确认原 fit/select/eval 清单合法且互斥，因此没有触发硬停机，也没有重抽划分。

| 折 | source-train | fit | select | eval | C_cut | 严格支持外起点 |
|---|---:|---:|---:|---:|---:|---:|
| ISU_ILCC | 392 | 255 | 59 | 78 | 680 | 741 |
| MATR | 427 | 278 | 64 | 85 | 911 | 972 |

修复后的覆盖表显示，内部 eval 的严格支持外电池数为 ISU_ILCC 26、MATR 24。源域内部划分由来源分层、20261129 固定随机种子和 65/15/20 比例确定。同一电池没有跨 fit、select、eval 集合。

## 前置验收

KRH-NoKnee 的 40 项模型级检查全部通过，未进行优化器更新。C0 默认构造与显式 query 模式状态完全一致。C1 只将 Query Head 的 sin 时间基函数置零。C2 的 Native SOH 变化量满足 `D_native(0)=0`，`t >= tau_r` 时解析一阶导数非正，解析导数与自动微分一致，控制器具有有效梯度路径。

参数量为 C0 101,459、C1 101,459、C2 109,974。C2 额外增加 8,515 个 KRH-NoKnee 控制器参数，不能描述为等参数对照。

KRH 的 `a0` 输入仍是训练编码空间的 anchor，只有动力学输出使用 Native SOH 关系并除以 0.2 回到编码空间。报告中的单调性检查针对解码后的 Native SOH 变化量，不把编码值直接称为 Native SOH。

## Source-select 结果

| 折 | 配置 | seed 2024 | seed 1234 |
|---|---|---:|---:|
| ISU_ILCC | B4-C0 | 2.360713 | 2.640634 |
| ISU_ILCC | B4-C1 | 2.364801 | 2.766246 |
| ISU_ILCC | B4-C2 | 2.165428 | 2.496565 |
| MATR | B4-C0 | 2.086117 | 2.373634 |
| MATR | B4-C1 | 2.227978 | 2.352874 |
| MATR | B4-C2 | 2.025040 | 1.939053 |

这些数值只用于 source 内部选模，不能代替严格支持外结果。

## 严格支持外评价

评价使用未截断的 source-train eval 标签，输入仍然只有前 100 条 VIQ。严格支持外点满足 `query_record > 740`（ISU_ILCC）或 `query_record > 971`（MATR），从而超过所有 K40、K60、K80、K100 合法训练输入的最大范围。

| 配置 | 严格支持外电池等权 MAPE | 严格支持外 MAE | 严格支持外 RMSE | 支持内 MAPE | Anchor MAE |
|---|---:|---:|---:|---:|---:|
| B4-C0 | 6.261595 | 0.054753 | 0.069070 | 2.599487 | 0.018301 |
| B4-C1 | 6.172848 | 0.054007 | 0.069596 | 2.628766 | 0.019159 |
| B4-C2 | 6.780542 | 0.059374 | 0.078788 | 2.459935 | 0.016401 |

按折平均的严格支持外 MAPE 如下。

| 折 | B4-C0 | B4-C1 | B4-C2 |
|---|---:|---:|---:|
| ISU_ILCC | 5.723507 | 5.729997 | 6.412672 |
| MATR | 6.799683 | 6.615699 | 7.148412 |

B4-C1 只在 MATR 折改善，在 ISU_ILCC 折略恶化。B4-C2 在两个折均恶化。B4-C1 的整体严格支持外下降为 0.088747 个百分点，10,000 次电池配对 bootstrap 的候选减 C0 差值为 -0.090795，95% 区间为 [-0.454956, 0.313897]。B4-C2 的差值为 +0.521319，95% 区间为 [-0.174099, 1.288273]。Bootstrap 先在同一折内对两个种子按电池求均值，再对两个折等权，电池数为 ISU_ILCC 28、MATR 24。

B4-C1 的 support-in MAPE 在两折相对 C0 的变化为 ISU_ILCC +2.86%、MATR -0.72%。Anchor MAE 的变化为 ISU_ILCC +2.60%、MATR +6.83%，因此 MATR 超过了预登记的 5% 容忍线。B4-C2 的支持内误差和 anchor MAE 多数下降，但严格支持外性能恶化，不能据此晋级。

严格支持外 Change MAE 与 Change Bias 的整体均值如下。

| 配置 | Change MAE | Change Bias |
|---|---:|---:|
| B4-C0 | 0.056354 | +0.011005 |
| B4-C1 | 0.058593 | +0.005510 |
| B4-C2 | 0.063765 | -0.009822 |

C1 减少了正向 Change Bias，但 Change MAE 增加。C2 将平均 Change Bias 推向负向，且 Change MAE 增加，说明单调动力学形式在当前外推区间产生了更大的形状误差。

## 架构裁决

预登记晋级条件要求候选在两个折的双种子平均严格支持外 MAPE 均下降，同时支持内 MAPE 和 Anchor MAE 的相对退化不超过 5%，并且支持外退化过冲风险不增加。

- **B4-C1 NoSin 不晋级**。整体点估计略好，但 ISU_ILCC 没有改善，MATR 的 Anchor MAE 退化超过 5%，因此不满足两折条件。
- **B4-C2 KRH-NoKnee 不晋级**。两个折的严格支持外 MAPE 都高于 C0，且 Change MAE 增加。即使其支持内误差较低，也不足以支持长时距生成形式。
- **唯一 Architecture Freeze 候选为原始 Route-10，也就是 B4-C0**。

本轮证据支持的范围是，NoSin 可能在 MATR 的内部严格支持外评估中提供有限的偏差修正，但跨折稳定性不足。KRH-NoKnee 的 Native SOH 单调结构满足数学验收，却没有在当前源域内部伪外推上提高性能。不能据此宣称物理状态建模已经被证实，也不能把 source-train 内部结果写成独立目标域泛化。

## 产物

- `P1B4_EXECUTION_LOCK.json`
- `P1B4_SPLIT_MANIFEST.json`
- `P1B4_PREFLIGHT.json`
- `P1B4_PREFLIGHT_SUPPORT.csv`
- `P1B4_PREFLIGHT_KRH.csv` 与 `P1B4_PREFLIGHT_KRH.json`
- `P1B4_LONG_LIFE_COVERAGE.csv`
- `P1B4_SPLIT_FEASIBILITY.csv`
- `P1B4_SOURCE_SELECTIONS_SEALED.json`
- `P1B4_INTERNAL_EVAL.csv`
- `P1B4_INTERNAL_EVAL_CELL.csv`
- `P1B4_INTERNAL_EVAL_SUMMARY.json`
- `.cache/eo_ddssm_p1b4/fits/` 下 12 个完整 selected checkpoint、resume、history 与 fit receipt

本轮至此停止，不启动新的结构搜索、target 评估或 P3。
