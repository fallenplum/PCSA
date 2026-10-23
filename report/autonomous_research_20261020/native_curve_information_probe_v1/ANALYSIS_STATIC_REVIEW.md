# 纯指标聚合与资格门：独立静态复核

状态：**静态范围内未发现预注册数值门和配对口径的实现冲突；本复核未执行代码或测试，未读取真实数据、标签、预测或权重，未执行 Git。** 根执行者已另行报告新文件 11 个合成测试通过；该测试结果不是本复核自行运行或重新验证的结果。

## 范围与来源身份

逐段阅读新分析模块、新测试、预注册，并核对继承模块中的 `TASKS`、`WINDOWS`、`METRICS` 和 `relative_gain`。只读取源码、协议文本和文件 SHA，不导入或运行这些模块。

| 文件 | SHA256 |
| --- | --- |
| `scripts/autonomous_research_20261020/native_curve_probe_analysis.py` | `822b2b5cd589f882db7572ddcd86b40890883ada20335c0f1f5e0f20f1df8040` |
| `tests/test_native_curve_probe_analysis.py` | `a3200ca81b7976d2e34172084740f7b4ec774acf66186f331740d68e838ddca7` |
| `report/autonomous_research_20261020/native_curve_information_probe_v1/FORMAL_PROTOCOL.md` | `32aafe229ffc43f0db29ffeafe3830dc0c3da44a1c209005f9d44747738819fa` |
| `scripts/autonomous_research_20261020/reference_transfer_analysis.py` | `daddb7df1bc1062b6b2ee0aec2ad328631e6e1e70deb81b48ed38e84da4d73b4` |

## 与预注册的对齐

| 合同 | 静态实现结论 |
| --- | --- |
| 唯一主候选 F，分别对 H_STRONG/Z/C | `CONTROLS` 和三个 control 的循环一致；H、Ridge只作背景和额外配对报告。没有把 C/Z 替换为晋级候选。 |
| full MAE 各相对改善至少 2% | 使用 `(control-F)/control >= .02`。继承函数将 0/0 记零收益，control 为零且 F 正值不产生可通过的收益。 |
| 至少 7 个域、3 个任务同时有利 | 每个域/任务内必须对三个 control 全部严格小于，再分别计数；相等不计有利。域汇总按该域实际出现的任务合并，没有把重复任务当额外独特域。 |
| 至少 55% 的任务/fold 宏配对改善率 | `battery_pair` 对同 fold、同电池先平均同组 seed MAE，再取 F 严格优于 control 的指示量；fold 内等电池、任务内等 fold、四任务等权。 |
| 宏比例与原始出现比例分开 | 返回 `macro_fraction`、改善/支持的 task-fold 出现次数和 `raw_appearance_fraction`。重复任务中的同一电池仍是重复出现，未称独立样本。 |
| near MAE 恶化不超过 2% | `relative_gain >= -.02`，分别对三个 control；没有另加必须优于 Ridge 的条件。 |
| full RMSE 不恶化 | F 与各 control 比较 `<=`；该 RMSE 是逐电池 RMSE 的层级宏均值，不能改称宏 MSE 开根号。 |
| 双 seed 不准用均值掩盖单 seed 失败 | `summarize` 先生成双 seed 结果，另分别构造两个单 seed Audit，要求两者各自全部数值门 PASS，最后与合并门联合判定。 |
| full/near 每 fold 必要支持 | 全组、全 seed 逐电池/窗口 support counts 配对相等；额外要求 F 的 full/near 每 fold 宏 MAE 非空。由于前述 count 配对，该检查并未仅允许其它组或另一 seed 缺支持。 |
| 原指标和窗口 | 保留 MAPE、MAE、RMSE、bias、MSE、level/residual/cross、负预测比例；窗口来自原定义，τ 为 `99+τ` 的单记录位置。 |
| 各窗口、域、任务及支持报告 | `support_summary` 仅读取每 fold 一份已配对 support，分别返回 supported folds、独特电池数、task-fold 电池出现次数和跨 task-fold 点出现次数，不重复 seed；`domains_windows`/`tasks_windows` 对全部窗口同时返回所有指标与支持。 |

输入检查还覆盖 32 fold、四任务各八个不同域、十个独特域、固定组/seed 记录集合、同电池窗口齐全、身份/域不一致、支持数量、有效指标有限及非负风险。`fold.roles.held`/`role_counts` 若提供，会与实际表中身份集合/数量核对。种子只能是 42、3407 或两者的固定组合。

新测试的静态覆盖包括阳性人工表、近端恶化、不能只胜旧 H 而输 C、坏 seed 不被均值隐藏、宏比例不等于 raw 出现比例，以及六种非法表拒绝，共 11 个参数化测试实例。阳性表还断言独特电池 10 与重复出现 32 分开、点出现次数、tau400 无支持以及域 near 风险。未看到对每个门限的所有边界值、零 control 和每个 RMSE/域/任务失败分支分别设独立测试；这属于覆盖的明确限度，不据此增加科学阈值或新实验臂。

## 必须由后续 finalizer 完成的验收

**该模块只是一道纯 metric gate，不能替代 source 执行屏障、锁身份与逐点标签/mask 一致性。** 当前实现保证表内 cell/window 支持数量及配对集合一致，不证明相同数量来自相同位置、相同 target 值或相同 mask。它也不复算点级误差和 level/residual/cross 公式，不检验恢复、初始化、真实旧 H 权重、训练次数、目标读取时序或已发布 source 屏障。错误或不相容的逐点风险若已被写成有限且同 count 的汇总表，纯聚合本身无法辨认。

因此 finalizer 仍须独立绑定本阶段执行锁、固定 fold 清单和角色，核验实际完成/恢复/屏障后，统一复算同一电池的 target/mask 逐值支持及各指标；必须把工程验收与本数值门联合判定。32 fold/十域的结构计数不等于实际锁定 fold 身份已认证。

本轮静态复核最初指出的窗口支持/独特电池数和任务/域 near 表缺项，已由根补入上述 `support_summary`、`domains_windows`、`tasks_windows`；本报告只读重看了相应改段及新增断言，未重新执行测试。报告应使用这些输出而非把原始出现次数充当独特电池数；`point_occurrences_across_task_folds` 是相关 task-fold 的点出现次数，仍不是去重后的物理观测数。

优势是数值门、严格配对和种子检查与数据读取彻底分离，便于独立复算；风险是若调用方把 metric PASS 当作完整执行 PASS，会掩盖支持位置或执行身份错误。对所读源码的数值门对齐判断置信度为高；对尚未核验的完整执行/评分链不作通过结论。该静态复核不证明真实 RAW 有增量、物理状态可辨识或模型已达到论文要求。
