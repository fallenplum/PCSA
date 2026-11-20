# 可行观测缓存与 Ordinary 联合训练的匹配结果

**保留可行解选择的工程修复，轨迹预测仍以原 FlexibleQuery 为主。** 与同训练的旧软解 Ordinary 相比，修复后的 Ordinary 整轨 MAPE 增加 **0.003252** 个百分点，合法尾段增加 **0.000485** 个百分点。恢复写入支持没有带来可重复的预测增量。相对 FlexibleQuery 仍有尾段收益，大小几乎等同于旧 Ordinary，且集中在 ISU_ILCC 的 3407 种子。

## 执行与匹配

本机 RTX 4060 以 FP32 完成 **4/4** 次新增训练，合计 1,200 次 AdamW 更新、36,414 次主批电池呈现及同量辅助前缀。训练循环累计 345.51 秒，含定期源验证。旧软解 Ordinary 和原 FlexibleQuery 各复用 4 份。正式训练失败和恢复均为 0，电极观测器新增拟合为 0。全部四份新 checkpoint 经源选、封存后统一评价 12 个单元。

两组 Ordinary 均使用原认证 PM16 selected 跨记录初始化和同一确定性重建头，58,856 参数联合训练，局部前端 25,012 参数沿用原冻结设置。四份重建初值散列与独立重建一致。历史实验保留了代码、初始化协议和前端证据，未保存独立初值权重归档。零投影时，各截止点用软解或可行缓存的初始输出逐位一致，真实源样本的投影梯度非零。两轮复用同一训练代码、确定性批次生成与监督分母。源点加权 MAPE 在 100、200、300 步比较，新旧四份都选中相同更新步，依次为 300、200、100、300。评分代码另行登记并绑定训练锁，登记时新目标预测尚未生成。 [协议](PROTOCOL_ZH.md) · [实际初值验收](LIVE_SOURCE_ACCEPTANCE.json) · [训练执行锁](SOURCE_EXECUTION_LOCK.json) · [评分登记](SCORING_LOCK.json)

使用原 245 块电池、原合法标签掩码、原 128 查询与六窗口。目标逐数组复算的最大误差为 0，旧两臂 48 条逐域逐种子窗口记录复现，12 份源验证复算的最大 MAPE 差为 1.78 × 10⁻¹⁵ 个百分点。 [执行记录](SOURCE_EXECUTION_AUDIT.json) · [目标缓存复用回执](TARGET_CACHE_REUSE.json) · [独立评分回执](../../results/electrode_feasible_joint_v1/SCORING_RECEIPT.json)

## 整轨和尾段

先对同电池的两种子风险取均值，再平均各域电池，最后两域等权。全轨迹有 245 块和 205,872 个合法点。尾段为提供记录 1001–5000，有 61 块和 60,654 个点，其中 ISU_ILCC 46 块，MATR 15 块。MAE、RMSE 用原生 SOH 比例单位。

| 模型 | 整轨 MAPE | 近端 MAPE | 尾段 MAPE | 整轨 MAE | 整轨 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FlexibleQuery | **9.530407%** | **8.615831%** | 10.088525% | **0.0863831** | **0.0903017** |
| OrdinarySoft | 9.634877% | 8.674334% | **9.817886%** | 0.0873216 | 0.0912484 |
| OrdinaryFeasible | 9.638129% | 8.675496% | 9.818371% | 0.0873500 | 0.0912791 |

| 域／种子 | FlexibleQuery 整轨 | OrdinarySoft 整轨 | OrdinaryFeasible 整轨 | FlexibleQuery 尾段 | OrdinarySoft 尾段 | OrdinaryFeasible 尾段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ISU_ILCC／2024 | 7.465261% | 7.541013% | 7.544177% | 6.429790% | 6.430126% | 6.429678% |
| ISU_ILCC／3407 | 7.280307% | 6.854735% | 6.857360% | 7.608784% | 6.333349% | 6.335987% |
| MATR／2024 | 11.688740% | 11.685842% | 11.685855% | 15.425629% | 15.354883% | 15.355352% |
| MATR／3407 | 11.687322% | 12.457919% | 12.465125% | 10.889897% | 11.153186% | 11.152466% |

四个域种子组合的修复版整轨 MAPE 均比旧 Ordinary 略高。整轨配对 90/245 块改善，分域为 43/142 与 47/103。尾段有 34/61 块改善，修复版等域 MAPE、MAE 略高，RMSE 略低，结论量级很小。在同一 61 块近尾均有支持的电池上，23 块两端同时改善，20 块方向相反。 [六窗口](../../results/electrode_feasible_joint_v1/EQUAL_DOMAIN_METRICS.csv) · [逐域逐种子](../../results/electrode_feasible_joint_v1/DOMAIN_SEED_METRICS.csv) · [逐电池改善汇总](../../results/electrode_feasible_joint_v1/CANDIDATE_COMPARISONS.csv) · [同电池近尾](../../results/electrode_feasible_joint_v1/SAME_CELL_NEAR_TAIL.csv)

相对 FlexibleQuery，修复版的整轨 ISU_ILCC 降低 0.172015 个百分点、MATR 增加 0.387459 个百分点，两域等权增加 0.107722 个百分点，仅 70/245 块改善。尾段等域降低 0.270154 个百分点，ISU_ILCC 降低 0.636454、MATR 增加 0.096146 个百分点。ISU_ILCC 的 3407 种子尾段降低 1.272797 个百分点，2024 降低 0.000112 个百分点。两组 Ordinary 保留的是同一历史局部信号。ISU_ILCC 尾段有实测起点的 44 块中，FlexibleQuery、旧 Ordinary、修复版去锚变化 MAE 分别为 0.069006、0.059534、0.059530 SOH。没有证据把已有尾段收益归因于本次覆盖修复。 [起点与去锚变化](../../results/electrode_feasible_joint_v1/ANCHOR_AND_CHANGE_DOMAIN.csv)

## 新覆盖电池与研究决定

第 20 条参考后可写入覆盖在 ISU_ILCC 从 138/142 增至 142/142，MATR 从 2/103 增至 103/103。配对评分对所有模型固定同一组电池和未来标签支持。

| 新获写入支持的域 | 电池 | 修复版整轨相对旧 Ordinary 增加的 MAPE 百分点 | 改善电池 |
| --- | ---: | ---: | ---: |
| ISU_ILCC | 4 | 0.02610 | 0/4 |
| MATR | 101 | 0.00399 | 45/101 |

两域恢复组极不平衡，分域报告。MATR 的 101 块配对比较中，修复版相对 FlexibleQuery 的整轨 MAPE 仍高 0.39380 个百分点，仅 6 块改善。此前报告显示两个域恢复记录留点 RMSE 中位数分别为 121.02 和 114.63 mV。覆盖恢复、曲线拟合质量与预测贡献应分别解释。 [写入支持](../../results/electrode_feasible_joint_v1/WRITE_SUPPORT_COVERAGE.csv) · [同支持误差](../../results/electrode_feasible_joint_v1/WRITE_SUPPORT_COMPARISONS.csv) · [上一轮观测器审计](../electrode_feasible_update_v1/REPORT_ZH.md)

旧普通更新与可行解普通更新的训练方式直接匹配，这是本轮最清晰的比较。补齐该比较后，修复缓存的预测增量仍缺少证据，结果限于已有曝光的两域、两个种子和 300 步协议。修复同时影响候选选择与有效坐标，不能将差值解释为覆盖量的单独预测效应。工程修复保留为观测器选解的正确性改进，当前 Ordinary 结果归档为匹配负例。
