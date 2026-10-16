# 投稿主张与已提交证据矩阵

**当前能支持的最强主张是：N30在其锁定的H0、K=100、十域三种子协议中，已完成并报告了确定性末点锚定相对绝对坐标的匹配收益。现有证据尚不足以建立超出既有锚定技巧的独立可发表贡献，也不支持把legacy Full的整体收益归因于状态调制。** raw-only与工况门槛均保持各自停止决定。

本文件为v2；[修订记录](REVISION_LOG_ZH.md)保留v1原件。复核固定提交中的报告与源码，并仅新增无原始数据的合成数组合同测试，未读取原始记录、逐电池指标或预测数组，未导入模型、加载权重、重算电池数据统计、p值或CI。合成测试不属于预测实验，也不认证历史执行身份。所有数值照录已提交材料，旧报告原样保留。报告宣称的完成/审计状态与代码中可见的执行路径分开记录，不把本轮只读核对说成重新验证了所有训练工件。

## 固定版本与术语

- **M**：main固定提交 `0d7ced3792f555cec10cda69c512bce9ad008246`。
- **R**：本轮已核验研究分支提交 `cdc1ac55c24130ebe00010accba214e34f58ea0b`。工况审计发布仅新增24个文件，102,796字节；正文/blob、24个提交父链、最终HEAD、目录tree及其它8个分支保持均已核验。
- **legacy Full / A0-PM / Final**：旧PCSA论文协议的三个不同系统；Final包含后续correction，不能与Full混名。
- **N30**：同H0的ABS_DIRECT与ANCHOR_DIRECT比较；`q`是未来query，`H`是历史表征，锚点为同记录`soh_input[99]`的encoded-SOH。
- **raw-only**：另立的`X_r=Q_r/Q_100`、`Y=Q_200/Q_100`开发任务；`Q_r`是提供PKL本条记录的有限正max discharge Ah。它不是N30的SOH目标。
- **域/来源**：当前数据集身份；记录级去重不等于物理独立电芯认证。**pp**在旧表表示MAPE百分点，在raw-only MAE表表示容量比百分点，不能互换。

任务统一采用谨慎表述：**前100条保留观测→可用处理后SOH目标**。这是数据产品和记录坐标层面的描述，不认证旧canonical索引与当前raw的物理循环逐条对应。`mask endpoint`是支持边界，不能仅凭`eol`字段名认定EOL事件。标量寿命标签审计不能直接替代trajectory目标审计。[S12–S13]

## 主张矩阵

| 层级与待审主张 | 支持证据 | 本轮判定 | 限制 | 不能声称 |
|---|---|---|---|---|
| legacy Full的系统级结果优于A0-PM | S01照录K=100：A0-PM 4.993146%、Full 3.672834%；Final为3.614087% | 支持该旧协议中的系统级比较 | 这是不同系统的总效果；固定K指标来自封存float16导出的离线重建，原报告记载精度核对 | 不能把Full−A0全部归因于state、FiLM或某个单模块；不能混用Final与Full |
| 状态摘要/调制机制已由Full−A0成立 | S02：seed2024、NoPattern矩阵中NP-NoState 3.598635，NP-ModOnly 4.130553，NP-SummaryOnly 3.771392，NP-Both 3.774217 | 不支持该正向机制主张 | S03固定`dual_coordinate`和`last_soh`；NoState只关闭专门state summary/modulation，仍可能获得SOH信息及锚定。六变体均关闭pattern，且只有一个seed | 不能称状态调制必要、统一优于无状态；也不能反向证明所有状态信息或完整Full在任何配置下均无效 |
| 调制算子本身是一种新的通用机制 | S04的`DegradationConditionedBlock`采用`h*(1+0.5*tanh(scale))+shift` | 算子属于已有条件仿射调制范畴 | 专门的状态构造、位置或尺度约束可能不同，仍需隔离其额外贡献 | 不能把通用缩放/平移首次化，不能把电池命名替代FiLM对照 |
| 旧bootstrap区间表示未知域泛化不确定性 | S05逐次遍历固定groups，只对各域电池重采样；S06调用该函数 | 不支持 | 这是条件于现有域集合的域内电池采样区间；seed先均值化也不等于重新抽样初始化 | 不能把窄CI解释为未知域保证；不能与N30的域重采样CI混成同一统计量 |
| N30绝对→锚定坐标尚未测，需作为全新外层实验 | S07–S09：已完成60/60 fits，十域、seeds 42/2024/3407，30配对；参数均807,652 | 已完成，不是缺失实验 | 报告记载初始state hash与共同epoch前缀的训练顺序hash匹配；early stopping终止epoch可不同 | 不得重复包装成未测试的新外层或新增贡献 |
| N30锚定在其协议内改善平均MAPE | S07：ABS 3.529104%、ANCHOR 2.763750%；报告增益0.765353 pp，9/10域正向，域重采样95% CI [0.334245,1.220121] pp | 支持有边界的经验性坐标收益 | SNL恶化0.627585 pp。增益照录原报告，未用四舍五入显示值重算。CI重采样的是已观察十域上的配对域增益，不是未见域或初始化总体保证 | 不能称所有域改善、真实退化机理成立、优于NLinear/RevIN或跨协议所有基线 |
| N30只是在测试时给ABS预测加常数 | S08训练行220–225和评价行118–123均加入锚点；S10读取同记录可见前缀第100位置 | 不成立；它是训练与评价共同采用的输出坐标 | 没有增加该锁定H0的输入信息或参数；优化/归纳偏置解释仍属于待验证解释 | 不能把后处理加常数等同已完成N30；不能将经验收益自动解释为新物理状态识别 |
| N30的target-fold从未训练/选模 | S08源train拟合统计、源val选checkpoint，再构造target test；S09为锁定政策；S07声明单次访问 | 支持代码政策与已提交报告的当轮声明 | 本轮不重新验证实际数据、日志或物理同体；后来开发已曝光的记录不能再次称独立未触碰确认集 | 不据当前审计认定历史泄漏，也不把旧外层当未来新确认数据 |
| 当前基线仍只有78/90或服务器未完成 | S11a本地Li-LODO已90/90；BatteryMFormer 4.852440%。S11b服务器108/108，pending/running/failures均为0 | 早期未完成叙述已过期 | 两报告属于各自矩阵；本地报告的cross-chemistry范围限制不否定服务器自己的108完成。服务器末段78/90是本地旧阶段叙述 | 不得沿用过期未完成状态，也不能合并成与N30同协议排名 |
| 原CPTransformer−Full或独立CP-FM/PCSA隔离了结构收益 | S11c说明原CP与Full输入差异；S19核实独立比较seed42的24/24已完成，paper_multiseed_complete=false | 不能作单因素结构因果归因；纠正v1的完成度未知 | 72是三seed计划。FM预算250 epochs/patience50/lr0.00005；PCSA预算40/patience15/lr0.0005，且架构/预训练存在差异 | 不能写成72/72完成、未运行或与N30同协议；不能忽略输入、训练预算及预训练混杂 |
| 数据产品通道可用即完整原始实测已认证 | S13十个固定首样本raw记录合同PASS，完整来源/物理同体/严格processed前缀认证UNKNOWN | 只支持记录级操作可用性 | 单样本/域不代表整域；当前RWTH代码存在潜在跨cutoff锚点解释，历史producer未绑定 | 不认证仪器链或历史canonical；不能据此宣布历史N30/N46泄漏 |
| raw-only证明近前缀歧义或稳健趋势优势 | S14–S15：87固定实体、85可用，near 36不复用对中0对`abs(deltaY)>0.04`；等域MAE linear 0.022037 vs persistence 0.024506，RMSE 0.027567 vs 0.026891 | 歧义假设为NO_SUPPORT_FOR_PROPOSED_AMBIGUITY；执行有效性GO；候选停止 | 固定阈值、固定第200记录、已曝光开发集合；MAE/RMSE方向不一致 | 不能把一般INCONCLUSIVE包装成方向成功、不能称linear稳健优于persistence，不能与旧SOH-MAPE混排 |
| 工况回转门槛的0事件否证容量回转 | S16：4来源35实体1400窗口无符合稳定A→B；6来源52实体阶段UNKNOWN；0个ABC | NO_GO_EVENT_COVERAGE，停止候选；未检验容量回转假设 | 没有计算容量位移/回转；未知域不能被当作已观测的无变化，温度/rest边界保留 | 不能否证容量回转、声称可逆/不可逆或工况/持续退化因果分解已识别 |

## v2补充的既有对照与合同边界

| 层级与待审主张 | 支持证据 | 本轮判定 | 限制 | 不能声称 |
|---|---|---|---|---|
| N24已经否定完整NLinear/RevIN或正确逐通道归一化 | S17报告12个新W1、12个复用H0，四fold、三seed；源码`raw[valid,:3,:].mean(axis=(0,1),keepdims=True)` | 只停止该已报告的50/50变换，不能扩大否定 | raw为[cycles,channels,positions]时得到[1,1,positions]，混合循环及异单位V/I/Q，非[1,3,1]逐通道前缀均值；四fold均值和三seed均值均恶化 | 不称完整NLinear/RevIN已比较或正确归一化普遍失败；本轮未独立认证历史运行代码身份 |
| TH1仍未做跨骨干坐标对照 | S18报告与完成清单为168/168=7骨干×2坐标×4fold×3seed，决策TH1_MODERATE_GENERALITY | 已有开发阶段对照；DLinear不是NLinear | 7骨干中不含未运行Mamba2；不是独立外层确认，也不是完整NLinear/RevIN控制 | 不当作缺失实验、不补跑第8骨干、不用更多fits制造add-last新颖性 |
| TH1的CP-FM已证明两组使用真实CE/EE | S18报告/注释称SOH/CE/EE；实际路径TH1→T1 CoordinateDataset→N1A V4，cf=False将physical[:,1:]置零 | 当前路径两坐标信息一致，CE/EE未作为数值特征使用；文档与代码不一致 | 抽查CP-FM的HUST seed42 ABS/ANCHOR清单均provenance_reconciled_after_training=true；本轮不遍历所有历史清单 | 不认证历史加载器已独立核验，不由当前代码推定所有历史实际输入或认定泄漏 |
| 简单SOH-only锚定模型完全缺失 | S20的N43四个source-internal任务K100：Ridge 2.8552%、小MLP 2.9514%、既有SADT 3.1814% | 已有强对照，应保留其不利于复杂模型的结果 | Ridge确定性，MLP为三seed均值；目标减末SOH并在输出加回，按query支持与源val选择；这四任务不是N30十域外层 | 不与N30 2.763750%跨协议排名，也不从有限表示负结果推断原始曲线无信息 |
| 合成合同PASS证明预测改善 | S21为14项合成数组测试，含N24跨通道耦合、SOH-only单位隔离及TH1 V4屏蔽 | 只验证数学轴/单位与当前代码语义 | 不导入旧runner，不读真实数据，不拟合，未修改N24；逐通道参照和SOH居中均未用于预测 | 不声称新准确率、正确归一化已完成实证或历史执行身份已认证 |

## 证据索引

以下均为已提交报告/源码的版本索引，不是输入文件指纹清单；不包含逐电池身份。

| 编号 | 固定来源与定位 |
|---|---|
| S01 | M：[LI_LODO_PAPER_K100_REPORT.md](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/report/LI_LODO_PAPER_K100_REPORT.md)，主表、Scope and precision |
| S02 | M：[PCSA_CORE_MECHANISM_V1_K100_REPORT.md](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/report/PCSA_CORE_MECHANISM_V1_K100_REPORT.md)，Protocol、K=100表、Interpretation boundaries |
| S03 | M：[pcsa_core_mechanism_audit_v1.json](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/configs/pcsa_core_mechanism_audit_v1.json)，固定anchor、六变体开关 |
| S04 | M：[model.py](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/src/models/moirai_battery_adapter/model.py#L264-L336)，条件调制；同文件13–56行为11D状态构造 |
| S05 | M：[metrics.py](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/src/paper_bdtf/metrics.py#L16-L34)，实际重采样轴 |
| S06 | M：[finalize_li_lodo.py](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/scripts/finalize_li_lodo.py#L175-L184)，第19行导入；175–184和325–347行调用 |
| S07 | R：[N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/reports/N30_OUTER_ANCHOR_CONFIRMATION_REPORT.md)，60fits、主表、逐域负例与匹配边界 |
| S08 | R：[run_n30_outer_anchor_confirmation.py](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n30_outer_anchor_confirmation.py)，95–108构造、118–123评价、159–267训练/选模/test、282–326域重采样 |
| S09 | R：[N30_OUTER_ANCHOR_CONFIRMATION_LOCK.json](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/configs/N30_OUTER_ANCHOR_CONFIRMATION_LOCK.json)，K、输入、optimizer、匹配与访问政策 |
| S10 | R：[CoordinateDataset](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_t1_target_coordinate_matched.py#L135-L151)；[N13继承](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n13_trend_conditioned_correction.py#L147-L148)；[H0构造](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n7_pretraining_audit.py#L94-L105) |
| S11a | M：[SELECTED_BASELINES_LOCAL_90_REPORT.md](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/reports/SELECTED_BASELINES_LOCAL_90_REPORT.md)，90/90及K=100表 |
| S11b | M：[SERVER_REFERENCE_BASELINES_108_FINAL_REPORT.md](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/report/SERVER_REFERENCE_BASELINES_108_FINAL_REPORT.md)，Completion audit、K=100与all-context区分 |
| S11c | M：[CPTRANSFORMER_PCSA_COMPARISON_PROTOCOL.md](https://github.com/fallenplum/PCSA/blob/0d7ced3792f555cec10cda69c512bce9ad008246/report/CPTRANSFORMER_PCSA_COMPARISON_PROTOCOL.md)，输入公平性、72-cell协议及预训练混杂 |
| S12 | R：[trajectory_support审计](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/audits/trajectory_support_20261016_190904Z/REPORT_ZH.md)，目标坐标、mask支持与EOL边界 |
| S13 | R：[observation_feasibility审计](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/audits/observation_feasibility_20261016_194538Z/REPORT_ZH.md)，当前raw合同/完整来源UNKNOWN及当前代码解释 |
| S14 | R：[raw-only先导报告](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/rounds/raw_only_pilot_20261016_202007Z/REPORT_ZH.md) |
| S15 | R：[raw-only研究决定附录](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/rounds/raw_only_pilot_20261016_202007Z/RESEARCH_DECISION_ADDENDUM_ZH.md) |
| S16 | R：[工况报告](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/rounds/condition_recurrence_gate_20261016_204317Z/REPORT_ZH.md)与[停止决定](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/research/life_stage1_20261016/rounds/condition_recurrence_gate_20261016_204317Z/STOP_DECISION_ZH.md) |

| S17 | R：[N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_REPORT.md](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/reports/N24_PREFIX_ADAPTIVE_CURVE_NORMALIZATION_REPORT.md)；[N24当前变换](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n24_prefix_adaptive_curve_normalization.py#L62-L80)。24结果行中只有12个新fit；均值负结果照录，不重算 |
| S18 | R：[TH1_CROSS_BACKBONE_ANCHOR_REPORT.md](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/report/TH1_CROSS_BACKBONE_ANCHOR_REPORT.md)、[168格完成清单](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/results/th1_cross_backbone_anchor/execution_manifest.json)、[既有审计](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/results/th1_cross_backbone_anchor/audit/TH1_CROSS_BACKBONE_ANCHOR_AUDIT.json)；[TH1加载器与CP接口](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_th1_cross_backbone_anchor.py#L176-L195)→[T1继承](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_t1_target_coordinate_matched.py#L135-L148)→[V4合同](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n1a_input_attribution.py#L69-L107)；抽查[ABS清单](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/results/th1_cross_backbone_anchor/CPTransformer/ABS/HUST/seed42/run_manifest.json)与[ANCHOR清单](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/results/th1_cross_backbone_anchor/CPTransformer/ANCHOR/HUST/seed42/run_manifest.json)的训练后来源补齐标志 |
| S19 | R：[独立CP状态](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/results/CPTRANSFORMER_PCSA_COMPARISON_STATUS.json)及[独立CP训练预算](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/configs/cptransformer_pcsa_comparison.json)；24/24 seed42 screening，三seed未完成 |
| S20 | R：[N43_MAIN_REPORT.md](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/report/n43/N43_MAIN_REPORT.md)、[SOH-only与锚定/还原](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/n43_common.py#L102-L163)、[简单模型与选择](https://github.com/fallenplum/PCSA/blob/cdc1ac55c24130ebe00010accba214e34f58ea0b/scripts/run_n43_simple_models.py#L7-L38)。数值直接照录报告，不读取逐电池结果 |
| S21 | 本包：[合成合同源码](synthetic_contracts.py)、[14项测试](test_synthetic_contracts.py)、[结果](TEST_RESULTS.json)；均为虚构数组，无电池身份或输入文件指纹 |

旧报告中“物理cycle”“直到EOL”“所有基线待回传”等措辞在此作为历史记录保留，不沿用为当前主张。S12的576条曝光开发联合体支持统计不能在缺少对应关系时直接移作N30每个目标子集的新计数。本轮没有重做这些统计。
