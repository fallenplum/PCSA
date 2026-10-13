# N36 Observable Change × Battery Context审计

## 1. 任务、假设与父协议

**INCONCLUSIVE_OR_BLOCKED**。P1稳定门禁未过；A2虽优于SOH-only，但基线最坏域门槛失败且缺少完整同构特异性对照；joint不优于错配delta。未开放多种子/解耦确认。

父N35实际远端HEAD：fe3e47e41f19afd399f8d975067fefe688de133f。N35扩展确认仅+0.014814pp且种子/最坏域门禁失败，因此本轮不换history Transformer或decoder；只辨别操作性delta/context条件信息。所有门槛与source/probe/forecaster代码在1fb2466653112ea193ac2e3deb8e1827d24a5faf先提交，后拟合。此为已反复暴露的source-internal development；正式outer/test不用于训练、选择或报告。

## 2. 数据合同

K100，规范float16 V/I/Q/normalized sampling coordinate，SOH1:100。第100圈anchor是index99；第101圈标签index100。真实SOH=.8+.2encoded。固定5000cycle物理query、128输出、4层history Transformer、masked mean和原direct anchored head。source-train标准化；仅source-validation选best，inner最终单次预测评分。规范NPZ内存读取在pruning之前，未声称OS从未读取outer字节。

reference为前五个固定历史slot的masked25/75percentile winsorized mean；delta为本电池各圈相对此reference的变化；context是此reference的绝对曲线。公共SOH输入所有cells一致，CE/EE在旧N1A-V4已归零，未另提供候选。fourth channel并非SOC，不以normalized曲线做ICA。

## 3. P0合同、测试与可辨识性

拟合前P0的10项pytest通过，交付阶段另有4项配对与工件测试，最终14项均通过（results/n36/FINAL_PYTEST.txt）。真实source未来SOH/EOL改变和outer标签pruning不改变推理信息，100/101边界、trueτ decode、mask、distinct-domain split derangement、batch/seed/order稳定等测试实际执行。所有16cells共有history/head初始SHA一致，active touched numel666848–690784，差异小于5%。同构delta/context干预参数完全相同。P0检查48task-domain行与144channel量化行；finite/mask/符号/跨圈描述符已存机器工件。物理axis、phase、单位不可验证，ICA阻塞；物理同胞identity仍未验证，禁止独立外部证据宣称。

## 4. P1条件预测信号

Q0–Q7，两固定CPU estimator×4τ×3source-domain folds×4source task，真实拟合768次。每CV训练fold独立StandardScaler，无inner/outerfeature选择。trueτ索引99+τ，未继承N35τ+1问题。每域MAE/medianAE、负R²、label方差、support/外推/失效率保存。未通过本轮稳定门禁，因此按lock只开放6cells最小P2，不开放解耦。局部正probe不能被解释为完整信息必要性；负probe也不代表互信息=0。

## 5. P2严格配对筛选

| cell | name | status | fits | MAPE_percent | gain_vs_A0_pp | active_params |
|---|---|---|---|---|---|---|
| A0 | EXACT_SADT_RAW | COMPLETE | 4 | 3.195019 | 0.000000 | 690784 |
| A1 | SOH_ONLY_MATCHED | COMPLETE | 4 | 2.939426 | 0.255593 | 690784 |
| A2 | SOH_DELTA_ONLY | COMPLETE | 4 | 2.717899 | 0.477120 | 686336 |
| A3 | SOH_CONTEXT_ONLY | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A4 | SOH_DELTA_CONTEXT_JOINT | COMPLETE | 4 | 2.964047 | 0.230972 | 686336 |
| A5 | JOINT_DELTA_SHUFFLED | COMPLETE | 4 | 2.957133 | 0.237886 | 686336 |
| A6 | JOINT_CONTEXT_SHUFFLED | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A7 | JOINT_DELTA_NULL | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A8 | JOINT_CONTEXT_NULL | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A9 | JOINT_DELTA_DUPLICATE | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A10 | JOINT_CONTEXT_DUPLICATE | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A11 | SINGLE_PATH_CONCAT_MATCHED | COMPLETE | 4 | 2.968849 | 0.226170 | 666848 |
| A12 | SINGLE_PATH_STAT_MLP_MATCHED | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A13 | JOINT_CONTEXT_MEAN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A14 | JOINT_DELTA_CYCLE_ORDER_BROKEN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A15 | JOINT_DELTA_ALIGNMENT_BROKEN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |

| candidate | control | pairs | mean_gain_pp | positive_domains | worst_gain_pp | domain_bootstrap_ci_low_pp | domain_bootstrap_ci_high_pp |
|---|---|---|---|---|---|---|---|
| A1 | A0 | 4 | 0.255593 | 2 | -0.960073 | -0.679533 | 1.396092 |
| A2 | A0 | 4 | 0.477120 | 3 | -0.782345 | -0.533082 | 1.838638 |
| A4 | A0 | 4 | 0.230972 | 3 | -0.590710 | -0.366243 | 0.846783 |
| A5 | A0 | 4 | 0.237886 | 3 | -0.420517 | -0.281933 | 0.886494 |
| A11 | A0 | 4 | 0.226170 | 2 | -0.698829 | -0.479472 | 1.072486 |
| A2 | A1 | 4 | 0.221527 | 4 | 0.052617 | 0.075583 | 0.442546 |
| A4 | A1 | 4 | -0.024621 | 3 | -0.792158 | -0.549309 | 0.313290 |
| A4 | A5 | 4 | -0.006914 | 2 | -0.170194 | -0.119342 | 0.114002 |
| A4 | A11 | 4 | 0.004802 | 2 | -0.342669 | -0.229972 | 0.220822 |
| A4 | A2 | 4 | -0.246148 | 3 | -1.349370 | -0.988914 | 0.163898 |

真实拟合24次，无blocked/failed，无历史分数拼表；四任务A0全轨迹MAPE逐值精确复现N35（差0pp）。A2在单seed对SOH-only四任务均改善，但对SADT最坏MATR退步未过−.15pp约束。A4与错配delta及简单单路径不可清楚区分，不支持互补/特异性叙事。尚未开放的40槽位明确为SKIPPED_BY_P1_GATE；不是0误差或训练失败。

## 6. P3/P3b

P3新增0，复用0；P3b新增0。没有完整必要性晋级，保持0fits；不为partial signal后验增加seed。不能说弱正则有用或无用，当前只是NOT_OPEN。最大完整closure虽登记224个新fits，但实际未触发，未为用预算扩张。

## 7. 特征解释与可证伪性

P4提取24个真实source-val-selected state及same-shape随机weights，逐state/cache SHA；公共SOH+private/fused frozen Ridge、域内错配不动SOH，额外2880次source-only readout拟合。encoder已在原forecast训练看过probe-heldout域，故P4是冻结读出诊断，不能当encoder未见域预测证明。真实delta/context替换、null敏感性与variance/covariance/effective-rank检查只是统计关联，不推出LLI/LAM/Rsei。

## 8. 域间失败与支持范围

四P2inner为ISU_ILCC、MATR、Stanford_2、Tongji。HUST/CALCE未因P3关闭而训练，本轮六域forecast等权统计NOT_AVAILABLE；它们在P1源内留域probe和数据观测合同中同等展示。不拿这些probe替代HUST/CALCE forecaster。MATR最坏负迁移、source-val/inner gap、各τ点有效量和每battery误差完整披露；support<5标LOW_SUPPORT。输入轴可比性、量化和label长度是待检验的相关解释，不是已证实原因。

## 9. 受限信息、量化及物理不可辨识

float16转float32不会恢复精度。source/domain电流可以编码施加激励与协议，不能解释成唯一退化状态。没有温度/化学/phase/电压grid可验证输入，不注入dataset ID/EOL或target整体统计。配对参数和共有初始化已控制，新增分支参数化/计算仍可改变优化；null biases/position有梯度不等于RAW信息存在。

## 10. 先行工作与创新边界

按audit/N36_PRIOR_WORK_CLAIM_BOUNDARY.md，BatteryMFormer已有双视角和轨迹memory；MAGNet已有meta/task-driven域泛化；DCIA-SOH的unlabeled-target adaptation与本轮strict zero-shot任务不同；Severson早期ΔQ(V)需要真实电压/阶段合同。DR-Net确切电池引用未唯一解析，NOT_AVAILABLE，不编造其代码/增益。本轮没证明可发表的新机制，更不能将development曲线宣称CCF-B/SOTA。

## 11. 科研决策

| hypothesis | probe_gate | forecast_screen | controls_complete | final_GO_NO_GO |
|---|---|---|---|---|
| H1 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | FAIL | False | NO_GO_NOT_PROMOTED |
| H2 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | SKIPPED_BY_P1_GATE | False | NO_GO_NOT_PROMOTED |
| H3 | NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE | FAIL | False | NO_GO_NOT_PROMOTED |
| H4 | CONDITIONAL_ON_H3 | NOT_OPEN_NO_COMPLEMENTARITY | False | NO_GO_NOT_OPEN |

保留单seeddelta的部分正信号，但不晋级新网络。完成这次审计后停止自动追加架构；后续研究须先补可观测phase/单位/坐标合同和独立未暴露资源，明确新预注册问题。实现复核置信度高；单seed条件平均改进置信度中；可迁移机制及论文创新置信度低。

## 12. 复现、资源与审计文件

lock SHA d4a7126236ee0f7d2173954ced3cb73540c6cbbd973dc24145448b72b95ae89f，pre-fit commit 1fb2466653112ea193ac2e3deb8e1827d24a5faf。P0为数据/测试，无优化fit；P1=768CPUfits、P2=24forecastfits、P3/P3b=0、P4=2880readoutfits。GPU参与run walltime 0.083293h、peak allocated VRAM 313.03MiB；P1/P4CPU与audit耗时另计，不等于GPU busy。actual selected checkpoints/hash、loader每epoch顺序、source scaler和optimizer合同hash可复核。

权威工件：configs/N36_LOCK.json；results/n36/STATUS.json、DELIVERY_AUDIT.json；P1/P1_PROBE_STATUS.json、P1_GATE_DETAILS.csv；P2/ALL_CELL_TASK_METRICS.csv、P2_GATE_STATUS.json、BASELINE_REPRODUCTION.csv；P4/SELECTED_STATE_AND_EMBEDDING_INDEX.csv、INDEPENDENT_METRIC_RECOMPUTATION.csv、SIX_DOMAIN_EVIDENCE_COVERAGE.csv；完整命令和环境见N36_REPRODUCTION_AND_RESOURCES.md。

优势：预注册门禁、same-task matched capacity、exact baseline、真实selected weights、独立metric复算及保留负结果。劣势：少数源域电池少，probe可能有假阴性；缺少所有特异性与multi-seed证据，不能确认delta机制；开发域已多轮暴露，没有新的外部验证；FLOPs仅profiler supported ops。图表导出Python editable SVG+PNG，真实数据源与视觉QA登记。
