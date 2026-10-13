# N35：输入编码器与双轴机制审计

## 完成状态与科研决策

**NO_NEW_MECHANISM_PROMOTED。保留 SADT，不替换输入编码器。**

完成 P0–P4；32 cells ×4任务的128次P1拟合，P2为4 cells ×8任务 ×3 seeds，共96条记录，其中16条复用P1、80次新增拟合。合计208次真实新拟合、224条登记记录；0失败、0训练阻塞。

训练段累计 wall time 1.110 h（GPU参与的run wall time，含评分/保存，非GPU busy time；不含P0/P3）；48 GPUh预算未超限。P3原始1794条probe，补充诊断仅Ridge和输入敏感性，不新增forecasting fit。

实现复核置信度高；稳定编码器增益证据不足；全新域泛化未测。

## 固定协议

K=100；V/I/Q + normalized sampling coordinate、SOH history；相同4层Transformer、masked mean、direct128、encoded SOH100 anchor。128查询按物理cycle坐标，real SOH=0.8+0.2×encoded。AdamW 3e-4、wd1e-4、batch32、40epoch、patience10、AMP前向/FP32损失。source-train scaler，source-val选best；outer/inner域从训练与选择中剔除。

四个历史SADT baseline逐任务MAPE、best epoch、共有初始化SHA完全复现。P1 L5=2.829821%，SADT=3.195019%，改善0.365198pp、3/4正向、最差−0.053895pp，满足P1结构门槛；这不构成严格RAW信息/局部对应机制确认。

## P2：扩展任务与三种子结果

| Cell | 8-task ×3-seed MAPE (%) | vs SADT gain (pp) |
|---|---|---|
| B0_EXACT_SADT | 3.177374 | +0.000000 |
| L5_PATCH_TEMP_ATTN | 3.162560 | +0.014814 |
| L3_PATCH_DILATED_TCN | 3.304917 | -0.127543 |
| L4_PATCH_TEMP_MLP | 3.250237 | -0.072863 |

L5 vs SADT：6/8任务均值正向、15/24任务种子对正向、2/3种子均值正向；task bootstrap探索区间[-0.288397, 0.320172]pp。最差单任务种子=-1.168174pp。

| Seed | SADT MAPE (%) | L5 MAPE (%) | gain (pp) |
|---|---|---|---|
| 2024 | 3.210923 | 3.190669 | +0.020254 |
| 42 | 3.273737 | 3.278539 | -0.004802 |
| 3407 | 3.047462 | 3.018471 | +0.028991 |

| Task | SADT mean (%) | L5 mean (%) | gain (pp) |
|---|---|---|---|
| outer_HUST__inner_ISU_ILCC | 4.119430 | 4.116882 | +0.002549 |
| outer_ISU_ILCC__inner_MATR | 2.717201 | 2.657127 | +0.060074 |
| outer_RWTH__inner_Stanford_2 | 5.080447 | 4.215830 | +0.864617 |
| outer_MATR__inner_Tongji | 0.808678 | 0.662056 | +0.146623 |
| outer_MICH__inner_Tongji | 0.967746 | 0.801836 | +0.165910 |
| outer_Stanford_2__inner_ISU_ILCC | 3.922273 | 3.870729 | +0.051544 |
| outer_MATR__inner_HUST | 5.653017 | 6.075530 | -0.422513 |
| outer_UL_PUR__inner_CALCE | 2.150198 | 2.900488 | -0.750290 |

失败条件：vs SADT mean 0.014814 pp < 0.05；vs SADT positive seed means 2/3 < 3/3；worst task-seed gain -1.168174 pp < -0.15；vs L3_PATCH_DILATED_TCN: worst gain -0.349650 pp；vs L4_PATCH_TEMP_MLP: positive seed means 2/3；vs L4_PATCH_TEMP_MLP: worst gain -0.607815 pp。不能只强调6/8正向而忽略平均门槛、种子不稳定及最坏结果。P2原始三种子与P1单种子任务集合不同，不能把两者均值之差归因于种子单一变量。

## 八个问题的结论

| 问题 | 本轮实证回答 |
|---|---|
| 1. RAW是否在SOH外有可信增量 | B0全输入3.195019%，同结构SOH-only2.939426%；不足以确认。树probe存在部分增量，而Ridge/MLP外推明显失败；不可推出RAW物理上无信息。 |
| 2. GlobalConv压缩是瓶颈吗 | B4 CyclePatch较SADT退步0.048222pp、2/4正向且无完备同结构输入控制；不能证明早压缩是主瓶颈。 |
| 3. 真跨循环mixing有效吗 | L3 vs kernel1仅+0.014159pp；vs时间乱序−0.012955pp；vs patch错位−0.081379pp。L5单种子较TCN/MLP好，但P2对SADT门禁失败。 |
| 4. Patch位置必要吗 | L3保留identity vs移除仅+0.000799pp；错位控制反而更好。未证明必要；该结论不自动外推到Attention，因为没有其同结构乱序/位置控制。 |
| 5. 双视角互补吗 | F1绝对改善+0.295024pp；vs等容量local-only L3C为+0.073747pp、3/4正向；但vs同结构null branch仅2/4正向，未满足必要对照3/4门槛，不能确认互补。 |
| 6. 只是容量/优化吗 | 共有history/head/位置初始tensor与DataLoader顺序均hash匹配；active参数对照在门禁核验。跨mixer新增readout/physical层不保证逐tensor同init，仍有参数化及优化因素。不能声称纯operator因果。 |
| 7. 哪些域和horizon稳定 | 详见8任务/3seed表与逐batteryCSV。任务目标只有6个不同域，有重复目标，并非8个独立域。Tongji原任务tau400仅1块电池；单点实际gap为tau+1。长horizon不作普适稳定断言。 |
| 8. 下一步择一 | 暂停追加encoder架构；先恢复/审计物理phase与采样轴可比性。只在输入可观测合同明确且新对照预注册后恢复结构研究。 |

## 机制诊断与工程修复

P3提取真实source-val-selected global/local/fused权重；同形随机权重是真的未训练初始化，feature-permuted仅域内错配。Ridge与StandardScaler只在source-train拟合，future系数只作标签。补充图给定内域battery bootstrap区间，不能当新域CI。saliency/central finite difference在固定source/inner历史样本比较trained/random/每圈patch错位，不以响应证明物理机制。

原rate_tau标签继承点索引100+tau后除以tau，是nominal单点率，不能混同真实区间平均退化率。P3_INTERVAL_RATE补充真正前50/100/200/400个未来cycle区间的平均signed loss rate：(anchor_encoded−target[99+tau])×0.2/tau；源训练拟合、同形随机/特征错配对照，future只作probe标签。不改原指标或门禁。

原runner P1完成后遇NumPy整数JSON序列化错误；continue_n35_reporting.py只把NumPy标量转等值Python类型。冻结核心源码、lock、loss、gate、初始化均未改，128已完结果复用。远端N34曾上传Base64文本：本分支按已存在有效本地证据恢复20文件原字节，逐hash相等，不改数值、不改父分支引用。

## 优势

固定预测任务与共有主模型；保存真实selected checkpoint/hash、训练顺序、逐battery风险；所有负结果留存；允许门禁失败。6项pytest通过，包含真实source未来标签/EOL打乱不改变预测。

## 劣势与风险

规范曲线含float16量化；第四通道不是可信实测SOC。物理对齐组为BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE；BatteryMFormer PDF为PAPER_ARTIFACT_NOT_LOCAL，只审计代码，不假称阅读全文。双视角已有先行工作，不能宣称原创。开发域反复暴露、任务依赖、probe跨域外推失败；参数匹配不等于算力匹配。Profiler只计支持的算子，Conv1d/fused Transformer可能漏计。active/nonzero统计是触达参数tensor的numel，不是有效自由度；零输入仍可激活bias与位置项。

## 工件索引

configs/N35_DUAL_AXIS_LOCK.json；results/n35/STATUS.json、DELIVERY_AUDIT.json、BASELINE_REPRODUCTION.csv；P1/P2/all_cell_task_seed_metrics.csv、paired_necessary_controls.csv；每run metrics_by_battery.csv/manifest.json/training_history.csv；P3与P3_COMPLETION冻结probe、错配与输入扰动；report/figures/n35 PNG/SVG和可编辑drawio。

结构图drawio XML验证0错误0警告；本机无native draw.io CLI，其native导出未验证。PNG/SVG由Matplotlib独立绘制，不冒充draw.io渲染。所有outer数值仅作历史背景；本轮未重新打开正式outer进行选择。
