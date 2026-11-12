# F0 最终执行独立元数据审计

## 审计范围与结论

本审计核对固定三折 UL_PUR、RWTH、ISU_ILCC，seed 2024 的锁、配置、训练回执、source 封存、K40 修订、控制流程元数据及公开聚合 JSON/CSV。审计状态为 `PASS_METADATA_AUDIT_WITH_DECLARED_LIMITATIONS`。科学锁 SHA256 为 `778302008d9de15648f1be27e44eec009a74440f57c6f658ca88f4ebcebad201`，登记191份代码和26项工件。

**15个正式策略单元、27个 pilot 和全部登记评分均有完成证据，source 选模与机制分析先于主 target 评分。** 本审计未新增训练。已认证回执给出了预测恢复与数组复算结果。本次独立审计的直接读取范围为元数据及聚合表，私有逐电池数组、标签和权重的逐值复核继续由既有回放和归档链提供证据。

研究范围固定为三个已有历史研发曝光的目标来源和一个种子。独立十域确认与完整训练随机性仍需其他证据。

## 训练数量与预算复核

| 阶段 | 完成单元 | 独立神经模型实例 | 客户端 batch 梯度当量 | Optimizer 更新 | 样本呈现次数 |
|---|---:|---:|---:|---:|---:|
| 正式 | 15 | 39 | 59,400 | 48,840 | 1,900,800 |
| Pilot | 27 | 27 | 9,720 | 6,840 | 311,040 |
| 合计 | 42 | 66 | 69,120 | 55,680 | 2,211,840 |

42次 controller worker 尝试逐项对应15份正式回执和27份 pilot 回执，全部退出码为0，未完成与活动单元均为0。正式训练每单元完成22轮，pilot 每单元完成2轮。正式 LOCAL 每折保留9个成员，其余四种策略每折各产生一个部署模型，因此正式模型实例为 `3 × (9 + 4) = 39`。临时客户端副本继续计入各策略的梯度与更新成本。

最终 runtime 元数据采集于 UTC 2026-11-12 19:14:58.477593，状态为 `COMPLETE_F0_WITH_SOURCE_DIAGNOSTICS_LOCAL_MEMBERS_AND_HISTORICAL_REFERENCE`，记录27个 pilot、15个正式单元、15个 target 及0个活动 worker，更新与梯度计数均与上表一致。直接报告目录和 stage 报告目录的 runtime 文件逐字节相同。此前 UTC 18:58 的14个正式单元运行中快照及其SHA保留在配套审计JSON的历史快照记录中。

每个正式策略单元均使用3,960个客户端 batch 梯度当量。CENTRAL 每次 global optimizer 更新累积9个客户端的加权梯度，每折440次更新。其余策略每折完成3,960次客户端更新。上述两种计数均与训练回执、成本表和预登记规格一致。

样本呈现次数包含带放回重复抽样。主查询和辅助查询各累计39,347,522个合法监督点呈现，主 anchor 与辅助 anchor 分别累计2,198,781和2,197,732次合法监督呈现。这些数值描述训练暴露量。Source-validation、工程验收和机制诊断的暴露量单独登记。

K40 机制分析共390次 source backward 调用，包括135次 probe1、135次 probe2、25次完整小客户端分析和95次 leave-one-out 分析，optimizer 更新数为0。有限工程验收另有1个 source backward batch和0次更新。训练任务累计耗时17,704.531300秒，其中正式15,585.712794秒、pilot 2,118.818507秒。这是并行任务训练时间之和，共享 GPU 的排队和竞争可影响该时间。独占 GPU 时间与网络端到端时间均未测量。

## Source 选择与时间顺序

独立根据27个 pilot 的 source selected point-MAPE 复算学习率及 FedProx 系数。复算结果与 controller choices 和15份正式训练回执全部一致。

| 折 | 共同学习率 | FedProx μ | Source-train | Source-validation | Target |
|---|---:|---:|---:|---:|---:|
| UL_PUR | 0.003 | 1.00 | 518 | 56 | 2 |
| RWTH | 0.003 | 0.01 | 477 | 51 | 48 |
| ISU_ILCC | 0.010 | 0.01 | 392 | 42 | 142 |

每折的 train、validation 和 target 数量之和均为576。部署输入身份记录为合法 VIQ 与 point mask，模型参数为100,525，输出为原 encoded 单位。全部正式及 pilot 回执的原始初始化 state SHA 与锁内认证值一致。输入坐标继续采用前100条 provided records，物理循环映射尚未完成认证。

所有15份 source fit 回执 SHA 与 `SOURCE_SELECTIONS_SEALED.json` 一致。Target 回执中的 selected checkpoint SHA、source seal SHA、source analysis seal SHA 与 source 阶段逐项一致。机制 summary SHA 同时得到 analysis seal 和 K40 execution revision 的绑定。

控制元数据提供以下 UTC 顺序。

| 事件 | UTC 时间 |
|---|---|
| 42个训练 worker 最后完成 | 2026-11-12 19:04:52.421326 |
| K40 修订执行启动 | 2026-11-12 19:05:21.085497 |
| K40 修订登记 | 2026-11-12 19:05:24 |
| K40 修订执行完成 | 2026-11-12 19:06:47.849325 |
| 既有 source 记录纯汇总完成 | 2026-11-12 19:06:48.268497 |
| 主 target 及统一评分启动 | 2026-11-12 19:06:55.164430 |
| 主 target 及统一评分完成 | 2026-11-12 19:07:14.855292 |
| LOCAL 成员诊断启动 | 2026-11-12 19:07:18.269286 |
| LOCAL 成员诊断完成 | 2026-11-12 19:07:45.550103 |
| 历史参照重评分启动 | 2026-11-12 19:07:45.550109 |
| 历史参照重评分完成 | 2026-11-12 19:07:52.962164 |

原父 pipeline 曾接受 SIGSTOP，训练 controller 与 worker 持续运行。因此训练完成时间取42个 worker 的 `completed_unix` 最大值。父 pipeline 的 source phase 结束时间包含等待父进程恢复的延迟。

K40 修订统一了原登记诊断的辅助 cutoff，保留训练 minibatch、selected 参数点及191份科学代码。原诊断的不同 tag 曾对应 K80、K40、K80、K60，修订通过锁外 wrapper 登记并在首次 source 机制诊断前实施。小客户端与 leave-one-out 比较仍包含 dropout 种子扰动。该诊断保留了这种解释边界。

## 数值、单位与评分支持

15份 source 回执的 `exact_selected_forward_replay` 均为 true。Source 和 target 的 `array_replay_max_abs_difference` 最大值均为0.0。三个历史 AdamW 参照的 source query 最大绝对差也均为0.0，原 encoded target 和 score mask 一致性均为 true。这些数值来自本轮认证回放回执。

评分使用 `FP32(0.8) + FP32(0.2) × FP32(encoded)` 恢复 native 单位，再以 FP64 计算误差。RMSE先在每块电池的合法点上开方，再计算域内电池均值与可评分目标域的等权均值。Source checkpoint 选择采用 native point-weighted MAPE，主结果保留电池及域等权口径。

| 队列 | Source-validation 电池上下文 | Target 电池 | Target full 合法点 |
|---|---:|---:|---:|
| UL_PUR | 56 | 2 | 223 |
| RWTH | 51 | 48 | 26,927 |
| ISU_ILCC | 42 | 142 | 135,074 |
| 合计 | 149 | 192 | 162,224 |

149个 source-validation 上下文对应56块去重电池。每个 fold/window 的五种策略评分支持完全一致。UL_PUR 的 far800、far1000、tail 以及 RWTH 的 tail 无评分支持，指标保持 null。正支持窗口中的主要误差指标均有限。68份候选公开 JSON 和13份 CSV 中未发现 NaN/Inf 数字。

有限工程验收记录了 masked NaN 隔离、cutoff 后未来 NaN 隔离、查询排列一致性和合法梯度路径。此次元数据审计直接核对这些认证记录及其绑定，逐值数组恢复继续采用原独立 replay 和私有归档工具。

## LOCAL 与历史参照

LOCAL 诊断完成27个成员和81个成员角色队列，固定权重 ensemble 的重构认证为逐值一致。成员风险逐项保留，诊断新增训练和 checkpoint/member 选择均为0。

三个历史集中式 AdamW SR-111 参照分别完成 source 与 target 重评分，共6份私有预测归档。其原 source 身份、selected checkpoint 和 fit 回执由旧 SOURCE_BINDINGS 认证。原三条训练回执记录的 successful updates 为2,500、3,700和2,800。显式 `optimizer_updates` 字段均缺失，继续记录缺失。原优化器、目标聚合和训练预算与本轮共同 SGD 协议存在差异，历史参照的证据身份保持 secondary。

Source 机制纯汇总覆盖15个参数点、330条 source history 记录和198个实际本地更新 context-round 记录，新增梯度调用、标签读取及 optimizer 更新均为0。原 pair 记录未保存 L2 梯度模长，现有 cosines 的证据范围限于方向关系。完整梯度能量或方差无法从这些记录重建。

## 通信与公开边界

单个模型的 FP32 参数 payload 为402,100字节。LOCAL 固定9模型部署对应3,618,900字节。每个22轮 FedAvg/FedProx 正式单元的双向参数 payload 为 `22 × 9 × 2 × 100525 × 4 = 159231600` 字节。SCAFFOLD另有同量控制变量 payload，合计318,463,200字节。正式和 pilot 的参数及控制变量逻辑 payload 合计2,171,340,000字节。

当前执行属于单机跨来源联邦模拟。上述 payload 按完整参与与FP32传输估算，排除了 buffers、元数据、通信协议和 source 输入传输。Source-validation 的真实网络传输登记为0，device-to-host 预测 payload 合计23,372,736字节。真实跨站点带宽、网络延迟和隐私保护强度仍无测量证据。

候选公开聚合 JSON/CSV 的检查未发现逐电池 ID/标签/mask 字段、私人绝对路径或私钥头。Source domain 名、策略单元名、聚合支持数与SHA用于可复核认证。历史认证摘要中的归档字段名称用于描述私有文件格式。私有数组、原始数据和权重继续保存在受控归档。

本次扫描覆盖候选聚合结果文件。Git index、远端实际发布内容及完整电池ID字典的交叉匹配属于后续交付验收范围。E盘安装的整包与逐成员SHA验收由私有归档工具完成后再登记。

## 证据强度与执行决定

**执行完整性置信度为高。** 依据包括42个成功 worker、严格匹配的预算、source-only pilot 重算、source 与 target 的SHA依赖链、完整控制时间链以及数值回放回执。

**跨来源研究结论的置信度仍受三折单种子限制。** UL_PUR仅2块 target 电池，CALCE与UL_PUR没有 source-validation，重复 source 上下文、历史开发曝光及客户端样本量差异均保留。有限筛查允许形成后续研究假设，独立泛化与真实联邦部署结论仍需相应证据。

主评价已满足本轮训练与评分完成条件。最终文件归档、Git公开文件验收和推送状态按各自实际交付回执更新。

配套 `EXECUTION_FINAL_AUDIT.json` 保存计数、逐项检查、时间链、范围限制及所用元数据文件的SHA。
