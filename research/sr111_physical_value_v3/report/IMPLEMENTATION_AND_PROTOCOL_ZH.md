# 物理数值贡献对照的实现、验收与成本口径

## 研究范围与工件身份

本轮执行 F_MASK 与 F_VIQ 两个从头训练的匹配控制。四个目标来源为 MATR、HUST、MICH、ISU_ILCC，种子为 11、22、33，共 24 个新增正式单元。每单元最多 4000 次成功更新，总上限为 96000 次。既有 O、F0、F_phys 的认证结果按原身份复用。本轮还登记了 24 个新模型的冻结全残差关闭推理任务，其新增优化器更新为零。

分支为 `codex/sr111-physical-value-record100-v3`，基点为 `b6cc5c80e593cf206c42f938fe585d01d4dd79cf`。任务矩阵、父锁、初始化归档与源数据身份分别由以下工件登记。

- `configs/sr111_physical_value_v3/SPEC.json`
- `configs/sr111_physical_value_v3/UNITS.json`
- `research/sr111_physical_value_v3/EXPERIMENT_LOCK.json`
- `research/sr111_physical_value_v3/ACCEPTANCE.json`

本文件依据已封存的实现、有限验收及成本记录接口编写。新增 target 数组访问次数为零，结果判定由后续统一评分报告提供。

## 输入与网络路径

本轮沿用 576 块电池、原四折划分和 319 块目标电池队列。输入为前 100 个供应记录槽位的 VIQ 与原 point mask，张量布局为 `[B,100,2,150,3]`。R 与 N、原 source-train scaler、物理支持、标签、anchor 合法性及固定 128 个 query 均沿用旧合同。

每个当前 cutoff K 使用的新增支路支持为

\[
m=\mathrm{physical\_mask}\land\mathrm{point\_mask}\land(\mathrm{record\_index}<K).
\]

原物理支持已包含恒流、窗口与早期参考可比性等冻结规则。新增支路输入使用同一支持，R/N 主路径继续使用原 point mask。物理支持之外且 point mask 有效的 VIQ 仍按旧模型路径参与预测。

两臂共用旧 F 的参数结构及同种子公共初值。新支路为零初始化的 `Linear(30,64,bias=False)`，其输出加到 N token，随后通过原 FUSE 融合进入普通局部 Mamba。跨记录 Mamba、状态映射、anchor 与解析 Flow 均继承旧 F。融合后的 token 同时参与普通局部块的内容、选择与残差计算。

| 项目 | F_MASK | F_VIQ |
|---|---|---|
| 每个 10 点 patch 的 30 维输入 | `[0×10,0×10,m1…m10]` | `[V1…V10,I1…I10,Q1…Q10]`，各点由 m 门控 |
| VIQ 数值坐标 | 数值槽在标准化后精确置零 | 原 R 缓存的 source 标准化 VIQ |
| 显式 mask 维度 | 10 | 0 |
| adapter 总参数 | 1920 | 1920 |
| 数据可激活的 adapter 输入连接上限 | 640 | 1920 |
| 恒零输入对应连接 | 1280 | 0 |
| 模型账面参数 | 110701 | 110701 |
| 诊断头参数与诊断损失 | 0 | 0 |

F_MASK 前 20 个输入恒为零，对应 1280 个权重的数据梯度恒为零。其余 640 个连接能否获得非零梯度还依赖样本支持与下游路径。F_VIQ 的 1920 个连接属于可能活跃的数值映射容量，逐个连接的实际激活情况由训练记录决定。两臂总参数相等与有效输入容量相等是分别核算的事项。

F_VIQ 继承物理支持筛选，可表述为“同参数、同支持的普通 VIQ 残差”。它保留了物理窗口与有效性规则带来的归纳偏置。F_phys 自带显式 mask 通道，F_VIQ 通过数值门控体现支持，两者比较仍包含输入编码方式差异。

某 patch 的 m 全零时，两个新臂的 adapter 输出严格为零，沿当前权重下的 R/N FUSE 路径继续预测。独立训练 F0 拥有自己的优化轨迹与权重，其比较保留为重训练对照。

## 有限工程验收

验收使用 source-train 与 source-validation，设备为本机 `cuda:0`，PyTorch 版本见 `ACCEPTANCE.json`。CPU 线程数为 2。验收未构造优化器，调试优化器更新数为 **0**。临时非零 adapter 与融合权重仅用于检查计算路径，检查后弃用。

| 检查 | 实际范围 | 验收结果 |
|---|---|---|
| 公共初始化 | 两臂 × 三种子，共 6 份完整 state_dict 哈希 | 与旧 F 同种子认证初值一致，覆盖参数与 buffers |
| 结构与参数 | 两臂 × 三种子 | 总参数 110701，adapter 1920，bias 为 None，adapter 初值全零 |
| F0 恢复 | 两臂 × 三种子 × 四折，每折 source-validation 固定前两块电池 | K40/60/80/100 的 queries 与 anchor 逐值相等，共 24 条模型情境记录 |
| F0 身份 | 从同一初值删除 adapter，恢复原 SelfReferenceFlow 类 | 三种子均匹配认证 F0 初始状态哈希 |
| 随机前向 | 两臂 × 三种子，固定 source 样本 | 同 RNG 下训练模式 main K100 后 auxiliary K40 的初始输出逐值相等 |
| 输入顺序 | 手工 10 点、三通道张量 | F_VIQ 为 channel-major 30 维，F_MASK 前 20 维精确为零、后 10 维为支持 |
| 新支路 NaN 清理 | m 外填 NaN，保留 m 内数据 | adapter 输入有限，支路输出逐值相等 |
| 空支持 | 全零物理支持，临时非零 adapter | adapter 输出逐值为零 |
| 前缀隔离 | 两臂、K40/60/80，临时非零 adapter 与融合权重 | cutoff 后 R/N 改为 NaN、物理 mask 翻转，前缀预测逐值相等 |
| 冻结关闭 | 两臂、临时非零支路 | residual-off 与同一当前权重下删除 adapter 的 FUSE 输出逐值相等 |
| 监督分母归约 | MATR、seed11、source-train 固定前 32 块，auxiliary K40 | 实际预测数组上的整批与 microbatch 8 损失及输出梯度一致 |
| 实际网络反传 | 上述有效 batch 中首个 microbatch 8，每臂一次 | loss 与全部已生成梯度有限，adapter 具有非零梯度 |

分母验收使用整批 1363 个未来 query 标签、32 个主 anchor 和 32 个辅助 anchor。F_MASK 的整批与分批 loss 绝对差为 0，F_VIQ 为 `2.384185791015625e-07`，两臂输出数组梯度最大绝对差均为 0。

临时非零权重下，F_MASK 的 adapter 梯度范数为 `0.0033382021356374025`，F_VIQ 为 `0.0016301580471917987`。F_MASK 前 20 列梯度精确为零，后 10 列具有非零梯度。这些数值属于工程路径检查。

验收的优势是直接覆盖了新增输入顺序、支持语义、零初始化等价、前缀隔离与可训练路径。其范围有三项限制。

- 32 样本整批归约在真实预测数组上检查，实际编码器反传采用 microbatch 8。该范围符合正式梯度累积入口。
- 共同 state_dict 身份、有限前向与反传检查提供实现证据。完整训练与 checkpoint 一致性须由正式执行账本及 source 审计补齐。
- 新支路的 m 外不敏感性只约束新支路。主路径依照原 point mask 保留有效观测，整模型可以对这些观测敏感。

## 原 F 训练与平台继承

配置结构化比较逐臂通过。配置变更字段为 arm 名称及关闭诊断前向的登记说明，目标函数继续直接调用已认证的旧 `microbatch_objective`。

\[
\mathcal L=\mathcal L^F_{100}+\mathcal L^A_{100}
+0.25\left(\mathcal L^F_{K}+\mathcal L^A_{K}\right),
\qquad K=(40,60,80)[u\bmod3].
\]

其中 u 为当前步之前的成功更新计数。第一步辅助 cutoff 为 40。未来项与 anchor 项在原 encoded 空间使用 MSE，权重各为 1。每个 microbatch 先 main 后 auxiliary，全部 microbatch 共用当前有效 batch 的合法标签分母。主 query 始终为原 101–5000 范围内的固定 128 个位置，辅助前缀沿用相同 query。

| 设置 | 继承值 |
|---|---|
| 优化器 | AdamW，lr `3e-4`，weight decay `0.01`，betas `(0.9,0.999)`，epsilon `1e-8`，amsgrad=False |
| scheduler 与 dropout | 无 scheduler，dropout `0.1` |
| 有效 batch 与 microbatch | 32 与 8，保留不足 32 的末尾 batch |
| epoch 排序 | `SeedSequence([seed,epoch,20261030])`，epoch 从 1 开始 |
| 训练随机状态 | 模型与 AdamW 构造后调用原 seed_training，恢复时读取原 RNG |
| 数值设置 | FP32，关闭 autocast、GradScaler 与 TF32，确定性 cuDNN 设置 |
| 梯度 | 完整 batch 累积后检查有限性，再 global-norm clip `1.0` |
| 验证与选模 | 每 100 次成功更新，K100 source-validation native point-weighted MAPE |
| 并列处理 | 仅 `new < best - 1e-12` 更新选中权重，update0 不参选 |
| 早停 | 更新数不超过 1500 时 stale 归零，1600 起计数，10 次无改善，最早 2500 停止 |
| 上限 | 每单元 4000 次成功更新 |

正式执行平台跟随各自同 fold/seed 的旧 F。MATR 的 seed11 与 seed33 两臂使用 Windows/RTX 4060，其余单元使用 Linux/A6000，形成 4 个本机单元与 20 个服务器单元。source 执行审计逐单元核对旧 F 的系统、GPU、PyTorch 与 CUDA 版本，并单列 Python 版本一致性。并行训练产生的设备争用影响单独记录的时间指标。

中断恢复保留 model、AdamW、RNG、epoch、batch cursor、成功更新数与恢复状态。每步保存梯度意图和完整恢复 checkpoint。若恢复时无法确定原进程是否已物理执行 pending optimizer step，账本保留该不确定性，依照登记恢复规则重建逻辑成功更新序列。

全部 24 个 source 训练及选模封存后，统一执行新增目标评价。封存前的准备、训练和 source 审计访问范围均受 source 身份约束。

## record100、相位及物理解释边界

时间坐标沿用供应记录槽位。前缀第 100 槽、辅助第 K 槽 anchor、query 偏移与 dense 评分均位于同一历史坐标合同。物理循环编号、形成圈与 RPT 的对应关系需要独立原始数据证据，本轮保留 record100 口径。

phase0/phase1 沿用缓存中的相位身份。既有上游 point support 使用 `abs(I) > 0.01 * static_nominal_Ah` 的相位规则，静态容量参与了上游筛选。网络部署输入为 VIQ 与 mask，公开数据说明同时保留这项上游依赖。cutoff 后数据的模型级隔离检查覆盖了已缓存输入，其证据范围止于所验算的处理层。

F_phys 使用电压窗口下的电量分布及其早期相对变化，能够作为受电化学观测启发的表示。物理支持还受窗口、电流与参考可比性影响。模型隐变量的电化学状态解释、LLI/LAM 可辨识性与真实 SOC 对应关系均需要额外证据。

本轮两个控制可用于区分物理数值、支持模式与同位置 VIQ 支路的预测贡献。确定性特征重表达、可活跃输入容量、联合训练适应及冻结干预的分布变化仍需分别讨论。主要反例保留逐域、逐种子、逐时距及有效支持数量。

## 执行成本字段与汇总规则

正式完成状态以认证 fit receipt、`SOURCE_EXECUTION_AUDIT.json` 和最终 `RUNS.csv` 为准。下表列出当前训练器和 source 审计实际提供的字段，供最终报告直接引用。

| 成本或身份项 | 原始字段或工件 | 报告口径 |
|---|---|---|
| 实验单元 | unit、fold、seed、arm | 24 单元逐行保留 |
| 模型规模 | parameters、adapter_parameters、data_active_adapter_connections、exact_zero_input_connections | 账面参数与可能活跃连接分别列示 |
| 平台 | system、GPU、device、precision、torch、python、cuda、cpu_threads | 同旧 F 平台逐单元核验 |
| 成功更新 | successful_updates | 24 单元求和并核对 96000 上限 |
| 实际样本访问 | sample_presentations | 包含合法的尾 batch，按提交账本逐步重算 |
| 选模及验证次数 | source_selected_update、source_full_point_MAPE、source_validation_checks、stopping_boundary | 保留源域选中步与停止原因 |
| 训练主循环时间 | training_seconds | 持久化状态中的累计训练计时 |
| 源验证时间 | validation_seconds | 单独列示 source 验证计时 |
| checkpoint 时间 | checkpoint_seconds | 单独列示梯度意图与恢复 checkpoint 的保存计时 |
| CUDA event 时间 | cuda_event_seconds | 事件间训练时间，带有调度间隙与共享设备争用影响 |
| 最近一次调用时间 | fit_call_seconds_last_invocation | 来自 seconds_this_invocation，仅覆盖最后一次训练调用的登记计时区间 |
| 显存 | peak_gpu_allocated_bytes、peak_gpu_reserved_bytes | 单调用 CUDA 峰值，转换 MiB 时除以 1048576 |
| 主监督访问 | main_future_label_visits、main_anchor_label_visits | 当前有效 batch 合法监督数逐步累加 |
| 辅助监督访问 | auxiliary_future_label_visits、auxiliary_anchor_label_visits | 与辅助 cutoff 顺序一并核验 |
| 诊断监督访问 | diagnostic_target_visits、diagnostic_valid_cell_visits | 本轮均为 0 |
| 失败 | failure_records、failure_types、failures_without_invocation_start | 每项失败保留类型与缺失计时范围 |
| 失败调用时间 | failed_invocation_wall_seconds_from_logged_boundaries | 从调用开始和失败 UTC 事件边界重建 |
| 恢复 | recoveries、recovered_pending_updates、physical_pending_optimizer_status | 逻辑恢复与物理执行不确定状态分别列示 |
| 物理步骤尝试 | physical_step_attempts_started、complete_tmp_commits_backfilled、invocations | 与逻辑成功更新并列 |
| 数据及权重身份 | source_fit_receipt_sha256、initial_state_sha256、checkpoint/预测/history/ledger SHA | 每单元认证链 |
| 同旧 F 一致性 | matched_F_batch_prefix_updates、matched_F_platform、matched_F_python_version | 保留共同 batch 前缀和环境核对结果 |
| 源数组复算 | source_validation_cells、source_validation_scored_points、source_score_absolute_difference | 验证 source 选模评分的独立重放 |

成本求和按同名字段独立进行。`training_seconds`、`validation_seconds`、`checkpoint_seconds`、`cuda_event_seconds`、失败调用 wall 时间与最近调用 wall 时间存在不同计时边界及重叠，报告分别呈现各列。失败调用内部可能已提交成功步骤，其时间与累计成功训练计时可以重叠。独立的项目经过时间需要任务调度起止证据。并行单元的时间之和属于累计单元成本，与实际等待时间分别计算。

训练器的单调用计时从源数据与模型准备完成后的训练循环附近开始。数据传输、环境准备与初始构建等费用若缺少独立计时，最终报告记录其覆盖缺口。CUDA event 列的计时范围由训练 receipt 的 `cuda_event_scope` 描述，报告使用其实际范围。

新增 target 正常评价 receipt 提供推理设备、`wall_seconds`、source-selected 预测重放差与 `additional_optimizer_updates=0`。24 个 residual-off 任务另有按 batch 的前向事件、完成凭证与推理成本表。正常预测复用、旧 F_phys 干预复用和新增关闭推理分别记账。

本轮 source 审计通过后产生逐单元 `RUNS.csv` 与累计计数。它检查成功更新、batch 顺序、完整监督分母、原损失组成、早停/选模、checkpoint/AdamW/RNG 与失败恢复记录。source 审计本身增加的 model forward 和 optimizer update 均为零。

## 证据与交付状态

工程验收已通过，`ACCEPTANCE.json` 记录全部检查数值与范围。训练完成数量、失败与恢复次数及最终预测增量由运行凭证和终稿更新。本文件提供实现与成本定义，作为后续五模型统一评分、逐电池比较、anchor/变化量分解和冻结关闭诊断的解释依据。

## 仓库内依据

- `scripts/sr111_physical_value_v3/model.py`
- `scripts/sr111_physical_value_v3/prepare.py`
- `scripts/sr111_physical_value_v3/train.py`
- `scripts/sr111_physical_value_v3/io.py`
- `scripts/sr111_physical_value_v3/audit_fits.py`
- `scripts/sr111_physical_value_v3/run.py`
- `scripts/sr111_physical_value_v3/residual_off.py`
- `scripts/sr111_physical_view_v1/losses.py`
- `scripts/mamba_flow_fair_confirmation/train.py`
- `scripts/signal_only_4lodo_epo/data.py`
