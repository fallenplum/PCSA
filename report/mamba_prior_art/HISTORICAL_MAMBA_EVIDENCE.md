# 旧 M0–M8：可复用证据与本轮不可沿用的结论

本表为固定版本 `c4568d31fd27dbe6156ee64e9a769cddf4fcf051` 的报告与实现只读复核。没有重新训练或重放旧权重；数字属于已完成历史工件，不能解释为本轮 V1.1 已完成实验。

## 先分清数据合同

旧 M0–M5 使用四个 source-validation 开发配置及旧 L 标签；旧 M6–M8 使用固定 HUST outer 配置的 source-train pool，含 480 个物理电池、9 个 source domains，做内部三折 OOF。这个 pool 不是 HUST 数据集自身的 480 块电池。outer 始终封存。其输入为 `[B,100,4,300]` 的 V/I/Q/SOC 曲线，CE/EE 置零、SOH100 anchor、128 节点 direct head，主指标为 dataset/domain-macro MAPE。

本轮输入为合法前 100 个 provided records 的双相 VIQ `[B,100,2,3,150]`、观测 mask 与 SOH，使用既有 V1.1 观测支持、G1/G2 协议组留出与 native MAE。两者的传感器通道、标签／支持、人口、划分与聚合均不同，不能直接拼接绝对数值或把旧 MAPE 与本轮 MAE 排名。G1/G2 仍是已暴露开发数据。

## 历史发现与反例

| 阶段 | 已执行的问题与数字 | 可以保留的解释 | 不能据此声称 |
| --- | --- | --- | --- |
| M0 | 相同 encoder/head/anchor 下四层官方 Mamba2 替换 Transformer。三种子四配置 R0=1.713733%、R2=1.613208%，相差 0.100525 pp，按旧门槛晋级。 | anchored Mamba2 曾在旧开发合同上成为强基线。 | SSM carry、选择性状态、电化学隐状态已经被独立验证。 |
| M1 | 96 次重训。carry R2_SPLIT=1.607049%，scan-only reset=1.605552%；carry gain −0.001497 pp，6/12 正配对。carry 相对普通 token MLP／local conv 的均值正收益不能覆盖 reset 反例。 | 已有强 `R2_NO_SSM`：它保留卷积、B/C、Δ、D、z、norm，只有官方 scan 每周期 reset；A_log 16 个不活跃参数冻结。 | 去掉 carry 就是去掉全部 Mamba 非线性，或全部状态模型普遍无效。 |
| M2/M3 | 趋势修正固定迁移 M2 总收益未过门槛；M3 起点损伤可复现，但冻结模型删修正头反而使起点更差，M3.1 未运行。M3 没有 source-train OOF。 | 不应继续以同一趋势／起点修正重命名创新；预测差异包含共同适应。 | post-hoc 删层可替代重训消融，或已证明起点模块必须抑制。 |
| M4 | reset 条件 120 次重训。local、B/C product、动态 Δ、softplus vs sigmoid 的独立比较均未达全部门槛；跨不同上下文平均的 MAIN_LOCAL 通过。 | 当前 token 乘性变换、局部卷积与递推是不同函数路径；上下文主效应和独立比较不能互换。 | “Δ 随输入变化”就是可识别的物理退化速率；剩余收益自动属于未消融路径。 |
| M5 | 48 次重训。Gate\|Local on gain +0.094439 pp、12/12 正配对；Local\|Gate on +0.044356 pp、9/12 正配对，处在一致性阈值边缘。Gate 主效应和 Local×Gate 协同未过。 | 旧开发合同的特定上下文有正向门控证据，须保留 23/56 电池不改善等边界。 | 全局协同机制、每块电池普遍有效或独立外部复现。 |
| M6 | 36 次内部 OOF。动态 SiLU=1.668412%，无门控+MLP=1.665573%；其差值不支持动态 z 必要性。四项预设比较均 NO_GO。 | M5 的局部门控结果未在严格 OOF 上成为稳定独立增益。静态门控初值和补偿函数类仍是限制。 | “门控无信息”的数学等价性结论。 |
| M7 | 36 次内部 OOF。k4 相对 k1 的有门控／无门控 gain +0.017282/+0.030004 pp，但均仅 5/9 正配对，均 NO_GO。 | k4 局部性尚未达到独立必要性门槛。须使用独立校正的 M7_VERIFIED_*（原聚合符号有误并保留）。 | 把旧未校正符号表直接当成机制方向，或局部混合已稳定有效。 |
| M8 | 45 次内部 OOF。Mamba2=1.6485%、reset=1.6589%、local conv=1.6919%、Transformer=1.6749%。carry 对 reset +0.0104 pp，仅 4/9 正配对；相对 local conv +0.0434 pp，但仅 2/3 折和 2/3 seed 正，皆 NO_GO。 | 简单局部网络复现大部分旧总体表现；剩余差异未把优势定位到 carry。local conv 在 long horizon 反而略好。 | 新的独立盲测或 Mamba2 的独有必要机制。 |

M8 的 BatteryMFormer matched adapter=7.5002%，只对应零 condition、CE/EE 置零、固定 SOH100 anchor 的适配路径；其原生 decoder/memory、容量和训练预算不同。不能拿这行替代论文原协议表现，亦不能只同它比较来证明本轮 Mamba 贡献。

## 实际实现位置

- `src/models/m0_anchored_mamba2/model.py:OfficialResidualMamba2`：官方 `Mamba2`／`Block`，四层 d_model128、state64、conv4、expand2、head64；残差、dropout、norm、mask 与 masked mean pooling。
- `src/models/m1_state_audit/model.py:AuditSplitMamba2`：共享官方非融合 convolution＋SSD 路径；`ResetOnlyMamba2` 仅传逐周期独立 `seq_idx`，卷积历史仍连续。
- `src/models/m4_local_mixing/model.py`、`m5_local_gating/model.py`、`m6_gate_information/model.py`：reset 后公式为 `x*(D+Δ*(B·C))`，不是无输入分支；官方安装 `norm_before_gate=False`，SiLU z 先门控再 RMSNorm。
- `src/models/m8_cross_architecture/model.py`：前三类共享原 cycle encoder/head，local conv 通过实际活动 MLP 参数匹配；BatteryMFormer 是单独的 released-architecture adapter。

旧完整模型的 scan 为 Mamba2/SSD：每 head A 是负标量、B/C 含状态维；reset 后 A 的跨周期 carry 不再参与，因而不能把 reset 误当“更短的稳定状态空间”。z 的 SiLU 也不是 [0,1] 的保留概率。

## 运行环境与本轮实现建议

旧历史实际环境为 WSL Ubuntu、Python3.12、torch2.8.0+cu126、mamba-ssm2.3.2.post1、causal-conv1d1.7.0，8GiB RTX4060 Laptop 串行运行。M0 的 32 次正式 fit 累计 1194 epoch、1207.76 秒训练循环时间；该历史量不含预处理、首次编译及环境修复，也不能当作新形状的时间保证。

当前 Windows 解释器的只读检查为 torch2.4.1+cu121、CUDA 可用、同型号 4060，未发现 `mamba_ssm`。最初沙箱内 WSL probe 返回 `Wsl/E_ACCESSDENIED`；随后经授权的只读核验成功，原 Python3.12.3／torch2.8.0+cu126／mamba-ssm2.3.2.post1 与 RTX4060 可用。该拒绝不表示环境不存在，本轮没有据此重装依赖。

若采用纯 PyTorch 参考实现，应明确标注实现版本与 Mamba1/Mamba2 数学配置，不能把近似门控 RNN 叫官方 fused Mamba2。长度100可用并行 SSD／因果核矩阵，逐时间 Python loop 只作合成正确性参考；新代码需前向、参数梯度和 CPU/CUDA 对照，记录实际时间与显存，不能从线性 scan 复杂度推出全模型更快。局部相位 patch 可把曲线100×2×150原点压成各相位15个 token，避免把全部原始点拼成90000个全局 token。

优势是历史对照已把 carry、局部和门控区分，并保留了失败；风险是标签和输入合同改变后不能直接复用旧权重或门槛结果。本轮从头建立同信息 baseline 有价值，但它是新合同的基线再验证，不是架构创新。数值与历史结论的复核置信度高（限于报告／代码）；新 V1.1 结果、运行效率和电化学机制目前均未检验。

## 主要证据

固定上述提交中的 `report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md`、`M1_SELECTIVE_STATE_AUDIT_REPORT.md`、`M2_TREND_HORIZON_TRANSFER_REPORT.md`、`M3_ZERO_TRAINING_DIAGNOSTIC_REPORT.md`、`M4_LOCAL_SELECTIVE_MIXING_REPORT.md`、`M5_LOCAL_GATING_REPORT.md`、`M6_GATE_INFORMATION_REPORT.md`、`M7_LOCAL_MIXING_OOF_REPORT.md`、`M8_CROSS_ARCHITECTURE_OOF_REPORT.md` 及上述模型文件；未合并或改写旧实现与负结果。
