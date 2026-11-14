# SRSR-Physics V2：原始物理特征方案复位与模型实现合同

**状态**：本包包含可运行的 48 维 ICA/DVA 特征提取原型、物理双视图 Adapter、针对 PCSA v1 的 Mamba 集成模块、以及 7 个通过的本地合成单元测试。**未经真实 BatteryLife 数据集验收、真实初始化权重恢复、端到端训练、十域评估；不得宣称研究结果或模型完成复现。**

**源码基线（不得覆盖）：** GitHub `fallenplum/PCSA`，提交 `1052a30b1cfa3c1535b61d8a31890b8d9d860656`，分支 `codex/srsr-physics-feature-state-dynamics-v1`。

**给 Codex 的执行指令：** 请将本包移植进一个**新建的 V2 分支**（不要修改历史 v1 源代码或已封存报告），逐阶段完成 P0 数据验收、物理双视图与 Mamba 接线、P1 公平对照与 P2/P3 机制验证。任何无法访问的数据或不具备辨识条件的物理指标必须按 FAIL-CLOSED 处理。**禁止把 ICA/DVA 等替换成 Q-span、V-median、I-median 并继续声称是原计划。**

## A. 研究问题及 Claim 边界

原 Insight：早期 VIQ 信号的曲线形态、相对变化与工况响应具有不同动态特征；将这些信息在内容路径与选择性 SSM 的状态更新路径中分工，有望更稳健地编码电池早期退化，并对未来长期轨迹外推更有帮助。

1. Insight 是**合理待证假设**，不是既成实证结论。
2. 目标仍为前 K 条**retained records**（严格物理循环的身份尚未闭环）预测未来 SOH 整条轨迹，保留十域、LODO、三种子、多窗口与现有 mask 规则。
3. VIQ 独立输入信息预算不得改变；不可读取未来 SOH、未来真实 Q/V/I、测试来源统计量、未来可用记录长度和未来标签条件。
4. 有物理意义的**观测特征**不自动等于真实微观退化机理标签。禁止将 ICA 峰、DVA 峰、数学隐藏状态命名为已辨识的 SEI、LLI、LAM。
5. **本阶段重点是新物理特征与职责路由的公平比较，不是“是否打赢旧 R0”的单项优化竞赛。** 旧 SR111-Flow 作为历史参照，主要因果对照为相同输入、相同预算下的普通融合和职责路由。

## B. P0 物理特征字典：固定 48 维

输入（每颗电池）：`VIQ.float32 [100,2,150,3]`（通道 `[V, I, Q]`）和 `point_mask.bool [100,2,150]`。这里 phase0、phase1 仍是存储相位编号，不能擅自称 charge/discharge。输出：`float32 [100,48]`，每个 record 的四组各为 6 个数值与对应 6 个有效性指示。原 `ABS/REF/innovation/quality` 设计在 V2 中不再是外部 48 维的语义分组。

| 组 | 六个数值特征（按代码索引） | 语义与条件 |
|---|---|---|
| G0 `observed_curve` | 两相位 Q-span (2)、V-span (2)、中间 throughput 对应 V (2) | Q(V) 的可测几何；完整的相位有效连续片段为前提 |
| G1 `ICA` | 各相位 dQ/dV 主峰相对电压位置 (2)、峰高 (2)、峰宽 (2) | 仅连续恒流、V/Q 近单调及峰稳定的片段有效 |
| G2 `DVA` | 各相位 dV/dQ 主峰相对 Q 位置 (2)、峰高 (2)、峰宽 (2) | 同 G1；峰不可辨识就 mask=0 |
| G3 `voltage_response_proxy` | 两相位匹配 SOC 电压差 q25/q50/q75 与面积 (4)、两个电流阶跃 V/I 响应 (2) | **需独立证实相位 SOC 对齐或快速采样时钟后才开放**，否则 6 个 availability=0，绝不伪造数值 |

总计 4×(6 values+6 availability)=48。G3 未认证时可全缺失，这是一项应被报告的**数据条件失败**，不是偷偷用普通统计值替代的理由。

当前仓库已有 `grid_time` 与原始样本子集的 provenance，但真实 calendar/time、相位角色、SOC、电池内部机制真值尚未全队列认证。G3 的开关只能由数据鉴定清单决定，**绝不能因实验性能选择开启**。

### ICA/DVA 提取严格要求

- 只用单条 record 中相邻、合法且连续的 point_mask 支持；不跨缺口拼接。
- 筛选近似恒流片段，验证 `I` 变异系数、`Q` 与 `V` 单调性、片段长度和覆盖电压/容量范围。
- 使用单调曲线的平滑插值和数值导数；主峰必须具有足够显著性和内部支撑，不能把端点的插值噪声当成峰。
- 对 ICA/DVA 峰位、峰宽计算单位/坐标身份，区分相对位置与真实电压/容量；同一种峰在跨化学体系未必可对齐。
- 最重要的是生成**真实数据源×特征维度的覆盖率表**，必须包括 G0/G1/G2/G3 的每个特征，而不仅是一个总体“P0 PASS”。
- 本包实现是**最低可运行原型**：移动平均 + 梯度 + 峰检验不是实验室黄金标准。Codex 需以已登记规则完善噪声鲁棒性，例如与 Savitzky–Golay / PCHIP 的匹配扰动测试；更新必须记录方法版本并重新运行全部单元测试。

### 数值与泄漏约束

- 构造特征只用当前 record 的有效 V/I/Q 点，历史变化只用 `<= n` 的过去记录。
- 标准化仅 `source-train` 数据拟合；R2 新特征的标准化不得使用 target/test 分布、未来标签、数据集标识。
- 不能因为数据完整读取过全寿命 PKL，就允许特征计算读取未来的 records；追踪上游 mask 依赖与前缀实际来源。
- `availability` 必须参与模型，缺失不能被当成观测到 0 的物理值。
- P0 报告保留两种身份：`retained-record coordinate` 与 `verified physical cycle/time`。前者不能包装为后者。
- 对恒流筛选、导数噪声、fragment 支持和相位对齐进行 source-only 资格审计；大量缺失的指标不得宣称得到广泛物理监督。

## C. 双视图与模型架构：先实现，再实验

不得将上述 4 个物理组当成旧版 v1 的 `ABS, REF, innovation, quality` 直接接进旧 `PhysicsFlow._features`。这会产生**语义错位**。

数据处理公式：

`p[n]` 为 24 个观测描述子，`m[n]` 为其各自的 24 个可用性指示。

`P_abs[n] = p[n] * m[n]`（source-train robust scaling 后使用）。

`P_rel[n] = (p[n]-p[first_valid]) * m[n] * m[first_valid]`（每个特征独立的首有效参考）。

`P_innov[n] = (p[n]-p[previous_valid]) * m[n] * m[previous_valid]`（仅前一有效记录，**不得称 d/d物理时间**）。

`P_quality[n] = availability aggregation and point_mask provenance`（可靠性辅助，而非某个电化学物理状态）。

模型计算路径：

```text
VIQ Raw [B,100,2,150,3] ------------> 原有 VIQ frontend ---------------------> Raw tokens
      |                                           |
      |-> PHYSICS_48 v2 [B,100,4,(6+6)]         |
                  |                               |
                  |-> 原物理描述编码 -----------> Content addition ------------> input x / gate / residual
                  |-> 自参考动态编码 -----------> Delta selector --------------> Δ / Abar
                  |-> 相邻有效变化编码 ---------> Write selector --------------> B / input-write
                  '--> 可用性+物理综合编码 ------> Read selector ----------------> C / state-readout
                                                                                     |
                                   原有原始 Flow (保持不变) <---- SRSR-Mamba 记录表征
                                                                                     |
                                                                    SOH full trajectory
```

本包 `dual_view.py` 和 `model.py` 提供一个**研究用的可接线版本**；原 Raw / N 视图继续保留，新的物理视图只作受控条件增强。原版 flow decoder 暂不变。`model.py` 的 `build` 支持同容量两组：

- `PHYSICS_V2_FUSED`：同 48 维输入 + 同 Adapter，普通统一融合，全部 SSM 选择参数读取同一个融合表示。
- `PHYSICS_V2_ROUTED`：同输入 + 同 Adapter，物理绝对、相对、创新、可用性在内容/Δ/B/C 中分工。

每个 arm 必须使用相同分割、特征 scaler、输入信息、优化预算与选模规则。 **同一 VIQ 的确定性特征重表达不是增加了独立观测信息。** 所有模型要记录 trainable/effective 参数量、有效梯度和延时。

### 物理理论支持的边界

- Q(V) / ICA / DVA / VIQ 对电池退化包含可观测线索，是设计动机。
- `Delta←relative`, `B←innovation`, `C←reliability` 是**待验证的工程性路由假设**，不可以写成由电化学第一性原理严格推出。
- 更深的机理 ODE 必须证明变量与可获得物理观测一致，不能仅因为加入可微方程就认为隐状态有真实化学语义。

## D. 必须先完成的工程验收

将包中三个模块导入新分支（不得覆盖 V1），并运行：

```bash
python -m pytest -q tests/test_srsr_physics_v2_features.py tests/test_srsr_physics_v2_dual_view.py
python -m compileall -q scripts/srsr_physics_v2/
```

**以上只覆盖合成样本；不得作为真实数据/真实模型验收。** Codex 还必须在真实仓库完成：

1. 在已有审计允许的原始 VIQ 上复算至少审计池中的 23 个供应 PKL 和 576 个 prefix trace 的特征，记录逐特征 availability 分布与 provenance；如真实数据无法访问，明确 `BLOCKED` 而不是造覆盖率。
2. 对 10 个来源分别报告 ICA/DVA 的有效 record 比例和电芯比例、从原始数据到峰检测的失败原因；应报告两种相位分别结果。
3. 前缀不变性：第 40/60/80 圈以后全部改写成 `NaN`，此前全部 48 维数值和掩码逐位不变。
4. 缺失不变性：所有 `point_mask=0` 的输入改成极端随机值，全部输出逐位不变。
5. 频段/单位/方向健壮性：阶跃电流、倒序相位、Q 重置、连续支持碎片、异常采样、平坦 V–Q、噪声峰均应 FAIL-CLOSED，无 inf/nan。
6. 源训练专属 scaler 验收：完全改写 target/test 数据时 source scaler 的全部统计量及 SHA 不变。
7. 在真实认证初始权重上运行 `PHYSICS_V2_FUSED` 与 `PHYSICS_V2_ROUTED` 的 forward + backward smoke，验证 `Δ/B/C` 与新 Adapter 参数真实接到长期 SOH 监督，并确认 shape [B,T,64] 到 token 广播正确。
8. 对同一旧 checkpoint/输入，当新物理分支全部屏蔽时，解释并测量 V2 与原模型的剩余差异（不得虚称 bitwise-identical）。
9. 所有新输出工件使用 `v2/` 目录与新的研究锁；禁止原地修改 v1 `results/srsr_physics_v1` 的封存评估。

## E. P1 实验：真正检验原 Insight，不预设新方法一定胜出

**首要主要比较**（非老 R0）：

`PHYSICS_V2_ROUTED` vs. `PHYSICS_V2_FUSED`：固定 48 维物理观测输入、相同 raw VIQ、相同模型容量/训练预算及 Flow。

其次再做：

| ARM | 输入 | 编码/选择结构 | 目的 |
|---|---|---|---|
| V0 | 原 VIQ | 旧 SR111 | 仅历史参照，重用合规历史证据 |
| V1 | 原 VIQ + 物理 48 | 同容量普通融合 | 测新增物理描述是否有价值 |
| V2 | 与 V1 相同 | 物理自参考的 SSM 路由 | **验证核心 Insight** |
| V3 | 与 V2 相同，ICA 组置缺失 | 同 V2 | ICA 是否必要 |
| V4 | 与 V2 相同，DVA 组置缺失 | 同 V2 | DVA 是否必要 |
| V5 | 与 V2 相同，曲线几何组置缺失 | 同 V2 | 容量/电压几何是否必要 |
| V6 | 物理代理错配/置乱 | 同 V2 | 排除缺失模式与额外容量导致的虚假收益 |

**注意**：如未认证 G3，不能做“去掉极化”的有意义消融；应直接报告 G3 无支持。特征选择及提取超参数不得用 target 分数调节。

建议先只在预登记的 source-internal 开发协议中跑单种子筛选并保存全矩阵；之后只对预登记候选执行十域三种子确认，防止把多次扫描当未见确认。正式确认应包含逐域、逐种子、近端/中端/尾端、多种误差指标与置信区间。所有结果包括零收益/负收益必须保留。

当 V2 优于 V1 且不同来源方向较稳定时，才能研究这种信息分工是否在统计上有效；即使如此，也**不能**直接宣称真实 LLI、LAM 状态已辨识。

## F. P2 机制验证

只在真实模型就绪后进行。将旧 P2 的 `capture_selection` 复用于 V2，记录：

- Δ_t、Abar_t、有效 memory retention / kernel；
- B_t 的写入状态增量，C_t 的读取状态响应；
- 组级特征真值、confidence mask、每条曲线的 ICA/DVA 提取质量；
- 固定权重、等支持扰动（不跨数据集/工况置乱），并显示 OOD 插值风险；
- 源域固定效应控制、不同seed与不同电池重复性。

最关键的 P2 对照是**同物理特征输入下 V1 vs V2 的行为差异**，而不是 V2 与旧 V0 的原始 MAPE 差。`Δ/B/C` 通道范数受潜状态坐标变换影响，不要直接解释成电化学反应强度。

## G. P3 动力学：候选模型，不要提前用固定 sqrt 头取代主任务

- 原 SRSR / V2 的 Flow 应作为明确基线，保持整个早期观测协议；
- 软约束 loss 与物理可微动力学分别建模，逐项隔离；
- 动力学从最小可辨识有效损伤状态开始，明确时间轴当前只是 retained-record，不可称真实 SEI 微分方程；
- 固定 `sqrt` 只表达特定凹累计增长，不能自动表达 knee/加速退化；若拟使用新阶段动力学，需先以现有数据做可辨识性与函数族覆盖审计，并对 OOD 拟合风险给出边界；
- 任何物理状态从概念名变成真实量，都需要独立诊断或者相应的实验干预证据。

## H. 交付格式与停止条件

每阶段输出：`PROTOCOL_LOCK.md`、`P0_REAL_COVERAGE.csv`、`P0_FAILED_FEATURE_REASONS.csv`、`P1_SOURCE.csv`、`P1_TARGET.csv`（仅符合封存时序才生成）、`P2_MECHANISM.csv`、`P3_DYNAMICS.csv`、`FINAL_AUDIT.md`、SHA清单、代码补丁与启动命令。

严禁：用 v1 的 48 维摘要冒充上述 48 维；改写失败样本为“物理 0”；按 target 表现选择 ICA/DVA 平滑参数或训练分支；把“真实梯度存在”说成“真实化学状态可解释”；重复已完成的旧 SR-111 Δ/B/C 八组与旧 Flow/Shared Query MLP 消融。

## I. V2 原型当前可复现的本地状态

- `scripts/srsr_physics_v2/features.py`：已实现 48 维四组结构与 fail-closed 导数峰检测原型。
- `scripts/srsr_physics_v2/dual_view.py`：已实现 prefix-causal absolute/reference/innovation 条件化、梯度可达。
- `scripts/srsr_physics_v2/model.py`：针对旧 `PhysicsFlow` 的 **V2 路由 vs 同参数普通融合** 接线类与构造器，依赖仓库真实模块和授权初始化存档。
- `tests/*`：本地 7 项合成测试通过、模块 py_compile 通过。
- 当前**未**接入 PCSA 训练驱动、未跑仓库端到端 smoke、未对真实数据作峰覆盖率计算、未完成任何新模型训练，不能宣称 V2 验证有效。
