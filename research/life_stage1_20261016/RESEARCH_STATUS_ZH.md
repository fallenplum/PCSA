# 电池研究状态索引

分支：`research/20261016-life-prefix-audit`。**当前所有候选维持停止；本轮发布后不自动新开本地实验。** 历史报告保留，下列条目区分性能、证据与可行性，不能把旧报告里的下一轮建议当成当前运行指令。全部相关开发记录已曝光，不重新包装为独立确认集。

| 已完成阶段/轮次 | 当前状态与含义 | 固定发布证据 |
|---|---|---|
| 首阶段数据审计与有限验证 | 完成；历史审计、源内基线和成本试跑，不能当跨域性能或创新达标。旧建议由当前停止状态覆盖 | [1bb473c](https://github.com/fallenplum/PCSA/commit/1bb473c8105f9080ede630393a33d0e00db941d0) |
| TRAIN-only标签复核 | 完成；冻结脚本的外推可合法解释部分告警，来源/口径未知不自动等于坏标签；不改旧标签 | [8d3cded](https://github.com/fallenplum/PCSA/commit/8d3cded5a6e448d1d46874d87401837f59d32685) |
| life_pilot_163924Z | NO_GO；在该固定开发试验中校准接受率未保持，不能靠拒答称达标 | [fd5af3b](https://github.com/fallenplum/PCSA/commit/fd5af3b20af020fa4dad429c35793b7ebd628daf) |
| wave_gain_171722Z | NO_GO_THIS_CONDITIONAL_GAIN_SCREEN；固定波形条件增益门未通过，只约束该筛查，不否定所有波形/任务 | [57597d1](https://github.com/fallenplum/PCSA/commit/57597d1b1add94220e0c21ca01e6939135ae6e99) |
| residual_mechanism_175708Z | INCONCLUSIVE_NO_GO_STOP_SCALAR_WAVE；未隔离出所要求增益，停止scalar-wave；证据不足不能升级为普遍无信息 | [8990ac9](https://github.com/fallenplum/PCSA/commit/8990ac9d1b92d46e9dad7274be1cb093acce1965) |
| trajectory_support_190904Z | 目标/mask支持审计完成；支持边界不等于EOL，数组序号不认证物理循环；不是性能失败，也不证明历史泄漏 | [5352560](https://github.com/fallenplum/PCSA/commit/5352560914e5cf5db10081c8e3263737e6c4c18b) |
| observation_feasibility_194538Z | 十个固定首样本记录级合同PASS；完整实测来源、物理同体及历史严格前缀仍UNKNOWN。合同可用不等于来源认证 | [af76712](https://github.com/fallenplum/PCSA/commit/af7671295823a4a63e4d79b6ab95e0d69eddf187) |
| raw_only_pilot_202007Z | 执行有效性GO；提出的近前缀歧义假设NO_SUPPORT_FOR_PROPOSED_AMBIGUITY，候选停止。MAE/RMSE方向不一致，不能称稳健优势 | [a7091f3](https://github.com/fallenplum/PCSA/commit/a7091f39b50af336e7169439a47d5b64d89b36c5) |
| condition_recurrence_gate_204317Z | NO_GO_EVENT_COVERAGE / STOP_CANDIDATE_NO_EXPANSION；事件覆盖不足，容量位移/回转未检验。0事件不否证回转，UNKNOWN阶段不是无变化 | [cdc1ac5](https://github.com/fallenplum/PCSA/commit/cdc1ac55c24130ebe00010accba214e34f58ea0b) |
| submission_evidence v2 | 证据包完成并保留v1；既有N24/TH1/CP/N43对照纳入，超出已知锚定/归一化/FiLM的新贡献未建立；14项合成合同不是性能实验 | [5a1b821](https://github.com/fallenplum/PCSA/commit/5a1b821797413bbba4ff2ac9565024fd86aa329b) |
| dqv_bounded_214254Z | INFEASIBLE；仅1实体第10观测触发0.146V>0.010V，29未检查，0真实fit、0候选Y、0评分。只否决当前固定设计可检验性，不否证物理坐标方法 | [本轮commit](https://github.com/fallenplum/PCSA/commit/1d868dc6f7fd0c7d085dcf7064f058bcdbfad32d)；[聚合报告](https://github.com/fallenplum/PCSA/blob/1d868dc6f7fd0c7d085dcf7064f058bcdbfad32d/research/life_stage1_20261016/rounds/dqv_bounded_20261016_214254Z/REPORT_ZH.md) |

`STOP`是行动决定；`INCONCLUSIVE`是证据未能区分；`INFEASIBLE`是固定设计未通过输入/支持门，不是性能负结果。实现合同失败也不能冒充性能失败。本轮不是INVALID_EXECUTION，合成42/42通过，冻结规则在真实读取后保持不变。

N46旧路线继续`STOP_PRIMARY`（[原分支提交](https://github.com/fallenplum/PCSA/commit/01439623d7a1065cfbcce8bb04c6bf8fcff9fe63)）；本索引不改写该分支。旧N30、N43、标量寿命和raw-only目标/分数各按自身协议保留，不混排。支持/来源UNKNOWN不由本索引补成认证，也不据当前producer推定历史泄漏。

本轮仅发布6个必要文件及此索引，不读取剩余29实体或候选Y，不拟合、不调阈值、不换记录/阶段，不开始新的本地实验。
