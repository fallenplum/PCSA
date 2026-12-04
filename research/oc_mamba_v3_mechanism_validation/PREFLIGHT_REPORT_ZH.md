# OC-Mamba V3 正式训练前 Preflight (G1–G5) 验收报告

- 规范版本：`oc_mamba_v3_mechanism_validation_v1`
- 执行分支：`codex/oc-mamba-v3-mechanism-validation`
- 硬件与数值精度：`NVIDIA GeForce RTX 4060 Laptop GPU`，严格 `FP32`（`TF32 off`）
- 锁定文件：[EXECUTION_LOCK.json](EXECUTION_LOCK.json)（SHA256 `e2ef749bfe8ac45de545179682d567f5790d08b77a6ad577b6189bd0039648e4`，严格 `target_reads = 0`）

---

## 门禁 G1–G5 验证汇总

| 门禁 | 验证项 | 实测关键指标 | 结论 |
|---|---|---|---|
| **G1** | 数据因果性与 Route-10 Anchor 全链冻结 | 全 4 折×种子 ×4 前缀 (`K40/60/80/100`) 上 `max|Anchor_A1/A2 - Anchor_A0| = 1.192e-07`、`max|a0 差| = 1.192e-07`；损坏 `>=K` 记录产生差异 `= 0.0`；`101,459` 冻结参数优化器排除且梯度全 `0` | **PASS** |
| **G2** | A1/A2 参数对称、初始态与真实任务梯度 | `trainable_A1 = trainable_A2 = 25780`（零占位死参数：`task_gradient_nonzero = 25780`）；全 4 组 `fold×seed` 初始 `state_dict` SHA256 与 A1/A2 严格一致（`init_sha_A1 == init_sha_A2`）；零权重修改 | **PASS** |
| **G3** | 仿射扫描等价、物理上下界与合成响应 | 并行/顺序扫描最大前向差 `A1: 1.192e-06` / `A2: 1.431e-06`，梯度差 `<= 2.235e-08`；A2 合法 `K_d ∈ [0.5451, 0.5478]`，`m_Q=0` 时增益严格 `0.0`，缺失 `rv=0` 状态保持差 `<= 1e-7`，衰减正状态/活化负状态均通过 | **PASS** |
| **G4** | 防旁路与物理状态输出依赖 | 归零 `d/r` 状态引起 Change 偏移 `A1=0.0005`、`A2=0.0002`；归零 `z` 引起偏移 `A1=0.0000`、`A2=0.0000`；无 `early_summary` 直连 | **PASS** |
| **G5** | 真实源训练整批、冻结等价加速与断点恢复 | Live 全链路 vs 冻结锚包前向损失差 `<= 0.000e+00`，梯度差 `<= 3.725e-09`；显存峰值 `<= 275.4 MB`；`atomic_torch_save` 断点回读 SHA256 一致 | **PASS** |

## 锁定参数范围声明（source-only preflight 后锁定）
- `K_d,k`: `[0.05, 0.95]`（`0.05 + 0.90 * sigmoid(g_d)`，`m_Q=0` 时严格 `0`）
- `K_r,k`: `[0.0, 50.0]`（继承 V2 已认证速率增益尺度，真实源批验证梯度与参数有限无溢出）
- `gamma_k ∈ [0.2, 8.0]`, `lam_z ∈ [0.5, 20.0]`, `delta = 0.001`
- 所有正式 `val_clean` 选模、`selected.pt` 复核、`test_clean` 推理与物理诊断均通过完整端到端 `model.forward()` 执行。

详细机器审计文件见 [ANCHOR_FREEZE_AUDIT.json](ANCHOR_FREEZE_AUDIT.json) 与 [PARAMETER_PARITY_AUDIT.json](PARAMETER_PARITY_AUDIT.json)。
