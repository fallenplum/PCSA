# EO-DDSSM P1-B0 + P1-B-Preflight 协议锁（v1）

- **基准仓库与提交**：`fallenplum/PCSA`，`22ca5efddbf543dd9130f80ceef84537be9850df`（`codex/eo-ddssm-p1a-p2a-rev2`）
- **本轮分支**：`codex/eo-ddssm-p1b-preflight`
- **任务边界**：仅执行 P1-B0（零训练离线重组与源验证 Jacobian 复算）、P1-B 非对称反馈路由实现、以及 P1-B-Preflight（退化等价性、反馈路径隔离、前缀复用、服务器单卡性能验收、100 步冒烟与隐式 Anchor 漂移监控）。**严禁启动 P1-B1 正式训练、P2-A rev3、P2-B 或 P3 十域实验**。
- **执行设备**：全部实验在远程服务器 NVIDIA RTX A6000（48 GB）上执行，不使用本机 RTX 4060。

## 1. 硬协议锁定

- **输入与参考**：仅 K100 VIQ + point-level Mask；参考统计仅使用前 20 圈；禁止真实 SOH 历史、额定容量或任何非法推理输入。
- **目标域强隔离**：全程 `target_reads = 0`，仅读取已认证的 `source-train` / `source-val` 划分与 R1 静态缓存；沿用历史认证评分器 `scripts/signal_only_4lodo_epo/metrics.py`（SHA256 `1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc`）。
- **训练配方与模型预算锁定**：
  - `lambda_V = 0`（无电压辅助损失，无额外隐式 Anchor 监督、视图一致性损失或正则项）。
  - FP32（`allow_tf32 = False`），FAIR batch 顺序（`FAIR_SEED_SALT = 20261030`），AdamW（`lr=3e-4, wd=0.01, betas=(0.9, 0.999), eps=1e-8`），`grad_clip = 1.0`。
  - `effective_batch = 32`，`microbatch = 8`，保留 `K40/K60/K80` 轮换辅助前缀（`aux_weight = 0.25`）与 `VALIDATE_EVERY = 100`。
  - 四臂严格共享全部可训练参数，预期可训练参数量均为 **`101,459`**（必须独立复算）。

## 2. 四臂路由与双视图复用定义

令 `H0` 为清零历史 16 个反馈读出槽（`delta_z_read[5]`、`innovation_dynamic/sV[1]`、`log1p(E_total)[10]`）的反馈关闭视图，`H1` 为保留 16 个反馈槽的反馈开启视图：

```text
a_i    = A(H_i)
D_j(t) = f(H_j, a_j, t) - f(H_j, a_j, 0)
y_ij(t)= a_i + D_j(t)
```

| 臂名 | Anchor | Change | 视图计算路径 |
|---|---|---|---|
| `Route-11` | `a1` | `D1` | 单视图 `H1`，直接复用 `M10-NoVoltageLoss` 历史路径 |
| `Route-00` | `a0` | `D0` | 单视图 `H0`，直接复用 `M10-DoubleOff` 历史路径 |
| `Route-10` | `a1` | `D0` | 每 microbatch 仅执行 1 次 Module 1 闭环观测器，复用 `obs_out` 构建 `H0/H1`；`D0` 保留内生 `a0`（禁止 detach） |
| `Route-01` | `a0` | `D1` | 每 microbatch 仅执行 1 次 Module 1 闭环观测器，复用 `obs_out` 构建 `H0/H1`；`D1` 保留内生 `a1`（禁止 detach） |

## 3. 停止与晋级门禁

- 任一硬验收（退化等价性、反馈路径隔离、前缀因果不变性、参数量、数值有限性、`target_reads = 0`）失败则输出 `FAIL`，禁止进入正式训练。
- 即使全部硬验收 `PASS`，本轮仍严格停止于正式训练启动前；后续 P1-B1 固定为 `Route-10 / Route-01 × ISU_ILCC / MATR × 2024 / 1234`（共 8 个新增正式单元，复用已有 `NoVoltageLoss`/`DoubleOff` 作为 `Route-11`/`Route-00`）。
