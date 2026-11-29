# EO-DDSSM P1-B3 rev2 协议锁定说明

- **协议版本**：`eo_ddssm_p1b3_rev2_v1`
- **锁文件 SHA256**：`69b73694e3c1ff7c4f0ad0add4a49eb5700d267f9f39e74562e603dad1ae6dc6`
- **参数量硬锁**：`101,459`（保持共享骨干、电化学观测器、`FutureReadoutHead`、`Route-10` 非对称路由及 `lambda_V = 0`；无 KRH、LayerNorm、Adapter、detach 或视图一致性损失）
- **实验矩阵（8 新增正式训练单元）**：
  - `B3-C0`：原始 `Route-10`（`lambda_delta = 0.0`）
  - `B3-C1`：`Route-10 + Direct Degradation Supervision`（`lambda_delta = 1.0`）
  - 双折 `ISU_ILCC` / `MATR` × 双种子 `2024` / `1234`，全部从正式初始化重训。
- **真实源域伪外推锁定边界（锁定前 `source_val_reads = 0`、`target_reads = 0`）**：
  - `source-train` 按电池做确定性域分层 80/20 划分（`INNER_SPLIT_SEED = 20261128`）：
    - `ISU_ILCC`：`inner_fit = 313`，`inner_select = 79`；预设 `80%` 分位数通过全部样本可行性门槛，锁定 **`C_cut = 988`**（`K40` 最大 `t_head = 0.948`，`K100` 严格相对时间支持外为 **`c >= 1049`**）。
    - `MATR`：`inner_fit = 341`，`inner_select = 86`；预设 `80%` 分位数通过全部样本可行性门槛，锁定 **`C_cut = 1335`**（`K40` 最大 `t_head = 1.295`，`K100` 严格相对时间支持外为 **`c >= 1396`**）。
  - 主任务与全部辅助前缀在训练与 `inner_select` 选模中均严禁读取 `c > C_cut` 的标签；原始 `source-val` 全程封存，仅在全部 8 个单元完成选模封存后做一次性伪外推评价；全程 `target_reads = 0`。
