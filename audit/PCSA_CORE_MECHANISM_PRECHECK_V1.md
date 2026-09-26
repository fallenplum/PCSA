# PCSA Core Mechanism & Observable Degradation State Audit V1 — Precheck

生成时间：2026-09-25（本机执行前预检）

## 1. 代码与仓库锁定

- 工作目录：`D:/develop/patchtst/battery_ai/battery-tsfm-bdtf-paper`
- 当前分支：`codex/finalize-pcsa`
- 当前 commit：`43071587a34a39ef688d0e7465d2018d37dd4d99`
- `pcsa/main`：`43071587a34a39ef688d0e7465d2018d37dd4d99`
- `origin`：`fallenplum/battery_prediction`；当前 checkout 不是远端仓库名 `fallenplum/PCSA`。本阶段以当前代码和 manifest 为事实来源，不静默改 remote 或重写历史结果。
- 当前工作树已有用户此前实验修改（baseline 调度、CPTransformer seed42 汇总、失败记录等），本阶段不覆盖这些修改。

## 2. 当前 Full / PCSA-NoPattern 配置

### Full（`configs/paper_models.json`）

- frozen Moirai/LoRA feature source（正式 Full；No-LoRA 另有 feature source）
- `hidden_dim=128`, `temporal_layers=2`, `n_heads=4`, `anchor_count=128`, `dropout=0.2`
- `epochs=40`, `patience=15`, `batch_size=512`, `learning_rate=5e-4`
- `adapter_variant=stage_conditioned_pattern`
- `trajectory_decoder=dual_coordinate`
- `trajectory_baseline=last_soh`
- StagePyramid bins 为代码固定 `(1,4,8)`；输出轨迹长度 5000；主评价 K=100，K=10/25/50 辅助。

### 历史 PCSA-NoPattern（`configs/mechanism_ablation_v1.json`）

- 与 Full 共用上面的 hidden/layers/heads/anchors/dropout/训练超参、Li LODO 和 seed=2024
- `adapter_variant=stage_conditioned_pattern`
- `trajectory_decoder=dual_coordinate`, `trajectory_baseline=last_soh`
- 历史 `functional_ablation=no_pattern`：现代码把 pattern summary 置零并冻结 pattern summary projection；本阶段新 six-variant 结果不写回该旧目录。

## 3. 当前 11D Observable Degradation State（以代码为准）

`MultiScaleDegradationState` 的索引顺序：

| index | 语义 |
|---:|---|
| 0 | 当前标准化 SOH（绝对 SOH_t） |
| 1 | Δ5 SOH：`x_t-x_(t-5)` |
| 2 | Δ5 CE |
| 3 | Δ5 EE |
| 4 | Δ25 SOH：`x_t-x_(t-25)` |
| 5 | Δ25 CE |
| 6 | Δ25 EE |
| 7 | Δfirst SOH：`x_t-x_1` |
| 8 | Δfirst CE |
| 9 | Δfirst EE |
| 10 | visible progress：可见 rank / 可见 prefix length |

差分索引采用 `(t-lag).clamp_min(0)`，因此 t<5 或 t<25 时，lag 差分退化为相对首周期差分；state 和 pattern 输入都先 clamp 到 [-5,5]，无效周期置零。代码仅把绝对 SOH 放入 state，绝对 CE/EE 未单独放入。

## 4. Forward 路径核对

- Moirai cycle representation 经 `moirai_projection`；物理输入仅在 generic variant 进入 physical gate，stage-conditioned variant 保持 Moirai token。
- token 由当前 token、相对首 token、相对前一 token 拼接后进入 `delta_projection`，再加 cycle position。
- stage-conditioned 路径计算 11D state；当前 `stage_conditioned_pattern` 还计算 12D `PrefixDegradationPattern`，把 pattern summary 广播到每个 cycle token，与 state 拼接后进入每个 `DegradationConditionedBlock`。
- `DegradationConditionedBlock` 当前由一个 condition MLP 产生 attention scale/shift 和 FFN scale/shift；两条路径都用 `value*(1+0.5*tanh(scale))+shift` 调制。
- `StagePyramidPool` 用 `(1,4,8)` 汇聚 13 个 stage token；之后拼接 mean token、可选 state summary（mean+last，共 22D 后投影）、可选 pattern token（12D 后投影），以及 prefix-ReVIN 时的 absolute summary。
- `dual_coordinate` head 同时计算 absolute 与 `r(t)+last SOH` residual 分支，用 anchor 插值 gate 融合；本阶段保持该 decoder、last-SOH anchor 和 stage pyramid 不变。

## 5. 已有证据、可复用内容与缺口

可复用但不覆盖：

- `cache/fold_corpora/*.npz`、`data/paper_canonical_data_v1/splits/li_lodo/*.json`、各自 manifest：作为 ODS 只读审计与新实验输入锁。
- `results/MECHANISM_ABLATION_V1_*`、`report/MECHANISM_ABLATION_V1_K100_REPORT.md`：历史 A0-FM/Full/NoPattern 单种子证据，仅作为背景；未证明本 prompt 的 six-way path decomposition。
- 既有 Full/No-LoRA formal results、sealed test artifacts、baseline DONE：只读，不重跑、不改写。

缺失、必须新增：

- clamp duplication 与 11D state 每 fold source-train 的统计、相关矩阵、有效秩/条件数；
- `pattern_mode`、`state_modulation_scope`、`use_state_summary`、11D mask 的路径级开关和 gradient audit 测试；
- NoPattern 六变体、seed=2024、10 Li LODO folds 的 validation-only development pass；
- candidate lock、sealed mechanism evaluation、paired hierarchical bootstrap、最终五问决策文件。

## 6. 结果隔离与保护边界

本阶段新输出只允许写入：

- `audit/PCSA_CORE_MECHANISM_PRECHECK_V1.md`
- `scripts/audit_observable_degradation_state_v1.py`
- `results/ods_audit_v1/`
- `configs/pcsa_core_mechanism_audit_v1.json`
- `results/pcsa_core_mechanism_v1/`
- `report/PCSA_CORE_PATHWAY_DEV_V1.md`
- `report/PCSA_CORE_MECHANISM_V1_K100_REPORT.md`
- `report/PCSA_STATE_CONTENT_NEXT_EXPERIMENTS.md`
- `FINAL_DECISION.md`
- 相关新增/更新单元测试和最小模型代码。

保护目录/文件：已有 `results/MECHANISM_ABLATION_V1_*`、正式 baseline `DONE.json` 和 split manifests、`results/final_*`/sealed test artifacts、历史 reports、`configs/paper_models.json` 的正式锁定 Full 配置，以及当前 baseline 调度修改。不得删除、覆盖、改 split 或使用 Na/Zn label 参与开发选择。

## 7. 新实验规模与资源估计

- Phase A：10 folds，零训练；每 fold 仅 source-train batteries，预计 <2 分钟 CPU、<1 GiB GPU（实际不申请 GPU）。
- Phase C1：6 variants × 10 Li LODO folds × seed 2024 = 最多 60 fits；每 fit 固定 K=100 主指标并保存 K=10/25/50 validation 辅助指标，outer test sealed。
- 单机 RTX 4060 Laptop GPU：总显存 8188 MiB；预检时 baseline 约使用 5602 MiB、GPU utilization 约 50%，剩余约 2.6 GiB。Full hidden=128、batch=512、100-cycle token 的机制 fit 预计与 baseline 并行存在 OOM 风险；因此先做单 fold smoke。若日志或进程出现 CUDA out-of-memory，立即停止 baseline 进程树，清理 GPU 后机制实验串行运行。
- 按历史 40 epoch/15 patience 协议，单 fit 运行时受数据集与 validation 影响，暂估 10–60 分钟；60 fits 总量预计为数小时至数十小时，实际以 smoke wall-clock 记录为准。不得用估算替代完成标记。

## 8. Prompt 与代码事实冲突

- Prompt 使用仓库名 `fallenplum/PCSA`，当前正式 checkout 的 origin 是 `fallenplum/battery_prediction`，但 `pcsa/main` 与当前 commit 一致；不做仓库迁移。
- Prompt 将 pattern off 描述为同时关闭 conditioned pattern 与 fusion pattern token；现有旧 `no_pattern` 只对 pattern summary 做 zero/freeze，conditioned state 仍保留固定宽度输入。本阶段将增加最小 config-driven bypass/freeze 开关并保留宽度以便可审计。
- Prompt 要求 state summary off 保留受控结构；当前构造函数按 variant 决定 fusion token 数。本阶段对新机制 variant 保留对应 fusion slot 并功能清零，避免改变其他层宽度。
- 代码当前 DataLoader `num_workers=0`；新机制训练先保持既有训练协议，资源问题单独记录，不借机改变超参。

## 9. 开始条件

本文件生成后，先运行 Phase A 只读 ODS 审计并检查结果完整性；只有该审计和最小路径单元测试通过后，才启动单折 smoke。outer test 在 C1 全程不读取。
