# EO-DDSSM V1 · R3 rev2 四臂集成、训练器实现与工程验收报告

## 1. 执行边界与版本血缘

- **阶段状态**：`R3_rev2` **PASS**；`formal_training_units = 0`、`formal_training_allowed = false`、`target_reads = 0`、`target_scoring = 0`、`source_selection_sealed = false`、`R4 = NOT_RUN`。
- **分支与祖先提交**：分支 `codex/eo-ddssm-v1-repair`，继承已认证 R1 提交 `b64690b4f06121dd66861060cddd336db4287341` 与 R2 提交 `cbf839f172a8313332ba41e96f8fa337044be46d`。所有 R1/R2 代码、测试、报告、8 份静态缓存及历史依赖文件均经 SHA256 核验未改动；旧原型 `scripts/eo_ddssm_v1/run.py`（`fit_unit` 与 `main`）仍处于 `BLOCKED` 状态。
- **源角色身份校验**：仅通过 `source_data.load_role(fold, role, include_physical=False)`（硬限制 `train/val`）读取标签与合法监督，与 `R1_CACHE_MANIFEST.json` 的 `archive_sha256`、`point_mask_sha256` 及电池数（`ISU_ILCC train/val = 392/42`，`MATR train/val = 427/46`）逐一核对一致。

### R3 新增文件清单与 SHA256

| 文件 | SHA256 |
|---|---|
| `scripts/eo_ddssm_v1/model_r3.py` | `58abe3c96bf11306b5f86c70ed1afa7012afeb040616d852111cf52be0046edd` |
| `scripts/eo_ddssm_v1/training_r3.py` | `3a008eb9e4d41f9484351a823977e6b427ec4caae2c4e4a3dcab4d832a0718f9` |
| `scripts/eo_ddssm_v1/r3_acceptance.py` | `c18a70c11dd59bf2d422d97e1abc00970d57ccac22d5eeb7a738eb25a4e737e7` |
| `tests/test_eo_ddssm_v1_r3.py` | `b67ef5dc46ec949126d47009264d46f9d80d4ea3e430beecd5b9fd4b06501f59` |
| `research/eo_ddssm_v1_repair/R3_MODEL_SPEC.json` | `0fc394569b2b7ce0c4cdcd01e71b7a005d32bc72b7b18e746d97096f6b9e9aa2` |
| `research/eo_ddssm_v1_repair/R3_TRAINING_CONTRACT.json` | `5e8ae8ef4ec7b84dfe57f97441d305dc0644e6fc3fd18acfc94c8bcefb049336` |
| `research/eo_ddssm_v1_repair/R3_RUNTIME_PROFILE.json` | `3783a7b0e721f7d3e7fb5be0db07ecceb998465bcf52ca948961ce9da8873902` |
| `research/eo_ddssm_v1_repair/R3_GRADIENT_AUDIT.csv` | `26ed5d61e68da5e89c975b083f4fdaf55a270344d81203c5f4e71e6303785612` |
| `research/eo_ddssm_v1_repair/R3_SUPERVISION_COVERAGE.csv` | `862ddf46262a7502f322f681bcfcd1436f5b4da222cc841491554dca32d2e427` |
| `research/eo_ddssm_v1_repair/R3_SUPERVISION_BLOCKS.csv` | `676f638ee2c9da9bf3e3f4e94226a9df197d93ccdf8ebe61411652b3ec0ddcac` |

---

## 2. 四臂集成结构、参数匹配与无旁路核验

四臂模型在 `scripts/eo_ddssm_v1/model_r3.py` 中从头初始化（CPU deterministic isolated submodule seeds，按 `(seed, semantic_tag)` 派生），共享 64 维 record token、统一有序汇聚（每相位全段均值、真实首/末有效点、4 个固定存储分块 `[0,37),[37,75),[75,112),[112,150)` 均值及有效标记，共 `458` 维）与共同 20 维记录字段（`S_chg/S_dis`、`S_*_valid`、`integrated_dq`、有效标记、`exposure_dq`、`E_valid`、`ref_lookup_ratio`、有效标记、`feedback_ratio`、有效标记）。

| 臂 | 圈内 Module 1 | 跨记录 Module 2（2 层 64 维） | 总可训练参数 | 分模块明细 |
|---|---|---|---|---|
| `M00` | `OrdinaryIntraRecordEncoder`（32 维选择性 ZOH SSM + 因果 `V_prior`）+ 478→64→64 投影 | 全耗散 64 维 SSM | `104,659` | `intra_ctx=1,616`, `intra_ssm=5,312`, `intra_v_head=2,049`, `record_proj=34,816`, `module2=41,728`, `head=19,138` |
| `M01` | 与 `M00` 完全共享结构与初值 | 32 维耗散 + 32 维非负累积 (`a_age=1`) | `104,659` | 同 `M00`；`module2` 每层保留 32 维 `lambda_raw` + 32 维 `age_gain_raw` |
| `M10` | `PhysicalIntraRecordEncoder`（已验收 R2 `ElectrochemicalObserver` + 20→32→32 点编码 + `log1p(E_total)`）+ 488→64→64 投影 | 全耗散 64 维 SSM | `101,459` | `observer=3,409`, `point_encoder=1,728`, `record_proj=35,456`, `module2=41,728`, `head=19,138` |
| `M11` | 与 `M10` 完全共享结构与初值 | 32 维耗散 + 32 维非负累积 (`a_age=1`) | `101,459` | 同 `M10`；与 `M01` 共享跨记录线性层与前 32 维 `lambda_raw` |

- **有效总参数差异**：`max(N_arm)/min(N_arm) - 1 = 104659 / 101459 - 1 = 0.03154`（**3.15%**，远低于 10% 目标与 15% 上限）。
- **物理无旁路审查**：
  - `M10/M11` 直接复用 `observer_r2.FORWARD_ALLOWLIST`（33 字段）；`M00/M01` 使用严格 27 字段白名单 `ORDINARY_FORWARD_ALLOWLIST`，均严格排除 `V_target`、`voltage_loss_mask`、标签及电池/来源身份。
  - `PhysicalPointEncoder` 为独立模块，仅接受固定 20 维张量：`z_open[5]`、`delta_z_read[5]`（入口按 `edge_valid` 清零，不修改 `observer` 原 `delta_z` 与 `E_total`）、`innovation_dynamic/sV[1]`、8 个注册 mask 及 `phase_sign[1]`。无任何原始 VIQ、连续物理量、参考曲线或 100 维摘要直连点编码器、Module 2 或预测头。
  - 共同预测头在真实 `t=0` 检验下严格满足 `queries(t=0) == anchor`；缺口记录在跨记录递推前设置 `(a=1, b=0)` 保持隐藏状态连续迁移。

---

## 3. 单次 Masked Module 1 复用、有效 batch=32 验收与独立四类梯度证据

- **单次前向与调用次数**：每个 `effective batch = 32 / microbatch = 8` 步骤中，完整 `K=100` Masked `Module 1` 仅执行 `4` 次（每 microbatch `1` 次，`tokens[:, :K]` 无 `detach` 切片复用于 `K=40/60/80` 辅助前缀）；`Module 2` 与 `Head` 各调用 `8` 次（主/辅各 4 次）；物理臂 `ElectrochemicalObserver`、参数生成器及 `dynamic_U_ref` 各调用 `4` 次；训练步骤内 Clean 视图调用为 `0` 次。
- **有效 batch 更新验收（8 次临时工程更新）**：在两折 × 四臂（`seed=2024`, `K=40`, 原 FAIR 首个有效 batch=32）的临时从头初始化模型上各完成 `1` 次真实 AdamW 更新（合计 `8/8` 成功，未保留任何权重）。全部更新前梯度裁剪与更新后权重有限且非零移动。
- **独立四类梯度硬门禁（`ISU_ILCC` 32 样本：`q_den=473, a_den100=32, a_denK=32, v_den=29305`；`MATR` 32 样本：`q_den=608, a_den100=32, a_denK=31, v_den=31179`）**：
  - 所有 4 臂均通过 `torch.autograd.grad` 分别独立计算 `L_Q100`（纯 K100 未来 Query）、`L_SOH`（纯 BOTH SOH）、`0.1*L_V`（纯电压辅助）与 `L_total` 的累积梯度（`R3_GRADIENT_AUDIT.csv` 共 512 条审计记录）。
  - **物理臂 `M10/M11` 在两折上**：仅依赖纯 `L_Q100` 与纯 `L_SOH` 时，生成的五个物理参数 `tau/R_chg/R_dis/G_chg/G_dis` 拼接样本梯度范数，以及 `param_fc1.weight/bias`、`param_fc2.weight/bias`、`mode_logits`（及 phase0/phase1 子组）、`gamma_logit`（及 phase0/phase1 子组）均**严格有限且大于 0**（硬门禁 **PASS**）。普通臂 `M00/M01` 的 `intra_v_head` 在纯 SOH 目标下按设计保持 `0.0`，仅在 `0.1*L_V` 路径获得梯度。
  - **仅前向路径干预（`B=8`, `train_masked`）**：保持共同 20 维记录字段（`shared20` 差异严格 `0.0`）与全部 mask 不变，仅置零点编码入口 `delta_z_read[5]`、`innovation_dynamic/sV[1]` 与记录级 `log1p(E_total)[10]`，各臂未来 Query 均有非零响应（`ISU_ILCC__M10` max/mean `7.90e-7 / 2.76e-7`，`ISU_ILCC__M11` `1.52e-6 / 5.23e-7`，`MATR__M10` `1.45e-6 / 6.06e-7`，`MATR__M11` `4.32e-7 / 1.75e-7`；同值重放对照差 `0.0`），证明观测器闭环反馈通道可实际到达未来 SOH 输出。

---

## 4. 离线遮挡辅助监督覆盖诊断（不调参）

对 4 份真实 masked 缓存离线汇总核对：总监督点数与 R1 manifest 完全吻合——`ISU_ILCC train: 373,853 / 1,557,181 (24.01%)`、`ISU_ILCC val: 36,975 / 166,659 (22.19%)`、`MATR train: 416,703 / 1,775,915 (23.46%)`、`MATR val: 43,241 / 191,827 (22.54%)`（明细见 `R3_SUPERVISION_COVERAGE.csv` 与 `R3_SUPERVISION_BLOCKS.csv`）。主要覆盖空间偏置如下：

- **主要不可监督来源为参考网格内部缺口（`inside_ref_gap`）**：例如 `ISU_ILCC train` 中 `phase0` 被遮挡点 `746,814` 内 `559,626` 落于 `inside_ref_gap`、`1,551` 落于 `outside_ref_range`；`phase1` `810,367` 内 `622,151` 落于 `inside_ref_gap`。`ref_unavailable` 在所有切分上均为 `0`。
- **相对电量位置偏置**：在有参考范围内，`ISU_ILCC train phase0` 的 `[0.00, 0.25)` 四分位监督覆盖达 `91.52%`，而 `[0.25, 0.50)` 为 `17.62%`、`[0.50, 0.75)` 为 `23.31%`、`[0.75, 1.00]` 为 `32.02%`；`phase1` 的 `[0.75, 1.00]` 区间无被遮挡支持，而 `val` 中 `[0.00, 0.25)` 区间均无被遮挡样本。
- **电压与块长分布偏置**：0.25 V 区间覆盖呈显著非均匀（如 `ISU_ILCC train phase1` `[3.25,3.50)V` 为 `17.17%`，`[4.00,4.25)V` 达 `100.0%`）；按 `held_v_mask` 连续存储块长统计，`ISU_ILCC train phase0` `16_30_pts` 块数 `31,235`（零监督块 `8,549`）、`06_15_pts` 块数 `7,849`（零监督块 `2,669`）。未覆盖区间不具有直接电压梯度监督。
- **同批工程初值参考误差与损失尺度**（同批 `batch 0`）：普通臂 `M00/M01` 未训练初始 `V_prior` MAE/RMSE 为 `0.04468 / 0.08891 V`（ISU_ILCC）与 `0.04667 / 0.08798 V`（MATR）；物理臂 `M10/M11` 基于观测器先验初值对应为 `0.01868 / 0.06338 V` 与 `0.01759 / 0.05932 V`；`0.1 * L_V` 约占联合损失 `0.5%–1.2%`（此初值仅用于核对尺度，不代表训练后预测表现）。

---

## 5. 实测 GPU 吞吐、显存与 R4 条件预算估算

运行环境：`PyTorch 2.4.1+cu121`，`NVIDIA GeForce RTX 4060 Laptop GPU`，严格 `FP32`（TF32 关闭），`effective batch = 32 / microbatch = 8`，`K=40`，单次 Masked Module 1：

| 单元 | 无更新单步中位数 (ms) | Clip+Step (ms) | `t_train` (s) | 整折 Clean Val (s) | 训练峰值 Alloc / Reserved (MB) | `n=2500` 双种子 (h) | `n=4000` 双种子 (h) |
|---|---|---|---|---|---|---|---|
| `ISU_ILCC__M00` | `603.525` | `89.948` | `0.693473` | `0.182463` | `1343.7 / 1708.0` | `0.9657` | `1.5451` |
| `ISU_ILCC__M01` | `625.974` | `2.664` | `0.628638` | `0.191842` | `1345.4 / 1584.0` | `0.8758` | `1.4012` |
| `ISU_ILCC__M10` | `507.221` | `2.216` | `0.509436` | `0.275301` | `433.9 / 530.0` | `0.7114` | `1.1382` |
| `ISU_ILCC__M11` | `528.553` | `2.290` | `0.530843` | `0.281052` | `436.4 / 538.0` | `0.7412` | `1.1859` |
| `MATR__M00` | `609.362` | `2.430` | `0.611792` | `0.193269` | `1343.9 / 1582.0` | `0.8524` | `1.3638` |
| `MATR__M01` | `613.173` | `3.147` | `0.616320` | `0.205210` | `1345.6 / 1590.0` | `0.8589` | `1.3742` |
| `MATR__M10` | `561.355` | `2.515` | `0.563870` | `0.306484` | `433.2 / 530.0` | `0.7874` | `1.2599` |
| `MATR__M11` | `1439.840` | `5.682` | `1.445522` | `0.793087` | `436.5 / 538.0` | `2.0187` | `3.2299` |

- **R4 串行条件情景估算**（公式 `sum_{fold,arm} 2 * (n * t_train + floor(n/100) * v_fold_arm) / 3600`）：
  - `n = 2500` 步最早早停情景：合计 **`7.8114` 小时**。
  - `n = 4000` 步预算上限情景：合计 **`12.4982` 小时**。
  - 注：`MATR__M11` 本次实测单步出现临时波动（`1.4455 s/步`），且上述估算**不含**进程与数据加载初始化、检查点序列化落盘、长时热降频、外部负载竞争及故障恢复成本；仅作同硬件串行条件规划，不作为完成时间承诺。
- **Clean 验证评分复算**：两折全部 `val_clean`（`42 / 46` 颗电池，分别 `23,230 / 32,741` 个合法评分点）经 `micro=8` 分批拼接与认证评分器对比独立手工计算，最大绝对误差均为 **`0.0`**。

---

## 6. 实测验证命令与尚未完成工作

- `python -m unittest tests/test_eo_ddssm_v1_r3.py -v`：退出码 `0`，`6/6` 测试全部通过（耗时 `26.614s`，`0` 失败、`0` 跳过），验证了四臂共享初值、Module 1/2 数学与缺失迁移、前缀切片梯度一致、极值/NaN 隐藏 V 隔离、非整除与零分母边界、`B=32/micro=8` 单次 Module 1 调用计数及 Clean 评分复算。
- `python -m scripts.eo_ddssm_v1.r3_acceptance`：退出码 `0`，输出 `{"status": "PASS", "stage": "R3_rev2", "formal_training_units": 0, "engineering_updates_succeeded": 8, "target_reads": 0, "target_scoring": 0, "source_selection_sealed": false, "R4": "NOT_RUN"}`。
- **明确未完成内容**：未启动 R4 16 单元（`2 folds × 2 seeds × 4 arms`）4000 步正式预测训练、未生成正式选模封存（`source_selection_sealed = false`）、未读取任何目标测试数据，因此**不存在任何 SOH 目标预测性能结论**。R4 正式训练须等待独立指令后实施。
