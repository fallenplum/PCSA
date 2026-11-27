# EO-DDSSM V1 · R2 rev3 可微圈内电化学观测器与验收报告

> **阶段边界声明：正式训练 0 次、optimizer 更新 0 次、目标读取 0 次、目标评分 0 次、未生成选模封存（`source_selection_sealed = false`），R3/R4 尚未执行。**

## 1. 基线绑定与 R1 身份核验

- 分支：`codex/eo-ddssm-v1-repair`
- R1 基点提交：`b64690b4f06121dd66861060cddd336db4287341`（已核验为当前 HEAD 祖先；`ace9a9c347e97582a80e6ca711d655251bff2579` 与 `9796f7ebe6a6d315e845884c0b7b5257a6fee36f` 亦为祖先）
- R1 工件保持零修改且校验通过：
  - Schema 版本：`eo_ddssm_v1_r1_static_cache_v1`（8 份 `.npz` 静态缓存 SHA256 与 `R1_CACHE_MANIFEST.json` 一致）
  - `R1_ACCEPTANCE.json`：`0bbd97a642f65177c6a17b353645ebe423b3289c5f4773fcf594bf5ed8fead7e`
  - `R1_SOURCE_CALIBRATION.json`：`a61fa6a5beb0623eb8e273637d087f13ff72d84432f8d2733dbf6163b8d7ed40`
  - `R1_CACHE_SCHEMA.json`：`1f99d1524168af693084bfb21a89c75b6771fede766022075bf48e2aae3bb91e`
  - `R1_CACHE_MANIFEST.json`：`a79c66e60159f0e6c1ad35cf54d92d9d2c8d4f9ef0bd6aa3afca9e7ee68ed528`
  - `R1_REFERENCE_REPLAY.json`：`a1a29e182aca5c0d0a038ef6091a20f446a985d1d5707b1956543f565908f0ac`
  - `R1_REPORT_ZH.md`：`d4a96bbad98af74406c74b149781d6deec252f28eb0e6d58778466aa81dcba4c`
- 旧原型入口 [scripts/eo_ddssm_v1/run.py](../../scripts/eo_ddssm_v1/run.py) 保持阻断（抛出 `BLOCKED`）。
- R2 新增代码与回执 SHA256（见 [R2_ACCEPTANCE.json](R2_ACCEPTANCE.json)）：
  - [scripts/eo_ddssm_v1/observer_r2.py](../../scripts/eo_ddssm_v1/observer_r2.py)：`201287155c18856b8ca4aa33391f0bdf49ce31f8f20ba757f6bdf090a3faeb16`
  - [scripts/eo_ddssm_v1/r2_acceptance.py](../../scripts/eo_ddssm_v1/r2_acceptance.py)：`510a9c5dbc71e0fc53f6876b0613a87e73b7cc550601358403a0782c99dd7cfc`
  - [tests/test_eo_ddssm_v1_r2.py](../../tests/test_eo_ddssm_v1_r2.py)：`5c31f23b89b7bdc80294a154c2f294fbe569725c36de23191be3d5b1a3ed0817`
  - [R2_MODEL_SPEC.json](R2_MODEL_SPEC.json) / [R2_REFERENCE_REPLAY.json](R2_REFERENCE_REPLAY.json) / [R2_RUNTIME_PROFILE.json](R2_RUNTIME_PROFILE.json)

## 2. R2 rev3 实现规格与数据边界

`ElectrochemicalObserver`（共 `3,409` 个可训练参数）独立实现于 [observer_r2.py](../../scripts/eo_ddssm_v1/observer_r2.py)，不包含数据加载或训练循环，严格执行以下边界：

1. **前向白名单隔离**：`forward` 仅接受 `FORWARD_ALLOWLIST` 规定的 33 个纯输入/几何字段；包含 `V_target`、`voltage_loss_mask`、`orig_v_valid`、`Qref`、`target_encoded` 或 `score_mask` 均直接拒绝；所有浮点输入及动态输出执行 fail-closed 有限性检查。
2. **五参数生成器（固定前 20 条 100 维输入）**：每相位按 `[calib_V_norm(16), calib_u(16), calib_mask(16), ref_common_mask.mean(-1)(1), ref_available(1)]` 拼接，两相位合并为 100 维经 `Linear(100,32)->SiLU->Linear(32,5)` 输出有界个体参数 `tau`（h）、分相位 `R_chg/R_dis`（V·h）与 `G_chg/G_dis`（V），校准边界直接读取 `R1_SOURCE_CALIBRATION.json`（ISU_ILCC `tau in [0.00244509, 1.66394309]` h；MATR `tau in [0.00290052, 1.98390373]` h）。共享可学习 `mode_logits[2,5]`（零初值）与 `gamma_logit[2]`（初值对应 `0.25`）。
3. **一次开环与动态 `U_ref`**：合并 `N = B * K * 2` 后使用对角仿射 scan 计算全 `K` 条 ZOH 开环状态 `z_open`；用 `ref_record_idx` 与 `ref_interp_idx/weight` gather 插值得到 `z_ref_interp`，按当前参数逐条扣除 `R_s*u_a + sum_m C_s,m*z_open_a`，再调用 R1 `supported_median_curve_axis` 计算 `U_ref` 并插值查询 `U_lookup`。
4. **向量化低秩闭环与反馈分类**：在 `N = B * K * 2` 合并批维上仅沿 150 位置步进，绝不物化 `5x5` 矩阵或 `B*K*2` Python 循环。断边先清零历史，仍允许合法可见且有参考的 `segment_start` 执行初始化校正，并以互斥掩码 `init_feedback_mask = feedback_mask & segment_start` 与 `dynamic_feedback_mask = feedback_mask & edge_valid` 区分初始化校正与正常创新（`innovation_dynamic` 在非正常连续边位置严格为 `0`）。主动遮挡 `V` 或缺参考本身不触发 I/Q 断边。
5. **rev3 唯一正式累计暴露规则**：`exposure_edge = edge_valid & previous_edge_valid`（在记录/相位末维左侧零填充，不跨记录/相位），排除初始化位置与紧随断边的首条合法边，从第二条连续合法边起按梯形公式积分 `E_total`。**严禁将 `feedback_mask`、`dynamic_feedback_mask`、`visible_v_mask`、`lookup_mask` 或 `voltage_loss_mask` 并入积分域。**

## 3. 实测验收结果（命令、误差、梯度与配对不变性）

- **运行命令与结果**（环境：`Python 3.11.14`、`PyTorch 2.4.1+cu121`、`NVIDIA GeForce RTX 4060 Laptop GPU`，CUDA 严格关闭 TF32）：
  1. `python -m scripts.eo_ddssm_v1.r2_acceptance` → 退出码 `0`，输出 `{"status": "PASS", "stage": "R2_rev3", "training_updates": 0, "optimizer_updates": 0, "target_reads": 0, "target_scoring": 0, "source_selection_sealed": false}`
  2. `python -m unittest tests/test_eo_ddssm_v1_r2.py -v` → `Ran 6 tests in 67.370s`、`OK`（0 failures, 0 errors, 0 skipped）

### 3.1 数学单元测试与 FP64 梯度一致性（`test_02`）

- 在含中途断边（`j=10`）、连续两遮挡点及跨遮挡边（`j=20..22`）、缺参考相位、并列/偶数中值与 `gamma=0` 的合成序列上，FP64 前向与独立标量/5×5 矩阵参考一致（`matrix_max_err <= 1e-12`，全部状态与暴露张量满足 `atol=1e-8, rtol=1e-6`）。
- 固定非零 `delta_z` 与 `dq` 验证手工梯形积分（`1e-12` 级一致）及未进入积分域的 `dq`、`j=0` 和断边位置梯度严格为 `0.0`；整条观测器 FP64 反向参数梯度（`param_fc1`、`param_fc2`、`mode_logits`、`gamma_logit`）与独立顺序 FP64 autograd 参考全部满足 `atol=1e-8, rtol=1e-6`。
- 隔离与前缀复用（`test_04`）：遮挡 `V` 注入 `NaN/Inf/±1e9` 重建后前向输出全零差；扰动第 21 条及以后记录不改变 100 维输入、五参数、`C/L` 与 `U_ref`；`clean/masked` 视图下 `K=40/60/80` 独立前向与 `K=100` 切片及 `L_100 + 0.25*L_60` 联合反传梯度完全一致。

### 3.2 真实 8 视图动态参考复算与配对积分支持不变性（前 8 颗样本）

| 角色 / 视图 | 最大绝对误差（字段） | `U_ref` 最大误差 | `E_total` 最大误差 | Bool 掩码不一致数 |
|---|---|---:|---:|---:|
| `ISU_ILCC__train__clean` | `8.171e-06` (`z_closed`) | `4.740e-07` | `2.580e-06` | 0 |
| `ISU_ILCC__train__masked` | `4.505e-06` (`delta_z`) | `4.678e-07` | `9.410e-07` | 0 |
| `ISU_ILCC__val__clean` | `1.009e-05` (`z_prior`) | `2.330e-07` | `2.534e-06` | 0 |
| `ISU_ILCC__val__masked` | `7.164e-06` (`z_prior`) | `2.514e-07` | `1.362e-06` | 0 |
| `MATR__train__clean` | `8.185e-06` (`z_prior`) | `5.068e-07` | `3.416e-06` | 0 |
| `MATR__train__masked` | `7.617e-06` (`delta_z`) | `4.729e-07` | `1.669e-06` | 0 |
| `MATR__val__clean` | `5.736e-06` (`z_closed`) | `4.482e-07` | `1.602e-06` | 0 |
| `MATR__val__masked` | `7.842e-06` (`z_closed`) | `4.277e-07` | `9.843e-07` | 0 |

- **配对 `clean` vs `masked` 暴露支持不变性**（`ISU_ILCC` train/val、`MATR` train/val 各前 8 颗）：`edge_valid`、`exposure_edge`、`E_valid` 不一致数均为 `0`，`exposure_dq` 最大绝对差均为 `0.0`。
- **真实批反传梯度（`B=8`, `train__masked`, 0 次 optimizer 更新）**：`v_prior_only`（7,023 个监督点，0.2 V 尺度）、`state_and_exposure_only` 与 `combined` 三种标量反传下，`tau`、`R_chg`、`R_dis`、`G_chg`、`G_dis`、`mode_logits`、`gamma_logit`、`param_fc1`、`param_fc2` 均获得有限非零梯度（详见 [R2_ACCEPTANCE.json](R2_ACCEPTANCE.json)）；空参考槽与无效结点梯度严格为 `0.0`。

## 4. 运行效率与显存实测（FP32，1 warmup + 3 repeats）

| 设备 | 批次 / 长度 | Forward (ms) | Backward (ms) | Total (ms) | Peak Alloc (MB) | Peak Reserved (MB) | OOM / Finite |
|---|---|---:|---:|---:|---:|---:|---|
| `RTX 4060` (CUDA, TF32 off) | `B=1, K=100` | 56.798 | 51.307 | 108.106 | 36.732 | 414.0 | 无 OOM / 全有限 |
| `RTX 4060` (CUDA, TF32 off) | `B=8, K=100` | 46.386 | 47.204 | 93.590 | 179.229 | 414.0 | 无 OOM / 全有限 |
| CPU | `B=1, K=100` | 26.333 | 37.669 | 64.002 | — | — | 无 OOM / 全有限 |
| CPU | `B=8, K=100` | 78.384 | 96.156 | 174.540 | — | — | 无 OOM / 全有限 |

## 5. 轻量同前向接口诊断（`B=8`, 未训练初值）

仅用于核查接口数量级与 rev2/rev3 差异，不构成训练或预测结论：

| Batch (`B=8`) | `tau` 范围 (h) | `init` / `dyn` 反馈点数 | `init` vs `dyn` `|e|` 中位 (V) | `rev3` vs `rev2` 暴露边数 | `rev3` vs `rev2` 积分 `dq` | 同状态 `E_total` 相对差（总 / Chg / Dis） |
|---|---|---|---|---|---|---|
| `ISU_ILCC__train__clean` | [0.06385, 0.06410] | 1,886 / 231,038 | 0.00890 / 0.00543 | 234,259 / 228,762 | 1545.38 / 1529.78 | 12.73% / 0.14% / 25.66% |
| `ISU_ILCC__train__masked` | [0.06382, 0.06401] | 1,885 / 186,234 | 0.00890 / 0.00597 | 234,259 / 182,360 | 1545.38 / 1235.48 | 19.26% / 10.60% / 26.30% |
| `MATR__train__clean` | [0.07597, 0.07628] | 1,886 / 231,038 | 0.00890 / 0.00539 | 234,259 / 228,762 | 1545.38 / 1529.78 | 9.74% / 0.19% / 25.98% |
| `MATR__train__masked` | [0.07593, 0.07622] | 1,885 / 186,234 | 0.00890 / 0.00595 | 234,259 / 182,360 | 1545.38 / 1235.48 | 17.94% / 11.47% / 26.78% |

可见废弃的 rev2 支持在遮挡视图下直接损失约 20.3% 的暴露积分边（`228,762 -> 182,360`），而正式 rev3 暴露支持在 `clean` 与 `masked` 下严格保持 `234,259` 条边与 `1545.38` 积分电量不变。未训练初值下两折 `train__masked` 的 `V_prior` 遮挡点诊断（7,023 点）为 `ISU_ILCC`: MAE `8.76 mV` / RMSE `33.34 mV`，`MATR`: MAE `8.51 mV` / RMSE `30.82 mV`。

## 6. 给 R3 的明确接口与诊断待办（本阶段 `NOT_RUN`）

1. 四臂集成（`M00` / `M10` / `M01` / `M11`）：`64` 维记录 token 汇聚与两层 `64` 维跨记录 SSM（`32+32`）、共享未来时间查询头；同一 `microbatch` 仅执行一次完整 `K=100` Module 1 前向并切片复用至 `K=40/60/80`（无 detach）。
2. R3 分层描述性辅助监督审计（**状态：`NOT_RUN`**）：
   - 按 fold/role/source dataset（仅离线审计）及 charge/discharge、参考 `q` 四分位与网格内外/缺口、连续遮挡块存储长度及 0.25 V 电压区间统计主动遮挡与有效监督覆盖率（`R1` 中 `ISU_ILCC` / `MATR` 源训练遮挡覆盖约 24.0% / 23.5%）。
   - 同一合法监督集上统计各臂 `V_prior` MAE/RMSE、固定分母下的 `0.1 * L_V` 与主 SOH 损失对共享圈内模块的独立梯度范数；不调权重、不放宽参考支持。
3. R4（**状态：`NOT_RUN`**）：`effective batch = 32 / microbatch = 8` 下 16 单元端到端从头训练、源选模封存及目标域统一评价。

---

**最终执行状态：正式训练 0 次、optimizer 更新 0 次、目标读取/评分 0 次、R3/R4 尚未执行。**
