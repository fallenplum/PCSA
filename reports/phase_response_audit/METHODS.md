# 方法、分母、例外与复现说明（Phase `phase_response_audit` E1–E4）

## 1. 冻结范围与固定哈希

- **基准仓库/提交**：`fallenplum/PCSA`，`codex/phase6-ce-mamba-main`，基线 `HEAD = c3131fdc7f68425121cf5fab75a27c29655b46a7`（保留工作区原有无关修改，仅新增 `scripts/phase_response_audit/` 与 `reports/phase_response_audit/`）。
- **固定划分与随机种子**：`reports/phase_v5b/assignment.csv`（`578` 颗 `Train_578`、`271` 个 `aging_condition_id`、5 折 `116/116/116/115/115`，同芯全前缀同折、工况零交叉）；前缀 `S ∈ {10, 25, 50, 100}`；种子 `{7, 42, 123, 2024, 3407}`。
- **固定校验摘要（SHA256）**：
  - `reports/phase_v5b/assignment.csv`：`2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95`
  - `reports/phase_response_audit/preregistration.json`（实测评分前锁定，未改）：`55c5762f55683dc8f0b69e8ed9b9f98487190f6789f7935bc218649cebc57ac2`
  - `scripts/phase_response_audit/ElectroSSM_E1_train578.py`（随附原稿未改）：`e8e6b0d2f0b7a81e0e4f9aac29d77d9b74dac78fabae7f4b1a707d53f50d0088`
  - 仓库外特征包 `e3_e4_features_train578.npz`（`2.86 MB`，未入仓）：`c910a4c57d84a82916372b34d303e1a8f0cb1d2d69b296dc30b7624d330d58ce`

## 2. 运行环境

- **本地（原始 PKL 无损缓存、E1、E2、因果特征包、离线校验）**：Windows，`Python 3.11.14`，`numpy 1.26.4`，`scipy 1.11.4`；原始数据 `V10_RAW_ROOT = D:\develop\patchtst\BatteryLife\dataset`（`578/578` 训练 `.pkl`，`42.40 GB`，`0` 缺失，`0` 缺 `nominal_capacity_in_Ah`，`0` 重复圈）。
- **训练机（E3/E4 评估与汇总，纯 CPU）**：`Linux 5.15.0-67-generic`，`128` 核 CPU，`Python 3.10.22`，`numpy 2.2.6`，`scipy 1.15.3`，`torch 2.6.0+cu124`；环境变量 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`，25 个 `(fold, seed)` 单元缓存并行运行（耗时 `18m14s`，汇总 `15.63s`）。
- **只读上游目录**：`/data1/chen_home/phase6_v5b_3abf27c`、`/data1/chen_home/phase6_ce_mamba`、`/data1/chen_home/phase_cr_probe_8f8ec17`、`/data1/chen_home/phase_cr_final_220fa39`。未调用旧 `audit_raw_data.py::main`、`load_train_val_whitelist` 或原始 `prepare_oof.py`。

## 3. 分母、异常与例外清单

1. **主评价有效掩码**：`578/578/575/578`，共 `2,309` 个有效 `(cell, S)` 对；主指标为 `CR-Final` 未来全轨迹 `Cell Change MSE × 10⁶`（有效前缀等权 → 等电池 → 等种子）。
2. **协议日志缺口**：V10 训练 PKL 不含逐圈设定倍率/工步日志；电芯级静态 `charge_protocol`/`discharge_protocol` 在 `573/578` 颗存在，`CALCE=5` 缺失。因此 `confirmed_per_cycle_protocol_change_rate = NA`。
3. **E1 首平台代理例外**：`S=100, delta=0.10, either` 下 `4` 颗 `unresolved` 全属 `ISU_ILCC`。`0.05/0.20` 敏感性与完整多段序列/交替检查独立汇报，不替代主比例。
4. **E1 原始时间戳与积分方向**：
   - `dt_zero`：`ISU_ILCC=175,218`、`RWTH=1,042`、`SNL=95`、`MATR=50`、`MICH=16`、`UL_PUR=12`；
   - `dt_neg`：`MATR=6` 点；`dt_gt300=0`；`n_nan=0`；
   - 静置开圈：`CALCE=499/499`、`Stanford_2=10,100/10,100`、`Tongji=6,780/6,780`、`RWTH=4,668/4,800`、`MATR=5,501/10,300`、`SNL=245/3,400`、`ISU_ILCC=149/14,200`；
   - 后向黎曼 `i[k]*dt[k-1]/3600` 在 `CALCE/HUST/RWTH/Tongji` 与 `ΔQ` 误差达 `1.73e-17–9.23e-15 Ah`；电流缺口处断开，不把裁剪或插值点计为观测。
5. **E2 局部 `ΔV` 评估**：局部近似 `ΔV = b ΔQ + r₀ Δi + Σ r_m Δq_m + ε` 严格排除同一窗口重叠，并以过去/训练段估参预测后续独立事件（`n_eval_events`: `chg_stop=2,578`, `dis_stop=1,895`, `loaded_step=4,883`）；恒压段闭环诊断单列（`V std` 中位数 `4.63 mV`）。
6. **E3 RBF KRR 内层网格边界命中**：按预注册固定 `(gamma_mult ∈ {0.25, 1.0, 4.0}, lam ∈ {0.003, 0.01, 0.03, 0.1})`（内层 4 折 `aging_condition_id` GroupCV）。`15/15` 个 `(fold, arm)` 选中 `lam=0.003`（下界），`14/15` 选中 `gamma_mult=0.25`（下界，仅 `fold=2, KRR_D` 选中 `1.0`）。严格遵照预注册未扩网重搜；即便受限于网格边界，`KRR_M0`（`raw=772.84`, `w50=675.56`）仍大幅领先 `KRR_R` 与 `KRR_D`。
7. **E4 匹配诊断计数口径**：`e4_matching_diagnostics.csv` 汇总了 `5 折 × 5 种子` 持出预测中的 `≥2` 历史候选事件实例（`n_events_ge2hist = 267,325`，对应 `53,465` 个独立 `(S, event)` 折外实例；`same_proxy=209,450`, `changed_proxy=57,480`, `unknown=395`）。带宽为外折训练侧跨电芯全局键距中位数，故同芯历史键距相对过小导致核权重近乎均匀（`TV_med=4.97e-7`, `ESS_med=27.0`）。
8. **E3 确定性探针说明**：岭回归探针在固定折上无随机性，故 `raw_D_vs_M0 = +97.22` 在 5 个种子列数值一致；融合结果 `w25/w50` 的种子波动来自 `G7` 逐点折外预测。

## 4. 跨折隔离与零泄露校验

- `val_accessed = false`、`test_accessed = false`、`labels_accessed = false`（特征包构造阶段）。
- **无损缓存往返校验**：10/10 域原始 `c=1..100` 提取与回读最大绝对差均为 `0.0`。
- **因果前缀硬断言**：扰动 `c > S` 未来原始波形后重提取特征包，`max_causal_diff = 0.0`；`D_shuffle` 严格保留前 `min(3, n)` 参考与末圈（`d_shuffle_endpoints_exact = true`）。
- **E2 门禁标签前锁定**：`e2_decision.json` 仅由 E2 输入激励与事件外局部 `ΔV` 决定，不接触任何 SOH/EOL 标签。
- **外折拟合隔离**：标准化、去趋势、`E4` 匹配键均值/方差与中位带宽、`KRR` 内层 4 折 GroupCV 超参选择均严格在当前外折 `fit` 集完成；主融合为固定权重算术平均 `F(X)=0.75 G7 + 0.25 X`（敏感性 `w50`）。
- **数值与基准复算精度**：
  - `G7 = 847.565557`（参考 `847.5656`），`M0_raw = 1158.579066`（参考 `1158.5791`），`F_M0_w25 = 715.560528`（参考 `715.5605`），`F_M0_w50 = 723.394437`（参考 `723.3944`），容差 `0.01`。
  - `M0` 与 `CR-Final` 逐点折外预测最大绝对差 `3.27e-09`；PCG 最大相对残差 `9.99e-10`（均 `≤ 1e-6`）。
  - 统计检验：配对 `cluster×seed` 共享权重重采样 `10,000` 次（RNG `2026`），`max-t` 同时 95% 区间（临界值 `cE3=2.4618`、`cE4=2.8864`）。
  - **离线匿名复算**：`anon_e3_e4_grid.csv.gz`（不含原电芯 ID、原始波形、逐点轨迹或权重）可独立复算出全部主比较的同时置信区间与判决分类。

## 5. 合成单元测试清单（`selftest` 全过）

1. `e1_verbatim_tests`：随附 `ElectroSSM_E1_train578.py --self-test` 解析误差 `6.93e-11`，纯松弛无限时域条件数 `Fick=41.3308 (cos=0.9684)`、`RC=6.8574 (cos=0.8000)`。
2. `e1_9_edge_cases_and_extended_plateaus`：时间重置、缺测、低频采样、首段静置、无静置、反向顺序、恒流单段、同协议不同响应、同首平台不同后续平台。
3. `e2_analytic_s_derivative_warm_const_cond_41.33_6.86_and_recovery`：`s_k` 中心差分导数校验、恒流热启动 `s_k=0` 保持、条件数核对及合成恢复。
4. `e3_causality_d_shuffle_endpoints_and_rbf_krr`：前缀因果不变性、`D_shuffle` 首末保持、RBF KRR 求解一致性。
5. `e4_identical_keys_exact_uniform_mean`：完全相同工况键下无位置偏置时精确退化为均匀均值。

## 6. 精确复现命令

```powershell
# 1) 本地离线自检
python scripts/phase_response_audit/run_response_audit.py selftest

# 2) 本地随附 E1 初筛（需要 V10_RAW_ROOT 指向本地 BatteryLife V10 dataset）
python scripts/phase_response_audit/ElectroSSM_E1_train578.py --self-test
python scripts/phase_response_audit/ElectroSSM_E1_train578.py `
  --raw-root "$env:V10_RAW_ROOT" `
  --out reports/phase_response_audit/current_screen

# 3) 本地无损缓存、E1 全量、E2 可识别性、因果 E3/E4 特征包（输出至仓库外目录）
python scripts/phase_response_audit/run_response_audit.py build_cache --raw-root "$env:V10_RAW_ROOT" --workers 8
python scripts/phase_response_audit/run_response_audit.py e1_full
python scripts/phase_response_audit/run_response_audit.py e2
python scripts/phase_response_audit/run_response_audit.py e3_e4_feats
```

```bash
# 4) 服务器 25 单元并行 E3/E4 评估与汇总（纯 CPU，OMP_NUM_THREADS=1）
for k in 0 1 2 3 4; do
  for sd in 7 42 123 2024 3407; do
    OMP_NUM_THREADS=1 python scripts/phase_response_audit/run_response_audit.py e3_e4_eval \
      --cache-root "$CACHE" --report-dir "$RD" \
      --v5-out "$V5_OUT" --v5-data "$V5_DATA" \
      --cr-out "$CR_OUT" --cr-final-out "$CR_FINAL_OUT" \
      --unit-cache-dir "$UC" --only-fold "$k" --only-seed "$sd" &
  done
done
wait
OMP_NUM_THREADS=1 python scripts/phase_response_audit/run_response_audit.py e3_e4_eval \
  --cache-root "$CACHE" --report-dir "$RD" \
  --v5-out "$V5_OUT" --v5-data "$V5_DATA" \
  --cr-out "$CR_OUT" --cr-final-out "$CR_FINAL_OUT" \
  --unit-cache-dir "$UC" --aggregate-only
```

```powershell
# 5) 本地离线独立复算与 manifest SHA256 校验（无需原始数据或服务器）
python scripts/phase_response_audit/run_response_audit.py verify
```
