# 方法、预注册链路、依赖哈希与复现说明（`phase_wave_axes` W7–W10）

## 1. 提交链路与锁定状态

- **上游基线**：`fallenplum/PCSA`，分支 `codex/phase6-ce-mamba-main`，参考提交 `0fe954ad06c9449067e00f9b38ce1802a1bd88ca`。
- **预注册锁定提交（首次读取新未来标签与计算新折外误差前独立提交）**：`5ce2b5b77efa55c235eb8b8cedd889b4fe7f5b5`（仅包含 `scripts/phase_wave_axes/__init__.py`、`scripts/phase_wave_axes/contrasts.json`、`reports/phase_wave_axes/preregistration.json`）。
- **只读上游目录**：`scripts/phase_wave_increment/`、`reports/phase_wave_increment/`、`scripts/phase_wave_info/`、`reports/phase_wave_info/` 全程未修改。
- **数据边界**：全程仅访问 `Train_578`（`578` 芯、`271` 工况、`10` 域、五折 `116/116/116/115/115`）。`VAL_183`、`Test_171` 与混合 `*_notest.*` 文件零访问（`val_accessed=false, test_accessed=false`）。

## 2. 上游 SHA256 与预检结果

- `reports/phase_v5b/assignment.csv`（CRLF）：`2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95`
- `V5b train.pt`：`5cb831745a6427dce98797026a5fb9db19c0dfbff8baa90a17d3876820738b16`
- `V5b prepared.json`：`a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f`
- `w2_wave_blocks_c50.npz`：`d42c4a9b64056906bded65ed3937e6aaf65614b85692f1d24ee59156eb416e5c`
- `w6_wave_views_c50.npz`：`87fdc609d36792b0dcab53e197b96770459963a7d946d938e40b885e64aefd99`
- `local_c50_w3_fixed_bundle.npz`：`42f920d4e672d621c7771b0fd6eb9332de77a408862ebb4775199ca70de3fec1`
- 本轮仓库外盲提取包 `w8_axes_blind_bundle.npz`：`c0e848b0861c4676b96e9d6a06d49056ff9f90097b0a99ef11c04bd47016b307`
- `psort_w6_max_diff`：`0.0`；`n_valid_T_rows`：`2309`；W7.1 历史回放全部项与参考值误差 `≤ 0.005`。

## 3. 盲提取阶段 bug 修复与底座资格回退日志

1. **盲提取阶段静置采样节奏边界修复（零未来标签读取前）**：
   - 初次盲覆盖审计发现 `Tongji` 仅 `4.35%`（`unconfirmed_end=1253`）、`SNL` 仅 `6–9%`（`unconfirmed_end=57–79`）。抽查 `c≤10` 原始段证实均为完整 `-1.0C`/`-0.5C` 恒流放电并精确到达 `vmin`（`2.650V`/`1.996–1.999V`），仅因后续静置段 logger 周期（`120s`/`60s`）高于放电段 `gap_thr=50s` 被误拒。
   - 修改 `scripts/phase_wave_axes/raw_axes_extract.py` 的 `end_ok`：在满足 `next_st in (0, 1)` 且 `dt_next >= 0` 时，若放电末端已触及 `vmin + 0.10V` 亦确认为完整放电结束；未达 `vmin` 的截断段仍被拒收（已加回归单测 `test_raw_discharge_edge_cases`）。
   - 修复后 `Tongji` 恢复至 `100.00% (69/69)`，`SNL` 有效段增至 `144`，全量 `ALL_578` 零 `unconfirmed_end`。`HUST`/`MATR`（多段阶梯与 CC-CV）、`RWTH`（动态工况）保持协议性排除，未放宽任何 CC、PAVA、温差或电压匹配门限。
2. **`C39_clean` 资格审计自动回退（严格遵循预注册）**：
   - 与 `fold0.pt['tr']` 对齐审计显示 37/39 列剪裁相关性为 `0.940–1.000`，仅 `col 9`（`chg_cr`：D3 基于等 SOC 网格中位而原始提取基于时间采样中位，`corr=0.489`）及 `UL_PUR` 2 芯 `cathode_material` 与 `cathode_canon` 映射不一致（`exact_bin_max_err=1.0`）。
   - 按 `preregistration.json` 预设规则（仅按字段资格切换、绝不按分数切换），`P` 主底座自动选用 `C54`（`W7` 同时报告 `C39_clean` 与 `C54` 双底座），`T` 主底座自动选用 `c37fb`（`13d + 4d + 4d S_onehot + 10-bin array_split SOH 均值/有效率`）。
3. **无副作用重构**：将 `_safe_lin_slope_r2_rms` 与 `_safe_quad_terms_fullrank` 内联至 `raw_axes_extract.py`，并以纯 NumPy `build_b3_interp_matrix_np` 构造 `M_B3 [36, 5000]`（本地单元测试校验与 `scripts/phase3_1/decoders.py` 最大绝对差严格为 `0.0`），彻底消除对训练模型代码的传递式 import。

## 4. 算法配置、随机种子与计算开销

- **环境版本**：本地 `Python 3.11.14 / numpy 1.26.4 / scipy 1.11.4`；计算节点 `Python 3.10.22 / numpy 2.2.6 / scipy 1.15.3 / torch 2.6.0+cu124`（仅用于 `torch.load` 读取 `train.pt` 与 `fold0..4.pt`）。全部子进程固定 `OMP/MKL/OPENBLAS_NUM_THREADS=1`。
- **关键种子**：内层 4 折 `GroupCV`=`2026`、`Residual` 3 子折=`2026`、`T` 128 地标 Nyström=`2026`、Bootstrap `10,000` 次=`2026`、固定匿名组码 `G000..G270`=`20261231`、`W10` 整圈交换与 `Psort` 整圈置乱=`81001..81020`。
- **实际运行耗时（32 CPU 进程）**：本地盲提取 `149.6s`；服务器 `selftest` `1.2s`、`preflight` `32.9s`、`W7`（135 任务）`11.3s`、`W8/W9`（P 185 任务 `4.9s` + T 112 任务 `51.0s`）、`W10`（P-swap 100 任务 `3.1s` + T-swap 100 任务 `34.6s` + PsortPerm 100 任务 `4.5s`）、`summarize + verify_offline` `~33s`。

## 5. 各阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 预注册锁定 | PASS | Commit `5ce2b5b77efa55c235eb8b8cedd889b4fe7f5b5` |
| W7 历史回放与同底座对照 | PASS | 全部历史项误差 ≤ 0.005；`C39_clean`/`C54` 双底座 + W6 桥接完成 |
| W8 三坐标轴与分解恒等式 | PASS | 盲审计修复静置节奏误拒；`max_identity_err_ah = 3.68e-16` |
| W9 四融合方法与残差血缘 | PASS | Exact P + Nyström(128)/PCG T（0 未收敛）+ Fold-0 精确核核验无反号 |
| W10 20 种子整圈交换与置乱 | PASS | 从头重拟合，先评分再平均；翻转率 P `99.74%`、T `94.86%` |
| 离线独立复算与卫生扫描 | PASS | 详见 `verify_offline.py` 输出与 `checks.json` |

## 6. 从新检出目录复现命令（脱敏占位符）

```powershell
# 本地：合成单测与盲提取（仅 Train_578 原始无损缓存）
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
python -m scripts.phase_wave_axes.run_wave_axes selftest
python -m scripts.phase_wave_axes.run_wave_axes extract --raw-cache-root "$RAW_CACHE" --assignment reports/phase_v5b/assignment.csv --out-cache-dir "$AXES_CACHE" --workers 8
```

```bash
# 纯 CPU 计算节点：预检、W7、W8-W9、W10、汇总
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.phase_wave_axes.run_wave_axes preflight --v5-out "$V5O" --old-cache-dir "$OLDC" --w6-cache-dir "$W6C" --local-fixed-bundle "$LB" --axes-bundle "$AXES_BUNDLE" --work-cache-dir "$WC"
python -m scripts.phase_wave_axes.run_wave_axes w7 --v5-out "$V5O" --old-cache-dir "$OLDC" --w6-cache-dir "$W6C" --local-fixed-bundle "$LB" --axes-bundle "$AXES_BUNDLE" --work-cache-dir "$WC" --workers 32
python -m scripts.phase_wave_axes.run_wave_axes w8_w9 --v5-out "$V5O" --local-fixed-bundle "$LB" --axes-bundle "$AXES_BUNDLE" --work-cache-dir "$WC" --workers 32
python -m scripts.phase_wave_axes.run_wave_axes w10 --v5-out "$V5O" --old-cache-dir "$OLDC" --w6-cache-dir "$W6C" --local-fixed-bundle "$LB" --axes-bundle "$AXES_BUNDLE" --work-cache-dir "$WC" --workers 32
python -m scripts.phase_wave_axes.run_wave_axes summarize --v5-out "$V5O" --local-fixed-bundle "$LB" --axes-bundle "$AXES_BUNDLE" --axes-cov-csv "$AXES_COV" --work-cache-dir "$WC" --report-dir reports/phase_wave_axes
```

```powershell
# 无服务器/无原始数据离线校验
python -m scripts.phase_wave_axes.verify_offline --repo-root .
```
