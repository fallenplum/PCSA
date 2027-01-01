# 方法、实现修复、依赖哈希与离线复算说明（`phase_wave_info` W4–W6）

## 1. 提交链路与锁定哈希

- **上游审阅基线**：`fallenplum/PCSA`，分支 `codex/phase6-ce-mamba-main`，基线提交 `e58ce9bc8b09da3464a62c2e0a8e559772200c27`。
- **预注册锁定提交（在首次读取未来标签或新算折外分数前单独提交）**：`e7f40dc31a78ac8fac2ade5ed0fa7b206a437cd9`（锁定 `scripts/phase_wave_info/__init__.py`、`scripts/phase_wave_info/w6_contrasts.json`、`reports/phase_wave_info/preregistration.json`）。
- **只读历史目录**：`scripts/phase_wave_increment/`、`reports/phase_wave_increment/`（全程未修改）。
- **固定 SHA256**：
  - `reports/phase_v5b/assignment.csv`（CRLF）：`2edef61f8e73d4357d8483056ae1dd9413e748d7b9d40e990c54e6f8d0ca8e95`
  - `V5b prepared.json`：`a42bef2bf8646090838ab25debd691f7046ea04c8c02cf50814764b5451ce28f`
  - `V5b train.pt`：`5cb831745a6427dce98797026a5fb9db19c0dfbff8baa90a17d3876820738b16`
  - `scripts/phase_wave_increment/wave_pair_core.py`：`b956876c121823ddd48ca15949a8625a5fbf202523c27150534245c11e123d44`
  - `scripts/phase_wave_info/w6_contrasts.json`：`a4bc90f1d55480d0d8e3421e72380e14a6943dafc265f3120215f98ad79fb036`
  - 历史 `w2_wave_blocks_c50.npz`：`d42c4a9b64056906bded65ed3937e6aaf65614b85692f1d24ee59156eb416e5c`
  - 历史 `w2_preds_all.npz`：`4078c48f4a3b2a4570034c5198cf59cf664cdf1fecc7e33df015ff87ff6dbd42`
  - 本轮仓库外因果包 `local_c50_w3_fixed_bundle.npz`：`42f920d4e672d621c7771b0fd6eb9332de77a408862ebb4775199ca70de3fec1`
  - 本轮仓库外视图包 `w6_wave_views_c50.npz`：`87fdc609d36792b0dcab53e197b96770459963a7d946d938e40b885e64aefd99`

## 2. 上游因果性与数据边界审计

- **严格 `Train_578` 隔离**：未调用旧 `prepare_oof.py`，未打开或索引 `VAL_183`、`Test_171` 或任何混合 `*_notest.*` 文件。仅只读加载认证 `train.pt` 与本地离线 `raw_c1_100_train578` 无损缓存（`c=1..50`）。
- **上游 `x9` 因果范围核查**（`scripts/phase_intramamba/extract_intramamba_cache.py`）：
  - `u_init(z)` 严格仅由每颗电池前 `1..3` 圈合法充放电构建；
  - 四尺度极化基 `q1..q4`（`τ ∈ {10, 45, 180, 900}s`）在单圈未重采样真实时间戳上递推，每圈独立从 `0` 开始；
  - `z`、`q/q_nom`、`eta = V - u_init` 均为单圈内独立计算；
  - 下游 `build_w6_views` 与 `w3_raw_fixed.py` 均通过 `c > 50` 大幅扰动硬断言（`max_diff = 0.0`）。
- **缺口与掩码耦合预检**：全部 `578` 芯 `c≤50` 连续充/放电段内 `internal_holes_runs = 0`（`internal_hole_pts = 0`）；`pts_total_dir = pts_i_rc_finite = pts_all_finite = 4,937,854`，`η/u_init` 有效性未剔除任何 `i_c/RC` 有限点（`has_coupling = false`）。

## 3. W5 四项修复与 W6 特征构造

1. **`B0` 87 列布局与 11 个二值列**：`[u_init_valid(1), chg(43), dis(43)]`。每个方向块内 `0..8` 为 `η` 分布与首末点、`9..17` 为 `u_init` 分布与首末点、`18..42` 为 `5` 个 `|I|` 箱 `[has, frac, mean, std, p50]`。旧版误将 `44`（放电 `η` 均值，`std=0.13896`）设为二值列跳过缩放。新版统一使用 `B0_BINARY = (0, 19, 24, 29, 34, 39, 62, 67, 72, 77, 82)` 并断言取值 ∈ `{0, 1}`。
   - `Bctx (39d)`：有效标记 + 每方向 `9..17` + 每箱 `has, frac`（重映射 `11` 个二值索引）。
   - `Bamp (83d)`：`B0` 删去每方向首末点 `7, 8`（重映射 `11` 个二值索引）。
   - `B0 (87d)`：完整 `B0`（`11` 个二值索引）。
2. **置乱审计**：`permute_eta_within_seg_bins_audited` 严格复用单次 `rng.permutation(loc)`（零额外随机数消耗），同步统计全部 `20` 个种子（`73001..73020`）的 `exchangeable_pts`、`index_changed_pts`、`value_changed_pts`、`profiles_changed`、`L2` 中位与 P90。
3. **`W3` 三阶段原始无损提取**：
   - `legacy_v1`：复刻旧版逻辑，与旧 `local_c50_w3_bundle.npz` 逐项一致（`chg_stop=1, dis_stop=32, loaded_step=109`）。
   - `signed_step_only`：修复 `loaded_step` 预筛为有符号 3 点中位数差 `abs(med(i[u:u+3]) - med(i[u-3:u])) >= 0.10`，且要求 `u - 3 >= last_load_run["u"]`。
   - `strict_30s_fixed`：叠加无中断持续窗口检查（同一连续同态段至少延续至 `max(30s, t_rel[idx2_rel])`，绝不越过 `v`）及单调连续段内 `60s` 历史 `searchsorted` 保护（`nonmono_or_gap_h60_protected = 6,735`）。
4. **W6 互斥 48 维视图**：在同一份修正 `B0` 上分别单独拼接一个 `48` 维块：`W = m(e) − μ`、`Psort = m(sort(e)) − μ`、`Bsort = sort(m(e)) − μ`、`Bpost = sort(agg_W, axis=-1)`、`Wpi = m(e_π) − μ`、`BsortPi = sort(m(e_π)) − μ`（`Wpi` 与 `BsortPi` 共享完全相同的 `e_π` 与原段均值 `μ`）。与历史 `w2_wave_blocks_c50.npz` 校验 `W`、`Bsort`、全部 `20` 组 `Wpi` 最大绝对差严格为 **`0.0`**。

## 4. 统计检验与离线复算保证

- **固定匿名键排序**：全部 `271` 个工况使用固定随机种子 `20261231` 映射至 `G000..G270`（跨版本/场景一致，绝不导出映射）。所有 `wave_pair_core.simultaneous` 调用（`10,000` 次、`seed=2026`、`max-t 97.5%` 及 `5%` 相对增益排除检验 `0.95*L_ctrl − L_cand`）均严格按 `anon_group` 升序排列行后再重采样，确保无训练机、无原始数据时离线 `verify_offline.py` 可将均值、区间、`c_crit` 及判决复算至 **`< 1e-6`**。
- **网格诊断（`cv_diagnostics.csv`）**：全部阶段 `fallback = 0`；边界命中汇总：`w5` (`n=75`) `lam_lo=21, lam_hi=24, gam_lo=46, gam_hi=12`；`w6` (`n=25`) `lam_lo=13, gam_lo=22`；`w6f` (`n=55`) `lam_lo=43, gam_lo=32, gam_hi=5`；`w6ncv` (`n=65`) `lam_lo=26, lam_hi=4, gam_lo=36, gam_hi=10`；`w3_en` (`n=30`) `lam_lo=4, lam_hi=10, gam_lo=12, gam_hi=9`。按预注册未扩网重搜。
- **版本化缓存**：服务器独立缓存目录记录 `code_version`、`train_pt_sha`、`local_bundle_sha`、`wave_views_sha`、`fold`、`target`、`arm`、`inner_cv_mode`、`perm_seed`，避免旧文件误复用。

## 5. 复现命令（脱敏占位路径）

```powershell
# 本地：合成测试与三阶段 W3 无损重提
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"
python scripts/phase_wave_info/run_wave_info.py selftest
python scripts/phase_wave_info/run_wave_info.py local_w3 --workers 8
```

```bash
# 训练机纯 CPU：预检、W4 复算、W5 修正重跑、W6 对照与汇总
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/phase_wave_info/run_wave_info.py selftest
python scripts/phase_wave_info/run_wave_info.py preflight --assignment "$AS" --v5-out "$V5O" --old-cache-dir "$OLDC" --local-fixed-bundle "$LB" --work-cache-dir "$WC" --report-dir "$RD"
python scripts/phase_wave_info/run_wave_info.py rescore --assignment "$AS" --v5-out "$V5O" --old-cache-dir "$OLDC" --local-fixed-bundle "$LB" --work-cache-dir "$WC" --report-dir "$RD"
python scripts/phase_wave_info/run_wave_info.py corrected --assignment "$AS" --v5-out "$V5O" --old-cache-dir "$OLDC" --local-fixed-bundle "$LB" --work-cache-dir "$WC" --report-dir "$RD" --workers 16
python scripts/phase_wave_info/run_wave_info.py controls --assignment "$AS" --v5-out "$V5O" --old-cache-dir "$OLDC" --local-fixed-bundle "$LB" --work-cache-dir "$WC" --report-dir "$RD" --workers 16
python scripts/phase_wave_info/run_wave_info.py aggregate --assignment "$AS" --v5-out "$V5O" --old-cache-dir "$OLDC" --local-fixed-bundle "$LB" --work-cache-dir "$WC" --report-dir "$RD"
```

```powershell
# 本地离线独立复算与卫生审计（无需训练机与原始电池数据）
python scripts/phase_wave_info/run_wave_info.py verify
```
