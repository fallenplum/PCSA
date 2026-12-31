# CR-Final 方法、复算说明与下一阶段结构退化红线

## 1. 数据边界与缓存来源

- 基准提交：`220fa391561292e877bf0d82977230db679f040e`（仓库 `fallenplum/PCSA`，分支 `codex/phase6-ce-mamba-main`）；V5b 基准 `3abf27c498d915f23182c2d151b2a33c0530772c`。
- 严格仅使用 `Train_578`（271 `aging_condition_id` 组，五折 `116/116/116/115/115`），训练顺序 SHA256 `56de1292da05029f2c7b6a36ca66324f92fb2cd3dc06a947438e6c211eeca0f1`，预检锁 `68c90ccf67ba191e08c801bc6e767bcd69c48627f7ba974b25bd193095cc429f`。
- **`val_accessed = false`，`test_accessed = false`，零神经网络训练**。
- 只读上游路径（训练机）：
  - `V5_OUT=/data1/chen_home/phase6_v5b_3abf27c`（验证 `75/75` `e60.pt` 与 `25/25` `A0 resume.pt`）
  - `CR_OUT=/data1/chen_home/phase_cr_probe_8f8ec17`（验证 `25/25` `extract` 与 `25/25` `fit` NPZ）
  - `CR_FINAL_OUT=/data1/chen_home/phase_cr_final_220fa39`（独立新缓存，不改动任何旧目录）
- 预注册文件 `reports/phase_cr_final/preregistration.json` 在真实数据执行前锁定，SHA256：`2624ffdd00c287420fd7f6214ad81ab98259fe49d928f034ac16bc23abd8ec39`。

## 2. 关键数学定义与实现

### 2.1 冻结首层重放与 `T` / `R` 两条路径

- 严格复用 `scripts/phase_cr_probe/run_cr_probe.py::_build_standardized_pt_for_all_cycles`（`5 * tanh((x10 - med10)/(5 * sc10))` 与 `eta_flag` 掩码）及 `scripts/phase_cr_probe/cr_scan.py::extract_layer0_pre_scan_tensors`，保证 14 维输入与 Stage-1 完全一致（实测 `T16-Fnat = 0.0`、`dH_chk-dH_full = 0.0`）。
- 未中心化二阶矩基底（每个 `(fold, seed, S, phase)` 仅在有效 `fit` 电池上拟合）：
  $$M = \frac{1}{n} \sum_{i \in \mathrm{fit}} q_i q_i^\top, \quad P_k = Q_k Q_k^\top, \quad k \in \{1, 2, 4, 8, 16\}$$
  最大绝对值坐标取正确定特征向量符号；`k = 16` 强制取 `I_16`。随机对照 `Rand4_j` (`j=0,1,2`) 由固定 RNG `[202601, fold, seed, si, p_idx, j]` 的高斯矩阵 QR 得到。
- **参考查询路径 `R_k`**：`proj_dH_with_P(dH, q_self, P_k)`，读出宽恒为 `4 × 8 × 16 = 512` 维（含公共块 25 维共 537 维，活跃非零列 `536`）。
- **原生逐点重放 `T_k`**：在 GPU 上按 FP64 环形缓冲区逐点累加外积 $\overline{HC}_p = \sum_t w_{p,t} H_t C_t^\top$ 与 $\overline{H_{\mathrm{rec}} C}_p$，再与全部 8 个投影矩阵收缩，等价于 $D(\langle H_t (P_k C_t) \rangle_p)$；同时保留真实首层参考状态 $I = \mathrm{mean}_R(\langle H_t \rangle_p) \mu$ 与 $E = \Delta H \mu$ 构造探索性 `IE` 对照（`I`, `E` 在 `fit` 上逐列标准化后构造 `I⊙E` 与跨工况打乱 `I⊙E_perm`）。

### 2.2 FP64 岭回归求解器与真实多输出 EDF

- 目标函数（复用 `probe_solver.py` FP64 PCG，`tol = 1e-9`，重算相对残差 ≤ `1e-6`，主 `λ = 0.01`，敏感性 `λ ∈ {0.001, 0.1}`）：
  $$\min_{W,b} \sum_n \frac{w_n}{L_n} \| T_n (W^\top z_n + b) - y_{\mathrm{change}, n} \|^2 + \frac{\lambda}{36} \|W\|_F^2$$
- 真实条件预测头 EDF（Schur 补剥离 36×36 截距块，`rcond = 1e-12`）：
  $$\mathrm{EDF}(\lambda) = \mathrm{rank}(A_{bb}) + \mathrm{tr}\left[S\left(S + \frac{\lambda}{36} I\right)^{-1}\right], \quad S = A_{WW} - A_{Wb} A_{bb}^\dagger A_{bW}$$
  - `M0`（`D_act = 24`）：`exact_dense` 精确特征值。
  - `D_act ≤ M`：`slq_primal`（全双 Pass Gram-Schmidt 重正交化 Lanczos，`m_step=60/100`，共同 Rademacher 探针 `16→32→64`，目标 MC SE ≤ `max(1, 0.02×EDF)`）。
  - `D_act > M`（如 `Concat-4/8/16`）：`slq_dual` 精确对偶算子（预先计算 `R_sym = sqrt(w_m) G_m^{1/2}`）。
- 同 EDF 二分匹配：仅利用 `fit` 端缓存 Ritz 谱在 `log10(λ) ∈ [-6, 2]` 上二分至 `R16@0.01`（`R` 链）或 `T16@0.01`（`T` 链），相对偏差 ≤ `5%`（实测 `525/525 MATCHED`，最大相对偏差 `9.99e-5`）。

### 2.3 固定权重融合与同步置信区间

- 权重函数 `w(h)` 定义于相对未来跨度 `h = 1..5000`：`smooth`: $u=\mathrm{clip}((h-200)/800,0,1),\, w=1-3u^2+2u^3$；另有常数 `{0, 0.25, 0.50, 0.75, 1}`, `reverse = 1-smooth`, `H200/H500/H1000`。
- 逐点恒等分解（验证误差 `8.73e-11`）：
  $$e = y - g,\quad d_X = x - g,\quad d_M = m - g,\quad \mathrm{Net}_{\mathrm{pt}} = 2 w e (d_X - d_M) - w^2 (d_X^2 - d_M^2)$$
- 统计推断：10,000 次联合簇×种子配对 bootstrap（RNG `2026`，271 工况簇 + 5 种子均放回抽样，共享权重），族内采用 studentized max-t 双侧 95% 同时区间与加一校正 p 值。主族 A（4 项）、B（12 项）、C（5 项）、D（7 项），并额外计算 `ABC_joint`（21 项）及 `Grid_176`（8 非端点权重 × 22 非重复分支）。
- 缺陷修复记录：执行评审发现并修复初版 `cmd_analyze` 与 `verify_from_anonymous_artifacts` 中 `E1b` 对 `P1` 重复相减一次的 bug（`tests.py` 已增回归断言）；修复同时覆盖 `_build_std_pt_all_cycles` 与 `cmd_edf` 中 `scaled_cache` 键检查。上述修复仅影响 `analyze/verify` 汇总或最初未通过的烟测，所有 25/25 `features/fit/edf/fuse` 缓存均在严格校验下生成。

## 3. 硬件、软件与耗时账本

- **硬件**：双路 `AMD EPYC 7543 32-Core`（`128` 逻辑核），`472 GiB` RAM，8× `NVIDIA RTX A6000`（`features` 使用 GPUs `7, 0, 2, 5, 3`）。
- **软件**：Python `3.10.22`，PyTorch `2.6.0+cu124`（CUDA `12.4`），NumPy `2.2.6`，SciPy `1.15.3`。
- **耗时与资源**：
  - `features`（5 折 GPU 并行，25/25）：墙钟 **`661s`**，累计单单元 **`2406.7s`**（`39.0–142.2s`），峰值显存 **`969.0 MiB`**。
  - `fit`（24 核并行 CPU `OMP=1`，25/25）：墙钟 **`716s`**，累计单单元 **`15639.4s`**（`395.2–707.6s`）。
  - `edf`（24 核并行 CPU `OMP=1`，25/25）：墙钟 **`1563s`**，累计单单元 **`33474.5s`**（`429.0–1519.5s`）。
  - `fuse`（5 折并行 CPU，25/25）：墙钟 **`72s`**，累计单单元 **`282.8s`**（`10.3–13.3s`）。
  - `analyze + verify`：墙钟 **`8s`**（`analyze=3.36s`）。
- **磁盘占用**：训练机 `cache/` `2.1 GB`；入库 `reports/phase_cr_final/` `3.3 MB`（含压缩匿名明细 `anon_cr_final_grid.csv.gz` `2.2 MB` 与 `anon_cr_final_bands.csv.gz` `954 KB`，无原始 ID/波形/权重）。

## 4. 复现与离线独立验证命令

```bash
# 1. 训练机端到端（支持按 --folds/--seeds 断点续跑）
python scripts/phase_cr_final/check_inputs.py
python scripts/phase_cr_final/check_inputs.py --root "$CR_OUT/cache"
python scripts/phase_cr_final/run_cr_final.py all \
  --v5-out "$V5_OUT" --v5-data "$V5_DATA" --cr-out "$CR_OUT" --cr-final-out "$CR_FINAL_OUT"

# 2. 本地零 GPU、零原始数据离线独立复算
python scripts/phase_cr_final/run_cr_final.py selftest
python scripts/phase_cr_final/run_cr_final.py verify
```

---

## 9. 下一阶段结构退化红线（**仅作检查清单，本轮未执行**）

当读取矩阵 $Q$ 为整段共享常矩阵、每头标量衰减且压缩状态是唯一被读出的状态时：

$$H_t = \alpha_t H_{t-1} + d_t X_t B_t^\top, \quad C_t = Q w_t, \quad M_t = H_t Q$$
$$M_t = \alpha_t M_{t-1} + d_t X_t (Q^\top B_t)^\top, \quad Y_t = M_t w_t$$

若 $B_t = W_B x_t$ 且写入与读出参数化可以被 $r$ 维基线完全表示，则 $Q^\top W_B$ 可直接吸收入新的写入矩阵。**必须严格区分“状态递推可压缩”与“整套网络严格同一函数类”**：当前 PCSA 路径的 $B$ 经过深度卷积和 SiLU，不能普遍将非线性后的 $Q^\top B$ 提前吸收到输入投影；且若每个阶段单独使用 $Q_p$，单个全局 rank $r$ 的吸收推论也不自动成立。但阶段偏置与 Softmax 本身不构成创新证明。

### 若后续立项，必须全部执行的强对照矩阵（Checklist Only）

| 对照类别 | 必跑配置 | 目的 |
|---|---|---|
| 原生小状态基线 | `Mamba2 d_state ∈ {2, 4, 8, 16}` | 排除低秩收益仅来自缩小状态容量 |
| 阶段机制拆解 | 等秩且无阶段偏置、仅 Softmax、仅阶段偏置、打乱阶段标签 | 区分固定/阶段条件切换与真正动态选择性 |
| 记忆窗口对照 | 同槽位 `Local`（近窗）、`P2` 式固定查询、原生动态查询 | 检验长程递推及动态 `C_t` 的独立增益 |
| 锚定与零对照 | `G7`、`G7 + M0` | 确认超越强非递推基线及零信息融合对照 |
| 公平控制项 | 同输入、同读出与解码、统一 Dropout 与训练预算；同时报参数量与耗时（必要时加参数匹配版） | 防止参数量/容量/优化差异混杂 |

- 针对 MambaSL 中 **TI-C / TV-C** 明确固定、时间变化与阶段条件的区别，不能把已有切换当新贡献。对每个新增机制须证明其无法被对应小状态基线直接吸收，或通过上述强对照证明独立作用。
- 参考文献：[MambaSL，ICLR 2026，TI-C 与 TV-C 的定义和消融](https://proceedings.iclr.cc/paper_files/paper/2026/file/4e07dbaa17e8344d5ef752a9668f3be3-Paper-Conference.pdf)。
