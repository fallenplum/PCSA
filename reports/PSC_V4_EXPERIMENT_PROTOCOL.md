# PSC-Mamba2 V4 实验协议与仓库审计锁定说明书

- **协议版本**：`psc_mamba2_v4_decisive_validation_v1`
- **工作分支**：`codex/psc-mamba2-v4-decisive-validation`
- **执行锁**：`research/psc_mamba2_v4/EXECUTION_LOCK.json`
- **硬件锁定**：全部 20 个正式训练单元统一锁定在服务器 `NVIDIA RTX A6000`（严格 FP32、关闭 TF32、禁用 AMP）。

---

## 1. 仓库基线、数据格式与参数化前置审计结果

1. **`Vanilla-Mamba2-Flow` 基座结构与训练配置**：
   - 原生实现为 `PooledStateDynamicsFlow(backbone='M', r=16)`（`100,525` 参数）：圈内 `1` 层 `MaskedMamba2`（`4 heads, d_state=4, headdim=16, expand=1`），跨圈 `2` 层 `MaskedMamba2`（`8 heads, d_state=16, headdim=16, expand=2, d_model=64, ngroups=1`），接 `mean + last` 池化、`Anchor Head`、16 维对角解析有界 `Future Flow` 及 `Future Decoder`。
   - 训练严格沿用 `SPEC.json`：AdamW（`lr=3e-4, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8`）、`effective_batch=32 / microbatch=8`、`clip=1.0`、主 `K=100` + 辅 `[40,60,80]` 轮换权重 `0.25`、`max_updates=4000`、早停 `patience=10 after 1500 min 2500`、源验证选模指标 `full_K100_native_point_weighted_MAPE`（`update 0` 不选）。
2. **十域 VIQ 原始单位、容量坐标与掩码语义**：
   - 物理单位严格为 `(V, A, Ah)`，`phase 0` 对应正电流充电，`phase 1` 对应负电流放电；`point_mask` 标明合法采样点，`raw` 为源训练集仿射标准化数组。
   - 核查源包全部记录证实：上游统一容量重采样在无重置段内单调保留 `Q` 路径与方向；部分来源（`MATR`, `CALCE`, `MICH`, `SNL`）在单相中间存在采样空洞（如 `MATR phase 0` 分段），而 `ISU_ILCC phase 0` 末点（`j=148->149`）存在 47 条 `dQ < 0` 重置边，已由连续无重置邻对过滤规则严格隔离。
3. **原始 Mamba2 参数化与初始化**：
   - `A = -exp(A_log)`（`A_log ~ log(Uniform(1, 16))`），`Delta = softplus(dt + dt_bias)`（初始 `[0.001, 0.1]`），状态写入为 `Delta * x * B.T`，`D skip = ones(nheads)`，`GatedRMSNorm`。
4. **历史诊断域口径与泄露核查**：
   - 上游 `DATA_PROVENANCE.md` 与 `signal_only_4lodo_epo/data.py` 验证：`nominal_override_applied = False`、`downstream_prefix_only = True`，无额定容量、真实 SOH 或全寿命统计量进入模型输入。
   - `ISU_ILCC` 严格超源支持沿用 `dense > 3187`（11 颗/6566 点）、`dense > 3197`（11 颗/6459 点）及 `sparse > 3187`（10 颗/164 点）；`ISU_ILCC` 与 `MATR` 均保留“具有历史研发曝光、非首次盲测”边界披露。

---

## 2. 自参考物理观测、应力时钟与五臂模型设计

1. **物理观测与应力时钟（严格无未来/目标信息）**：
   - 仅使用前 100 位置 VIQ 与 `point_mask`（任意 `k >= cutoff` 在特征构造前清零隔离）；`Q_ref` 与参考电压曲线 `U_ref,b(q)` 仅使用前 20 位置；缺失 `Q_ref` 禁用额定容量回退。
   - 方向均衡吞吐量 `ell_bal[k]` 消除双程相对于单程的 2 倍机械放大；相对电流负荷 `r[k,b]`（`h^-1`）与 32 点同工况自参考电压漂移 `d[k,b]`（`V`）经 `phi(u)=u/(1+u)` 映射，缺失项采用中性中位回退 `0.5`。
   - 源训练集采用**记录均衡口径**标定尺度 `s_r, s_d` 及步长尺度 `s_p`，定义 `Delta_k = 0`（全缺失）、`min(3, p[k]/s_p)`（可靠吞吐）、`1`（有效记录但吞吐不可计算）。
2. **五组受控实验臂（2 折 `ISU_ILCC, MATR` × 2 种子 `2024, 1234` = 20 单元）**：
   - `M0`（`100,525` 参数）：原始 `Vanilla-Mamba2-Flow`。
   - `M1-G`（`103,181` 参数）：接入 16 维物理观测 `A_k`，单位静态增益写入 + 原生可学习步长与可学习衰减。
   - `M2-Const`（`102,125` 参数）：接入 `A_k` + 单位静态增益写入 + 固定双尺度半衰期 `[2,4,8,16,32,64,128,256]` + 有效记录 `Delta=1`。
   - `M2-Learned`（`102,702` 参数）：同构于 `M2-Const`，由轻量 MLP 学习共享标量 `Delta = 3*sigmoid(f(A_k))`（初值标定约 `1.0`，沿用相同缺失/回退规则）。
   - `M2-Physics`（`102,125` 参数）：完整 PSC-Mamba2（`A_k` + 显式方向均衡应力时钟 + 中性回退 + 单位静态增益 + 固定双尺度谱）。

---

## 3. 源域预登记子群与 Gate A / Gate B 锁定判据

- **源验证集第 9.7 节子群阈值（训练前锁定，样本充足性标准 `N >= 10`）**：
  - 显著初衰：`anchor_SOH_100 < 0.96`（`ISU_ILCC/val N=18`, `MATR/val N=20`，均 `>= 10`）。
  - 平台型：`0.96 <= anchor_SOH_100 <= 1.02`（`ISU_ILCC/val N=24`, `MATR/val N=17`，均 `>= 10`）。
  - 容量回升：`anchor_SOH_100 > 1.02`（`ISU_ILCC/val N=7`, `MATR/val N=9`，标记 `N < 10` 为样本不足谨慎解读）。
  - `RWTH`：`domain == 'RWTH'`（每折验证集 `N=5`，标记小样本参考）。
  - 风险调查阈值：显著初衰子群相对 `M0` 的 `Anchor MAE` 或 `Full MAPE` 恶化 `> 5%`。
- **Preflight 锁定通过摘要**：Check A/B/C 全部 `PASS`（格式审计全 16 项反事实删减中位变化 `2.18%–2.77%`、`p90` `5.23%–7.44%`）；Check D 确认 `M1-G`（`103,181` 参数）无需额外重标定即可稳定训练；Check E 确认 `T=128/256` 慢头在源域非坍缩。
- **Gate A（核心机制）与 Gate B（完整任务）**：严格执行任务书第 10 节预登记公式，先逐单元算电池等权误差，再对 `2 域 × 2 种子` 等权平均后计算 `relative_gain = (E_control - E_physics) / E_control`，并在封存前零目标接触（`target_reads = 0`）。
