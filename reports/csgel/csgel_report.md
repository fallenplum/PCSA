# CSGEL 最终实验报告：工况与退化状态引导的电化学知识共享

## 1. 预注册假说总判决

基于提交 `3d8ca708`，在锁定 `CE0 + B3` 主干（零 TW、零 ODE、零新残差头）、统一预算（`400` steps, `AdamW lr=0.003, WD=1.0`, `Cosine eta_min=1e-4`）及严格参数匹配（`Arm B = Arm C = 12,014` 参数，低秩 `R=2` 新增 `962 < 2,000` 参数）的 RTX A6000 三臂决胜实验中，**研究核心假说（CSGEL 条件乘性交互 $C$ 优于仅共享映射 $B$）未获支持（`hypothesis_supported = False`）**：

| 预注册验收标准（`C vs B` 主检验） | 观测结果 | 判定 |
|---|---|---|
| 1a. `LODO_578 CellChg MSE` 改善 | `B = 0.0022846` vs `C = 0.0022871`（`-0.11%`，差值 `+2.5e-6`） | **FAIL** |
| 1b. `LODO_578` 域宏平均 `MacroCellChg MSE` 改善 | `B = 0.0019879` -> `C = 0.0019776`（`-0.52%`） | PASS |
| 2. 两个随机种子改善方向一致 | `seed=42`: `0.0022872 -> 0.0022713`（微胜）；`seed=2024`: `0.0022820 -> 0.0023029`（退化） | **FAIL** |
| 3. 配对 Cluster Bootstrap `95% CI` 支持正向增益 | `diff_imp = -2.5e-6`, `95% CI [-7.54e-5, +9.89e-5]`, `p_pos = 43.52%`, `342/578` 改善 | **FAIL** |
| 4. `VAL_183` 不出现明显退化（`<= +2%`） | `B = 0.0007879` vs `C = 0.0007897`（`-0.23%`） | PASS |

**结论分离**：
- **`A -> B`（引入 Quantile-VRCSS + 共享低秩映射与状态先验）**：在同域 `VAL_183` 上带来明确增益（`0.0008253 -> 0.0007879`, `+4.53%`, `120/183` 改善, `p_pos = 95.68%`；`CLEAN_CORE`: `+4.94%`, `95% CI [+1e-6, +8.74e-5]`），但在跨实验室 `LODO_578` 上相比裸 `CE0 (Arm A)` 退化（`0.0018456 -> 0.0022846`, `-23.79%`, `p_pos = 0.0%`）。
- **`B -> C`（独立检验条件—状态乘性交互项 $\gamma(c) \odot V^\top e$）**：在同等特征与参数量下，启用交互项 `C` 与无交互共享映射 `B` 在总体轨迹误差、分前缀误差与 `810` 对排序上几乎等价甚至略逊一筹（`LODO CellChg -0.11%`, `VAL -0.23%`），交互项未能解决“电化学分位分布特征在未见实验域上的可迁移性瓶颈”。

---

## 2. Stage 1 预检、GPU 冒烟与 Gate A 审计摘要

1. **Stage 1 数据质量与 Quantile-VRCSS**（详见 [data_quality_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/data_quality_audit.md) 与 [quantile_vrcss_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/quantile_vrcss_preflight.csv)）：
   - `Tongji c132`（`Tongji2_CY45-05`, `24` 颗）原始 `.pkl` 传感器温度与顶层温度键均为 `0`，保持标记缺失（`NaN`, `temp_is_finite = 0`）。
   - 全量唯一 2 颗末端 `SOH > 0.85` 的 `True-EOL` 电芯（`ISU-ILCC_G21C3` `eol=449, end_soh=0.9445`；`ISU-ILCC_G43C3` `eol=994, end_soh=0.9839`）经波形核查均属于中期零容量采集断档（`c=448..485` 与 `c=993..1127`）后于 `c=486 / c=1128` 恢复循环并分别于 `c=634 / c=2541` 真实跌破 `80%`；保留其合法前段构建 `DQ_Corrected` 对照口径，同时冻结 `Clean-Core`（`train = 537/578`、`val = 181/183`，保留全部 `10` 训练域与 `7` 验证域）。
   - 基于 cycles `1..3` 容量加权提取的 Quantile-VRCSS 在全数据集、全前缀 `S={10,25,50,100}` 达到 **`100.0%` 覆盖率**、`neg_bins = 0`、`cons_err_p99 = 4e-7`，`LFP` 归一化香农熵从等宽桶 `0.4995` 跃升至 **`1.0000`**（`train overall: 0.7679 -> 0.9904`、`val overall: 0.7921 -> 0.9998`）；因果扰动硬门禁 `max|diff| = 2.22e-16 <= 1e-7`。
2. **GPU 硬件与冒烟检验（`ubuntu`, `NVIDIA RTX A6000`, `GPU-e04e2a6e-3bc7-bc6a-c4fa-3a08cea09218`）**：
   - `test_accessed = False`；参数量 `A = 11,052`、`B = 12,014`、`C = 12,014`（`+962 < 2,000`）；
   - 同种子 step-0 输出严格相等（`max|B - C| = 0.0`）；step-1 `g[-1]` 梯度 `1.8e-5 > 0`，step-2 `g[0]` 梯度 `1e-6 > 0`、`V` 梯度 `0.000588 > 0`，单独交互项 $\gamma(c) \odot V^\top e$ 对 `g[-1]`（`9.5e-5`）与 `V`（`5e-6`）梯度均严格非零。
3. **Gate A（历史 CE0 复现，门槛 `<= 1.0%`）**：**PASS**（`LODO CellChg = 0.0018456`, `PtChg = 0.0026192`, `PtMAPE = 4.07938%`, `VAL CellChg = 0.0008253`，最大相对误差 **`0.0434%`**）。

---

## 3. 总体成绩对比（`Orig`、`DQ_Corrected`、`Clean-Core` 与分种子）

| Scope | 口径 / 子集 | Arm | `Seed 42 CellChg` | `Seed 2024 CellChg` | `2-Seed CellChg` | `PtChg MSE` | `PtMAPE (%)` | `MacroCellChg` | `γ RMS` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `LODO_578` | `Orig ALL (578)` | **`A`** | **`0.0017717`** | **`0.0019194`** | **`0.0018456`** | **`0.0026192`** | **`4.07938`** | **`0.0016052`** | `0.0` |
| `LODO_578` | `Orig ALL (578)` | `B` | `0.0022872` | `0.0022820` | `0.0022846` | `0.0034299` | `4.74410` | `0.0019879` | `0.09498` |
| `LODO_578` | `Orig ALL (578)` | `C` | `0.0022713` | `0.0023029` | `0.0022871` | `0.0034234` | `4.76823` | `0.0019776` | `0.09559` |
| `LODO_578` | `CLEAN_CORE (537)` | `A / B / C` | — | — | **`0.0018769`** / `0.0023107` / `0.0023131` | — | **`4.117`** / `4.767` / `4.792` | **`0.0016075`** / `0.0020357` / `0.0020186` | — |
| `LODO_578` | `RIGHT_CENSORED (101)` | `A / B / C` | — | — | **`0.0020723`** / `0.0036401` / `0.0038711` | — | **`3.888`** / `5.239` / `5.481` | **`0.0016799`** / `0.0029010` / `0.0033836` | — |
| `LODO_578` | `DQ_RightCens (103)` | `A / B / C` | — | — | **`0.0021728`** / `0.0036896` / `0.0039169` | — | **`3.927`** / `5.260` / `5.500` | **`0.0020014`** / `0.0031717` / `0.0036471` | — |
| `LODO_578` | `ABNORMAL_TERM (2)` | `A / B / C` | — | — | `0.0072465` / **`0.0061872`** / `0.0062296` | — | `7.925` / **`7.390`** / `7.407` | `0.0072465` / **`0.0061872`** / `0.0062296` | — |
| `VAL_183` | `Orig ALL (183)` | `A` | `0.0008229` | `0.0008277` | `0.0008253` | `0.0009039` | `2.22828` | `0.0006917` | `0.0` |
| `VAL_183` | `Orig ALL (183)` | **`B`** | **`0.0007857`** | **`0.0007901`** | **`0.0007879`** | **`0.0008427`** | **`2.15704`** | **`0.0006713`** | `0.08649` |
| `VAL_183` | `Orig ALL (183)` | `C` | `0.0007870` | `0.0007923` | `0.0007897` | `0.0008437` | `2.16250` | `0.0006751` | `0.08059` |
| `VAL_183` | `CLEAN_CORE (181)` | `A / B / C` | — | — | `0.0008307` / **`0.0007896`** / `0.0007912` | — | `2.232` / **`2.157`** / `2.163` | `0.0006910` / **`0.0006640`** / `0.0006671` | — |
| `VAL_183` | `RIGHT_CENSORED (37)` | `A / B / C` | — | — | `0.0008396` / **`0.0007456`** / `0.0007491` | — | `2.124` / **`2.028`** / `2.044` | `0.0005900` / **`0.0005252`** / `0.0005277` | — |

（注：`DQ_Corrected ALL` 因仅修正 `G21C3`/`G43C3` 的 `right_censored` 与断档 `eol` 标签并完整保留合法前段轨迹，全集均值 `A=0.0018456, B=0.0022846, C=0.0022871` 与 `Orig` 完全一致；两颗异常断档前段在 `B/C` 下较 `A` 有 `-14.6%` 改善。）

---

## 4. 分域、固定 Horizon、`810` 对排序与配对 Bootstrap 细则

### 4.1 分域 `CellChg MSE`（2-seed 均值，[csgel_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_by_dataset.csv)）

- **`LODO_578`（`10` 域）**：
  - `A -> B` 改善域：`CALCE`（`0.002764 -> 0.001440`, `-47.9%`）、`ISU_ILCC`（`0.003066 -> 0.002871`, `-6.4%`）、`UL_PUR`（`0.000263 -> 0.000212`, `-19.6%`）；退化域：`HUST`（`0.003015 -> 0.004624`）、`SNL`（`0.001030 -> 0.002714`）、`MATR`（`0.001344 -> 0.002118`）、`RWTH`（`0.001188 -> 0.001961`）、`Stanford_2`（`0.001753 -> 0.002079`）、`MICH`（`0.000912 -> 0.001056`）、`Tongji`（`0.000716 -> 0.000805`）。
  - `B -> C`（交互项净变化）：`SNL` 改善（`0.002714 -> 0.002334`, `-0.000381`），`Tongji / Stanford_2 / RWTH / MICH / ISU_ILCC` 微弱改善（`-0.00001 ~ -0.00002`），但被 `HUST`（`+0.000240`）与 `MATR`（`+0.000089`）退化抵消。
- **`VAL_183`（`7` 域）**：`B` 与 `C` 均在 `HUST`（`-0.000174`）、`ISU_ILCC`（`-0.000080`）、`MATR`（`-0.000055`）、`Tongji`（`-0.000038`）显著超越 `A`，仅在 `SNL`（`0.000306 -> 0.000477`）与 `Stanford_2`（`0.000970 -> 0.000999`）略逊。

### 4.2 固定预测跨度与 `810` 对排序（[csgel_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_summary.csv) & [csgel_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_paired_bootstrap.csv)）

- **固定跨度（`LODO_578`, `ALL_VALID_DS`, `total_mse / within_spearman_macro`）**：
  - `S=100, h=100`: `A=0.000520 / 0.2345`, `B=0.000543 / 0.1918`, `C=0.000553 / 0.1899`
  - `S=100, h=500`: `A=0.003272 / 0.1216`, `B=0.002521 / 0.2127`, **`C=0.002465 / 0.2054`**（中程 `h=500` 上 `B/C` 显著压低总误差并提升域内排序，但被 `h=1000` `A=0.008080` vs `B=0.009545 / C=0.009860` 域间偏差反超）。
- **`810` 对电芯隐含寿命排序（`Orig_810` 与 `DQ_ExclAbn (809)` / `DQ_PostGapEOL (810)` 三口径结论完全一致）**：
  - `Orig_810`:
    * `S=10`: `A=0.4549`, `B=0.4290`, `C=0.4265`（`C vs B: -0.0025`）
    * `S=25`: `A=0.4796`, `B=0.4623`, `C=0.4549`（`C vs B: -0.0074`）
    * `S=50`: `A=0.4870`, `B=0.4833`, `C=0.4932`（`C vs B: +0.0099`）
    * `S=100`: `A=0.4796`, `B=0.5043`, `C=0.4994`（`B vs A: +0.0247, CI [-0.0635, +0.1120]`；`C vs B: -0.0049, CI [-0.0293, +0.0175]`）。
- **配对 Cluster Bootstrap（`10,000` 次）**：
  - `LODO_578 C vs B`: `-2.5e-6`（`CI [-7.54e-5, +9.89e-5]`, `p_pos=43.52%`）；`B vs A`: `-0.0004391`（`CI [-0.0007175, -0.0001909]`, `p_pos=0.0%`）。
  - `VAL_183 B vs A`: **`+3.74e-5`**（`CI [-5.2e-6, +8.49e-5]`, `p_pos=95.68%`, `120/183`）；`VAL_183 CLEAN_CORE B vs A`: **`+4.10e-5`**（**`CI [+1.0e-6, +8.74e-5]`, `p_pos=97.71%`**）。

---

## 5. 严格停止结论与交付清单

按预注册验收条款，**CSGEL 条件乘性交互假说在 `LODO_578` 上未获支持，严格终止探索——不再改标、不删域、不增模块、不调参，亦禁止触碰 `171` 颗封存 test**。唯一经过实证的发现是：分位桶 Quantile-VRCSS 与低秩状态映射在同域（`VAL_183`）与中程 `h=500` 上具备明确信号，但在严苛留一实验域外推中，新增输入极易引入域偏移而拉高远期偏差，裸 `CE0 (Arm A)` 依然是最稳健的跨域基准模型。

- 报告 6 项交付物（均位于 [reports/csgel/](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel)）：
  - [data_quality_audit.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/data_quality_audit.md)
  - [quantile_vrcss_preflight.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/quantile_vrcss_preflight.csv)
  - [csgel_report.md](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_report.md)
  - [csgel_summary.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_summary.csv)
  - [csgel_by_dataset.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_by_dataset.csv)
  - [csgel_paired_bootstrap.csv](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/reports/csgel/csgel_paired_bootstrap.csv)
- 实验脚本：[run_stage1_preflight.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_csgel/run_stage1_preflight.py)、[run_csgel_stage2.py](file:///d:/develop/patchtst/battery_ai/_eo_ddssm_p1b_preflight/scripts/phase_csgel/run_csgel_stage2.py)
