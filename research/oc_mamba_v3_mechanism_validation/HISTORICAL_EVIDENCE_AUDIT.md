# OC-Mamba V3 历史实证审计与口径核正

- 规范版本：`oc_mamba_v3_mechanism_validation_v1`
- 执行分支：`codex/oc-mamba-v3-mechanism-validation`（自 `codex/sr-psm-v2-diagnosis` 派生）
- 审计数来源（严格只读）：`research/eo_ddssm_final_validation/`、`research/sr_psm_v2_idea_validation/`、`research/sr_psm_v2_diagnosis/` 及核心源码 `scripts/eo_ddssm_p1b/router.py`、`scripts/eo_ddssm_v1/model_r3.py`、`scripts/sr_psm_v2/{model.py,ssm.py,trainer.py}`

---

## 1. 本轮必须继承的历史核心实证结论

| 主题 | 核心事实与认证数值（取自原始 CSV/JSON 与源码） | 对 OC-Mamba V3 设计的硬约束意义 |
|---|---|---|
| **Route-10 Anchor 通路保护** | 在 [P3_DIAGNOSIS_REPORT_ZH.md](../eo_ddssm_final_validation/P3_DIAGNOSIS_REPORT_ZH.md) 十域 LODO 中，Route-10 十域等域 MAPE 为 `5.8463%`（`anchor_MAE = 0.03661`，显著优于 `Mamba3-Direct` `0.06126` 与 `Mamba3-Flow` `0.05509`）；`Five-dim Fick` 观测器内部有效秩仅 `1.28–1.34 / 5`（`FreeSpectrum` 未证明独立多尺度优越性），但 **Route-10 整体 `H1 -> a1` 通路具有明确跨域 Anchor 保底价值**。 | **本轮完整冻结 Route-10 Anchor 所依赖的全部上游模块**（五维观测器、圈内编码器、Record Proj、CrossRecordSSM、`anchor_mlp`），统一输出冻结 `a1`；Change 条件统一使用冻结 `a0`。 |
| **V2 容量观测信号有效性** | [MAIN_METRICS.csv](../sr_psm_v2_idea_validation/MAIN_METRICS.csv) 中 `V2-C1` 将 `MATR` `Change MAE` 从 `V2-C0` 的 `0.03404 / 0.03302` 降至 `0.02462 / 0.02176`；[D2_RATE_MAPPING.csv](../sr_psm_v2_diagnosis/D2_RATE_MAPPING.csv) 显示模型早期初始速率 `r0` 与未来真实对数衰退速率显著正相关（`ISU target` Pearson `+0.501 / +0.505`，`MATR target` `+0.578 / +0.535`，`near` 窗 `+0.922 ~ +0.959`）。 | 继承 V2 的 **`compute_capacity_and_voltage_obs`** 归一化相对容量观测 `l_k = -log(Q_obs / Q_ref)` 与严格可比性掩码 `m_Q,k` 及 `m_V,k`。 |
| **`early_summary` 直连跨域失效** | [D2_DOMAIN_PROBE.csv](../sr_psm_v2_diagnosis/D2_DOMAIN_PROBE.csv) 显示 `P1-Summary` / `P1-AnchorInput` 域身份分类达 `90.5%–95.2%`；[D2_FROZEN_INTERVENTIONS.csv](../sr_psm_v2_diagnosis/D2_FROZEN_INTERVENTIONS.csv) 证明用 `source_train` 均值仅替换 `Anchor` 端 `early_summary` 即把 `MATR` `Anchor MAE` 从 `0.0744 / 0.0547` 降至 `0.0104 / 0.0100`，仅替换动力学 `r_b` 端 `early_summary` 即把 `ISU` 超边界降至 `32.0% / 38.8%`。同时物理尺度缩放 `c in {0.8, 1.25}` 验证严格不变（`<= 2.51e-7`）。 | **严禁 `early_summary` 直连、原 `H0/H1` 绕过 SSM、或原始 record token 直连新 Change Head**；采用早 20 圈参考中心化的 H0 记录特征。 |
| **自主指数 ODE 必须停止** | `ISU` 目标域上 `gamma = 3.72–3.85` 在约 1000 圈内擦除 `r0` 记忆，`4900` 圈对 `r_b` 灵敏度比 `S_b / S_0 = 17.2x–17.9x`；而 `r_b` 在 `ISU source_train` 上对域名 `one-hot R² = 0.971–0.972`，造成 `ISU >3187 dense` 崩塌（`C1: 52.33% / 53.55%`，`C2: 72.27% / 71.36%` vs `C0: 13.91% / 18.62%`）。 | **彻底移除自主指数 ODE、`r_b` 与损伤反馈 `a, D_c`**，回归 Route-10 共享六项有界时间基 `FutureReadoutHead`（不再用 KRH 或搜索时间基）。 |
| **D1 交叉替换与交叉项归因** | [D1_MAIN_METRICS.csv](../sr_psm_v2_diagnosis/D1_MAIN_METRICS.csv) 显示 `D1-01 (a0 + C1 Change)` 在 `MATR` 大幅战胜 `D1-11`（`5.43%/4.55%` vs `8.09%/6.47%`），在 `MATR 1234` 战胜 `D1-00`（`4.55% vs 5.39%`），但在 `MATR 2024` 输给 `D1-00`（`5.43% vs 4.24%`）因失去 `D1-00` `-0.002050` 负交叉项抵消且在 `ISU >3187` 仍崩至 `63.4%/55.2%`。 | D1 冻结拼装既未证明 `C1 Change` 无条件优于 `C0`，也未否定容量创新机制；必须将 **A2 vs A1（因果机制）** 与 **A2 vs A0（整体竞争力）** 分层独立裁决，并始终做 `Anchor + Change + Cross-Term` 分解。 |

---

## 2. 历史口径与技术审计核正声明

1. **V2 实际 Checkpoint 选模指标核正（重要）**：
   - 核查 `scripts/sr_psm_v2/trainer.py`（L298–306）及 `SOURCE_SELECTIONS_SEALED.json`：V2-C1/C2 实际早停与 `selected.pt` 选模指标为 **`cert_point_MAPE`（`full_K100_native_point_weighted_MAPE`）**，`cert_macro_MAPE` 仅作为辅助日志 `source_macro_MAPE` 同步记录；此前 `research/sr_psm_v2_diagnosis/TECHNICAL_CORRECTIONS.md` L66 曾误述“真实用于早停选模的标准认证指标为 `source_val_macro_MAPE`”。
   - **OC-Mamba V3 严格沿用历史真实选模指标 `full_K100_native_point_weighted_MAPE` (`cert_point_MAPE`)**，并同步记录域等权 `cert_macro_MAPE`，绝不在事后依 `Macro MAPE` 切换 checkpoint。
2. **历史参数与回放校准口径**：
   - `V2-C1` 真实非零任务梯度参数量经 `technical_audit` 实测为 `71,981`（总 `74,256` 扣除 `2,275` 个零梯度参数，较原报告 `73,021` 额外扣除因 `beta=0` 零梯度的 `Lambda` `1,040` 参数）。本轮 OC-Mamba V3 必须在 Preflight G2 阶段直接用一次冻结梯度审计核验 A1 与 A2 均满足 `total_trainable == task_gradient_nonzero`。
   - 历史 `V2-C0 (Route-10)` 成绩：2 折等权目标 Full MAPE **`6.0428%`**（`ISU 2024: 7.9198%`、`ISU 1234: 6.6193%`、`MATR 2024: 4.2420%`、`MATR 1234: 5.3900%`），2 折等权 Anchor MAE **`0.04440`**，Change MAE **`0.03813`**，ISU `>3187 dense` **`16.2697%`**（`13.9149% / 18.6246%`）。本轮将直接从 `.cache/eo_ddssm_p1b/p1b1_fits/` 复用经 SHA256 认证的 4 个 `Route-10` checkpoint 作为 `V3-A0`。
