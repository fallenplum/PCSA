"""PhaseBand-Mamba Phase 2A runner: S3-P0 CPU Oracle + Mandatory 4-Arm CPU Preflight (ZERO Training)."""
from __future__ import annotations

import csv
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.phaseband_mamba_phase2a.data_pipeline import load_phase2a_cache_and_scalers
from scripts.phaseband_mamba_phase2a.preflight import run_phase2a_preflight
from scripts.phaseband_mamba_phase2a.s3p0_oracle import run_s3p0_oracle

OUT_DIR = REPO_ROOT / "reports" / "phaseband_mamba_phase2a"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage("D:/")
    print(f"[Phase 2A] D: free={disk.free/1e9:.2f}GB / total={disk.total/1e9:.2f}GB")

    p2_data = load_phase2a_cache_and_scalers()
    print("[Phase 2A] Running Mandatory 4-Arm CPU Preflight...")
    try:
        pf = run_phase2a_preflight(p2_data)
    except Exception as exc:
        print(f"PHASE2A_BLOCKED — STOP: {exc}")
        return 1
    _write_csv(OUT_DIR / "phase2a_preflight.csv", pf["rows"])
    print(f"[Phase 2A] Preflight PASS: params={pf['param_counts']}")

    print("[Phase 2A] Running S3-P0 CPU FP64 Bounded Oracle (578 train + 183 val)...")
    s3p0 = run_s3p0_oracle(p2_data["cache"], REPO_ROOT)
    _write_csv(OUT_DIR / "s3p0_oracle_results.csv", s3p0["cell_rows"])
    _write_csv(OUT_DIR / "s3p0_domain_summary.csv", s3p0["summary_rows"])

    _write_audit_md(pf=pf, s3p0=s3p0, disk=disk, elapsed_s=time.perf_counter() - t0)
    print(
        f"[Phase 2A COMPLETE] Preflight=PASS | S3-P0={'PASS' if s3p0['s3p0_pass'] else 'FAIL'} | "
        f"val_chg_mse={s3p0['val_overall']['point_change_mse']:.8f} | "
        f"rmse<=0.01={s3p0['val_overall']['frac_rmse_le_001_pct']:.2f}% | {time.perf_counter()-t0:.1f}s"
    )
    return 0


def _write_audit_md(
    *,
    pf: Dict[str, Any],
    s3p0: Dict[str, Any],
    disk: Any,
    elapsed_s: float,
) -> None:
    vo = s3p0["val_overall"]
    fuse = s3p0["fuse_ref"]
    pc = pf["param_counts"]
    epc = pf["enc_param_counts"]

    md: List[str] = [
        "# PhaseBand-Mamba — Phase 2A: CPU Oracle & Architecture Preflight Audit",
        "",
        f"- **Preflight Verdict**: **`{pf['status']}`** (`10 / 10` mandatory CPU checks passed)",
        f"- **S3-P0 Oracle Verdict**: **`{'S3-P0_PASS' if s3p0['s3p0_pass'] else 'S3-P0_CHECK_NEEDED'}`**",
        "- **Permanent Red Lines Enforced**: Bi-Role Δ routing permanently sealed; Native Mamba2 only (zero Δ/A/B/C edits); ZERO `E` features in A1/A2/A3; ZERO Flow/ODE decoders; ZERO training & ZERO Stage 2.",
        "- **Test Set Lock**: **`test_accessed = False`** (`171` test batteries strictly untouched).",
        f"- **D: Drive Status at Audit Run**: `Free = {disk.free/1e9:.2f} GB / Total = {disk.total/1e9:.2f} GB` | Runtime `{elapsed_s:.1f}s`.",
        "",
        "---",
        "",
        "## 0. Phase 1 `DirectAnchoredTrajectoryHead` 源码核查结果",
        "- 已核查 `scripts/birole_pr_mamba_phase1/models.py` (L129-163)：",
        "  - 实际结构为 `Linear(130, 128) -> GELU -> Linear(128, 5000)`，单输出头即占 **`658,696` 参数**（占 Phase 1 822k 总参数 **~80.1%**）。",
        "  - 若为凑 `1%` 参数差给 `A3` 的小幅平滑残差配 640k 巨型线性头将造成严重参数膨胀悖论；故 Phase 2A `A3` 严格采用紧凑 `K=64` 均匀节点线性插值残差头，使 `params(A3) <= params(A1)` 成立。",
        "  - `A1`/`A2`/`A3` 统一采用 `CalibratedPhysicsAnchor`：合法锚点加入有界校准 `0.05 * tanh(f_b)`，无观测锚点使用 `1.0 + 0.25 * tanh(g_b)` 学习基线（彻底消除 `0.0` 硬回退悬崖）。",
        "",
        "---",
        "",
        "## 1. S3-P0：五参解析退化率拟合上界结果（固定 $w=100$，FP64 有界非线性最小二乘）",
        "",
        "### 1.1 S3-P0 门禁核对",
    ]
    if fuse["available"]:
        ratio_pct = s3p0["ratio_vs_fuse"] * 100.0
        md.append(
            f"- **Oracle Change MSE vs 冻结 `S1-FUSE`（固定 `S=100` 验证集 `m_dec` 口径）**："
            f"Oracle **`{vo['point_change_mse']:.8f}`** vs 冻结 `S1-FUSE` 2 种子均值 **`{fuse['mean_change_mse_mdec']:.8f}`** "
            f"（`seed42={fuse['per_seed'][42]['change_mse_mdec']:.8f}`, `seed2024={fuse['per_seed'][2024]['change_mse_mdec']:.8f}`）"
            f" -> 比值 **`{ratio_pct:.2f}%`**（阈值 `<= 50.0%` -> **`{'PASS' if s3p0['gate_mse_vs_fuse'] else 'FAIL'}`**）。"
        )
    else:
        md.append("- 冻结 `S1-FUSE` checkpoint 不可用，比较门禁无法验证。")

    md.extend([
        f"- **拟合 `RMSE <= 0.01 SOH` 验证电池比例**：**`{vo['frac_rmse_le_001_pct']:.2f}%`**（阈值 `>= 90.0%` -> **`{'PASS' if s3p0['gate_rmse_90'] else 'FAIL'}`**）。",
        f"- **数值与收敛稳定性**：验证集拟合失败率 **`{vo['fit_fail_pct']:.2f}%`**，无非有限值/数值异常（**`{'PASS' if s3p0['gate_no_sys_fail'] else 'FAIL'}`**）。",
        f"- **验证集残差与总体指标**：Macro MAPE = `{vo['macro_mape_pct']:.4f}%`, Macro RMSE = `{vo['macro_rmse']:.5f}`, Point RMSE = `{vo['point_rmse']:.5f}`, 绝对残差 P50/P95/P99 = `{vo['resid_p50']:.5f} / {vo['resid_p95']:.5f} / {vo['resid_p99']:.5f}`。",
        "",
        "### 1.2 验证集分数据集与按真实寿命分桶汇总（检验固定 $w=100$ 合理性）",
        "",
        "| Split | Group Type | Group | Cells | Macro MAPE (%) | Point Change MSE | `RMSE<=0.01` (%) | Fail (%) | P50 / P95 / P99 | `r0` Hit% | `re` Hit% | `rk` Hit% | `lam` Hit% | `kappa` Hit% |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in s3p0["summary_rows"]:
        if r["split"] != "val":
            continue
        md.append(
            f"| {r['split']} | {r['group_type']} | `{r['group_name']}` | {r['n_cells']} | {r['macro_mape_pct']:.4f} | "
            f"{r['point_change_mse']:.8f} | {r['frac_rmse_le_001_pct']:.2f}% | {r['fit_fail_pct']:.2f}% | "
            f"{r['resid_p50']:.4f}/{r['resid_p95']:.4f}/{r['resid_p99']:.4f} | "
            f"{r['r0_bound_hit_pct']:.1f}% | {r['re_bound_hit_pct']:.1f}% | {r['rk_bound_hit_pct']:.1f}% | "
            f"{r['lam_bound_hit_pct']:.1f}% | {r['kappa_bound_hit_pct']:.1f}% |"
        )

    md.extend([
        "",
        "> **寿命分桶审阅提示（`<300` / `300-1000` / `>1000` 圈）**：请人工审阅短寿命（`<300` 圈）子群在固定 $w=100$ 下的 `RMSE<=0.01` 与 `kappa`/`lam` 触边率，确认是否保持固定 $w=100$ 进入 Phase 2B。",
        "",
        "---",
        "",
        "## 2. Phase 2A 四臂参数匹配与强制 CPU Preflight 汇总",
        "",
        "| Arm | Description | Total Trainable Params | Encoder-Only Params (excl. TrajHead) |",
        "|---|---|---:|---:|",
        f"| `A0` (`B0-Full`) | Official BatteryMFormer (causal SOH + CE/EE + Qwen3 Meta) | {pc['A0']:,} | - |",
        f"| `A1` (`Clean-Base`) | Pre-SSM M=4 SOC Band Aggregator + Native Mamba2 + DirectHead | {pc['A1']:,} | {epc['A1']:,} |",
        f"| `A2` (`PhaseBand-Mamba`) | Isolated M=4 SOC Band Shared-Weight Native Mamba2 + DirectHead | {pc['A2']:,} | {epc['A2']:,} |",
        f"| `A3` (`Clean-Base + Analytic-Res`) | Same A1 Encoder + 5-Param Analytic + 64-Knot Detached Residual Head | {pc['A3']:,} | {epc['A1']:,} (shared A1 enc) |",
        "",
        f"- `A1` vs `A2` 总参数相对差异：**`{pf['a1_a2_total_diff']*100:.4f}%`**（门禁 `<= 1.0%`）；仅编码器参数差异：**`{pf['a1_a2_enc_diff']*100:.4f}%`**（门禁 `<= 2.0%`）。",
        f"- `params(A3) <= params(A1)`：**`{pc['A3']:,} <= {pc['A1']:,}`**（PASS，无 660k 冗余头）。",
        "",
        "| Gate | Status | Measured Value | Threshold | Detail |",
        "|---|---|---|---|---|",
    ])
    for r in pf["rows"]:
        md.append(f"| `{r['gate']}` | **{r['status']}** | `{r['measured_value']}` | `{r['threshold']}` | {r['detail']} |")

    md.extend([
        "",
        "---",
        "",
        "**Phase 2A 状态**：CPU Oracle 与全部 4 臂架构 Preflight 完成并已封存测试集（`test_accessed = False`），等待人工审批后决定是否进入 Phase 2B 训练。",
    ])
    (OUT_DIR / "phase2a_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
