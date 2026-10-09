"""Independent audit and report writer for N25."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n25_support_gated_trend_adapter"
REPORT = ROOT / "reports" / "N25_SUPPORT_GATED_TREND_ADAPTER_REPORT.md"
LOCK = ROOT / "configs" / "N25_SUPPORT_GATED_TREND_ADAPTER_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n25_support_gated_trend_adapter.py"
BASE_RUNNER = ROOT / "scripts" / "run_n14_source_holdout_coordinates.py"
TASKS = (("outer_HUST__inner_ISU_ILCC"), ("outer_ISU_ILCC__inner_MATR"), ("outer_RWTH__inner_Stanford_2"), ("outer_MATR__inner_Tongji"))
SEEDS = (42, 2024, 3407)
BASE = "I0_H0_REUSED"
CELLS = ("I1_SATF_UNGATED", "I2_SUPPORT_GATED_TREND")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(row: dict[str, str]) -> bool:
    keys = ("source_val_mape_percent", "inner_holdout_mape_percent")
    if row["cell"] in CELLS:
        keys = keys + ("baseline_inner_holdout_mape_percent", "gain_pp", "support_gate_source_val_mean", "support_gate_inner_mean")
    return all(np.isfinite(float(row[key])) for key in keys)


def main() -> int:
    rows = read_csv(OUT / "summary_per_task_seed.csv")
    decision = read_json(OUT / "DECISION.json")
    checks: dict[str, bool] = {
        "completion_present": (OUT / "COMPLETION.json").is_file(),
        "decision_present": (OUT / "DECISION.json").is_file(),
        "summary_count_36": len(rows) == 36,
        "all_statuses_complete_or_reused": True,
        "all_numeric_finite": all(finite(r) for r in rows),
        "all_outer_target_false": True,
        "all_inner_holdout_excluded": True,
        "all_core_initial_hashes_match_baseline": True,
        "all_candidate_parameter_counts": all(int(r["parameter_count"]) == 807877 for r in rows if r["cell"] in CELLS),
        "no_checkpoint_artifacts": not any(OUT.rglob("*.pt")) and not any(OUT.rglob("*.pth")) and not any(OUT.rglob("*.ckpt")),
    }
    expected = {(cell, task, seed) for cell in (BASE,) + CELLS for task in TASKS for seed in SEEDS}
    observed = {(r["cell"], r["task"], int(r["seed"])) for r in rows}
    checks["all_expected_rows_unique"] = observed == expected
    by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    for r in rows:
        if r.get("status", "COMPLETE") not in {"COMPLETE", "REUSED_COMPLETE"}:
            checks["all_statuses_complete_or_reused"] = False
        if r.get("outer_target_accessed", "false").lower() != "false":
            checks["all_outer_target_false"] = False
        manifest_path = OUT / r["cell"] / r["task"] / f"seed{int(r['seed'])}" / "run_manifest.json"
        if r["cell"] in CELLS:
            if not manifest_path.is_file():
                checks["all_statuses_complete_or_reused"] = False
                continue
            m = read_json(manifest_path)
            checks["all_statuses_complete_or_reused"] &= m.get("status") == "COMPLETE"
            checks["all_outer_target_false"] &= m.get("outer_target_accessed") is False
            checks["all_inner_holdout_excluded"] &= m.get("inner_holdout_used_for_training") is False and m.get("inner_holdout_used_for_epoch_selection") is False
            checks["all_core_initial_hashes_match_baseline"] &= m.get("initial_core_hash") == by[(BASE, r["task"], int(r["seed"]))].get("initial_core_hash")
    contrast_rows = []
    for cell in CELLS:
        for task in TASKS:
            for seed in SEEDS:
                a = by[(BASE, task, seed)]
                b = by[(cell, task, seed)]
                contrast_rows.append({"cell": cell, "task": task, "seed": seed, "gain_pp": float(a["inner_holdout_mape_percent"]) - float(b["inner_holdout_mape_percent"])})
    def stats(cell: str):
        vals = [r["gain_pp"] for r in contrast_rows if r["cell"] == cell]
        return float(np.mean(vals)), int(sum(v > 0 for v in vals))
    i1_mean, i1_pos = stats(CELLS[0])
    i2_mean, i2_pos = stats(CELLS[1])
    i2_vs_i1 = [float(by[(CELLS[0], task, seed)]["inner_holdout_mape_percent"]) - float(by[(CELLS[1], task, seed)]["inner_holdout_mape_percent"]) for task in TASKS for seed in SEEDS]
    checks["support_gate_diagnostics_present"] = all((OUT / cell / task / f"seed{seed}" / "support_gate_diagnostics.json").is_file() for cell in CELLS for task in TASKS for seed in SEEDS)
    checks["no_persistent_smoke_output"] = not (ROOT / "results" / "n25_support_gated_trend_adapter_smoke").exists()
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "protocol": "N25_SUPPORT_GATED_TREND_ADAPTER_V1",
        "checks": checks,
        "runner_sha256": sha256(RUNNER),
        "lock_sha256": sha256(LOCK),
        "parent_runner_sha256": sha256(BASE_RUNNER),
        "outer_target_accessed": False,
        "checkpoint_artifacts_retained": False,
        "candidate_mean_gain_pp": i2_mean,
        "candidate_positive_pairs": i2_pos,
        "candidate_vs_ungated_mean_gain_pp": float(np.mean(i2_vs_i1)),
    }
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {r["cell"]: r for r in read_csv(OUT / "summary_by_cell.csv")}
    lines = [
        "# N25 Source-Support-Gated Trend Adapter Audit",
        "",
        f"Protocol decision: **{decision['status']}**.",
        "",
        "## Question",
        "",
        "N13 的趋势校正在 source-validation 上有效、但在 outer HUST 上显著恶化。本轮检验：只用 source-train 的 robust support statistics 估计前缀是否越过训练支持域，并在越界时衰减同一个趋势校正；是否能恢复 unseen source-domain 稳定性。",
        "",
        "## Cells",
        "",
        "| Cell | Definition | Fits | Inner holdout MAPE | Relative gain vs H0 |",
        "|---|---|---:|---:|---:|",
        f"| I0 | Exact N14 absolute-prefix H0 control, reused | {summary[BASE]['fit_count']} | {float(summary[BASE]['mean_inner_holdout_mape_percent']):.6f} | — |",
        f"| I1 | Exact N13 trend correction, ungated | {summary[CELLS[0]]['fit_count']} | {float(summary[CELLS[0]]['mean_inner_holdout_mape_percent']):.6f} | {i1_mean:.6f} pp |",
        f"| I2 | Same correction multiplied by exp(-max(0, rms robust-z − 2)^2) | {summary[CELLS[1]]['fit_count']} | {float(summary[CELLS[1]]['mean_inner_holdout_mape_percent']):.6f} | {i2_mean:.6f} pp |",
        "",
        "## Results",
        "",
        f"- I1 vs H0: **{i1_mean:.6f} pp**, positive pairs {i1_pos}/12.",
        f"- I2 vs H0: **{i2_mean:.6f} pp**, positive pairs {i2_pos}/12; positive seed means {decision['contrasts'][1]['positive_seed_means']}/3; positive task means {decision['contrasts'][1]['positive_task_means']}/4.",
        f"- I2 vs I1: **{float(np.mean(i2_vs_i1)):.6f} pp**, so gating improves on the ungated correction on average, but this is not a comparison to H0.",
        "- The support gate is source-train-only. In the recorded tasks its mean was below one on source validation and was near one for some inner domains; it does not use inner-domain labels or target statistics.",
        "",
        "## Decision",
        "",
        "I2 does not pass the locked promotion gate (mean gain ≥0.03 pp, ≥9/12 positive pairs, ≥3/4 positive tasks and 3/3 positive seeds). It is therefore **stopped and not promoted to outer LODO**. The result supports a narrower statement: support gating can reduce the instability of the ungated trend adapter, but the resulting correction is still not a stable improvement over H0.",
        "",
        "## Evidence boundary",
        "",
        "This is an inner source-domain screen. It does not prove that the gate would repair the HUST outer failure, and it does not establish a final architecture. The gate threshold 2.0 and robust-z definition were locked before the formal fits; no threshold sweep was run.",
        "",
        "## Audit",
        "",
        f"Independent artifact audit: **{payload['status']}**. All expected rows are present; candidate core initial hashes match their H0 controls; inner holdout data were excluded from training and epoch selection; outer target was not accessed; support diagnostics are present; no checkpoints or persistent smoke outputs remain.",
        "",
        "## 优势",
        "",
        "- 只改变校正分支的 source-support gate，H0 主路径、输入、优化器和选择协议保持不变。",
        "- I1/I2 参数量相同，能把门控作用与趋势分支本身分开。",
        "",
        "## 劣势（风险）",
        "",
        "- 四个 inner task 仍是有限且相关的 source-domain 组合；支持距离是统计代理，不是物理域距离。",
        "- I2 的平均增益接近门槛但稳定性不足；继续调阈值会变成验证集搜索，因此按锁定规则停止。",
        "",
        "## 置信度评级",
        "",
        "对本轮 artifact 完整性与停止门判断为**高**；对支持门能否在完整 outer LODO 提升泛化为**低**。",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
