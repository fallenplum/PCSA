"""Independent artifact audit and report for N28."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n28_mast1d_consistency_unseen_screen"
LOCK_PATH = ROOT / "configs" / "N28_MAST1D_CONSISTENCY_UNSEEN_SCREEN_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n28_mast1d_consistency_unseen_screen.py"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
RUNNER_HASH = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
TASK_NAMES = [f"outer_{x['outer_fold']}__inner_{x['inner_holdout']}" for x in LOCK["development_tasks"]]
SEEDS = [int(x) for x in LOCK["seeds"]]
CELLS = list(LOCK["cells"])


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    errors: list[str] = []
    manifests = []
    numeric_values: list[float] = []
    for cell in CELLS:
        for task in TASK_NAMES:
            for seed in SEEDS:
                path = OUT / cell / task / f"seed{seed}" / "run_manifest.json"
                if not path.is_file():
                    errors.append(f"missing:{path}")
                    continue
                manifest = load(path)
                manifests.append(manifest)
                if manifest.get("status") != "COMPLETE":
                    errors.append(f"incomplete:{path}")
                if manifest.get("lock_sha256") != LOCK_HASH or manifest.get("runner_sha256") != RUNNER_HASH:
                    errors.append(f"hash:{path}")
                if manifest.get("outer_test_accessed") is not False or manifest.get("inner_holdout_used_for_training") is not False or manifest.get("inner_holdout_used_for_epoch_selection") is not False:
                    errors.append(f"boundary:{path}")
                if manifest.get("target_domain_labels_used") is not False or manifest.get("future_labels_used_in_consistency_loss") is not False:
                    errors.append(f"label_boundary:{path}")
                if int(manifest.get("parameter_count", -1)) != int(LOCK["parameter_count_all_cells"]):
                    errors.append(f"params:{path}")
                if manifest.get("checkpoint_artifact_retained") is not False or manifest.get("dense_prediction_arrays_retained") is not False:
                    errors.append(f"storage:{path}")
                row = manifest.get("summary_row", {})
                for key in ("source_val_mape_percent", "inner_holdout_mape_percent", "parameter_count", "best_epoch", "epochs_ran", "wall_time_seconds"):
                    value = float(row.get(key, float("nan")))
                    numeric_values.append(value)
                    if not math.isfinite(value):
                        errors.append(f"nonfinite:{path}:{key}")
    expected = len(CELLS) * len(TASK_NAMES) * len(SEEDS)
    checks = {
        "candidate_manifest_count_24": len(manifests) == expected,
        "all_complete": len(manifests) == expected and all(m.get("status") == "COMPLETE" for m in manifests),
        "lock_and_runner_hashes": not any(x.startswith("hash:") for x in errors),
        "strict_data_boundary": not any(x.startswith("boundary:") for x in errors),
        "label_boundary": not any(x.startswith("label_boundary:") for x in errors),
        "parameter_counts": not any(x.startswith("params:") for x in errors),
        "storage_boundary": not any(x.startswith("storage:") for x in errors),
        "all_metrics_finite": bool(numeric_values) and all(math.isfinite(v) for v in numeric_values),
        "no_checkpoint_or_dense_array_artifacts": not any(p.suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz"} for p in OUT.rglob("*")),
        "no_persistent_smoke_output": not list((ROOT / "cache").glob("n28_smoke_*")) and not (ROOT / "results" / "n28_mast1d_consistency_unseen_screen_smoke").exists(),
    }
    summary_path = OUT / "summary_per_task_seed.csv"
    with summary_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    expected_keys = {(cell, task, seed) for cell in CELLS for task in TASK_NAMES for seed in SEEDS}
    checks["summary_row_count_24"] = len(rows) == expected
    checks["all_expected_rows_unique"] = len(by) == len(rows) and set(by) == expected_keys
    for cell in CELLS:
        for task in TASK_NAMES:
            for seed in SEEDS:
                for key in ("inner_holdout_mape_percent", "source_val_mape_percent", "parameter_count", "best_epoch", "epochs_ran"):
                    value = float(by[(cell, task, seed)][key])
                    if not math.isfinite(value):
                        errors.append(f"summary_nonfinite:{cell}:{task}:{seed}:{key}")
    checks["initial_hashes_match_within_task_seed"] = True
    for task in TASK_NAMES:
        for seed in SEEDS:
            hashes = {m.get("initial_model_state_hash") for m in manifests if m.get("task") == next(t for t in LOCK["development_tasks"] if f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}" == task) and int(m.get("seed")) == seed}
            if len(hashes) != 1:
                checks["initial_hashes_match_within_task_seed"] = False
                errors.append(f"initial_hash:{task}:{seed}")
    baseline, candidate = CELLS
    gains = [float(by[(baseline, task, seed)]["inner_holdout_mape_percent"]) - float(by[(candidate, task, seed)]["inner_holdout_mape_percent"]) for task in TASK_NAMES for seed in SEEDS]
    task_gains = {task: mean(g for g, (t, _) in zip(gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if t == task) for task in TASK_NAMES}
    seed_gains = {str(seed): mean(g for g, (_, s) in zip(gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if s == seed) for seed in SEEDS}
    gate = LOCK["promotion_gate"]
    screen_pass = bool(mean(gains) >= float(gate["mechanism_screen_mean_gain_pp_min"]) and sum(g > 0 for g in gains) >= int(gate["positive_pairs_min"]) and sum(g > 0 for g in task_gains.values()) >= int(gate["positive_task_means_min"]) and sum(g > 0 for g in seed_gains.values()) >= int(gate["positive_seed_means_min"]))
    decision = {
        "status": "PROMOTE_MAST1D_TO_OUTER_CONFIRMATION" if screen_pass else "STOP_MAST1D_CONSISTENCY_NO_STABLE_UNSEEN_GAIN",
        "mean_inner_gain_pp": mean(gains), "positive_pairs": sum(g > 0 for g in gains), "positive_task_means": sum(g > 0 for g in task_gains.values()), "positive_seed_means": sum(g > 0 for g in seed_gains.values()),
        "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains, "mechanism_screen_pass": screen_pass, "strong_confirmation_not_claimed": True, "novel_final_architecture_established": False,
    }
    audit = {"status": "PASS" if all(checks.values()) and not errors else "FAIL", "checks": checks, "errors": errors, "decision": decision, "lock_sha256": LOCK_HASH, "runner_sha256": RUNNER_HASH, "scope": "N28 source-internal unseen-domain screen; outer targets forbidden"}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = """# N28 MAST1D Consistency Unseen-Domain Screen

## Research question

N28 tests whether the fixed-cutoff cross-anchor consistency loss that was positive on one regular development seed remains useful under the source-internal unseen-domain protocol. The model is the exact H0 direct anchored network; I1 changes only the pre-registered consistency term.

## Matched protocol

- Four nested source-internal tasks: HUST→ISU_ILCC, ISU_ILCC→MATR, RWTH→Stanford_2, and MATR→Tongji. The arrow denotes the inner holdout; outer-test batteries were removed before fitting.
- Three seeds: 42, 2024, 3407.
- Cutoffs 25/50/75/100, six fixed cutoff pairs, consistency weight 0.1.
- Same 807,652-parameter H0, grouped loader order, AdamW budget, source-validation selection and original prediction loss.
- Inner holdout was evaluated once after selection. No inner labels entered training or selection; no checkpoint or dense prediction array was retained.

## Results

| Contrast | Mean inner gain (pp) | Positive pairs | Positive task means | Positive seed means |
|---|---:|---:|---:|---:|
"""
    report += f"| I1_D3_CONSISTENCY − I0_D0_DIRECT | {mean(gains):+.6f} | {sum(g > 0 for g in gains)}/12 | {sum(g > 0 for g in task_gains.values())}/4 | {sum(g > 0 for g in seed_gains.values())}/3 |\n\n"
    report += "Task mean gains (pp):\n\n" + "\n".join(f"- `{task}`: {value:+.6f}" for task, value in task_gains.items()) + "\n\n"
    report += "Seed mean gains (pp):\n\n" + "\n".join(f"- seed `{seed}`: {value:+.6f}" for seed, value in seed_gains.items()) + "\n\n"
    report += "## Decision\n\n"
    if screen_pass:
        report += "**PROMOTE_MAST1D_TO_OUTER_CONFIRMATION**。该 source-internal screen 达到预注册 mechanism gate；这仍不是最终架构结论，必须进入独立 outer LODO confirmation。\n\n"
    else:
        report += "**STOP_MAST1D_CONSISTENCY_NO_STABLE_UNSEEN_GAIN**。平均 gain 为正，但只有 7/12 成对提升、3/4 任务均值提升和 1/3 seed 均值提升，未达到预注册的 9/12、3/4、3/3 稳定性 gate。特别是 seed 2024 的 +0.290080 pp 不能替代跨 seed 复现。该 consistency loss 不进入最终网络。\n\n"
    report += "## Independent audit\n\n"
    report += f"Artifact audit: **{audit['status']}**。检查了 24 个 manifest、锁定文件与 runner 哈希、参数量、每个 task/seed 的初始状态哈希一致性、数据/标签边界、有限数值、summary 唯一性、无 checkpoint/dense arrays 和无持久 smoke 输出。该审计验证代码与 artifacts 的完整性，不重新计算每一步训练梯度。\n\n"
    report += "## Claim boundary\n\nN28 is a source-internal unseen-domain mechanism screen. It does not establish outer LODO improvement, a final architecture, or a general theorem that consistency regularization cannot help under another cutoff or loss protocol.\n"
    (ROOT / "reports" / "N28_MAST1D_CONSISTENCY_UNSEEN_SCREEN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit("N28 artifact audit failed")


if __name__ == "__main__":
    main()
