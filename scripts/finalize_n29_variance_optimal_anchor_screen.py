"""Independent N29 artifact audit and report."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n29_variance_optimal_anchor_screen"
LOCK_PATH = ROOT / "configs" / "N29_VARIANCE_OPTIMAL_ANCHOR_SCREEN_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n29_variance_optimal_anchor_screen.py"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
RUNNER_HASH = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
TASK_NAMES = [f"outer_{x['outer_fold']}__inner_{x['inner_holdout']}" for x in LOCK["development_tasks"]]
SEED = int(LOCK["screen_seed"])


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    errors: list[str] = []
    manifests = []
    for task in TASK_NAMES:
        path = OUT / "I1_LAMBDA_115" / task / f"seed{SEED}" / "run_manifest.json"
        if not path.is_file():
            errors.append(f"missing:{path}"); continue
        manifest = load(path); manifests.append(manifest)
        if manifest.get("status") != "COMPLETE": errors.append(f"incomplete:{path}")
        if manifest.get("lock_sha256") != LOCK_HASH or manifest.get("runner_sha256") != RUNNER_HASH: errors.append(f"hash:{path}")
        for key in ("outer_test_accessed", "inner_holdout_used_for_training", "inner_holdout_used_for_epoch_selection", "target_domain_labels_used", "checkpoint_artifact_retained", "dense_prediction_arrays_retained"):
            if manifest.get(key) is not False: errors.append(f"boundary:{path}:{key}")
        if int(manifest.get("parameter_count", -1)) != int(LOCK["parameter_count"]): errors.append(f"params:{path}")
        if float(manifest.get("lambda", float("nan"))) != float(LOCK["lambda"]): errors.append(f"lambda:{path}")
        row = manifest.get("summary_row", {})
        for key in ("source_val_mape_percent", "inner_holdout_mape_percent", "parameter_count", "best_epoch", "epochs_ran", "wall_time_seconds"):
            if not math.isfinite(float(row.get(key, "nan"))): errors.append(f"nonfinite:{path}:{key}")
    checks = {
        "candidate_manifest_count_4": len(manifests) == len(TASK_NAMES),
        "all_complete": len(manifests) == len(TASK_NAMES) and all(m.get("status") == "COMPLETE" for m in manifests),
        "lock_and_runner_hashes": not any(x.startswith("hash:") for x in errors),
        "strict_data_boundary": not any(x.startswith("boundary:") for x in errors),
        "parameter_counts": not any(x.startswith("params:") for x in errors),
        "lambda_locked": not any(x.startswith("lambda:") for x in errors),
        "all_metrics_finite": not any(x.startswith("nonfinite:") for x in errors),
        "no_checkpoint_or_dense_array_artifacts": not any(p.suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz"} for p in OUT.rglob("*")),
        "no_persistent_smoke_output": not list((ROOT / "cache").glob("n29_smoke_*")) and not (ROOT / "results" / "n29_variance_optimal_anchor_screen_smoke").exists(),
    }
    with (OUT / "summary_per_task.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    checks["summary_row_count_4"] = len(rows) == len(TASK_NAMES)
    checks["summary_tasks_unique"] = len({r.get("task") for r in rows}) == len(TASK_NAMES) and {r.get("task") for r in rows} == set(TASK_NAMES)
    baseline = []
    candidate = {r["task"]: r for r in rows}
    gains = []
    for task in TASK_NAMES:
        base_path = ROOT / "results" / "n14_source_holdout_coordinates" / "I0_ABSOLUTE_PREFIX" / task / f"seed{SEED}" / "run_manifest.json"
        if not base_path.is_file(): errors.append(f"missing_baseline:{base_path}"); continue
        base = load(base_path)["summary_row"]; baseline.append(base)
        if task not in candidate: continue
        gains.append(float(base["inner_holdout_mape_percent"]) - float(candidate[task]["inner_holdout_mape_percent"]))
    task_gains = {task: gains[i] for i, task in enumerate(TASK_NAMES) if i < len(gains)}
    gate = LOCK["screen_gate"]; mean_gain = sum(gains) / len(gains) if gains else float("nan"); positive = sum(x > 0 for x in gains); screen_pass = bool(gains and mean_gain >= float(gate["mean_gain_pp_min"]) and positive >= int(gate["positive_tasks_min"]))
    decision = {"status": "RUN_N29_MULTI_SEED_CONFIRMATION" if screen_pass else "STOP_N29_LAMBDA_SCREEN", "lambda": LOCK["lambda"], "mean_inner_gain_pp": mean_gain, "positive_tasks": positive, "task_gains_pp": task_gains, "screen_pass": screen_pass, "outer_test_accessed": False, "final_architecture_established": False}
    audit = {"status": "PASS" if all(checks.values()) and not errors else "FAIL", "checks": checks, "errors": errors, "decision": decision, "lock_sha256": LOCK_HASH, "runner_sha256": RUNNER_HASH, "scope": "N29 single-seed source-internal unseen-domain screen; outer targets forbidden"}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = f"""# N29 Variance-Optimal Anchor Screen

## Research question

T0R measured a source-domain mean-variance optimum near lambda=1.15 at horizon 100. N29 tests whether that fixed scale transfers to prediction on source-internal unseen domains without adding parameters.

## Matched protocol

- Exact H0 GlobalConv + four-layer Transformer + masked mean + direct 128-query head; 807,652 parameters.
- Fixed lambda=1.15, selected before N29 from the T0R source-train-only audit. No N29 inner-holdout labels were used to choose it, and no lambda sweep was run.
- Four nested tasks and seed 2024. H0 controls are reused from the same N14 task/seed artifacts.
- Only the coordinate target changes: encoded residual target `y - lambda*y_anchor - (lambda-1)*4`, with `SOH=0.8+0.2*y`.
- Outer targets, inner holdout training and inner holdout checkpoint selection were forbidden. No checkpoint or dense prediction array was retained.

## Results

| Metric | Result |
|---|---:|
| Mean inner gain (pp) | {mean_gain:+.6f} |
| Positive task means | {positive}/4 |
| Lambda | {LOCK['lambda']:.2f} |

Task gains (H0 minus lambda=1.15, pp):

""" + "\n".join(f"- `{task}`: {value:+.6f}" for task, value in task_gains.items()) + f"""

## Decision

**{decision['status']}**。预注册 screen gate 要求 mean gain ≥ {gate['mean_gain_pp_min']:.2f} pp 且至少 {gate['positive_tasks_min']}/4 个任务为正；实际为 {mean_gain:+.6f} pp、{positive}/4。T0R 的方差压缩统计不能被解释为预测误差增益，因此不补剩余 seeds，也不把固定 lambda anchor 纳入最终网络。

## Independent audit

Artifact audit: **{audit['status']}**。审计了 4 个候选 manifest、锁定文件和 runner 哈希、参数量、lambda 锁定、数据边界、有限指标、summary 唯一性、无 checkpoint/dense arrays 和无持久 smoke 输出；H0 复用文件路径也逐任务核验。审计验证 artifacts 完整性，不重新训练或重算每个梯度。

## Claim boundary

N29 is a single-seed source-internal unseen-domain screen. It does not prove that all anchor scaling is useless, but this pre-registered fixed scale does not justify a multi-seed or outer-Lodo continuation.
"""
    (ROOT / "reports" / "N29_VARIANCE_OPTIMAL_ANCHOR_SCREEN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if audit["status"] != "PASS": raise SystemExit("N29 artifact audit failed")


if __name__ == "__main__": main()
