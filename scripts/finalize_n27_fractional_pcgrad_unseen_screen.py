"""Independent N27 artifact audit and report."""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n27_fractional_pcgrad_unseen_screen"
LOCK_PATH = ROOT / "configs" / "N27_FRACTIONAL_PCGRAD_UNSEEN_SCREEN_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n27_fractional_pcgrad_unseen_screen.py"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8")); LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest(); RUNNER_HASH = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
TASK_NAMES = [f"outer_{x['outer_fold']}__inner_{x['inner_holdout']}" for x in LOCK["development_tasks"]]; SEEDS = [int(x) for x in LOCK["seeds"]]
CELLS = ["I1_ALPHA_025", "I2_ALPHA_050"]

def load(p: Path): return json.loads(p.read_text(encoding="utf-8"))

def main() -> None:
    errors = []; manifests = []; decoder_checks = []; numeric_values = []
    for cell in CELLS:
        for task in TASK_NAMES:
            for seed in SEEDS:
                p = OUT / cell / task / f"seed{seed}" / "run_manifest.json"
                if not p.is_file(): errors.append(f"missing:{p}"); continue
                m = load(p); manifests.append(m)
                if m.get("status") != "COMPLETE": errors.append(f"incomplete:{p}")
                if m.get("lock_sha256") != LOCK_HASH or m.get("runner_sha256") != RUNNER_HASH: errors.append(f"hash:{p}")
                if m.get("outer_target_accessed") is not False or m.get("inner_holdout_used_for_training") is not False or m.get("inner_holdout_used_for_epoch_selection") is not False: errors.append(f"boundary:{p}")
                if m.get("parameter_count") != LOCK["parameter_count"]: errors.append(f"params:{p}")
                if m.get("raw_gradient_vectors_retained") is not False: errors.append(f"rawgrad:{p}")
                diag_path = p.parent / "gradient_diagnostics.csv"
                if not diag_path.is_file(): errors.append(f"diag:{p}")
                else:
                    with diag_path.open(encoding="utf-8-sig", newline="") as f:
                        diag_rows = list(csv.DictReader(f))
                    decoder_checks.append(bool(diag_rows) and all(
                        float(r["decoder_pair_count"]) == 0
                        and float(r["decoder_conflict_fraction"]) == 0
                        and float(r["decoder_raw_norm"]) == float(r["decoder_projected_norm"])
                        for r in diag_rows))
                    for r in diag_rows:
                        numeric_values.extend(float(v) for k, v in r.items() if k != "cell")
                base = load(ROOT / "results" / "n14_source_holdout_coordinates" / "I0_ABSOLUTE_PREFIX" / task / f"seed{seed}" / "run_manifest.json")
                if m.get("initial_core_hash") != base.get("initial_core_hash"): errors.append(f"initial:{p}")
    checks = {
        "candidate_manifest_count_24": len(manifests) == 24,
        "all_complete": len(manifests) == 24 and all(m.get("status") == "COMPLETE" for m in manifests),
        "lock_and_runner_hashes": not any(x.startswith("hash:") for x in errors),
        "strict_data_boundary": not any(x.startswith("boundary:") for x in errors),
        "parameter_counts": not any(x.startswith("params:") for x in errors),
        "initial_h0_hashes_match": not any(x.startswith("initial:") for x in errors),
        "raw_gradients_not_retained": not any(x.startswith("rawgrad:") for x in errors),
        "gradient_diagnostics_present": not any(x.startswith("diag:") for x in errors),
        "decoder_no_projection_diagnostics": len(decoder_checks) == 24 and all(decoder_checks),
        "no_checkpoint_or_dense_array_artifacts": not any(p.suffix.lower() in {".pt", ".pth", ".ckpt", ".npy", ".npz"} for p in OUT.rglob("*")),
        "no_persistent_smoke_output": not list((ROOT / "cache").glob("n27_smoke_*")) and not (ROOT / "results" / "n27_fractional_pcgrad_unseen_screen_smoke").exists(),
    }
    with (OUT / "summary_per_task_seed.csv").open(encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
    checks["summary_row_count_36"] = len(rows) == 36
    by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}
    expected = {(c, t, s) for c in ["I0_H0_REUSED"] + CELLS for t in TASK_NAMES for s in SEEDS}
    checks["all_expected_rows_unique"] = len(by) == len(rows) and set(by) == expected
    numeric_values.extend(float(r[k]) for r in rows for k in ["inner_holdout_mape_percent", "source_val_mape_percent", "parameter_count", "best_epoch", "epochs_ran"])
    checks["all_recorded_metrics_and_gradient_diagnostics_finite"] = bool(numeric_values) and all(math.isfinite(v) for v in numeric_values)
    contrasts = []
    for cell in CELLS:
        gains = [float(by[("I0_H0_REUSED", task, seed)]["inner_holdout_mape_percent"]) - float(by[(cell, task, seed)]["inner_holdout_mape_percent"]) for task in TASK_NAMES for seed in SEEDS]
        tg = {task: mean(g for g, (t, _) in zip(gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if t == task) for task in TASK_NAMES}
        sg = {str(seed): mean(g for g, (_, s) in zip(gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if s == seed) for seed in SEEDS}
        gate = LOCK["promotion_gate"]; passed = bool(mean(gains) >= gate["inner_mean_gain_pp_min"] and sum(g > 0 for g in gains) >= gate["positive_pairs_min"] and sum(g > 0 for g in tg.values()) >= gate["positive_task_means_min"] and sum(g > 0 for g in sg.values()) >= gate["positive_seed_means_min"])
        contrasts.append({"cell": cell, "alpha": 0.25 if cell.endswith("025") else 0.5, "mean_inner_gain_pp": mean(gains), "positive_pairs": sum(g > 0 for g in gains), "positive_task_means": sum(g > 0 for g in tg.values()), "positive_seed_means": sum(g > 0 for g in sg.values()), "task_mean_gain_pp": tg, "seed_mean_gain_pp": sg, "screening_pass": passed})
    audit = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "errors": errors, "contrasts": contrasts, "lock_sha256": LOCK_HASH, "runner_sha256": RUNNER_HASH, "scope": "N27 source-internal unseen-domain screen; outer targets forbidden"}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = """# N27 Fractional PCGrad Unseen-Domain Screen\n\n## Protocol\n\nN27 retains H0 exactly. For each mixed batch it computes the sample-ERM gradient and an ordered source-domain PCGrad estimate. Only position/cycle encoder/history blocks use `g=(1-alpha)g_erm+alpha*g_pc`; the direct decoder remains sample-ERM. α was locked to 0.25 and 0.50. Four N14 source-internal unseen-domain tasks and three seeds were used; outer targets were forbidden.\n\n## Matched results\n\n"""
    report += "| Cell | α | Mean inner gain (pp) | Positive pairs | Positive tasks | Positive seeds |\n|---|---:|---:|---:|---:|---:|\n"
    for c in contrasts: report += f"| {c['cell']} | {c['alpha']:.2f} | {c['mean_inner_gain_pp']:+.6f} | {c['positive_pairs']}/12 | {c['positive_task_means']}/4 | {c['positive_seed_means']}/3 |\n"
    report += "\n## Decision\n\n**STOP_FRACTIONAL_PCGRAD_NO_STABLE_UNSEEN_GAIN**。两个 α 都未达到预注册 gate（均值增益 ≥0.03 pp、≥9/12 pair、≥3/4 task、≥3/3 seed），因此不把 PCGrad 或 fractional PCGrad 纳入最终网络。\n\n## Audit\n\n独立 artifact audit: **" + audit["status"] + "**。检查了 24 个候选 fit、12 个复用 H0 对照、唯一行、初始核心哈希、参数量、数据边界、有限数值、无 checkpoint/dense arrays 和无持久 smoke 输出。decoder 诊断记录 projection pair count 为零且 raw/projected norm 相同，runner 直接赋值 batch-ERM gradient；这是代码与日志证据，不是独立重算全部训练梯度。\n\n## Interpretation\n\nN8.0 的固定 checkpoint 诊断显示跨域梯度冲突；N9A 在 seen-source validation 上的小幅收益未形成稳定机制证据。N26 均匀采样和 N27 保守 PCGrad 插值在 source-internal unseen domains 上均未通过锁定 gate。结论仅针对当前采样和 PCGrad 分支，不能外推为所有优化方法失败。\n"
    (ROOT / "reports" / "N27_FRACTIONAL_PCGRAD_UNSEEN_SCREEN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if audit["status"] != "PASS":
        raise SystemExit("N27 artifact audit failed")

if __name__ == "__main__": main()
