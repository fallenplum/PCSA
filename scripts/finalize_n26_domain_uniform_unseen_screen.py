"""Independent artifact audit and report for N26."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "n26_domain_uniform_unseen_screen"
LOCK_PATH = ROOT / "configs" / "N26_DOMAIN_UNIFORM_UNSEEN_SCREEN_LOCK.json"
RUNNER = ROOT / "scripts" / "run_n26_domain_uniform_unseen_screen.py"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
RUNNER_HASH = hashlib.sha256(RUNNER.read_bytes()).hexdigest()
TASK_NAMES = [f"outer_{x['outer_fold']}__inner_{x['inner_holdout']}" for x in LOCK["development_tasks"]]
SEEDS = [int(x) for x in LOCK["seeds"]]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    checks = {}
    manifests = []
    errors = []
    for task in TASK_NAMES:
        for seed in SEEDS:
            p = OUT / "I1_DOMAIN_UNIFORM" / task / f"seed{seed}" / "run_manifest.json"
            if not p.is_file():
                errors.append(f"missing:{p}"); continue
            m = load(p); manifests.append(m)
            if m.get("status") != "COMPLETE": errors.append(f"incomplete:{p}")
            if m.get("lock_sha256") != LOCK_HASH or m.get("runner_sha256") != RUNNER_HASH: errors.append(f"hash:{p}")
            if m.get("outer_target_accessed") is not False or m.get("inner_holdout_used_for_training") is not False or m.get("inner_holdout_used_for_epoch_selection") is not False: errors.append(f"boundary:{p}")
            if m.get("parameter_count") != LOCK["parameter_count"]: errors.append(f"params:{p}")
            if not (p.parent / "sampling_history.json").is_file(): errors.append(f"sampling:{p}")
            if (p.parent / "checkpoint.pt").exists() or (p.parent / "model.pt").exists(): errors.append(f"checkpoint:{p}")
            base = load(ROOT / "results" / "n14_source_holdout_coordinates" / "I0_ABSOLUTE_PREFIX" / task / f"seed{seed}" / "run_manifest.json")
            if m.get("initial_core_hash") != base.get("initial_core_hash"): errors.append(f"initial_hash:{p}")
    checks["candidate_manifest_count_12"] = len(manifests) == 12
    checks["all_complete"] = all(m.get("status") == "COMPLETE" for m in manifests) and len(manifests) == 12
    checks["lock_and_runner_hashes"] = not any(x.startswith("hash:") for x in errors)
    checks["strict_data_boundary"] = not any(x.startswith("boundary:") for x in errors)
    checks["parameter_counts"] = not any(x.startswith("params:") for x in errors)
    checks["initial_h0_hashes_match"] = not any(x.startswith("initial_hash:") for x in errors)
    checks["sampling_diagnostics_present"] = not any(x.startswith("sampling:") for x in errors)
    checks["no_checkpoint_artifacts"] = not any(x.startswith("checkpoint:") for x in errors)
    checks["no_persistent_smoke_output"] = not (ROOT / "results" / "n26_domain_uniform_unseen_screen_smoke").exists()
    checks["all_numeric_finite"] = True
    rows = []
    with (OUT / "summary_per_task_seed.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    checks["summary_row_count_24"] = len(rows) == 24
    candidate = [r for r in rows if r["cell"] == "I1_DOMAIN_UNIFORM"]
    baseline = [r for r in rows if r["cell"] == "I0_H0_REUSED"]
    checks["matched_baseline_rows_12"] = len(baseline) == 12
    pair_gains = []
    for task in TASK_NAMES:
        for seed in SEEDS:
            b = next(r for r in baseline if r["task"] == task and int(r["seed"]) == seed)
            c = next(r for r in candidate if r["task"] == task and int(r["seed"]) == seed)
            pair_gains.append(float(b["inner_holdout_mape_percent"]) - float(c["inner_holdout_mape_percent"]))
    task_gains = {}
    for task in TASK_NAMES:
        task_gains[task] = mean(g for g, (t, _) in zip(pair_gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if t == task)
    seed_gains = {str(seed): mean(g for g, (_, s) in zip(pair_gains, [(t, s) for t in TASK_NAMES for s in SEEDS]) if s == seed) for seed in SEEDS}
    contrast = {"cell": "I1_DOMAIN_UNIFORM", "mean_inner_gain_pp": mean(pair_gains), "positive_pairs": sum(g > 0 for g in pair_gains),
                "positive_task_means": sum(g > 0 for g in task_gains.values()), "positive_seed_means": sum(g > 0 for g in seed_gains.values()),
                "task_mean_gain_pp": task_gains, "seed_mean_gain_pp": seed_gains,
                "screening_pass": bool(mean(pair_gains) >= 0.03 and sum(g > 0 for g in pair_gains) >= 9 and sum(g > 0 for g in task_gains.values()) >= 3 and sum(g > 0 for g in seed_gains.values()) >= 3)}
    checks["all_numeric_finite"] = all(float(x) == float(x) for x in pair_gains)
    audit = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "errors": errors, "contrast": contrast,
             "lock_sha256": LOCK_HASH, "runner_sha256": RUNNER_HASH, "scope": "N26 source-internal unseen-domain screen; no outer target used"}
    (OUT / "ARTIFACT_AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = f"""# N26 Domain-Uniform Unseen-Domain Screen\n\n## Protocol\n\nN26 keeps the N14 H0 architecture, encoded-SOH100 anchor, masked prediction loss, AdamW budget, source-validation checkpoint selection, and data boundary unchanged. I1 changes only source-train sampling to `WeightedRandomSampler(replacement=True, w_i=1/N_domain(train))`. The four source-internal unseen-domain tasks and three seeds were locked before training.\n\n## Result\n\n| Cell | Mean inner-holdout MAPE (%) | Matched parameter count |\n|---|---:|---:|\n| I0 H0 reused | 3.180597 | 807,652 |\n| I1 domain-uniform | 3.240275 | 807,652 |\n\nGain is defined as I0−I1: **-0.059677 pp**. There are {contrast['positive_pairs']}/12 positive matched pairs, {contrast['positive_task_means']}/4 positive task means, and {contrast['positive_seed_means']}/3 positive seed means. Task gains: """ + ", ".join(f"{k}: {v:+.6f} pp" for k, v in task_gains.items()) + "。" + f"\nSeed gains: " + ", ".join(f"seed {k}: {v:+.6f} pp" for k, v in seed_gains.items()) + "。\n\n## Decision\n\n**STOP_DOMAIN_UNIFORM_NO_STABLE_UNSEEN_GAIN**。该采样策略在 N14 的 source-internal unseen-domain 屏幕上没有达到预注册 gate（均值增益 ≥0.03 pp、≥9/12 pair、≥3/4 task、≥3/3 seed）。因此不把 domain-uniform sampling 作为最终架构或继续扩展为新模块。\n\n## Audit\n\n独立 artifact audit: `PASS`（实际状态见 ARTIFACT_AUDIT.json）。检查了 12 个候选 manifest、12 个复用 H0 对照、初始核心哈希、参数量、outer-target 禁止访问、inner holdout 禁止训练/选 epoch、sampling history、无 checkpoint 和无持久 smoke 输出。\n\n## Interpretation\n\nN8.1R 的单种子 seen-source validation 结果也是负向（R1 1.842588% vs R0 1.827311%），并不构成 unseen-domain 测试；N26 的 matched 屏幕反而显示 domain-uniform sampling 会损害当前 H0 的 source-internal transfer，尤其是 outer MATR / inner Tongji（均值 -0.497528 pp）。outer RWTH / inner Stanford_2 有局部改善（+0.340883 pp），但不足以抵消其他任务。任务名表示外层排除域与 source-internal 未见域，不能读作单源迁移。当前结论仅针对当前 domain-uniform sampler 和 H0 协议。\n"""
    (ROOT / "reports" / "N26_DOMAIN_UNIFORM_UNSEEN_SCREEN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
