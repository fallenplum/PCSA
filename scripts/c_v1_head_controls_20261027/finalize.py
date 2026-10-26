"""Uniform saved-prediction scoring after all 24 source fits are published."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from scripts import finalize_autonomous_capacity_baselines as legacy

ROOT = Path(__file__).resolve().parents[2]
STAGE = "c_v1_head_controls_20261027"
ARMS = ("POOL_NODES", "TOKEN_QUERY", "POOL_FUNCTION")
TASKS, SEEDS = tuple(legacy.TASKS), tuple(legacy.SEEDS)
METRICS = (*legacy.METRICS, "local_level_mse", "local_centered_mse", "local_centered_rmse")
PUBLIC_PATHS = [f"results/{STAGE}/{name}.csv" for name in
                ("UNITS", "DOMAINS", "TASKS", "SEEDS", "OVERALL", "PAIRED_BATTERY_SUMMARY")] + [
                f"results/{STAGE}/RESULTS.json", f"report/{STAGE}/RESULTS_REPORT.md"]


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def csvwrite(path, rows):
    require(bool(rows), "EMPTY_REQUIRED_SCORE_TABLE")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = list(values)
    return math.fsum(float(value) for value in values) / len(values) if values else None


def aggregate(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in ("arm", "task", "seed", "horizon"))].append(row)
    units, domains = [], []
    for (arm, task, seed, horizon), group in buckets.items():
        meta = dict(arm=arm, task=task, seed=seed, horizon=horizon)
        available = []
        for domain in sorted({r["domain"] for r in group}):
            supported = [r for r in group if r["domain"] == domain and r["support"]]
            row = {**meta, "domain": domain, "batteries": len(supported), "points": sum(r["support"] for r in supported),
                **{m: mean(r[m] for r in supported) for m in METRICS}}
            domains.append(row)
            if supported:
                available.append(row)
        units.append({**meta, "registered_batteries": len(group), "batteries": sum(r["batteries"] for r in available),
            "points": sum(r["points"] for r in available), "domains": len(available),
            **{m: mean(r[m] for r in available) for m in METRICS}})
    tasks = []
    for arm in ARMS:
        for task in TASKS:
            for horizon in legacy.WINDOWS:
                selected = [r for r in units if r["arm"] == arm and r["task"] == task and r["horizon"] == horizon]
                require({r["seed"] for r in selected} == set(SEEDS), "BOTH_SEEDS_REQUIRED")
                require(all(len({r[key] for r in selected}) == 1 for key in ("batteries", "points", "domains")), "SEED_SUPPORT_CHANGED")
                tasks.append({"arm": arm, "task": task, "horizon": horizon,
                    **{key: selected[0][key] for key in ("batteries", "points", "domains")},
                    **{m: mean(r[m] for r in selected) if all(r[m] is not None for r in selected) else None for m in METRICS}})
    overall, seeds = [], []
    for arm in ARMS:
        for horizon in legacy.WINDOWS:
            selected = [r for r in tasks if r["arm"] == arm and r["horizon"] == horizon and r["batteries"]]
            overall.append({"arm": arm, "horizon": horizon, "supported_tasks": len(selected),
                **{m: mean(r[m] for r in selected) for m in METRICS}})
            for seed in SEEDS:
                selected = [r for r in units if r["arm"] == arm and r["seed"] == seed and r["horizon"] == horizon and r["batteries"]]
                seeds.append({"arm": arm, "seed": seed, "horizon": horizon, "supported_tasks": len(selected),
                    **{m: mean(r[m] for r in selected) for m in METRICS}})
    return units, domains, tasks, seeds, overall


def paired(rows):
    combined = defaultdict(list)
    for r in rows:
        if r["support"]:
            combined[r["arm"], r["task"], r["domain"], r["battery_id"], r["horizon"]].append(r)
    by_arm = {}
    for key, group in combined.items():
        require({r["seed"] for r in group} == set(SEEDS), "PAIRED_BOTH_SEEDS_REQUIRED")
        by_arm[key] = {m: mean(r[m] for r in group) for m in METRICS}
    private, public = [], []
    for baseline, candidate in (("POOL_NODES", "TOKEN_QUERY"), ("POOL_NODES", "POOL_FUNCTION"), ("TOKEN_QUERY", "POOL_FUNCTION")):
        for (arm, task, domain, battery, horizon), old in by_arm.items():
            if arm != baseline:
                continue
            require((candidate, task, domain, battery, horizon) in by_arm, "MATCHED_CANDIDATE_MISSING")
            new = by_arm[candidate, task, domain, battery, horizon]
            private.append({"baseline": baseline, "candidate": candidate, "task": task, "domain": domain,
                "battery_id": battery, "horizon": horizon, "baseline_mae": old["mae"], "candidate_mae": new["mae"],
                "delta_mae": new["mae"] - old["mae"], "improved": new["mae"] < old["mae"]})
    for baseline, candidate in (("POOL_NODES", "TOKEN_QUERY"), ("POOL_NODES", "POOL_FUNCTION"), ("TOKEN_QUERY", "POOL_FUNCTION")):
        for horizon in legacy.WINDOWS:
            tasks = []
            for task in TASKS:
                group = [r for r in private if r["baseline"] == baseline and r["candidate"] == candidate and r["horizon"] == horizon and r["task"] == task]
                domains = []
                for domain in sorted({r["domain"] for r in group}):
                    members = [r for r in group if r["domain"] == domain]
                    domains.append({"improvement_fraction": mean(r["improved"] for r in members),
                        "delta_mae": mean(r["delta_mae"] for r in members)})
                tasks.append({"task": task, "paired_battery_appearances": len(group),
                    "improved_appearances": sum(r["improved"] for r in group),
                    "domain_macro_improvement_fraction": mean(r["improvement_fraction"] for r in domains),
                    "delta_mae": mean(r["delta_mae"] for r in domains)})
            for task in tasks:
                public.append({"baseline": baseline, "candidate": candidate, "horizon": horizon, **task})
    return public, private


def local_publication(private_root, name, expected_paths):
    """Independently check retained publication receipts against local Git blobs.

    The driver checks the live remote before this phase.  Here no extra network
    or model operation is needed to bind every retained receipt to its commit.
    """
    receipt = read(private_root / "publication" / (name + ".json"))
    require(receipt.get("status") == "PUSHED_REMOTE_SHA_AND_EXACT_BLOBS_VERIFIED" and
            receipt.get("commit") == receipt.get("remote_ref_sha") and
            receipt.get("remote") == "https://github.com/fallenplum/PCSA.git" and
            receipt.get("branch") == "codex/query-objective-head-audit-20261027",
            "EXACT_RETAINED_PUBLICATION_REQUIRED")
    require({p["path"] for p in receipt["files"]} == set(expected_paths), "EXACT_PUBLISHED_PATH_SET_REQUIRED")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", receipt["commit"], "HEAD"],
                              cwd=ROOT, capture_output=True, check=False)
    require(ancestor.returncode == 0, "PUBLISHED_COMMIT_NOT_IN_CURRENT_LINEAGE")
    for item in receipt["files"]:
        path = (ROOT / item["path"]).resolve()
        require(path.is_relative_to(ROOT.resolve()) and sha(path) == item["sha256"], "PUBLISHED_WORKING_BYTES_CHANGED")
        blob = subprocess.run(["git", "show", receipt["commit"] + ":" + item["path"]],
                              cwd=ROOT, capture_output=True, check=False)
        require(blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == item["sha256"],
                "RETAINED_PUBLICATION_BLOB_CHANGED")
    return receipt


def historical_context(lock):
    """Frozen public source summaries only; no old prediction/model decodes."""
    source_root = ROOT.parent / "_n36_mechanism_attribution_worktree"
    prefix = "results/autonomous_research_20261020/"
    labels = (("BS_MLP_MSE", "baselines", "BS_MLP"),
              ("BS_MLP_L1", "c_v1_l1_baseline_v1", "BS_MLP"),
              ("OLD_SOH_TRANSFORMER", "baselines", "SOH_TRANSFORMER"))
    context = []
    for label, folder, arm in labels:
        scores = []
        for task in TASKS:
            for seed in SEEDS:
                name = prefix + folder + f"/{task}__{arm}__seed{seed}/source_receipt.json"
                require(name in lock["context_public_sha256"] and
                        sha(source_root / name) == lock["context_public_sha256"][name], "OLD_CONTEXT_IDENTITY_CHANGED")
                receipt = read(source_root / name)
                require(receipt["status"] == "COMPLETE" and receipt["task"] == task and
                        receipt["seed"] == seed and receipt["arm"] == arm, "OLD_CONTEXT_UNIT_CHANGED")
                scores.append(receipt["source_validation"])
        for horizon in legacy.WINDOWS:
            context.append({"arm": label, "horizon": horizon,
                **{m: mean(s[horizon][m] for s in scores if s[horizon][m] is not None) for m in legacy.METRICS}})
    name = prefix + "baselines/INDEPENDENT_SUMMARY.csv"
    require(sha(source_root / name) == lock["context_public_sha256"][name], "OLD_RIDGE_CONTEXT_CHANGED")
    with (source_root / name).open(encoding="utf-8", newline="") as stream:
        ridge = [r for r in csv.DictReader(stream) if r["arm"] == "RIDGE"]
    require(len(ridge) == len(legacy.WINDOWS), "OLD_RIDGE_WINDOWS_REQUIRED")
    for row in ridge:
        context.append({"arm": "OLD_BS_RIDGE", "horizon": row["horizon"],
                        **{m: float(row[m]) if row[m] else None for m in legacy.METRICS}})
    return context


def finalize(lock, *, private_root, public_root):
    private_root, public_root = Path(private_root), Path(public_root)
    barrier = read(public_root / "TRAINING_COMPLETION.json")
    require(barrier["completed"] == 24 and barrier["failed"] == barrier["not_started"] == 0,
            "ALL_TWENTY_FOUR_SOURCE_UNITS_REQUIRED")
    publication = local_publication(private_root, "barrier", [f"results/{STAGE}/TRAINING_COMPLETION.json"])
    require(publication["commit"] == publication["remote_ref_sha"] and publication["status"].startswith("PUSHED"),
            "PUBLISHED_TRAINING_BARRIER_REQUIRED")
    expected = {(a, t, s) for a in ARMS for t in TASKS for s in SEEDS}
    require(len(lock["units"]) == 24 and {(u["arm"], u["task"], u["seed"]) for u in lock["units"]} == expected,
            "EXACT_REGISTERED_HEAD_MATRIX_REQUIRED")
    phase = private_root / "finalization"
    write(phase / "CLAIM.json", {"status": "SAVED_SOURCE_PREDICTIONS_ONLY", "neural_fits": 0})
    lock_sha = sha(ROOT / "configs" / STAGE / "execution_lock.json")
    require(barrier["protocol_lock_sha256"] == lock_sha, "BARRIER_FORMAL_LOCK_CHANGED")
    records, receipts, identities, checkpoint_hashes, orders = [], [], {}, [], {}
    order_arms = defaultdict(set)
    max_error, legacy_comparisons = 0., 0
    for unit in lock["units"]:
        uid = unit["unit_id"]
        directory = private_root / "units" / uid
        external = read(private_root / "receipts" / (uid + ".json"))
        require(external["status"] == "COMPLETED_EXTERNAL_PROCESS" and external["returncode"] == 0 and external["unit_id"] == uid,
                "ACTUAL_SUCCESSFUL_WORKER_EXIT_REQUIRED")
        require(external["protocol_lock_sha256"] == lock_sha, "EXTERNAL_FORMAL_LOCK_CHANGED")
        require(external["model_receipt_sha256"] == sha(directory / "receipt.json"), "HEAD_RECEIPT_BYTES_CHANGED")
        receipt = read(directory / "receipt.json")
        require(receipt["status"] == "COMPLETE" and receipt["unit_id"] == uid and
                not (directory / "failure.json").exists(), "SUCCESSFUL_HEAD_UNIT_REQUIRED")
        require(receipt["lock_sha256"] == lock_sha, "HEAD_FORMAL_LOCK_CHANGED")
        local_publication(private_root, uid, [f"results/{STAGE}/units/{uid}.json"])
        for filename, expected_sha in receipt["private_artifact_sha256"].items():
            require(Path(filename).name == filename and sha(directory / filename) == expected_sha, "PRIVATE_HEAD_ARTIFACT_CHANGED")
        history = read(directory / "history.json")
        require(len(history) == receipt["completed_epochs"], "HEAD_HISTORY_LENGTH_CHANGED")
        for row in history:
            key = unit["task"], unit["seed"], row["epoch"]
            order = row["sample_order_sha256"]
            require(key not in orders or orders[key] == order, "MATCHED_HEAD_SAMPLE_ORDER_CHANGED")
            orders[key] = order
            order_arms[key].add(unit["arm"])
        pack_path = directory / "selected_source_val_predictions_labels_masks.npz"
        with np.load(pack_path, allow_pickle=False) as archive:
            require(set(archive.files) == legacy.PREDICTION_KEYS, "SOURCE_PREDICTION_SCHEMA_CHANGED")
            values = {key: archive[key] for key in legacy.PREDICTION_KEYS}
        grid = values["query_positions"]
        legacy.verify_prediction_archive(values, grid.tolist(), len(values["ids"]))
        summary, rows, _, difference = legacy.independent_metrics(values)
        legacy.assert_same(summary, receipt["source_validation"], uid)
        legacy_comparisons += 1
        max_error = max(max_error, difference)
        cohort = legacy.cohort_hash(values)
        require(unit["task"] not in identities or identities[unit["task"]] == cohort, "COMMON_TASK_TARGET_SUPPORT_CHANGED")
        identities[unit["task"]] = cohort
        for row in rows:
            row.update(arm=unit["arm"], task=unit["task"], seed=unit["seed"])
            if row["support"]:
                level = row["bias"] ** 2
                centered = row["mse"] - level
                require(centered >= -1e-12, "INVALID_WINDOW_MSE_DECOMPOSITION")
                row.update(local_level_mse=level, local_centered_mse=max(0., centered),
                           local_centered_rmse=math.sqrt(max(0., centered)))
            else:
                row.update({m: None for m in METRICS})
            records.append(row)
        receipts.append(receipt)
        checkpoint_hashes.append({"unit_id": uid, "selected_checkpoint_sha256": receipt["private_artifact_sha256"]["selected.pt"]})
    units, domains, tasks, seeds, overall = aggregate(records)
    paired_summary, pairs_private = paired(records)
    context = historical_context(lock)
    encoder_costs = {(r["task"], r["seed"]): r["encoder_identity"] for r in receipts}
    require(len(encoder_costs) == 8, "EIGHT_RETAINED_ENCODERS_REQUIRED")
    qualification = read(private_root / "qualification/QUALIFICATION.json")
    for name, rows in (("per_battery.csv", records), ("paired_gains.csv", pairs_private)):
        csvwrite(phase / name, rows)
    tables = {"UNITS.csv": units, "DOMAINS.csv": domains, "TASKS.csv": tasks,
              "SEEDS.csv": seeds, "OVERALL.csv": overall, "PAIRED_BATTERY_SUMMARY.csv": paired_summary}
    files = []
    for name, rows in tables.items():
        path = public_root / name
        csvwrite(path, rows)
        files.append(path.relative_to(ROOT).as_posix())
    unique = len({r["battery_id"] for r in records})
    result = {"status": "COMPLETE_MATCHED_FROZEN_ENCODER_HEAD_CONTROLS_STOP", "formal_fits": 24,
        "failed": 0, "not_started": 0, "arms": list(ARMS), "tasks": list(TASKS), "seeds": list(SEEDS),
        "main_metric": "source_validation_equal_domain_native_capacity_ratio_MAE",
        "aggregation": "per_battery_then_equal_domains_then_seeds_within_task_then_equal_tasks",
        "unique_physical_batteries": unique, "cohort_identity": identities, "overall": overall,
        "historical_context_source_summaries_only": context,
        "formal_completed_epochs": sum(r["completed_epochs"] for r in receipts),
        "formal_optimizer_updates": sum(r["attempt"]["optimizer_updates"] for r in receipts),
        "debug_optimizer_updates": 0, "automatic_retries": 0,
        "existing_encoder_pretraining_cost": {"retained_models": 8, "new_encoder_fits": 0,
            "historical_epochs": sum(r["old_completed_epochs"] for r in encoder_costs.values()),
            "historical_optimizer_updates": sum(r["old_optimizer_updates"] for r in encoder_costs.values())},
        "qualification_ledger_separate_from_training": qualification["ledger"],
        "matched_head_trainable_parameters": {a: next(r["trainable_parameters"] for r in receipts if r["arm"] == a) for a in ARMS},
        "checkpoint_hashes": checkpoint_hashes, "new_fits_during_finalization": 0,
        "model_forwards_during_finalization": 0, "optimizer_updates_during_finalization": 0,
        "inner_evaluations": 0, "outer_evaluations": 0,
        "scoring_audit": {"saved_source_validation_npz_reads": 24, "selected_summary_recomputations": legacy_comparisons,
            "maximum_window_mse_identity_error": max_error, "checkpoint_objects_deserialized": 0,
            "sample_order_task_seed_epoch_keys_observed": len(orders),
            "three_arm_common_epoch_shuffle_keys_verified": sum(len(a) == 3 for a in order_arms.values()),
            "at_least_two_arm_epoch_shuffle_keys_verified": sum(len(a) >= 2 for a in order_arms.values()),
            "unit_publications_reverified": 24},
        "limitations": ["previously_exposed_source_validation_used_for_selection",
            "frozen_encoder_pretrained_with_a_pooled_head_so_no_end_to_end_head_causal_claim",
            "parameter_counts_close_not_equal_effective_capacity",
            "seeds_change_retained_encoder_state_and_new_head_initialization",
            "overlapping_tasks_and_seeds_do_not_create_independent_batteries",
            "provided_record_capacity_proxy_not_certified_RPT_SOH",
            "ordinary_readout_controls_not_architecture_novelty_or_physical_state_identification"],
        "private_scores_sha256": sha(phase / "per_battery.csv"), "private_pairs_sha256": sha(phase / "paired_gains.csv")}
    write(public_root / "RESULTS.json", result)
    files.append((public_root / "RESULTS.json").relative_to(ROOT).as_posix())
    lines = ["**C-v1：固定同一历史 Encoder 的三种读出控制**", "",
        "24次source-only正式训练全部完成。每任务、每种子复用同一已保存SOH Transformer Encoder，不更新Encoder；仅训练三个普通读出。没有inner/outer评估，也不将本轮称为新模型或创新机制。", "",
        "|读出|可训练参数|full MAE|full RMSE|near MAE|far MAE|", "|---|---:|---:|---:|---:|---:|"]
    lookup = {(r["arm"], r["horizon"]): r for r in overall}
    for arm in ARMS:
        full, near, far = (lookup[arm, h] for h in ("full", "near_100_150", "500_5000"))
        lines.append(f"|{arm}|{result['matched_head_trainable_parameters'][arm]}|{full['mae']:.8f}|{full['rmse']:.8f}|{near['mae']:.8f}|{far['mae']:.8f}|")
    lines += ["", "旧结果上下文（复用公开source聚合，未重读旧逐电池预测；不同训练路径，不是Head因果对照）：", "",
              "|旧模型|full MAE|full RMSE|near MAE|far MAE|", "|---|---:|---:|---:|---:|"]
    context_lookup = {(r["arm"], r["horizon"]): r for r in context}
    for arm in ("BS_MLP_MSE", "BS_MLP_L1", "OLD_SOH_TRANSFORMER", "OLD_BS_RIDGE"):
        full, near, far = (context_lookup[arm, h] for h in ("full", "near_100_150", "500_5000"))
        lines.append(f"|{arm}|{full['mae']:.8f}|{full['rmse']:.8f}|{near['mae']:.8f}|{far['mae']:.8f}|")
    lines += ["", "固定比较：以下正值表示候选降低MAE；比例先在每个任务、每个种子的风险上核查。", "",
              "|基线→候选|总体MAE相对改善|改善任务/4|改善种子/2|", "|---|---:|---:|---:|"]
    for old, new in (("POOL_NODES", "TOKEN_QUERY"), ("POOL_NODES", "POOL_FUNCTION"), ("TOKEN_QUERY", "POOL_FUNCTION")):
        old_mae, new_mae = lookup[old, "full"]["mae"], lookup[new, "full"]["mae"]
        task_wins = sum(next(r["mae"] for r in tasks if (r["arm"], r["task"], r["horizon"]) == (new, t, "full")) <
                        next(r["mae"] for r in tasks if (r["arm"], r["task"], r["horizon"]) == (old, t, "full")) for t in TASKS)
        seed_wins = sum(next(r["mae"] for r in seeds if (r["arm"], r["seed"], r["horizon"]) == (new, s, "full")) <
                        next(r["mae"] for r in seeds if (r["arm"], r["seed"], r["horizon"]) == (old, s, "full")) for s in SEEDS)
        lines.append(f"|{old}→{new}|{(old_mae-new_mae)/old_mae*100:.3f}%|{task_wins}|{seed_wins}|")
    lines += ["", "MAE/RMSE为容量比例，MSE及其分量为比例平方，MAPE以百分数报告。完整各域、种子、窗口与配对改善数保存于CSV；RMSE先逐电池计算再平均，不是汇总MSE开根。", "",
        f"执行消费：24次正式Head训练，{result['formal_completed_epochs']}个已完成epoch，{result['formal_optimizer_updates']}次optimizer更新；失败0、未启动0、调试更新0、自动重试0。另复用8个旧Encoder，其历史训练{result['existing_encoder_pretraining_cost']['historical_epochs']}个epoch、{result['existing_encoder_pretraining_cost']['historical_optimizer_updates']}次更新，不混作本轮等总预算。", "",
        f"独立资格阶段实际提取前缀特征：{qualification['ledger']['encoder_forward_batches']}批Encoder前向，处理{qualification['ledger']['encoder_samples_processed']}个样本出现；旧Head重放{qualification['ledger']['old_head_replay_forward_batches']}批。资格训练更新0；统一最终复算只读已保存预测，神经前向0。详细身份与消费见QUALIFICATION_SUMMARY.json和RESULTS.json。", "",
        "优势：同一冻结历史token、同一容量历史和anchor、原128 Query与mask、相同损失与训练规则下比较读出，避免把换Encoder同时归功于Head。参数数量相近但有效容量不等同，普通attention存在标准对称冗余。", "",
        f"风险：只有{unique}块唯一验证电池，跨任务/种子重复；Encoder原先按池化头训练，冻结比较不能证明端到端交互或原BS_MLP的因果失败。历史开发暴露、容量代理及前缀加工边界保留，无盲测或物理状态结论。", "",
        "本轮到此停止，不自动追加种子、联合微调、loss、节点或高级模块。结果只是已有表示下的普通读出证据；是否有值得保留的稳定模式，应同时查看各任务、种子、近远风险，不能只挑总体均值。", ""]
    report = ROOT / "report" / STAGE / "RESULTS_REPORT.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    files.append(report.relative_to(ROOT).as_posix())
    write(phase / "DONE.json", {"status": result["status"], "result_sha256": sha(public_root / "RESULTS.json"),
        "public_files": [{"path": p, "sha256": sha(ROOT / p)} for p in files]})
    return {"public_paths": files}
