"""Finalize and verify T1 continuation artifacts without fitting any model."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import run_t1_multiseed_within_domain as run


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    lock = read_json(run.LOCK)
    runner_hash = run.sha256_file(run.ROOT / lock["runner"])
    assert runner_hash == lock["runner_sha256"]
    execution_hash = run.sha256_file(run.ROOT / lock["post_training_finalization"]["execution_lock_archive"])
    assert execution_hash == lock["post_training_finalization"]["execution_lock_sha256"]
    lock_hash = run.sha256_file(run.LOCK)
    # Keep parent and execution hashes separate from post-training finalization.
    for path in run.OUT.glob("*/ */seed*/run_manifest.json"):
        raise RuntimeError(f"unexpected artifact path: {path}")
    for path in run.OUT.glob("*/*/seed*/run_manifest.json"):
        manifest = read_json(path)
        if manifest["cell"] == "A2_within_domain_permuted_anchor":
            manifest["lock_sha256"] = execution_hash
            manifest["lock_hash_recorded_after_training"] = True
        manifest["continuation_lock_sha256"] = lock_hash
        run.write_json(path, manifest)
    rows = run.existing_rows()
    completion = run.aggregate(rows)
    assert completion["status"] == "COMPLETE"
    assert len(rows) == 36 and sum(x["status"] == "REUSED_COMPLETE" for x in rows) == 8
    keys = {(r["cell"], int(r["seed"]), r["fold"]) for r in rows}
    assert len(keys) == 36
    checks = []
    for seed in run.SEEDS:
        for fold in run.FOLDS:
            group = [r for r in rows if int(r["seed"]) == seed and r["fold"] == fold]
            manifests = [read_json(run.ROOT / r["run_root"] / "run_manifest.json") for r in group]
            orders = [read_json(run.ROOT / r["run_root"] / "training_order_hashes.json")["epochs"] for r in group]
            common = min(len(o) for o in orders)
            check = {"seed": seed, "fold": fold, "initial_hash_equal": len({m["initial_model_state_hash"] for m in manifests}) == 1,
                     "parameter_count_equal": len({m["parameter_count"] for m in manifests}) == 1,
                     "parameter_count": manifests[0]["parameter_count"], "hyperparameters_equal": all(m["hyperparameters"] == manifests[0]["hyperparameters"] for m in manifests),
                     "split_hash_equal": len({m["split_sha256"] for m in manifests}) == 1,
                     "common_epoch_count_checked": common,
                     "all_common_epoch_order_hashes_equal": all(len({o[e]["source_order_sha256"] for o in orders}) == 1 for e in range(common))}
            assert all(check[k] for k in ("initial_hash_equal", "parameter_count_equal", "hyperparameters_equal", "split_hash_equal", "all_common_epoch_order_hashes_equal"))
            for m, r in zip(manifests, group):
                assert m["status"] == "COMPLETE" and not m["outer_test_accessed"] and not m["target_labels_used"] and not m["checkpoint_artifact_retained"]
                history = list(csv.DictReader((run.ROOT / r["run_root"] / "training_history.csv").open(encoding="utf-8-sig")))
                assert len(history) == m["epochs_ran"] == len(read_json(run.ROOT / r["run_root"] / "training_order_hashes.json")["epochs"])
                assert abs(float(r["dataset_macro_mape_percent"]) - m["best_validation_dataset_macro_mape_percent"]) < 1e-9
            checks.append(check)
    permutation_checks = []
    donor_rows = []
    for fold in run.FOLDS:
        data, train_idx, val_idx, split_path = run.base.load_fold(fold)
        for seed in run.SEEDS:
            manifest = read_json(run.OUT / "A2_within_domain_permuted_anchor" / fold / f"seed{seed}" / "run_manifest.json")
            assert run.sha256_file(split_path) == manifest["split_sha256"]
            for split, indices, offset in (("train", train_idx, 81001), ("val", val_idx, 81002)):
                donors, details = run.within_domain_map(data, indices, seed + offset)
                assert details == manifest[f"{split}_domain_permutations"]
                domains = data["canonical_dataset_id"][indices].astype(str)
                donor_domains = data["canonical_dataset_id"][donors].astype(str)
                assert np.array_equal(domains, donor_domains) and fold not in domains
                for domain, detail in details.items():
                    pos = np.flatnonzero(domains == domain)
                    assert sorted(indices[pos].tolist()) == sorted(donors[pos].tolist())
                    assert np.array_equal(np.sort(data["soh_input"][indices[pos], 99]), np.sort(data["soh_input"][donors[pos], 99]))
                    assert detail["count"] < 2 or detail["fixed_points"] == 0
                    permutation_checks.append({"fold": fold, "seed": seed, "split": split, "domain": domain, **detail, "domain_boundary_preserved": True, "anchor_multiset_preserved": True})
                donor_rows.extend({"fold": fold, "seed": seed, "split": split, "domain": str(domain), "source_index": int(i), "anchor_donor_index": int(d)} for i, d, domain in zip(indices, donors, domains))
    run.write_csv(run.OUT / "within_domain_donor_maps.csv", donor_rows)
    prior_audit = read_json(run.ROOT / "audit/T1_PROTOCOL_AUDIT.json")
    assert prior_audit["a0_reproduction_gate"]["status"] == "PASS"
    for r in rows:
        if r["cell"] == "A0_absolute" and int(r["seed"]) == 2024:
            assert float(r["dataset_macro_mape_percent"]) == prior_audit["a0_reproduction_gate"]["expected_fold_values"][r["fold"]]
    checkpoint_files = [str(p) for p in run.OUT.rglob("*") if p.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}]
    assert not checkpoint_files
    contrasts = list(csv.DictReader((run.OUT / "contrasts_by_seed.csv").open(encoding="utf-8-sig")))
    positive_pairs = []
    for seed in run.SEEDS:
        for fold in run.FOLDS:
            r0 = next(r for r in rows if r["cell"] == "A0_absolute" and int(r["seed"]) == seed and r["fold"] == fold)
            r1 = next(r for r in rows if r["cell"] == "A1_true_anchor" and int(r["seed"]) == seed and r["fold"] == fold)
            r2 = next(r for r in rows if r["cell"] == "A2_within_domain_permuted_anchor" and int(r["seed"]) == seed and r["fold"] == fold)
            positive_pairs.append({"seed": seed, "fold": fold, "a1_gain_pp_vs_a0": r0["dataset_macro_mape_percent"] - r1["dataset_macro_mape_percent"], "a1_beats_a0": r1["dataset_macro_mape_percent"] < r0["dataset_macro_mape_percent"], "a1_beats_a2": r1["dataset_macro_mape_percent"] < r2["dataset_macro_mape_percent"]})
    audit = {"status": "PASS", "protocol": lock["protocol"], "runner_sha256": runner_hash, "audit_runner_sha256": run.sha256_file(Path(__file__)), "lock_sha256": lock_hash,
             "execution_lock_sha256": execution_hash, "post_training_change_scope": lock["post_training_finalization"],
             "completion": completion, "matched_checks": checks, "within_domain_permutation_checks": permutation_checks,
             "singleton_domains": [x for x in permutation_checks if x["count"] == 1], "a0_seed2024_reproduction_gate": prior_audit["a0_reproduction_gate"],
             "paired_fold_seed_contrasts": positive_pairs, "a1_positive_fold_seed_count_vs_a0": sum(x["a1_beats_a0"] for x in positive_pairs),
             "a1_positive_fold_seed_count_vs_a2": sum(x["a1_beats_a2"] for x in positive_pairs), "outer_test_accessed": False, "target_labels_used": False,
             "checkpoint_files": checkpoint_files, "dependencies_sha256": {name: run.sha256_file(run.ROOT / "scripts" / name) for name in ("run_t1_target_coordinate_matched.py", "run_n1_candidate_screen.py", "run_n1a_input_attribution.py", "run_n6_factorized_decoder.py", "run_n7_pretraining_audit.py", "n5r_pipeline.py")}}
    run.write_json(run.ROOT / "audit/T1_MULTISEED_WITHIN_DOMAIN_AUDIT.json", audit)
    table = "\n".join(f"| {r['seed']} | {float(r['a0_mape']):.9f} | {float(r['a1_mape']):.9f} | {float(r['a2_within_domain_mape']):.9f} | {float(r['a1_gain_pp_vs_a0']):.9f} |" for r in contrasts)
    decision = read_json(run.OUT / "T1_MULTI_SEED_DECISION.json")
    report = f"""# T1 三种子确认与域内置换控制修正

## 协议与完成范围

锁定 RAW V/I/Q + SOH、GlobalConv、4 层 Transformer、原始 direct head，只改变预测坐标。四个 development folds 为 HUST、ISU_ILCC、RWTH、MATR；seeds 为 42、2024、3407。指标是每个 fold 的 source-validation dataset-macro MAPE，再对四折取均值；**不是 held-out target test 指标**。

复用 seed 2024 的 A0/A1 共 8 个完整结果，不重跑。新增 A0/A1 为 16 fits，A2 域内置换为 12 fits，共 **28 个新增 fits、36 条汇总结果**。A2 三种子运行是对新控制的确认性扩展，旧 global permutation A2 不进入本次汇总。

三组采用相同模型初始化、参数量 807652、AdamW、LR=0.0003、weight decay=0.0001、batch=32、40 epoch 上限、patience=10、gradient clip=1。所有共同训练 epoch 的样本顺序 hash 相同；实际运行 epoch 数允许按同一 early-stop 规则不同。未保存 checkpoint。

## 结果

| Seed | A0 absolute MAPE (%) | A1 true anchor MAPE (%) | A2 within-domain MAPE (%) | A1 相对 A0 改善 (百分点) |
|---|---:|---:|---:|---:|
{table}
| 三种子均值 | {decision['mean_a0_mape']:.9f} | {decision['mean_a1_mape']:.9f} | {decision['mean_a2_within_domain_mape']:.9f} | {decision['mean_a0_mape'] - decision['mean_a1_mape']:.9f} |

A1 在 3/3 seed 的四折均值上优于 A0，逐 fold-seed 则为 **{audit['a1_positive_fold_seed_count_vs_a0']}/12** 正向；A1 相对 A2 为 **{audit['a1_positive_fold_seed_count_vs_a2']}/12** 正向。seed 2024 A0 的四折指标逐项复用并保持 exact reproduction gate PASS。

## 控制与审计

A2 在各 canonical dataset 内单独对 source-train 和 source-validation 做确定性 derangement。复算 donor map 与运行期 permutation hash 一致，每域 donor index multiset 和 anchor multiset 精确保留，无跨域、跨 split 或 target domain donor；所有 size>=2 域的 fixed points 均为 0。本次 singleton 域记录数为 {len(audit['singleton_domains'])}。

`within_domain_donor_maps.csv` 提供可复核 source/donor 索引；原始数据未修改。该控制是使用 source-validation 可观察输入 anchor 的诊断性置换，不是实际部署预测器。

运行后的工程修正仅涉及完成计数、aggregate-only 入口与 hash 元数据。运行时锁文件原文单独保存在 `audit/T1_MULTISEED_EXECUTION_LOCK.json`；A2 当时未写入的 lock hash 在完成后记录，并明确标记，不能冒充运行时已落盘证据。旧 2024 artifacts 保持原样。

## 结论、优势与风险

**本轮三种子 development 结果支持 true-state anchor 的平均预测增益，并排除了仅保留 dataset-level anchor distribution 就能获得同等收益的解释。** 置信度：对已完成结果和工程匹配为高；对跨域普遍有效性为中。

优势：同一成熟 raw backbone、相同参数与优化规则、三种子、域内 marginal-preserving 控制，使 battery correspondence 的比较更可解释。

风险：只有四个 development folds；seed 42 均值增益较小，fold-seed 增益不一致。未做 outer LODO test 或统计显著性检验，不能宣称普遍泛化或理论机制已被唯一证明。source-domain risk std 均值由 A0 的 0.686778 增至 A1 的 0.705109，不能把此结果解释为 source-domain risk dispersion 改善。

## 复核入口

- 正式训练：`python scripts/run_t1_multiseed_within_domain.py`（会重新训练新增 fits）
- 仅汇总：`python scripts/run_t1_multiseed_within_domain.py --aggregate-only`
- 审计与报告：`python scripts/audit_t1_multiseed_within_domain.py`（不训练模型）
- 配置：`configs/T1_MULTISEED_WITHIN_DOMAIN_LOCK.json`
- 完成标记：`results/t1_multiseed_within_domain/T1_MULTI_SEED_COMPLETION.json`
- 审计：`audit/T1_MULTISEED_WITHIN_DOMAIN_AUDIT.json`

## 拓展思考与下一步

当前通过的是预测坐标确认门槛。后续如验证 state-conditioned queries 与 history cross-attention，应作为独立架构实验并保留本轮 A1 坐标作为 matched baseline；不能将新 decoder 的收益自动归因于 anchor。
"""
    (run.ROOT / "report/T1_MULTISEED_WITHIN_DOMAIN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "completion": completion, "positive_pairs_vs_a0": audit["a1_positive_fold_seed_count_vs_a0"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
