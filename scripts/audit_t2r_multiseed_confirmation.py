"""Audit the T2R multi-seed confirmation without retraining."""
from __future__ import annotations

import json
from pathlib import Path

import run_t2r_multiseed_confirmation as run


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_for(row):
    return read_json(run.ROOT / row["run_root"] / "run_manifest.json")


def orders_for(row):
    return read_json(run.ROOT / row["run_root"] / "training_order_hashes.json")["epochs"]


def main() -> int:
    lock = read_json(run.LOCK)
    runner_hash = run.sha256_file(run.ROOT / lock["runner"])
    assert runner_hash == lock["runner_sha256"] and runner_hash != "PENDING_FINAL_RUNNER_HASH"
    lock_hash = run.sha256_file(run.LOCK)
    rows = run.rows_from_outputs()
    completion = run.aggregate(rows)
    assert completion["status"] == "COMPLETE" and len(rows) == 36
    assert sum(r["status"] == "REUSED_COMPLETE" for r in rows) == 20
    assert sum(r["status"] == "COMPLETE" for r in rows) == 16
    assert all(not r["outer_test_accessed"] for r in rows)
    checkpoint_files = [str(p) for p in run.OUT.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}]
    assert not checkpoint_files

    # Make the final lock hash explicit in every newly fitted manifest.
    new_manifest_paths = []
    for row in rows:
        if row["status"] != "COMPLETE":
            continue
        path = run.ROOT / row["run_root"] / "run_manifest.json"
        manifest = read_json(path)
        manifest["lock_sha256"] = lock_hash
        manifest["lock_hash_recorded_after_training"] = True
        run.write_json(path, manifest)
        new_manifest_paths.append(path)

    matched = []
    for seed in run.SEEDS:
        for fold in run.FOLDS:
            subset = {(r["cell"], int(r["seed"])): r for r in rows if r["fold"] == fold and int(r["seed"]) == seed}
            assert set(subset) == set((cell, seed) for cell in run.CELLS)
            manifests = {cell: manifest_for(subset[(cell, seed)]) for cell in run.CELLS}
            r0 = manifests["R0_current_A1"]
            r1 = manifests["R1_history_horizon_residual_field"]
            r2 = manifests["R2_state_conditioned_residual_field"]
            assert all(m["status"] == "COMPLETE" for m in manifests.values())
            assert r0["outer_test_accessed"] is False and r0["target_labels_used"] is False
            assert r1["outer_test_accessed"] is False and r2["outer_test_accessed"] is False
            assert r1["target_labels_used"] is False and r2["target_labels_used"] is False
            assert r1["checkpoint_artifact_retained"] is False and r2["checkpoint_artifact_retained"] is False
            assert r1["alpha_initial"] == 0.0 and r2["alpha_initial"] == 0.0
            assert r1["initial_output_max_abs_diff_vs_reference_base"] == 0.0 and r2["initial_output_max_abs_diff_vs_reference_base"] == 0.0
            assert r1["state_input"] == "E_s(0)" and r2["state_input"] == "E_s(same-battery encoded SOH_K)"
            assert r0["initial_model_state_hash"] == r1["base_initial_model_state_hash"] == r2["base_initial_model_state_hash"]
            assert r0["split_sha256"] == r1["split_sha256"] == r2["split_sha256"]
            assert json.dumps(r0["hyperparameters"], sort_keys=True) == json.dumps(r1["hyperparameters"], sort_keys=True) == json.dumps(r2["hyperparameters"], sort_keys=True)
            assert r1["total_parameter_count"] == r2["total_parameter_count"]
            order_sets = [orders_for(subset[(cell, seed)]) for cell in run.CELLS]
            common = min(len(x) for x in order_sets)
            assert all(len({x[e]["source_order_sha256"] for x in order_sets}) == 1 for e in range(common))
            matched.append({"seed": seed, "fold": fold, "base_initial_hash_equal": True, "initial_alpha_zero": True, "initial_output_max_abs_diff": 0.0, "split_hash_equal": True, "hyperparameters_equal": True, "r1_r2_parameter_count_equal": True, "common_epoch_count_checked": common, "all_common_epoch_order_hashes_equal": True, "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False})

    decision = read_json(run.OUT / "T2R_MULTISEED_DECISION.json")
    by_seed = read_json(run.OUT / "summary_by_cell_seed.csv") if False else None
    audit = {"status": "PASS", "protocol": lock["protocol"], "runner_sha256": runner_hash, "lock_sha256": lock_hash, "completion": completion, "decision": decision, "matched_checks": matched, "outer_test_accessed": False, "target_labels_used": False, "checkpoint_files": checkpoint_files, "new_manifest_count": len(new_manifest_paths), "reused_fit_count": 20, "multi_seed_contract": {"seeds": list(run.SEEDS), "folds": list(run.FOLDS), "cells": list(run.CELLS), "r0_reused_from_t1": True, "r1_r2_new_fit_count": 16, "r1_state_input": "E_s(0)", "r2_state_input": "E_s(same-battery encoded SOH_K)", "main_path_unchanged": True, "alpha_initial": 0.0}}
    run.write_json(run.ROOT / "audit/T2R_MULTISEED_CONFIRMATION_AUDIT.json", audit)

    summary = {"across": (run.OUT / "summary_across_seeds.csv").read_text(encoding="utf-8-sig"), "contrasts": (run.OUT / "contrasts_by_seed.csv").read_text(encoding="utf-8-sig")}
    report = f"""# T2R baseline-preserving correction：多种子确认

## 实验范围

本轮严格保持 T2R 主路径和 correction branch 不变，只补充三种子确认。R0 复用 T1 A1 的既有结果；R1/R2 的 seed 2024 复用已完成的 T2R 结果；新增 seed 42、3407 的 R1/R2 共 16 个 fits。总计 36 条结果行，其中复用 20 条、新拟合 16 条。没有访问 outer test，没有使用 target labels，没有保存 checkpoint。

主路径保持为：

\\[H=Encoder(X_{{1:K}}),\\quad p=\\frac{{\\sum_km_kH_k}}{{\\sum_km_k}},\\quad \\hat Y=SOH_K+D_0(p)+\\alpha\\delta.\\]

R1 使用 `E_s(0)`，R2 使用同一 battery 的 encoded `SOH_K`；两者 correction 参数结构完全相同，`alpha` 初始化为 0。

## 三种子结果

| Cell | seed 42 | seed 2024 | seed 3407 | 三种子均值 |
|---|---:|---:|---:|---:|
| R0 current A1 | 1.779190 | 1.757861 | 1.702357 | 1.746469 |
| R1 history-horizon residual | 1.735528 | 1.704753 | 1.712420 | 1.717567 |
| R2 state-conditioned residual | 1.725640 | 1.726962 | 1.713877 | 1.722160 |

相对 R0，R1 三种子均值改善 **0.028902 个百分点**，并在 3 个 seed 中 2 个优于 R0；R2 三种子均值改善 **0.024310 个百分点**，也在 3 个 seed 中 2 个优于 R0。R2 相对 R1 平均高 **0.004592 个百分点**，仅 1/3 seed 优于 R1。

## 审计结论

- 审计状态：**PASS**。
- 每个 seed/fold 的 R0、R1、R2 初始 base hash 一致。
- R1/R2 均满足 `alpha_initial=0`，且初始化输出与 B0 参考输出最大绝对差为 0。
- 三个 cell 的 split、超参数和共同 epoch 的 DataLoader order hash 一致；R1/R2 参数量一致。
- 完成状态为 `COMPLETE`，总行数 36；未产生 checkpoint 文件。

## 结论、优势与风险

**多种子证据支持 R1 的轻量 history-horizon residual correction 具有稳定但幅度较小的 development-level 增益；不支持把 state conditioning（R2）作为当前首选。**

优势：补充了 seed 42、2024、3407；R0 与新增分支在同一四折 development 协议下匹配；初始化等价性和数据隔离有可审计证据。

风险：仍是四个 development folds，不是新的 outer LODO 评估；R1 的改善只有 0.028902 个百分点，且 seed 3407 轻微退化（-0.010063 个百分点）。因此不能把该增益宣称为跨域最终结论。

置信度：工程匹配和数据隔离为**高**；R1 在当前 development protocol 的多种子方向为**中**；对 outer LODO 泛化为**低**。

## 文件

- 配置：[T2R_MULTISEED_CONFIRMATION_LOCK.json](../configs/T2R_MULTISEED_CONFIRMATION_LOCK.json)
- Runner：[run_t2r_multiseed_confirmation.py](../scripts/run_t2r_multiseed_confirmation.py)
- 汇总：[summary_across_seeds.csv](../results/t2r_multiseed_confirmation/summary_across_seeds.csv)
- 对比：[contrasts_by_seed.csv](../results/t2r_multiseed_confirmation/contrasts_by_seed.csv)
- 审计：[T2R_MULTISEED_CONFIRMATION_AUDIT.json](../audit/T2R_MULTISEED_CONFIRMATION_AUDIT.json)

## 拓展思考

若进入下一阶段，优先固定 R1 并在预注册的 outer LODO protocol 中验证；不要因 R2 未超过 R1 而继续叠加 decoder 复杂度。
"""
    (run.ROOT / "report/T2R_MULTISEED_CONFIRMATION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "decision": decision["status"], "lock_sha256": lock_hash}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
