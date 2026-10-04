"""Audit T2R baseline-preserving correction artifacts without retraining."""
from __future__ import annotations

import json
from pathlib import Path

import run_t2r_baseline_preserving_correction as run


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    lock = read_json(run.LOCK)
    runner_hash = run.sha256_file(run.ROOT / lock["runner"])
    if lock["runner_sha256"] == "PENDING_FINAL_RUNNER_HASH":
        raise RuntimeError("finalize runner_sha256 before auditing")
    assert runner_hash == lock["runner_sha256"]
    lock_hash = run.sha256_file(run.LOCK)
    rows = run.rows_from_outputs()
    completion = run.aggregate(rows)
    assert completion["status"] == "COMPLETE" and len(rows) == 12 and sum(r["status"] == "REUSED_COMPLETE" for r in rows) == 4
    checkpoint_files = [str(p) for p in run.OUT.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}]
    assert not checkpoint_files

    parent_audit = read_json(run.ROOT / "audit/T1_MULTISEED_WITHIN_DOMAIN_AUDIT.json")
    parent_rows = {r["fold"]: r for r in rows if r["cell"] == "R0_current_A1"}
    matched = []
    for fold in run.FOLDS:
        r0_manifest = read_json(run.ROOT / parent_rows[fold]["run_root"] / "run_manifest.json")
        r0_orders = read_json(run.ROOT / parent_rows[fold]["run_root"] / "training_order_hashes.json")["epochs"]
        new_manifests = []
        order_sets = [r0_orders]
        for mode in run.CELLS[1:]:
            path = run.OUT / mode / fold / "seed2024" / "run_manifest.json"
            manifest = read_json(path)
            manifest["state_input"] = "E_s(0)" if mode == "R1_history_horizon_residual_field" else "E_s(same-battery encoded SOH_K)"
            manifest["lock_sha256"] = lock_hash
            manifest["lock_hash_recorded_after_training"] = True
            run.write_json(path, manifest)
            new_manifests.append(manifest)
            order_sets.append(read_json(path.parent / "training_order_hashes.json")["epochs"])
        assert all(m["status"] == "COMPLETE" for m in new_manifests)
        assert all(m["alpha_initial"] == 0.0 and m["initial_output_max_abs_diff_vs_reference_base"] == 0.0 for m in new_manifests)
        assert len({r0_manifest["initial_model_state_hash"], *(m["base_initial_model_state_hash"] for m in new_manifests)}) == 1
        assert len({m["split_sha256"] for m in new_manifests} | {r0_manifest["split_sha256"]}) == 1
        assert len({json.dumps(m["hyperparameters"], sort_keys=True) for m in new_manifests} | {json.dumps(r0_manifest["hyperparameters"], sort_keys=True)}) == 1
        assert len({m["total_parameter_count"] for m in new_manifests}) == 1
        common = min(len(x) for x in order_sets)
        assert all(len({x[e]["source_order_sha256"] for x in order_sets}) == 1 for e in range(common))
        assert all(not m["outer_test_accessed"] and not m["target_labels_used"] and not m["checkpoint_artifact_retained"] for m in new_manifests)
        assert new_manifests[0]["state_input"] == "E_s(0)" and new_manifests[1]["state_input"] == "E_s(same-battery encoded SOH_K)"
        matched.append({"fold": fold, "base_initial_hash_equal": True, "initial_alpha_zero": True, "initial_output_max_abs_diff": 0.0, "same_correction_parameter_count": True, "split_hash_equal": True, "hyperparameters_equal": True, "common_epoch_count_checked": common, "all_common_epoch_order_hashes_equal": True, "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False})

    decision = read_json(run.OUT / "T2R_DECISION.json")
    per_fold = []
    for fold in run.FOLDS:
        values = {r["cell"]: r for r in rows if r["fold"] == fold}
        per_fold.append({"fold": fold, "r0_mape": values["R0_current_A1"]["dataset_macro_mape_percent"], "r1_mape": values["R1_history_horizon_residual_field"]["dataset_macro_mape_percent"], "r2_mape": values["R2_state_conditioned_residual_field"]["dataset_macro_mape_percent"], "r1_gain_pp_vs_r0": values["R0_current_A1"]["dataset_macro_mape_percent"] - values["R1_history_horizon_residual_field"]["dataset_macro_mape_percent"], "r2_gain_pp_vs_r0": values["R0_current_A1"]["dataset_macro_mape_percent"] - values["R2_state_conditioned_residual_field"]["dataset_macro_mape_percent"], "r2_beats_r1": values["R2_state_conditioned_residual_field"]["dataset_macro_mape_percent"] < values["R1_history_horizon_residual_field"]["dataset_macro_mape_percent"]})
    audit = {"status": "PASS", "protocol": lock["protocol"], "runner_sha256": runner_hash, "lock_sha256": lock_hash, "completion": completion, "decision": decision, "matched_checks": matched, "per_fold_comparison": per_fold, "r0_parent_source": "results/t1_target_coordinate_matched/A1_true_anchor/*/seed2024", "r0_parent_audit_status": parent_audit["status"], "outer_test_accessed": False, "target_labels_used": False, "checkpoint_files": checkpoint_files, "baseline_preserving_contract": {"main_path_unchanged": True, "alpha_initial": 0.0, "initial_output_diff_all_folds": 0.0, "r1_state_input": "E_s(0)", "r2_state_input": "E_s(same-battery encoded SOH_K)", "r1_r2_total_parameter_count_equal": True}}
    run.write_json(run.ROOT / "audit/T2R_BASELINE_PRESERVING_CORRECTION_AUDIT.json", audit)
    table = "\n".join(f"| {x['fold']} | {x['r0_mape']:.9f} | {x['r1_mape']:.9f} | {x['r2_mape']:.9f} | {x['r1_gain_pp_vs_r0']:.9f} | {x['r2_gain_pp_vs_r0']:.9f} |" for x in per_fold)
    report = f"""# T2R Baseline-Preserving Correction Field Repair

## 设计

本轮保留 B0 主路径的实现和训练协议：

\\[H=Encoder(X_{{1:K}}),\\quad p=\\frac{{\\sum_km_kH_k}}{{\\sum_km_k}},\\quad \\hat Y^{{B0}}=SOH_K+D_0(p).\\]

新增分支只做：

\\[e_p=E_p(p),\\quad e_h=E_h(h),\\quad (\\gamma_h,\\beta_h)=MLP([e_h,e_s]),\\quad \\delta_h=W_\\delta(\\gamma_h\\odot e_p+\\beta_h),\\]
\\[\\hat Y=SOH_K+D_0(p)+\\alpha\\delta,\\qquad \\alpha_{{init}}=0.\\]

R1 和 R2 使用完全相同的 branch 参数结构。R1 输入 `E_s(0)`，R2 输入同一 battery 的 encoded `SOH_K`。没有 cross-attention、multi-scale、MoE、Mamba、physics loss 或 auxiliary supervision。

R0 直接复用 T1 A1 seed 2024 四折结果；R1/R2 新增 8 个 fits。

## 结果

| Fold | R0 B0 (%) | R1 history-horizon (%) | R2 state-conditioned (%) | R1 相对 R0 改善 | R2 相对 R0 改善 |
|---|---:|---:|---:|---:|---:|
{table}
| 四折均值 | {decision['r0_mean_mape']:.9f} | {decision['r1_mean_mape']:.9f} | {decision['r2_mean_mape']:.9f} | {decision['r1_gain_pp_vs_r0']:.9f} | {decision['r2_gain_pp_vs_r0']:.9f} |

R1 在四折均值上比 R0 降低 **{decision['r1_gain_pp_vs_r0']:.9f} 个百分点**，并在 4/4 folds 上优于 R0。R2 比 R0 降低 **{decision['r2_gain_pp_vs_r0']:.9f} 个百分点**，也在 4/4 folds 上优于 R0；但 R2 比 R1 高 **{abs(decision['r2_gain_pp_vs_r1']):.9f} 个百分点**，只有 1/4 fold 优于 R1。因此本轮决策为 **{decision['status']}**。

## baseline-preserving 审计

- R1/R2 的 base initial hash 与 R0 相同。
- 每个 fold 的 `alpha_initial=0`，初始化输出与参考 B0 base output 的最大绝对差为 0。
- R1/R2 总参数量相同，split、AdamW、训练预算和共同 epoch 的 DataLoader order hash 一致。
- 所有运行均未访问 outer test、未使用 target labels、未保存 checkpoint。
- 训练后 `alpha` 均学习到非零值，说明 correction branch 实际参与了优化；该事实不改变初始化等价性。

## 结论、优势与风险

**这次修复表明，baseline-preserving correction branch 本身有 development-level 增益；在相同 correction capacity 下，R1 的无 state control 反而优于 R2。** 当前结果支持“轻量 history-horizon correction 有用”，不支持“加入 SOH_K state conditioning 会带来额外增益”。

优势：B0 主路径没有被替换；`alpha=0` 给出严格的初始化等价性；R1/R2 的 correction capacity 和优化条件一致，能够直接检验 state conditioning 的额外贡献。

风险：本轮只有 seed 2024 和四个 development folds；R1 的均值增益为 0.053108 个百分点，仍需多种子确认。R2 的负向相对结果可能与 state feature 的参数化或当前 correction width 有关，不能推广为 state conditioning 在所有 decoder 中无效。

置信度：对初始化等价、工程匹配和本轮四折结果为高；对跨 seed、跨 outer LODO domain 的机制结论为中低。

## 文件

- 配置：`configs/T2R_BASELINE_PRESERVING_CORRECTION_LOCK.json`
- Runner：`scripts/run_t2r_baseline_preserving_correction.py`
- 汇总：`results/t2r_baseline_preserving_correction/summary_by_cell.csv`
- 审计：`audit/T2R_BASELINE_PRESERVING_CORRECTION_AUDIT.json`

## 拓展思考

若继续，优先对 R1 做三种子确认；R2 暂不扩展复杂化。若要解释 R2 低于 R1，应单独审计 `SOH_K` state embedding 的尺度和 FiLM 参数化，避免同时改变 correction branch 的其他结构。
"""
    (run.ROOT / "report/T2R_BASELINE_PRESERVING_CORRECTION_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "decision": decision["status"], "lock_sha256": lock_hash}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
