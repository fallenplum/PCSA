"""Audit T2 matched decoder artifacts without retraining."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import run_t2_state_anchored_query_decoder as run


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    lock = read_json(run.LOCK)
    runner_hash = run.sha256_file(run.ROOT / lock["runner"])
    if lock["runner_sha256"] == "PENDING_FINAL_RUNNER_HASH":
        raise RuntimeError("finalize runner_sha256 in the lock before auditing")
    assert runner_hash == lock["runner_sha256"]
    lock_hash = run.sha256_file(run.LOCK)

    rows = run.rows_from_outputs()
    completion = run.aggregate(rows)
    assert completion["status"] == "COMPLETE"
    assert len(rows) == 12 and sum(x["status"] == "REUSED_COMPLETE" for x in rows) == 4
    assert not [p for p in run.OUT.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}]

    # The four B0 rows must be exact reads of the parent T1 A1 artifacts.
    parent_audit = read_json(run.ROOT / "audit/T1_MULTISEED_WITHIN_DOMAIN_AUDIT.json")
    parent_rows = {r["fold"]: r for r in rows if r["cell"] == "B0_current_A1"}
    parent_expected = parent_audit["completion"]
    assert parent_expected["status"] == "COMPLETE"
    b0_source = read_json(run.ROOT / "results/t1_target_coordinate_matched/T1_COMPLETION.json")
    assert b0_source["status"] == "COMPLETE"

    matched = []
    for fold in run.FOLDS:
        b0 = parent_rows[fold]
        b0_manifest = read_json(run.ROOT / b0["run_root"] / "run_manifest.json")
        b0_orders = read_json(run.ROOT / b0["run_root"] / "training_order_hashes.json")["epochs"]
        b1_manifest = read_json(run.OUT / "B1_state_conditioned_query" / fold / "seed2024" / "run_manifest.json")
        b2_manifest = read_json(run.OUT / "B2_state_query_history_cross_attention" / fold / "seed2024" / "run_manifest.json")
        b1_orders = read_json(run.OUT / "B1_state_conditioned_query" / fold / "seed2024" / "training_order_hashes.json")["epochs"]
        b2_orders = read_json(run.OUT / "B2_state_query_history_cross_attention" / fold / "seed2024" / "training_order_hashes.json")["epochs"]
        manifests = [b0_manifest, b1_manifest, b2_manifest]
        assert all(m["status"] == "COMPLETE" for m in manifests)
        assert len({m["base_initial_model_state_hash"] if "base_initial_model_state_hash" in m else m["initial_model_state_hash"] for m in manifests}) == 1
        assert b1_manifest["base_initial_model_state_hash"] == b0_manifest["initial_model_state_hash"]
        assert b2_manifest["base_initial_model_state_hash"] == b0_manifest["initial_model_state_hash"]
        assert b1_manifest["split_sha256"] == b2_manifest["split_sha256"] == b0_manifest["split_sha256"]
        assert b1_manifest["hyperparameters"] == b2_manifest["hyperparameters"] == b0_manifest["hyperparameters"]
        orders = [b0_orders, b1_orders, b2_orders]
        common = min(len(o) for o in orders)
        assert all(len({o[e]["source_order_sha256"] for o in orders}) == 1 for e in range(common))
        assert all(not m["outer_test_accessed"] and not m["target_labels_used"] and not m["checkpoint_artifact_retained"] for m in manifests)
        assert b1_manifest["history_usage"] == "no token-level history readout"
        assert b2_manifest["history_usage"] == "history cross-attention"
        assert "MultiheadAttention" in b2_manifest["decoder"] and "MultiheadAttention" not in b1_manifest["decoder"]
        matched.append({"fold": fold, "base_initial_hash_equal": True, "split_hash_equal": True, "hyperparameters_equal": True, "common_epoch_count_checked": common, "all_common_epoch_order_hashes_equal": True, "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifact_retained": False})

    # Final lock hash is written after training as auditable metadata only.
    for mode in run.CELLS[1:]:
        for fold in run.FOLDS:
            path = run.OUT / mode / fold / "seed2024" / "run_manifest.json"
            manifest = read_json(path)
            manifest["lock_sha256"] = lock_hash
            manifest["lock_hash_recorded_after_training"] = True
            run.write_json(path, manifest)

    decision = read_json(run.OUT / "T2_DECISION.json")
    per_fold = []
    for fold in run.FOLDS:
        vals = {r["cell"]: r for r in rows if r["fold"] == fold}
        per_fold.append({"fold": fold, "b0_mape": vals["B0_current_A1"]["dataset_macro_mape_percent"], "b1_mape": vals["B1_state_conditioned_query"]["dataset_macro_mape_percent"], "b2_mape": vals["B2_state_query_history_cross_attention"]["dataset_macro_mape_percent"], "b1_beats_b0": vals["B1_state_conditioned_query"]["dataset_macro_mape_percent"] < vals["B0_current_A1"]["dataset_macro_mape_percent"], "b2_beats_b0": vals["B2_state_query_history_cross_attention"]["dataset_macro_mape_percent"] < vals["B0_current_A1"]["dataset_macro_mape_percent"], "b2_beats_b1": vals["B2_state_query_history_cross_attention"]["dataset_macro_mape_percent"] < vals["B1_state_conditioned_query"]["dataset_macro_mape_percent"]})
    audit = {"status": "PASS", "protocol": lock["protocol"], "runner_sha256": runner_hash, "lock_sha256": lock_hash, "completion": completion, "decision": decision, "matched_checks": matched, "per_fold_comparison": per_fold, "b0_parent_source": "results/t1_target_coordinate_matched/A1_true_anchor/*/seed2024", "b0_parent_completion": b0_source, "outer_test_accessed": False, "target_labels_used": False, "checkpoint_artifacts_retained": False, "decoder_scope": {"B1": "horizon/state/FiLM query plus residual head; no token-level history cross-attention", "B2": "same query plus one MultiheadAttention(query, history, history) and residual head"}}
    run.write_json(run.ROOT / "audit/T2_STATE_ANCHORED_QUERY_DECODER_AUDIT.json", audit)

    table = "\n".join(f"| {x['fold']} | {x['b0_mape']:.9f} | {x['b1_mape']:.9f} | {x['b2_mape']:.9f} |" for x in per_fold)
    report = f"""# T2 State-Anchored Query Decoder matched screening

## 实验定义

本轮固定 T1 A1 的 RAW V/I/Q + SOH、GlobalConv、4 层 Transformer、source-validation 选择规则和训练预算，只比较 decoder。B0 是已完成的 T1 A1；B1 使用

\\[q_h=e_h+e_s+\\operatorname{{FiLM}}(e_h,e_s),\\qquad \\hat Y=S_K+D(q_h).\\]

B1 不做 token-level history readout。B2 在完全相同的 state-conditioned query 上加入一次

\\[Z_h=\\operatorname{{CrossAttn}}(q_h,H_{{1:K}},H_{{1:K}}),\\qquad \\hat Y=S_K+W_oZ_h.\\]

本轮没有加入 multi-scale、MoE、Mamba、physics loss 或 auxiliary supervision。B0 四折直接复用 T1 seed 2024 A1，不重复训练；B1/B2 新增 8 个 fits。

## 四折 source-validation 结果

| Fold | B0 current A1 (%) | B1 state-conditioned query (%) | B2 + history cross-attention (%) |
|---|---:|---:|---:|
{table}
| 四折均值 | {decision['b0_mean_mape']:.9f} | {decision['b1_mean_mape']:.9f} | {decision['b2_mean_mape']:.9f} |

相对均值：B1 比 B0 **增加 {abs(decision['b1_gain_pp_vs_b0']):.9f} 个百分点**；B2 比 B0 **增加 {abs(decision['b2_gain_pp_vs_b0']):.9f} 个百分点**；B2 比 B1 降低 **{decision['b2_gain_pp_vs_b1']:.9f} 个百分点**。B2 虽然明显优于 B1，但仍未超过当前 A1，因此本轮决策为 **{decision['status']}**。

## 匹配审计

- 4 个 B0 结果来自 `results/t1_target_coordinate_matched/A1_true_anchor/*/seed2024`，没有重新选择或重新训练。
- 每个 fold 的 B1/B2 backbone 初始 hash 与 B0 相同，split hash、AdamW 超参数和 DataLoader source-order hash 在共同 epoch 上一致。
- B1/B2 都没有访问 outer test 或 target label；没有保存 checkpoint。
- B2 只比 B1 多一个 history cross-attention；没有引入其他机制。

## 结论、优势与风险

**当前证据不支持把这个 State-Anchored Query Decoder 作为 A1 的独立改进。** B2 相比 B1 的改善说明 history retrieval 对这个新 query 是有帮助的，但它仍不足以弥补相对当前 A1 direct decoder 的性能损失。

优势：本轮把“state-conditioned query”和“history cross-attention”拆开，能够区分 query 构造与 history retrieval 的贡献；匹配审计通过，且没有引入目标域信息。

风险：本轮是 seed 2024、四个 development folds 的 screening，不是 multi-seed 或 outer LODO confirmation。B1 的 query-only 定义严格不读取 token-level history，性能较差部分反映了历史信息被移除的代价；因此不能把 B1 的失败单独解释为 state conditioning 有害。B2 的新增参数量也高于 B0，结果不是参数量完全相等的比较。

置信度：对本轮四折 source-validation 结果和工程匹配为高；对跨 seed、跨 held-out domain 的结论为低到中。

## 文件

- 配置：[configs/T2_STATE_ANCHORED_QUERY_DECODER_LOCK.json](configs/T2_STATE_ANCHORED_QUERY_DECODER_LOCK.json)
- Runner：[scripts/run_t2_state_anchored_query_decoder.py](scripts/run_t2_state_anchored_query_decoder.py)
- 汇总：[results/t2_state_anchored_query_decoder/summary_by_cell.csv](results/t2_state_anchored_query_decoder/summary_by_cell.csv)
- 审计：[audit/T2_STATE_ANCHORED_QUERY_DECODER_AUDIT.json](audit/T2_STATE_ANCHORED_QUERY_DECODER_AUDIT.json)

## 拓展思考

下一步不应直接堆叠更复杂 decoder。若继续研究，应先做一个严格的 pooled-history matched B1，或把 B2 的 decoder 参数预算压回与 A1 接近，再决定 cross-attention 的负增益是否来自容量/优化不匹配。当前最稳妥的模型仍是 T1 A1。
"""
    (run.ROOT / "report/T2_STATE_ANCHORED_QUERY_DECODER_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"audit": audit["status"], "decision": decision["status"], "lock_sha256": lock_hash}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
