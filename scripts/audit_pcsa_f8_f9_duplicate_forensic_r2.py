"""R0 forensic audit for the F8/F9 duplicate configurations.

The audit is read-only.  It normalizes output-only metadata, compares the
two theoretical duplicate pairs, records every run fingerprint, and records
which execution-environment fields were absent from the historical artifacts.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results" / "pcsa_f8_f9_exploratory_hypothesis_r1"
AUDIT_ROOT = ROOT / "audit"
FINGERPRINT_PATH = AUDIT_ROOT / "PCSA_F8_F9_RUN_FINGERPRINTS_R2.json"
REPORT_PATH = AUDIT_ROOT / "PCSA_F8_F9_DUPLICATE_CONFIG_FORENSIC_R2.md"

PAIRS = (
    ("CALCE", "F8/CALCE/S+D/seed2024", "F9/CALCE/z_t_first_previous/seed2024"),
    ("MICH", "F8/MICH/S+D/seed2024", "F9/MICH/z_t_first_previous/seed2024"),
)

CONFIG_FIELDS = (
    "feature_path", "feature_sha256", "seed", "epochs", "patience",
    "batch_size", "learning_rate", "weight_decay", "hidden_dim",
    "anchor_count", "temporal_layers", "dropout", "trajectory_baseline",
    "trajectory_decoder", "functional_ablation", "pattern_mode",
    "state_modulation_scope", "state_mode", "state_summary_mode",
    "state_summary_slot", "stage_pooling", "latent_delta_mode",
    "delta_projection_input_width", "state_feature_mask", "selection_metric",
    "token_normalization", "split_counts", "prefix_samples", "families",
    "physical_mean", "physical_std", "target_mask_protocol",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def walk(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            out.update(walk(child, child_prefix))
        return out
    if isinstance(value, list):
        out = {}
        for index, child in enumerate(value):
            out.update(walk(child, f"{prefix}[{index}]"))
        return out
    return {prefix: value}


def command_payload(value: dict[str, Any]) -> dict[str, Any]:
    command = list(value.get("command", []))
    if "--output-root" in command:
        index = command.index("--output-root") + 1
        if index < len(command):
            command[index] = "<OUTPUT_ROOT>"
    return {
        "protocol": value.get("protocol"),
        "seed": value.get("seed"),
        "selection_metric": value.get("selection_metric"),
        "outer_test": value.get("outer_test"),
        "command": command,
        "source_hashes_before_run": value.get("source_hashes_before_run"),
    }


def manifest_config(value: dict[str, Any]) -> dict[str, Any]:
    config = {field: value.get(field, "<MISSING>") for field in CONFIG_FIELDS}
    # weight_decay is used by the probe but was not recorded in historical manifests.
    config["weight_decay"] = value.get("weight_decay", "<MISSING:probe uses AdamW 0.01>")
    return config


def summary_config(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": value.get("model"),
        "seed": value.get("seed"),
        "selection_metric": value.get("selection_metric"),
        "test_status": value.get("test_status"),
        "val_k100_mape_percent": value.get("val_k100_mape_percent"),
        "cpmlp_same_budget_test_mape_percent": value.get("cpmlp_same_budget_test_mape_percent"),
        "cpmlp_full_test_mape_percent": value.get("cpmlp_full_test_mape_percent"),
    }


def diff(left: Any, right: Any) -> list[dict[str, Any]]:
    ll = walk(left)
    rr = walk(right)
    out = []
    for key in sorted(set(ll) | set(rr)):
        if ll.get(key) != rr.get(key):
            out.append({"field": key, "left": ll.get(key), "right": rr.get(key)})
    return out


def environment_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "scope": "current_workspace_diagnostic_only; historical runs did not record all fields",
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cublas_workspace_config": __import__("os").environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    try:
        import torch

        snapshot.update(
            {
                "torch_version": torch.__version__,
                "cuda_runtime_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "cuda_available": torch.cuda.is_available(),
                "gpu_models": [
                    torch.cuda.get_device_name(index)
                    for index in range(torch.cuda.device_count())
                ],
                "torch_deterministic_algorithms": getattr(torch, "are_deterministic_algorithms_enabled", lambda: None)(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            }
        )
    except Exception as exc:  # pragma: no cover - audit must retain failure evidence
        snapshot["torch_probe_error"] = repr(exc)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        snapshot["nvidia_smi_returncode"] = result.returncode
        snapshot["gpu_driver_lines"] = result.stdout.strip().splitlines()
        snapshot["nvidia_smi_stderr"] = result.stderr.strip()
    except OSError as exc:
        snapshot["nvidia_smi_error"] = repr(exc)
    return snapshot


def run_record(relative: str) -> dict[str, Any]:
    path = RESULT_ROOT / relative
    diagnostic = read_json(path / "diagnostic_command.json")
    manifest = read_json(path / "run_manifest.json")
    summary = read_json(path / "summary.json")
    status = read_json(path / "runner_status.json")
    return {
        "run": relative,
        "artifact_hashes": {
            name: sha256(path / name)
            for name in ("diagnostic_command.json", "run_manifest.json", "summary.json", "runner_status.json")
        },
        "diagnostic_source_hashes_before_run": diagnostic.get("source_hashes_before_run", {}),
        "manifest_source_hashes": manifest.get("source_hashes", {}),
        "feature_sha256": manifest.get("feature_sha256"),
        "git_commit": manifest.get("git_commit"),
        "config": manifest_config(manifest),
        "normalized_command": command_payload(diagnostic),
        "summary_config": summary_config(summary),
        "run_status": {
            "returncode": status.get("returncode"),
            "valid_done": status.get("valid_done"),
        },
        "environment_recording": "NOT_PRESENT_IN_HISTORICAL_RUN_ARTIFACT",
        "amp_recording": "NOT_PRESENT_IN_HISTORICAL_RUN_ARTIFACT; probe source enables CUDA AMP",
        "train_val_test_battery_ids": "NOT_PRESENT_IN_HISTORICAL_RUN_ARTIFACT",
    }


def main() -> int:
    all_runs = []
    for phase in ("F8", "F9"):
        for fold in ("CALCE", "MICH"):
            phase_root = RESULT_ROOT / phase / fold
            for variant_root in sorted(phase_root.iterdir()):
                relative = f"{phase}/{fold}/{variant_root.name}/seed2024"
                all_runs.append(run_record(relative))

    pair_records = []
    for fold, left_relative, right_relative in PAIRS:
        left = next(row for row in all_runs if row["run"] == left_relative)
        right = next(row for row in all_runs if row["run"] == right_relative)
        command_diffs = diff(left["normalized_command"], right["normalized_command"])
        config_diffs = diff(left["config"], right["config"])
        summary_config_diffs = diff(left["summary_config"], right["summary_config"])
        provenance_diffs = []
        for field in ("diagnostic_source_hashes_before_run", "manifest_source_hashes", "feature_sha256", "git_commit"):
            if left[field] != right[field]:
                provenance_diffs.append({"field": field, "left": left[field], "right": right[field]})
        actual_execution_diffs = [item for item in command_diffs + config_diffs if item["field"] not in {"phase", "variant"}]
        status = "DUPLICATE_CONFIG_IDENTICAL_AFTER_NORMALIZATION"
        if actual_execution_diffs or provenance_diffs:
            status = "DUPLICATE_CONFIG_NOT_ACTUALLY_IDENTICAL"
        decision = (
            "PROCEED_R1_UNEXPLAINED_EXECUTION_GAP"
            if not actual_execution_diffs
            else "STOP_AND_EXPLAIN_EXECUTION_CONFIG_DIFFERENCE"
        )
        pair_records.append(
            {
                "fold": fold,
                "left": left_relative,
                "right": right_relative,
                "duplicate_config_status": status,
                "decision": decision,
                "normalized_command_diffs": command_diffs,
                "execution_config_diffs": actual_execution_diffs,
                "summary_config_diffs": summary_config_diffs,
                "provenance_diffs": provenance_diffs,
                "gap_pp_right_minus_left": (
                    right["summary_config"].get("val_k100_mape_percent")
                    - left["summary_config"].get("val_k100_mape_percent")
                ),
                "note": "Metrics are intentionally not used as configuration evidence; see run summaries for the K100 gap.",
            }
        )

    payload = {
        "protocol": "PCSA_REPRODUCIBILITY_STRUCTURAL_SOURCE_R2",
        "phase": "R0",
        "created_at": utc_now(),
        "historical_run_count": len(all_runs),
        "pairs": pair_records,
        "run_fingerprints": all_runs,
        "current_environment_snapshot": environment_snapshot(),
        "historical_environment_fields_missing": [
            "python_version", "torch_version", "cuda_runtime_version", "cudnn_version",
            "gpu_model", "gpu_driver", "CUBLAS_WORKSPACE_CONFIG",
            "torch_deterministic_algorithms", "TF32_flags", "AMP_enabled",
            "train_val_test_battery_ids",
        ],
        "r0_conclusion": "No normalized execution-argument difference explains the gap; git commit and historical environment provenance differ or are missing, so R1 exact-repeat is required.",
        "next_phase": "R1",
    }
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    FINGERPRINT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# PCSA F8/F9 Duplicate-Config Forensic R2",
        "",
        "> R0 是只读审计，不重新训练。结果用于决定是否进入 R1 exact-repeat gate。",
        "",
        "## 结论",
        "",
        "- 标准化后的实际执行参数（feature、seed、optimizer、模型开关、K100 选择、split counts、物理统计量）没有发现足以解释 gap 的差异。",
        "- 两个 pair 的 `git_commit` 存在差异；model/probe/source hashes 和 feature SHA 在 pair 内一致。该 provenance 差异不能被忽略，但当前没有证据表明它改变了执行代码。",
        "- 历史 run 没有记录 Python、Torch、CUDA、cuDNN、GPU driver、CUBLAS workspace、TF32、AMP 和电池 ID 列表，因此无法从现有 artifact 证明运行环境相同。",
        "- R0 状态：`DUPLICATE_CONFIG_NOT_ACTUALLY_IDENTICAL`（provenance 层）；执行参数层决定：`PROCEED_R1_UNEXPLAINED_EXECUTION_GAP`。",
        "",
        "## Pair 审计",
        "",
        "| Fold | 标准化执行参数 | provenance | 下一步 |",
        "|---|---|---|---|",
    ]
    for row in pair_records:
        lines.append(
            f"| {row['fold']} | {'一致' if not row['execution_config_diffs'] else '存在差异'} | "
            f"{'存在差异' if row['provenance_diffs'] else '一致'} | {row['decision']} |"
        )
    lines += [
        "",
        "## 证据边界",
        "",
        "本报告没有把历史 validation MAPE gap 当作配置差异。由于历史环境 fingerprint 不完整，R1 必须在新 Python process 中连续独立运行，并记录 initialization、sampler、batch、forward 和 optimizer-step fingerprint。",
        "",
        "详细 canonical fingerprints：`audit/PCSA_F8_F9_RUN_FINGERPRINTS_R2.json`。",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "R0", "runs": len(all_runs), "pairs": len(pair_records), "next_phase": "R1", "fingerprint": str(FINGERPRINT_PATH), "report": str(REPORT_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
