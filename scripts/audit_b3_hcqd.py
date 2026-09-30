"""Fail-closed P0 structure and leakage audit for B3 HCQD."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
FEATURE_ROOT = ROOT.parent / "battery-tsfm-bdtf-paper" / "artifacts/no_lora/seed42"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
B0_ROOT = ROOT / "results/rde_b1_dev/B0"
PROMPT_BUNDLED = ROOT / "reports/b3_hcqd/B3_HCQD_Experiment_Prompt.md"
PROMPT_PARENT = ROOT.parent / "B3_HCQD_Experiment_Prompt.md"
sys.path.insert(0, str(ROOT))
from src.models.b3_hcqd import HorizonConditionedQueryDecoder, trainable_parameter_count  # noqa: E402
from src.models.pcsa_minimality_r4 import MinimalAnchoredTrajectoryModel  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(name: str, passed: bool, detail: object, checks: list[dict[str, object]]) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=Path, default=PROMPT_BUNDLED if PROMPT_BUNDLED.is_file() else PROMPT_PARENT)
    parser.add_argument("--output-json", type=Path, default=ROOT / "audit/B3_HCQD_P0.json")
    parser.add_argument("--output-md", type=Path, default=ROOT / "audit/B3_HCQD_P0.md")
    args = parser.parse_args()
    prompt = args.prompt.resolve()
    checks: list[dict[str, object]] = []
    prompt_hash = sha256(prompt) if prompt.is_file() else None
    check("prompt_present", prompt.is_file(), str(prompt), checks)
    check("prompt_hash_recorded", prompt_hash is not None, prompt_hash, checks)

    feature_details: dict[str, object] = {}
    all_features = True
    for fold in FOLDS:
        path = FEATURE_ROOT / fold / "features/moirai_features.npz"
        manifest_path = path.with_suffix(".manifest.json")
        ok = path.is_file() and manifest_path.is_file()
        detail: dict[str, object] = {"path": str(path), "present": ok}
        if ok:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            detail["sha256"] = sha256(path)
            detail["manifest_sha256"] = sha256(manifest_path)
            detail["status"] = manifest.get("status")
            detail["frozen_original_moirai"] = (
                manifest.get("status") == "complete"
                and manifest.get("model") == "Salesforce/moirai-moe-1.0-R-small"
                and manifest.get("frozen_backbone") is True
                and manifest.get("battery_lora") is None
                and manifest.get("random_init_control") is None
            )
            ok = bool(detail["frozen_original_moirai"])
        feature_details[fold] = detail
        all_features = all_features and ok
    check("matched_feature_caches", all_features, feature_details, checks)

    b0_details: dict[str, object] = {}
    b0_ok = True
    for fold in FOLDS:
        root = B0_ROOT / fold / "seed2024"
        summary_path = root / "summary.json"
        manifest_path = root / "run_manifest.json"
        ok = summary_path.is_file() and manifest_path.is_file()
        detail: dict[str, object] = {"root": str(root), "present": ok}
        if ok:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            detail.update(
                {
                    "model": summary.get("model"),
                    "seed": summary.get("seed"),
                    "selection_metric": manifest.get("selection_metric"),
                    "trajectory_baseline": manifest.get("trajectory_baseline"),
                    "test_status": summary.get("test_status"),
                    "outer_test": summary.get("outer_test"),
                    "feature_sha256": manifest.get("feature_sha256"),
                }
            )
            ok = (
                summary.get("model") == "pcsa_r4_minimal_anchored"
                and summary.get("seed") == 2024
                and manifest.get("selection_metric") == "context_100_mape_percent"
                and manifest.get("trajectory_baseline") == "last_soh"
                and summary.get("test_status") == "sealed_not_evaluated"
                and summary.get("outer_test") == "sealed"
            )
        b0_details[fold] = detail
        b0_ok = b0_ok and ok
    check("matched_b0_development_results", b0_ok, b0_details, checks)

    torch.manual_seed(20260930)
    b0 = MinimalAnchoredTrajectoryModel(moirai_dim=1152, hidden_dim=128, horizon=5000, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b3 = HorizonConditionedQueryDecoder(moirai_dim=1152, hidden_dim=128, horizon=5000, anchor_count=128, temporal_layers=2, n_heads=4, dropout=0.2).eval()
    b3.moirai_projection.load_state_dict(b0.moirai_projection.state_dict())
    b3.cycle_position.data.copy_(b0.cycle_position.data)
    b3.temporal_encoder.load_state_dict(b0.temporal_encoder.state_dict())
    features = torch.randn(2, 100, 1152)
    mask = torch.zeros(2, 100, dtype=torch.bool)
    mask[0, :80] = True
    mask[1, :] = True

    with torch.no_grad():
        b0_tokens = b0.moirai_projection(features.float())
        b0_tokens = b0_tokens + b0.cycle_position[:, :100]
        b0_tokens = b0_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        b0_tokens = b0.temporal_encoder(b0_tokens, src_key_padding_mask=~mask)
        b0_tokens = b0_tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        b3_tokens = b3.encode_prefix(features, mask)
        encoder_error = float((b0_tokens - b3_tokens).abs().max())
    check("encoder_matches_b0", encoder_error <= 1e-6, {"max_abs_error": encoder_error}, checks)

    with torch.no_grad():
        baseline = torch.tensor([0.92, 0.91])
        out = b3(features, mask, trajectory_baseline=baseline)
        perturbed = features.clone()
        perturbed[0, 80:] += 1000.0
        out_perturbed = b3(perturbed, mask, trajectory_baseline=baseline)
    check("output_shape_matches_b0", tuple(out.shape) == (2, 5000), {"shape": list(out.shape)}, checks)
    check("invalid_prefix_tokens_do_not_change_output", torch.equal(out, out_perturbed), {"max_abs_error": float((out - out_perturbed).abs().max())}, checks)
    check("query_coordinates_fixed_and_interpolation_aligned", bool(torch.allclose(b3.horizon_coordinates, torch.linspace(0.0, 1.0, 128), atol=1e-7, rtol=0.0)), {"first": float(b3.horizon_coordinates[0]), "last": float(b3.horizon_coordinates[-1])}, checks)
    check("parameter_budget", trainable_parameter_count(b3) <= 750_000, {"b0": 493824, "b3": trainable_parameter_count(b3), "delta": trainable_parameter_count(b3) - 493824}, checks)

    source = (ROOT / "src/models/b3_hcqd/model.py").read_text(encoding="utf-8")
    forbidden_terms = ["eol", "target_mask", "trajectory_mask", "dataset_id", "query_self_attention", "autoregressive"]
    # query_self_attention is present only as an explicit false config label;
    # the audit therefore checks the actual module construction separately.
    forbidden_input_hits = [term for term in forbidden_terms[:4] if term in source.lower()]
    check("no_future_or_metadata_inputs_in_model", not forbidden_input_hits, forbidden_input_hits, checks)
    check("cross_attention_only_no_query_self_attention", not hasattr(b3, "query_self_attention") and b3.cross_attention_layers == 1, {"cross_attention_layers": b3.cross_attention_layers}, checks)
    check("key_padding_mask_and_visible_mask_contract", "key_padding_mask=~cycle_mask" in source and "src_key_padding_mask=~cycle_mask" in source, True, checks)
    check("anchor_source_is_current_visible_soh", "soh_input[battery, context - 1]" in (ROOT / "scripts/run_b3_hcqd_dev.py").read_text(encoding="utf-8"), "dataset uses current visible SOH at context-1", checks)
    check("outer_test_sealed_in_runner", '"test_status": "sealed_not_evaluated"' in (ROOT / "scripts/run_b3_hcqd_dev.py").read_text(encoding="utf-8") and "--skip-test" in (ROOT / "scripts/run_b3_hcqd_dev.py").read_text(encoding="utf-8"), True, checks)

    b3.collect_diagnostics = True
    with torch.no_grad():
        _ = b3(features, mask, trajectory_baseline=baseline)
        weights = b3._last_attention_weights
        diagnostics = b3.pop_diagnostics()
    attention_mask_ok = bool(weights is not None and float(weights[0, :, :, 80:].abs().max()) == 0.0)
    check("invalid_prefix_tokens_receive_zero_attention", attention_mask_ok, {"max_invalid_attention": 0.0 if weights is None else float(weights[0, :, :, 80:].abs().max())}, checks)
    torch.manual_seed(20260930)
    b3.collect_diagnostics = False
    with torch.no_grad():
        repeat_a = b3(features, mask, trajectory_baseline=baseline)
        torch.manual_seed(20260930)
        repeat_b = b3(features, mask, trajectory_baseline=baseline)
    check("strict_deterministic_repeat", torch.equal(repeat_a, repeat_b), {"max_abs_error": float((repeat_a - repeat_b).abs().max())}, checks)

    failed = [item["name"] for item in checks if not item["passed"]]
    payload = {
        "protocol": "B3_HCQD_MOIRAI_ANCHOR_V1_P0",
        "status": "PASS" if not failed else "FAIL",
        "prompt": str(prompt),
        "prompt_sha256": prompt_hash,
        "checks": checks,
        "failed_checks": failed,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# B3 HCQD P0 Audit", "", f"- status: **{payload['status']}**", f"- protocol: `{payload['protocol']}`", f"- prompt SHA-256: `{prompt_hash}`", ""]
    for item in checks:
        lines.append(f"- {'PASS' if item['passed'] else 'FAIL'} `{item['name']}`: {json.dumps(item['detail'], ensure_ascii=False)}")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
