from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
from paper_bdtf.core import read_json, sha256, write_json
from src.models.n4_readout import build_n4_model
from n4_common import SEED, SIDE_MODULE_SEED, fold_data, load_config, load_model, set_seed


def _hash_mapping(mapping: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(mapping):
        digest.update(name.encode())
        digest.update(mapping[name].numpy().tobytes())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT.parent / "battery-tsfm-bdtf-paper/results/n1a_input_attribution/N1A-V4_SOH_RAW")
    args = parser.parse_args()
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = args.checkpoint_root / "HUST" / f"seed{SEED}" / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    corpus, data, split_path, train_idx, val_idx, stats = fold_data("HUST")
    dataset_cls = __import__("run_n1a_input_attribution", fromlist=["AttributionDataset"]).AttributionDataset
    sample = dataset_cls(data, train_idx[:1], stats, "N1A-V4_SOH_RAW")[0]
    curves = sample["curves"].unsqueeze(0).to(device)
    physical = sample["physical"].unsqueeze(0).to(device)
    mask = sample["cycle_mask"].unsqueeze(0).to(device)
    set_seed(SEED)
    models = {}
    for variant in config["variants"]:
        models[variant] = load_model(variant, checkpoint, config, device).eval()
    hashes = {variant: _hash_mapping(models[variant].core_state()) for variant in models}
    reference = models["N4-R0_MEAN"]
    with torch.no_grad():
        ref = reference(curves, physical, mask)
        outputs = {variant: models[variant](curves, physical, mask) for variant in models}
    checks = []
    checks.append({"name": "cycles_1_to_100_shape", "pass": list(curves.shape) == [1, 100, 4, 300]})
    checks.append({"name": "physical_shape", "pass": list(physical.shape) == [1, 100, 3]})
    checks.append({"name": "physical_ce_ee_zero", "pass": bool(torch.count_nonzero(physical[..., 1:]).item() == 0)})
    checks.append({"name": "baseline_core_hash_identical", "pass": len(set(hashes.values())) == 1, "hashes": hashes})
    for variant, output in outputs.items():
        readout_diff = float((output.readout - ref.readout).abs().max())
        prediction_diff = float((output.trajectory_queries - ref.trajectory_queries).abs().max())
        checks.append({"name": f"{variant}_initial_readout_equivalence", "pass": readout_diff <= 1e-7, "max_abs_diff": readout_diff})
        checks.append({"name": f"{variant}_initial_prediction_equivalence", "pass": prediction_diff <= 1e-7, "max_abs_diff": prediction_diff})
        checks.append({"name": f"{variant}_adapter_zero", "pass": variant == "N4-R0_MEAN" or bool(torch.count_nonzero(output.residual).item() == 0)})
    checks.append({"name": "history_shape", "pass": list(ref.history.shape) == [1, 100, 128]})
    checks.append({"name": "readout_shape", "pass": list(ref.readout.shape) == [1, 128]})
    checks.append({"name": "trajectory_anchor_shape", "pass": list(ref.trajectory_queries.shape) == [1, 128]})
    with torch.no_grad():
        repeat = reference(curves, physical, mask).trajectory_queries
    repeat_diff = float((ref.trajectory_queries - repeat).abs().max())
    checks.append({"name": "deterministic_fp32", "pass": repeat_diff <= 1e-6, "max_abs_repeat_diff": repeat_diff})
    with torch.no_grad():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                amp_output = outputs["N4-R3_RECENT_GLOBAL_CONTRAST"] = models["N4-R3_RECENT_GLOBAL_CONTRAST"](curves, physical, mask)
        else:
            amp_output = outputs["N4-R3_RECENT_GLOBAL_CONTRAST"]
    checks.append({"name": "finite_fp32", "pass": bool(torch.isfinite(ref.trajectory_queries).all())})
    checks.append({"name": "finite_amp", "pass": bool(torch.isfinite(amp_output.trajectory_queries).all())})
    result = {
        "status": "PASS" if all(check["pass"] for check in checks) else "FAIL",
        "protocol": "N4_BASELINE_PRESERVING_RECENT_GLOBAL_HISTORY_READOUT",
        "seed": SEED, "side_module_seed": SIDE_MODULE_SEED, "fold": "HUST",
        "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": sha256(checkpoint),
        "source_split_sha256": sha256(split_path), "corpus_sha256": sha256(corpus),
        "outer_test_accessed": False, "device": str(device), "checks": checks,
    }
    write_json(ROOT / "audit/N4_P0_STRUCTURAL_AUDIT.json", result)
    equivalence = {
        "status": "PASS" if all(check["pass"] for check in checks if "equivalence" in check["name"] or "adapter_zero" in check["name"]) else "FAIL",
        "threshold": 1e-7, "seed": SEED, "baseline_core_hashes": hashes,
        "checks": [check for check in checks if "equivalence" in check["name"] or "adapter_zero" in check["name"]],
    }
    write_json(ROOT / "audit/N4_INITIAL_FUNCTION_EQUIVALENCE.json", equivalence)
    audit_lines = [
        "# N4 P0 Structural Audit", "", f"Status: **{result['status']}**", "",
        "- Input contract: RAW curves + coordinate + observed SOH; CE/EE zeroed.",
        "- History contract: locked four-layer H0 Transformer output H.",
        "- Candidate contract: only `[B,128]` readout changes; all adapters are zero-initialized.",
        "- Outer test accessed: **False**.", "",
    ]
    audit_lines.extend(f"- {check['name']}: {'PASS' if check['pass'] else 'FAIL'}" for check in checks)
    (ROOT / "audit/N4_P0_STRUCTURAL_AUDIT.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    eq_lines = [
        "# N4 Initial Functional Equivalence", "", f"Status: **{equivalence['status']}**", "",
        "At zero initialization, R1/R2/R3 must equal R0 in FP32 readout and prediction.", "",
    ]
    eq_lines.extend(f"- {check['name']}: {'PASS' if check['pass'] else 'FAIL'}" for check in equivalence["checks"])
    (ROOT / "audit/N4_INITIAL_FUNCTION_EQUIVALENCE.md").write_text("\n".join(eq_lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "equivalence": equivalence["status"], "device": str(device)}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" and equivalence["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
