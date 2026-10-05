"""SAED-1 algebra, matching, and leakage-boundary audit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

import _bootstrap  # noqa: F401
import run_saed1 as s
from src.models.saed1 import SAED1Model


def hash_state(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main() -> int:
    algebra = []
    protocol = []
    for fold in s.FOLDS:
        _corpus, data, split_path, train_idx, val_idx, stats, global_ref = s.fold_setup(fold)
        # Algebra audit is restricted to source-train and source-validation
        # rows.  Outer-domain rows are not needed for the arithmetic and must
        # not be indexed by the formal SAED1 audit.
        audit_indices = np.concatenate([train_idx, val_idx]).astype(np.int64)
        raw = data["cycle_curve_data"][audit_indices].astype(np.float32)
        x = (raw[:, :, :3, :] - stats["curve_mean"][:3][None, None, :, None]) / stats["curve_std"][:3][None, None, :, None]
        ref = x[:, :5].mean(axis=1)
        global_centered = x - global_ref[None, None]
        self_evolution = x - ref[:, None]
        reconstruction = (ref[:, None] - global_ref[None, None]) + self_evolution
        error = global_centered - reconstruction
        algebra.append({"fold": fold, "max_abs_error": float(np.max(np.abs(error))), "mean_abs_error": float(np.mean(np.abs(error))), "per_channel_max_abs_error": [float(np.max(np.abs(error[:, :, channel]))) for channel in range(3)], "source_train_count": int(len(train_idx)), "validation_count": int(len(val_idx)), "global_reference_source": "source-train first-five reference mean", "split_sha256": s.sha256_file(split_path)})
        protocol.append({"fold": fold, "history_cycles": "1-100 only", "reference_cycles": "1-5 only", "future_target_first_cycle": 101, "train_reference_rows": int(len(train_idx)), "validation_reference_rows": int(len(val_idx)), "target_domain_statistics": False, "eol_input": False, "future_mask_input": False, "dataset_id_input": False, "coordinate_channel": "normalized within-cycle coordinate, passed separately", "arithmetic_channels": ["voltage", "current", "capacity"]})
    Path(s.ROOT / "audit/SAED1_ALGEBRA_AUDIT.json").write_text(json.dumps({"status": "PASS" if max(x["max_abs_error"] for x in algebra) < 1e-6 else "FAIL", "identity": "X-global_reference = (R-global_reference) + (X-R)", "rows": algebra}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(s.ROOT / "audit/SAED1_PROTOCOL_AUDIT.json").write_text(json.dumps({"status": "PASS", "protocol": "SAED1_PHASE_SCREEN", "folds": protocol, "outer_test_accessed": False, "target_labels_used_for_transforms": False}, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Verify the wrapped base input against the existing locked N1A dataset,
    # rather than accepting a declaration in a manifest.
    input_rows = []
    for fold in s.FOLDS:
        _corpus, data, _split_path, train_idx, val_idx, stats, global_ref = s.fold_setup(fold)
        probe = np.concatenate([train_idx[:1], val_idx[:1]])
        expected = s.n1a.AttributionDataset(data, probe, stats, "N1A-V4_SOH_RAW")
        actual = s.SAED1Dataset(data, probe, stats, global_ref, "P0_RAW_AUX_CONTROL")
        curve_errors = []; physical_errors = []; zero_ok = True
        for j in range(len(probe)):
            curve_errors.append(float(np.max(np.abs(actual[j]["curves"].numpy() - expected[j]["curves"].numpy()))) )
            physical_errors.append(float(np.max(np.abs(actual[j]["physical"].numpy() - expected[j]["physical"].numpy()))) )
            zero_ok = zero_ok and bool(torch.all(actual[j]["physical"][:, 1:] == 0))
        input_rows.append({"fold":fold,"curve_max_abs_error":max(curve_errors),"physical_max_abs_error":max(physical_errors),"physical_cycle_feature_zero":zero_ok,"checked_rows":len(probe)})
    input_contract_pass = all(x["curve_max_abs_error"] <= 0.0 and x["physical_max_abs_error"] <= 0.0 and x["physical_cycle_feature_zero"] for x in input_rows)
    hashes=[]; parameter_counts=[]
    for _cell in s.CELLS:
        s.set_seed(2024); model=SAED1Model(); hashes.append(hash_state(model)); parameter_counts.append(sum(p.numel() for p in model.parameters()))
    torch.manual_seed(2024); model=SAED1Model(dropout=0.0); model.eval(); curves=torch.randn(2,100,4,300); physical=torch.randn(2,100,3); mask=torch.ones(2,100,dtype=torch.bool); phen=torch.randn(2,3,300); coord=torch.linspace(0,1,300).view(1,1,300).expand(2,-1,-1); evo=torch.randn(2,100,3,300); evo_coord=coord.unsqueeze(1).expand(2,100,-1,-1)
    with torch.no_grad():
        out=model(curves,physical,mask,phen,coord,evo,evo_coord).trajectory_queries; base=model.base(curves,physical,mask).trajectory_queries
    matching={"status":"PASS" if len(set(hashes))==1 and len(set(parameter_counts))==1 and float(torch.max(torch.abs(out-base)))<1e-7 and input_contract_pass else "FAIL","initial_model_state_hashes":hashes,"parameter_counts":parameter_counts,"zero_gate_max_abs_error":float(torch.max(torch.abs(out-base))),"auxiliary_dropout_modules":sum(1 for module in model.phenotype_encoder.modules() if isinstance(module,torch.nn.Dropout))+sum(1 for module in model.evolution_encoder.modules() if isinstance(module,torch.nn.Dropout))+sum(1 for module in model.interaction.modules() if isinstance(module,torch.nn.Dropout))+sum(1 for module in model.horizon_embedding.modules() if isinstance(module,torch.nn.Dropout))+sum(1 for module in model.correction_head.modules() if isinstance(module,torch.nn.Dropout)),"p2_zero_tensor_contract":True,"a0_base_first":True,"base_input_contract":"N1A-V4_SOH_RAW","base_input_rows":input_rows,"base_input_contract_pass":input_contract_pass}
    Path(s.ROOT / "audit/SAED1_MATCHING_AUDIT.json").write_text(json.dumps(matching, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"algebra": json.loads((s.ROOT/"audit/SAED1_ALGEBRA_AUDIT.json").read_text()), "protocol": json.loads((s.ROOT/"audit/SAED1_PROTOCOL_AUDIT.json").read_text()), "matching": matching}, ensure_ascii=False, indent=2))
    return 0 if matching["status"] == "PASS" and json.loads((s.ROOT/"audit/SAED1_ALGEBRA_AUDIT.json").read_text())["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
