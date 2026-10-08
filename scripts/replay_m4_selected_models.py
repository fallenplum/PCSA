"""Independent selected-weight FP32 replay and descriptive coefficient traces.

Traces measure usage/variation, not causal necessity or electrochemical state.
No training, candidate selection, trend windows or losses are added.
"""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_m4_local_mixing import evaluate
from m4_common import *
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.models.m4_local_mixing import M4Model


def main():
    cfg = read_json(LOCK)
    torch.set_num_threads(4)
    checks, traces = [], []
    started = time.perf_counter()
    for fold in FOLDS:
        data, train, val, stats, lineage = load_fold(fold)
        assert lineage == read_json(ROOT / "audit/M4_PREFLIGHT.json")["lineage"][fold]
        loader = DataLoader(SourceDataset(data, val, stats), batch_size=32, shuffle=False, num_workers=0)
        for seed in cfg["seeds"]:
            for variant in cfg["variants"]:
                path = run_path(variant, fold, seed)
                manifest, expected, rows = verify(path)
                set_seed(seed)
                model = M4Model(variant).cuda().eval()
                assert module_hash(model) == manifest["initial_full_state_sha256"]
                model.load_state_dict(torch.load(path / "selected_model.pt", map_location="cpu", weights_only=True))
                actual_rows, actual = evaluate(model, loader)
                for key, value in actual.items():
                    if isinstance(value, float):
                        assert abs(value - expected[key]) < 1e-8, (variant, fold, seed, key, value, expected[key])
                ordered = {r["battery_id"]: r for r in rows}
                for row in actual_rows:
                    assert abs(row["mape_percent"] - float(ordered[row["battery_id"]]["mape_percent"])) < 1e-8
                checks.append({"variant": variant, "fold": fold, "seed": seed, "status": "PASS", "batteries": len(actual_rows),
                               "macro_mape_percent": actual["dataset_macro_mape_percent"]})
                if variant in ("L1_B1_D1", "BC_ADD", "DELTA_SIGMOID"):
                    hooks, active = [], {}
                    def hook(layer):
                        def capture(mixer, args):
                            z, x, b, c, delta = mixer.terms(args[0].detach())
                            bc = (b.float() * c.float()).sum(-1)
                            factor = delta.float() * bc[..., None]
                            ratio = factor.abs() / mixer.D.float().abs()[None, None].clamp_min(1e-6)
                            effective = mixer.D.float()[None, None] + factor
                            # A positive common multiplier is largely removed by
                            # gated RMSNorm (up to epsilon). Relative head scaling
                            # survives; these summaries are descriptive only.
                            relative = effective / effective.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
                            for i, battery in enumerate(active["battery_id"]):
                                traces.append({"variant": variant, "fold": fold, "seed": seed, "layer": layer, "battery_id": battery,
                                    "dataset": active["dataset"][i], "delta_mean": float(delta[i].mean()),
                                    "delta_temporal_std_mean_over_heads": float(delta[i].std(dim=0, unbiased=False).mean()),
                                    "bc_mean": float(bc[i].mean()), "bc_temporal_std": float(bc[i].std(unbiased=False)),
                                    "selective_factor_abs_mean": float(factor[i].abs().mean()),
                                    "selective_factor_temporal_std_mean_over_heads": float(factor[i].std(dim=0, unbiased=False).mean()),
                                    "selective_over_D_abs_ratio_mean": float(ratio[i].mean()),
                                    "effective_coefficient_negative_fraction": float((effective[i] < 0).float().mean()),
                                    "effective_head_relative_std_mean_over_cycles": float(relative[i].std(-1, unbiased=False).mean()),
                                    "relative_head_coeff_temporal_std_mean_over_heads": float(relative[i].std(0, unbiased=False).mean()),
                                    "interpretation": "descriptive coefficient usage, not causal contribution or physical degradation state"})
                        return capture
                    for i, block in enumerate(model.base.mamba.blocks):
                        hooks.append(block.mixer.register_forward_pre_hook(hook(i)))
                    with torch.no_grad():
                        for raw in loader:
                            active = {k: raw[k] for k in ("battery_id", "dataset")}
                            bb = batch_device(raw, "cuda")
                            model(bb["curves"], bb["physical"], bb["cycle_mask"], bb["soh_prefix"])
                    for h in hooks:
                        h.remove()
                print(f"REPLAY_PASS {variant}/{fold}/{seed}", flush=True)
                del model
        del data
    write_csv(OUT / "SELECTED_COEFFICIENT_TRACES.csv", traces)
    write_csv(OUT / "SELECTED_WEIGHT_REPLAY.csv", checks)
    write_json(ROOT / "audit/M4_SELECTED_WEIGHT_REPLAY.json", {"status": "PASS", "selected_cells": len(checks),
        "per_battery_absolute_tolerance": 1e-8, "initial_full_state_identity": "PASS", "precision": "FP32",
        "coefficient_trace_variants": ["L1_B1_D1", "BC_ADD", "DELTA_SIGMOID"], "trace_rows": len(traces),
        "wall_seconds": time.perf_counter() - started, "source_validation_only": True,
        "coefficient_variation_does_not_prove_mechanism_benefit": True, "outer_test": "SEALED_NOT_RUN"})


if __name__ == "__main__":
    main()
