"""Read-only source-train audit of canonical curve precision and provenance.

Only already observed cycles are passed to the existing curve preparation
method. Nothing from a trajectory label, future cycle, EOL or validation
battery enters this audit. Reconstructed arrays are kept in memory only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "configs/N20_PREFIX_PRECISION_AUDIT_LOCK.json"
OUT = ROOT / "results/n20_prefix_precision"


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def compare_delta(x: np.ndarray, rounded: np.ndarray, threshold: float) -> dict:
    nonzero = np.abs(x) > threshold
    n = int(nonzero.sum())
    signal = rms(x)
    error = rms(rounded - x)
    return {
        "float32_delta_rms": signal,
        "rounding_delta_error_rms": error,
        "relative_rms_error": error / signal if signal > threshold else None,
        "nonzero_float32_values": n,
        "nonzero_erased_fraction": float(np.mean(rounded[nonzero] == 0)) if n else None,
        "sign_reversal_fraction": float(np.mean(rounded[nonzero] * x[nonzero] < 0)) if n else None,
    }


def amp_probe(curves: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict:
    """Observe the actual installed PyTorch/CUDA dtype, without training."""
    import torch
    sys.path.insert(0, str(ROOT))
    from src.models.n1_history_query.model import CycleEncoder
    if not torch.cuda.is_available():
        return {"status": "NO_CUDA", "forecasting_claim": False}
    torch.manual_seed(2024)
    model = CycleEncoder(4, 3, 128).cuda().eval()
    normalized = (curves.astype(np.float32) - mean[None, :, None]) / std[None, :, None]
    inputs = torch.from_numpy(normalized[None]).cuda()
    physical = torch.zeros((1, 100, 3), device="cuda")
    dtypes = {}
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Linear, torch.nn.LayerNorm)):
            hooks.append(module.register_forward_hook(
                lambda _m, _i, output, name=name: dtypes.update({name: str(output.dtype)})))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        encoded = model(inputs, physical)
    for hook in hooks:
        hook.remove()
    output = {"status": "PASS", "torch_version": torch.__version__,
              "cuda_version": torch.version.cuda, "input_dtype": str(inputs.dtype),
              "observed_output_dtypes": dtypes, "final_cycle_token_dtype": str(encoded.dtype),
              "first_convolution_uses_float16_output": dtypes.get("curve.0") == "torch.float16",
              "limitation": "Random cycle encoder dtype observation, not a selected forecasting model or proof of prediction error."}
    del model, inputs, physical, encoded
    torch.cuda.empty_cache()
    return output


def main() -> None:
    started = time.time()
    lock = json.loads(LOCK_PATH.read_text())
    loader_path = ROOT / lock["loader"]
    sys.path.insert(0, str(loader_path.parents[1]))
    from data_provider.data_loader_soh_optimized import Dataset_SOH_Forecasting
    adapter = Dataset_SOH_Forecasting.__new__(Dataset_SOH_Forecasting)
    adapter.args = SimpleNamespace(model="BatteryMFormer")
    adapter.seq_len, adapter.early_cycle_threshold = 1, 100
    adapter.charge_discharge_len = 300
    adapter.input_mode, adapter.use_capacity_resample = "current_voltage", True
    adapter.alignment_check = False
    adapter.ZN_coin_charge_first_file_names = []
    adapter.need_keys = ["current_in_A", "voltage_in_V", "charge_capacity_in_Ah",
                         "discharge_capacity_in_Ah", "time_in_s"]
    fold = lock["development_task"]["outer_fold"]
    inner = lock["development_task"]["inner_holdout"]
    corpus = ROOT / "cache/fold_corpora" / f"{fold}.npz"
    with np.load(corpus, allow_pickle=False) as z:
        names = z["file_name"].astype(str)
        domains = z["canonical_dataset_id"].astype(str)
        roles = z["split"].astype(str)
        train = np.flatnonzero((roles == "train") & (domains != inner) & (domains != fold))
        curves = z["cycle_curve_data"]
        curve_mean = curves[train].astype(np.float32).mean(axis=(0, 1, 3))
        curve_std = curves[train].astype(np.float32).std(axis=(0, 1, 3))
        curve_std[curve_std < 1e-6] = 1.0
    selected = []
    for domain in sorted(set(domains[train])):
        domain_ids = sorted(train[domains[train] == domain], key=lambda i: names[i])
        for rank in sorted(set([0, len(domain_ids) // 2, len(domain_ids) - 1])):
            selected.append(int(domain_ids[rank]))
    if len(selected) != lock["expected_batteries"]:
        raise RuntimeError(f"Unexpected sample size: {len(selected)}")
    if any(roles[i] != "train" or domains[i] in (fold, inner) for i in selected):
        raise RuntimeError("non-source-train sample survived")
    operating_manifest = ROOT / "results/li_prefix_operating_features/MANIFEST.json"
    identity = {r["file_name"]: r for r in json.loads(operating_manifest.read_text())["raw_identity"]}
    OUT.mkdir(parents=True, exist_ok=True)
    selection = [{"file_name": names[i], "domain": domains[i], "role": roles[i],
                  "raw_path": identity[names[i]]["raw_path"]} for i in selected]
    write_json(OUT / "SELECTED_SOURCE_TRAIN.json", selection)
    rows, reconstruction, identity_rows = [], [], []
    threshold = float(lock["nonzero_threshold"])
    for number, i in enumerate(selected, start=1):
        name, domain = names[i], domains[i]
        path = Path(identity[name]["raw_path"])
        stat = path.stat()
        if stat.st_size != identity[name]["raw_size_bytes"] or stat.st_mtime_ns != identity[name]["raw_mtime_ns"]:
            raise RuntimeError(f"Raw file identity changed: {name}")
        raw_sha = digest(path)
        with path.open("rb") as f:
            raw = pickle.load(f)
        prefix = raw["cycle_data"][:100]
        if len(prefix) != 100:
            raise RuntimeError(f"Incomplete prefix: {name}")
        nominal = float(raw["nominal_capacity_in_Ah"])
        start_soc, end_soc = map(float, raw["SOC_interval"])
        # The sentinel is never indexed. The loader uses k < len(cycle_data),
        # although it accesses cycle_data[k-1]. This avoids giving it cycle101.
        reconstructed, _, _ = adapter._prepare_charge_discharge_curves(
            name, list(prefix) + [None], nominal, start_soc, end_soc)
        reconstructed = np.asarray(reconstructed[:, :3], dtype=np.float32)
        if reconstructed.shape != (100, 3, 300) or not np.isfinite(reconstructed).all():
            raise RuntimeError(f"Invalid reconstruction: {name}")
        rounded = reconstructed.astype(np.float16).astype(np.float32)
        canonical = curves[i, :, :3].astype(np.float32)
        match = float(np.mean(rounded == canonical))
        reconstruction.append({"file_name": name, "domain": domain, "exact_fraction": match,
                               "canonical_rms_difference": rms(rounded - canonical),
                               "canonical_max_absolute_difference": float(np.max(np.abs(rounded - canonical))),
                               "gate_passes": match >= 0.999})
        identity_rows.append({"file_name": name, "domain": domain, "path": str(path),
                              "size_bytes": stat.st_size, "sha256": raw_sha})
        for channel, label in enumerate(("voltage", "current", "capacity")):
            x, q = reconstructed[:, channel].astype(np.float64), rounded[:, channel].astype(np.float64)
            rounding_rms = rms(q - x)
            for lag in (1, 5, 20):
                rows.append({"file_name": name, "domain": domain, "channel": label,
                             "comparison": f"lag{lag}", "absolute_rounding_rms": rounding_rms,
                             **compare_delta(x[lag:] - x[:-lag], q[lag:] - q[:-lag], threshold)})
            rows.append({"file_name": name, "domain": domain, "channel": label,
                         "comparison": "cycle100_minus_cycle10", "absolute_rounding_rms": rounding_rms,
                         **compare_delta(x[99] - x[9], q[99] - q[9], threshold)})
        del raw, prefix, reconstructed, rounded, canonical
        print(json.dumps({"stage": "N20", "completed": number, "expected": len(selected),
                          "file_name": name, "canonical_exact_fraction": match}), flush=True)
    write_csv(OUT / "per_battery_channel_precision.csv", rows)
    write_json(OUT / "RAW_CONTENT_IDENTITY.json", identity_rows)
    write_json(OUT / "RECONSTRUCTION_AUDIT.json", reconstruction)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["domain"], row["channel"], row["comparison"])].append(row)
    domain_rows = []
    for (domain, channel, comparison), values in sorted(grouped.items()):
        numeric = [r["relative_rms_error"] for r in values if r["relative_rms_error"] is not None]
        erased = [r["nonzero_erased_fraction"] for r in values if r["nonzero_erased_fraction"] is not None]
        domain_rows.append({"domain": domain, "channel": channel, "comparison": comparison,
                            "battery_count": len(values), "median_relative_rms_error": float(np.median(numeric)) if numeric else None,
                            "median_nonzero_erased_fraction": float(np.median(erased)) if erased else None})
    write_csv(OUT / "per_domain_channel_precision.csv", domain_rows)
    amp = amp_probe(curves[selected[0]], curve_mean, curve_std)
    write_json(OUT / "AMP_DTYPE_AUDIT.json", amp)
    reconstruction_pass = all(r["gate_passes"] for r in reconstruction)
    gate = lock["numerical_followup_gate"]
    voltage = [r for r in rows if r["channel"] == "voltage" and r["comparison"] == "lag1"]
    limit = gate["voltage_lag1_relative_rms_error_min"]
    fraction = float(np.mean([r["relative_rms_error"] is not None and r["relative_rms_error"] >= limit for r in voltage]))
    n_domains = sum(r["median_relative_rms_error"] is not None and r["median_relative_rms_error"] >= limit
                    for r in domain_rows if r["channel"] == "voltage" and r["comparison"] == "lag1")
    qualifies = fraction >= gate["battery_fraction_above_threshold_min"] and n_domains >= gate["source_domains_with_median_above_threshold_min"]
    decision = "REPAIR_RAW_TO_CANONICAL_PROVENANCE_FIRST" if not reconstruction_pass else (
        "PERMIT_ONE_MATCHED_PRECISION_SCREEN" if qualifies else "STOP_PRECISION_SPECIFIC_DEVELOPMENT")
    write_json(OUT / "AUDIT.json", {"status": "PASS", "protocol": lock["protocol"],
               "script_sha256": digest(Path(__file__)), "lock_sha256": digest(LOCK_PATH),
               "loader_sha256": digest(loader_path), "corpus_sha256": digest(corpus),
               "operating_manifest_sha256": digest(operating_manifest),
               "source_train_id_sha256": hashlib.sha256("\n".join(names[train]).encode()).hexdigest(),
               "battery_count": len(selected), "domain_count": len(set(domains[selected])),
               "future_labels_accessed": False, "source_validation_accessed": False,
               "outer_target_used": False, "inner_holdout_used": False,
               "reconstruction_gate_passes": reconstruction_pass,
               "voltage_lag1_fraction_above_locked_threshold": fraction,
               "voltage_lag1_domains_above_locked_threshold": int(n_domains),
               "numerical_followup_gate_passes": bool(qualifies), "decision": decision,
               "forecasting_gain_established": False, "novel_architecture_established": False,
               "elapsed_seconds": time.time() - started})
    write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "audited_batteries": len(selected),
               "decision": decision, "trained_models": 0, "raw_arrays_saved": False})
    print(json.dumps({"stage": "N20_COMPLETE", "decision": decision, "reconstruction_passes": reconstruction_pass,
                      "voltage_lag1_domains": int(n_domains), "voltage_lag1_fraction": fraction}), flush=True)


if __name__ == "__main__":
    main()
