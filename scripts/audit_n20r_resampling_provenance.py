"""Forensic comparison of two existing resamplers, with no forecast labels."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import audit_n20_prefix_precision as util

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/n20r_resampling_provenance"
LOCK_PATH = ROOT / "configs/N20R_RESAMPLING_PROVENANCE_LOCK.json"


def main() -> None:
    lock = json.loads(LOCK_PATH.read_text())
    prior = ROOT / "results/n20_prefix_precision"
    source_records = {r["file_name"]: r for r in json.loads((prior / "SELECTED_SOURCE_TRAIN.json").read_text())}
    identities = {r["file_name"]: r for r in json.loads((prior / "RAW_CONTENT_IDENTITY.json").read_text())}
    loader = ROOT / "baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py"
    sys.path.insert(0, str(loader.parents[1]))
    from data_provider.data_loader_soh_optimized import Dataset_SOH_Forecasting
    adapters, keys = {}, {}
    for mode, model in (("SOC", "BatteryMFormer"), ("CAPACITY", "CPTransformer")):
        a = Dataset_SOH_Forecasting.__new__(Dataset_SOH_Forecasting)
        a.args = SimpleNamespace(model=model, seed=2021)
        a.dataset_name, a.flag, a.input_mode = "Li_ion", "train", "current_voltage"
        a.seq_len, a.early_cycle_threshold, a.charge_discharge_len = 1, 100, 300
        a.max_trajectory_len, a.use_capacity_resample, a.alignment_check = 5000, True, True
        a.need_keys = ["current_in_A", "voltage_in_V", "charge_capacity_in_Ah", "discharge_capacity_in_Ah", "time_in_s"]
        a.ZN_coin_charge_first_file_names = []
        keys[mode] = a._get_cache_key()
        a.alignment_check = False
        adapters[mode] = a
    corpus_path = ROOT / "cache/fold_corpora/HUST.npz"
    with np.load(corpus_path, allow_pickle=False) as z:
        names = z["file_name"].astype(str)
        data = z["cycle_curve_data"]
        nominal = z["nominal_capacity"]
        roles = z["split"].astype(str)
    lookup = {name: i for i, name in enumerate(names)}
    rows, batteries = [], []
    OUT.mkdir(parents=True, exist_ok=True)
    for name in lock["batteries"]:
        r = source_records[name]
        if r["role"] != "train" or roles[lookup[name]] != "train":
            raise RuntimeError(f"Not source-train: {name}")
        path = Path(r["raw_path"])
        if util.digest(path) != identities[name]["sha256"]:
            raise RuntimeError(f"Raw content changed: {name}")
        with path.open("rb") as f:
            raw = pickle.load(f)
        prefix = raw["cycle_data"][:100]
        start, end = map(float, raw["SOC_interval"])
        raw_nominal = float(raw["nominal_capacity_in_Ah"])
        canon = data[lookup[name], :, :3].astype(np.float32)
        scores = {}
        for mode, adapter in adapters.items():
            x, _, _ = adapter._prepare_charge_discharge_curves(name, list(prefix) + [None], raw_nominal, start, end)
            x = np.asarray(x[:, :3], dtype=np.float32).astype(np.float16).astype(np.float32)
            if x.shape != canon.shape or not np.isfinite(x).all():
                raise RuntimeError(f"Invalid reconstruction: {name}/{mode}")
            scores[mode] = {"exact_fraction": float(np.mean(x == canon)),
                            "rms_difference": util.rms(x - canon),
                            "max_absolute_difference": float(np.max(np.abs(x - canon)))}
            for j, channel in enumerate(("voltage", "current", "capacity")):
                for phase, sl in (("charge", slice(0, 150)), ("discharge", slice(150, 300))):
                    delta = x[:, j, sl] - canon[:, j, sl]
                    rows.append({"file_name": name, "domain": r["domain"], "mode": mode, "channel": channel,
                                 "phase": phase, "exact_fraction": float(np.mean(delta == 0)),
                                 "rms_difference": util.rms(delta), "max_absolute_difference": float(np.max(np.abs(delta))),
                                 "affected_cycles": int(np.any(delta != 0, axis=1).sum())})
            del x
        batteries.append({"file_name": name, "domain": r["domain"], "raw_nominal_capacity": raw_nominal,
                          "canonical_nominal_capacity": float(nominal[lookup[name]]), "modes": scores})
        del raw, prefix, canon
        print(json.dumps({"stage": "N20R", "file_name": name, "modes": scores}), flush=True)
    util.write_csv(OUT / "channel_phase_mismatches.csv", rows)
    util.write_json(OUT / "BATTERY_RECONSTRUCTION.json", batteries)
    capacity_pass = all(r["modes"]["CAPACITY"]["exact_fraction"] >= 0.999 for r in batteries)
    soc_pass = all(r["modes"]["SOC"]["exact_fraction"] >= 0.999 for r in batteries)
    collision = keys["SOC"] == keys["CAPACITY"]
    decision = "CAPACITY_BRANCH_EXPLAINS_SAMPLED_CACHE_WITH_KEY_COLLISION" if capacity_pass and not soc_pass and collision else "NO_UNIQUE_RESAMPLING_PROVENANCE_ESTABLISHED"
    summary = {"status": "COMPLETE", "protocol": lock["protocol"], "decision": decision,
               "script_sha256": util.digest(Path(__file__)), "lock_sha256": util.digest(LOCK_PATH),
               "loader_sha256": util.digest(loader), "corpus_sha256": util.digest(corpus_path),
               "prior_raw_identity_sha256": util.digest(prior / "RAW_CONTENT_IDENTITY.json"),
               "cache_keys": keys, "cache_key_collision": collision,
               "sampled_batteries": len(batteries), "capacity_branch_passes_all": capacity_pass,
               "soc_branch_passes_all": soc_pass, "future_labels_accessed": False,
               "trained_models": 0, "canonical_corpus_changed": False,
               "scope_limit": "Six selected source-train cases; not full-corpus proof or forecasting evidence.",
               "n20_failed_numerical_gate_unchanged": True}
    util.write_json(OUT / "AUDIT.json", summary)
    util.write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "audited_batteries": len(batteries), "decision": decision})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
