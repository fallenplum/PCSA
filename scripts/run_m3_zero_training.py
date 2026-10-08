"""Zero-training replay of audited selected M2 checkpoints, source-only.

Stores all 128 prediction/base/correction queries for exact linear trajectory
reconstruction, dense startup probes, and full-window numerical summaries.
No optimizer, backward pass, checkpoint selection or model mutation exists.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CC = ROOT / "cache/m0_toolchain/cc"
if CC.exists(): os.environ.setdefault("CC", str(CC))
import numpy as np
import torch
from torch.utils.data import DataLoader
import m2_common as m2
from m0_common import read_json, write_json, write_csv, sha, ids_hash, module_hash
from m3_diagnostics import diagnostic_row, trend_numpy, trend_group, GRID, WINDOWS
from src.models.m2_trend_horizon import M2Model
from src.models.m0_anchored_mamba2.model import M0Output
from run_m0_anchored_mamba2 import environment

LOCK = ROOT / "configs/M3_ZERO_TRAINING_DIAGNOSTIC_LOCK.json"
OUT = ROOT / "results/m3_zero_training"
SOURCES = ("scripts/m3_diagnostics.py", "scripts/run_m3_zero_training.py", "scripts/audit_m3_zero_training.py",
           "tests/test_m3_diagnostics.py")


def hashes(): return {p: sha(ROOT/p) for p in SOURCES}


def verify_cell(root):
    complete = read_json(root/"COMPLETE.json"); manifest = read_json(root/"run_manifest.json")
    assert complete["status"] == manifest["status"] == "COMPLETE_ZERO_TRAINING"
    assert manifest["lock_sha256"] == sha(LOCK) and manifest["source_sha256"] == hashes()
    assert manifest["training_steps"] == manifest["selection_steps"] == 0 and not manifest["outer_test_accessed"]
    for p, h in complete["artifacts"].items(): assert sha(root/p) == h
    return manifest


def collect(fold, resume=False):
    data, train, val, stats, lineage = m2.load_fold(fold)
    assert lineage == read_json(ROOT/"audit/M2_PREFLIGHT.json")["lineage"][fold]
    prefixes = data["soh_input"]
    features = trend_numpy(prefixes)
    cuts = np.quantile(features[train, 0], [1/3, 2/3]).tolist()
    roles = np.full(len(prefixes), "source_train_held_in", dtype="U30")
    roles[val] = "source_validation_replay"
    indices = np.r_[train, val]
    assert len(np.unique(indices)) == len(prefixes)
    loader = DataLoader(m2.SourceDataset(data, indices, stats), batch_size=32, shuffle=False, num_workers=0)
    for variant in ("B0", "B1", "B2"):
        dest = OUT/fold/variant
        if (dest/"COMPLETE.json").exists() and resume:
            verify_cell(dest); print(f"REUSE_DIAGNOSTIC {fold}/{variant}", flush=True); continue
        assert not (dest/"COMPLETE.json").exists(), "Use --resume for an existing diagnostic"
        old = m2.cell_path(variant, fold, 2024)
        prior, _ = m2.verify(old)
        checkpoint = Path(prior["original_run"])/"selected_model.pt" if variant == "B0" else old/"selected_model.pt"
        checkpoint_hash = sha(checkpoint)
        m2.set_seed(2024); model = M2Model(variant, 2024).cuda()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if variant == "B0": model.base.load_state_dict(state)
        else: model.load_state_dict(state)
        model.eval()
        for p in model.parameters(): p.requires_grad_(False)
        before = module_hash(model)
        rows, probes, historical = [], [], []
        query, base_query, correction_query, battery_ids, domains, row_roles, source_indices = [], [], [], [], [], [], []
        started = time.perf_counter()
        with torch.inference_mode():
            for raw in loader:
                b = m2.batch_device(raw, "cuda")
                base = model.base(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                if model.correction is None:
                    output = base; correction = torch.zeros_like(base.trajectory_queries)
                else:
                    c = model.correction(model.correction_features(b["soh_prefix"], b["curves"].dtype).reshape(-1,5))
                    correction = c.reshape(len(raw["battery_id"]), 128)
                    output = M0Output(base.trajectory_queries + correction, base.history)
                full, full_base = model.full_trajectory(output), model.full_trajectory(base)
                assert torch.isfinite(full).all() and torch.isfinite(full_base).all()
                pred, pred_base = full.cpu().numpy(), full_base.cpu().numpy()
                target, mask, prefix = raw["target"].numpy(), raw["target_mask"].numpy(), raw["soh_prefix"].numpy()
                batch_indices = raw["source_index"].tolist()
                query.append(output.trajectory_queries.cpu().numpy()); base_query.append(base.trajectory_queries.cpu().numpy())
                correction_query.append(correction.cpu().numpy())
                for j, idx in enumerate(batch_indices):
                    battery, domain, role = raw["battery_id"][j], raw["dataset"][j], str(roles[idx])
                    common = {"fold": fold, "model": variant, "seed": 2024, "role": role,
                              "battery_id": battery, "dataset": domain, "source_index": idx,
                              "trend_recent": float(features[idx,0]), "trend_medium": float(features[idx,1]),
                              "trend_change": float(features[idx,2]), "trend_group": trend_group(features[idx,0], cuts),
                              "trend_sign": "decreasing" if features[idx,0] < 0 else "nondecreasing"}
                    rows.append({**common, **diagnostic_row(pred[j], pred_base[j], target[j], mask[j], prefix[j])})
                    valid = mask[j,GRID] & ((target[j,GRID]*.2+.8) > .01)
                    for k, cycle in enumerate(GRID):
                        if not valid[k]: continue
                        actual = float(target[j,cycle])*.2+.8
                        error_pp = (float(pred[j,cycle])-float(target[j,cycle]))*20.
                        base_error_pp = (float(pred_base[j,cycle])-float(target[j,cycle]))*20.
                        probes.append({"fold": fold, "model": variant, "role": role, "battery_id": battery,
                            "dataset": domain, "trend_group": common["trend_group"], "cycle_index": int(cycle),
                            "future_offset": int(cycle-100), "prediction_soh": float(pred[j,cycle])*.2+.8,
                            "target_soh": actual, "signed_error_soh_pp": error_pp, "head_zero_signed_error_soh_pp": base_error_pp,
                            "mape_percent": abs(error_pp)/actual, "correction_soh_pp": (float(pred[j,cycle])-float(pred_base[j,cycle]))*20.})
                    battery_ids.append(battery); domains.append(domain); row_roles.append(role); source_indices.append(idx)
                keep = [j for j, idx in enumerate(batch_indices) if roles[idx] == "source_validation_replay"]
                if keep:
                    historical.extend(m2.metric_rows(pred[keep], target[keep], mask[keep],
                        [raw["battery_id"][j] for j in keep], [raw["dataset"][j] for j in keep]))
        assert before == module_hash(model), "inference altered selected parameters"
        assert sha(checkpoint) == checkpoint_hash
        # Strict source-validation parity protects unit/index/checkpoint identity.
        saved = {r["battery_id"]: r for r in m2.csv_rows(old/"validation_per_battery.csv")}
        maximum = 0.
        for r in historical:
            for key, value in r.items():
                prior_value = saved[r["battery_id"]][key]
                if value is None: assert prior_value == ""
                elif isinstance(value,(int,float)):
                    diff = abs(float(value)-float(prior_value)); maximum=max(maximum,diff)
                    assert diff <= 1e-5, (fold,variant,key,diff)
                else: assert value == prior_value
        assert len(historical) == len(saved)
        dest.mkdir(parents=True, exist_ok=True)
        write_csv(dest/"per_battery.csv", rows)
        # Probe rows are stored compactly in NPZ, with numerical curve summaries in CSV.
        curve = []
        for role in ("source_train_held_in", "source_validation_replay"):
            rs = [r for r in probes if r["role"] == role]
            for cycle in GRID:
                at = [r for r in rs if r["cycle_index"] == cycle]
                if not at: continue
                ds = sorted({r["dataset"] for r in at})
                def dm(key): return float(np.mean([np.mean([r[key] for r in at if r["dataset"] == d]) for d in ds]))
                curve.append({"fold":fold,"model":variant,"role":role,"cycle_index":int(cycle),"future_offset":int(cycle-100),
                    "battery_support":len(at),"domain_support":len(ds), "mape_percent":dm("mape_percent"),
                    "signed_error_soh_pp":dm("signed_error_soh_pp"),
                    "head_zero_signed_error_soh_pp":dm("head_zero_signed_error_soh_pp"),
                    "correction_soh_pp":dm("correction_soh_pp"),
                    "correction_abs_mean_soh_pp":float(np.mean([abs(r["correction_soh_pp"]) for r in at])),
                    "correction_q10_soh_pp":float(np.quantile([r["correction_soh_pp"] for r in at],.1)),
                    "correction_q90_soh_pp":float(np.quantile([r["correction_soh_pp"] for r in at],.9))})
        write_csv(dest/"horizon_curve.csv",curve)
        np.savez_compressed(dest/"prediction_queries.npz", prediction_encoded=np.concatenate(query),
            base_prediction_encoded=np.concatenate(base_query), correction_encoded=np.concatenate(correction_query),
            query_positions=model.query_positions.cpu().numpy(), battery_id=np.asarray(battery_ids), dataset=np.asarray(domains),
            role=np.asarray(row_roles), source_index=np.asarray(source_indices,dtype=np.int64),
            soh_prefix=prefixes[indices].astype(np.float32), trend_features=features[indices].astype(np.float32),
            probe_cycle=np.asarray([r["cycle_index"] for r in probes],dtype=np.int16),
            probe_battery_id=np.asarray([r["battery_id"] for r in probes]),
            probe_role=np.asarray([r["role"] for r in probes]),
            probe_prediction_soh=np.asarray([r["prediction_soh"] for r in probes],dtype=np.float32),
            probe_target_soh=np.asarray([r["target_soh"] for r in probes],dtype=np.float32))
        manifest={"status":"COMPLETE_ZERO_TRAINING","fold":fold,"model":variant,"seed":2024,
            "training_steps":0,"selection_steps":0,"outer_test_accessed":False,"true_oof_available":False,
            "source_sha256":hashes(),"lock_sha256":sha(LOCK),"lineage":lineage,"trend_source_train_tertile_cuts":cuts,
            "selected_checkpoint_sha256":checkpoint_hash,"checkpoint_origin":str(checkpoint),
            "selected_model_state_before_after_sha256":before,"parent_run_manifest_sha256":sha(old/"run_manifest.json"),
            "parent_complete_sha256":sha(old/"COMPLETE.json"),"source_commit":read_json(LOCK)["parent_m2_commit"],
            "environment":environment(),"inference_wall_seconds":time.perf_counter()-started,
            "source_validation_maximum_absolute_replay_metric_difference":maximum,
            "role_counts":{r:int(np.sum(roles == r)) for r in sorted(set(roles))},
            "role_id_hashes":{r:ids_hash(data["battery_id"][roles == r]) for r in sorted(set(roles))},
            "scope":"source_only_zero_training_diagnostic","prediction_reconstruction":"linear interpolate queries using unchanged M0 interpolate_queries, indices 0..4999"}
        write_json(dest/"run_manifest.json",manifest)
        names=("per_battery.csv","horizon_curve.csv","prediction_queries.npz","run_manifest.json")
        write_json(dest/"COMPLETE.json",{"status":"COMPLETE_ZERO_TRAINING","artifacts":{p:sha(dest/p) for p in names}})
        print(f"M3_CELL_DONE {fold}/{variant} train={len(train)} val={len(val)} replay_diff={maximum:.2g}",flush=True)
        del model; torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--fold",choices=m2.FOLDS); parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(); torch.set_num_threads(4)
    config=read_json(LOCK)
    assert config["status"] == "LOCKED_BEFORE_M3_PREDICTIONS" and config["training_steps"] == config["selection_steps"] == 0
    assert {k:list(v) for k,v in WINDOWS.items()} == config["windows"]
    for fold in ([args.fold] if args.fold else m2.FOLDS): collect(fold,args.resume)


if __name__ == "__main__": main()
