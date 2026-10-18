"""Preregistered, zero-training delta mismatch on frozen retrospective R3.

Only observed processed prefixes determine donors. No new fit or tuning is
performed. The scope is legacy L prediction correspondence, not causality.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import run_n36_mechanism_attribution as run
from verify_n36_retrospective_cache import load_task_data

PROTOCOL = run.ROOT / "report/n36_mechanism_attribution/RETROSPECTIVE_PROTOCOL.md"
SALT = "N36_MISMATCH_V1|3407"


def prefix_features(soh_encoded: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if soh_encoded.ndim != 2 or soh_encoded.shape[1] != 100 or mask.shape != soh_encoded.shape:
        raise ValueError("ONLY_OBSERVED_100_SLOT_PREFIX_ALLOWED")
    result = []
    for encoded, valid in zip(soh_encoded, mask.astype(bool)):
        if not valid[99]:
            raise RuntimeError("MISSING_REGISTERED_ANCHOR")
        t = np.flatnonzero(valid).astype(np.float64)
        value = encoded[valid].astype(np.float64) * .2 + .8
        centered = t - t.mean()
        slope = float(np.sum(centered * (value - value.mean())) / np.sum(centered ** 2)) if len(t) > 1 else 0.
        result.append([float(encoded[99]) * .2 + .8, slope, float(len(t))])
    return np.asarray(result, dtype=np.float64)


def donor_map(features: np.ndarray, masks: np.ndarray, identities: list[str],
              source_mean: np.ndarray, source_scale: np.ndarray):
    standardized = (features - source_mean) / source_scale
    selected = np.full(len(features), -1, dtype=np.int64)
    distances = np.full(len(features), np.nan)
    for recipient in range(len(features)):
        choices = []
        for donor in range(len(features)):
            if donor == recipient or identities[donor] == identities[recipient]:
                continue
            if not masks[donor, :5].any() or np.any(masks[recipient] & ~masks[donor]):
                continue
            distance = float(np.linalg.norm(standardized[recipient] - standardized[donor]))
            tie = hashlib.sha256(f"{SALT}|{identities[recipient]}|{identities[donor]}".encode()).hexdigest()
            choices.append((distance, tie, donor))
        if choices:
            distance, _, donor = min(choices)
            selected[recipient], distances[recipient] = donor, distance
    return selected, distances


def subset_metrics(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray,
                   identities: list[str], domains: list[str]):
    rows, _ = run.original.metrics(prediction, target, mask, identities, domains)
    return run.original.n32.metric_summary(rows)


def diagnose() -> None:
    lock, lock_sha = run.verify_lock()
    run.source_barrier(lock, lock_sha)
    # Diagnostics wait for ALL main inner assessments, and never change them.
    for unit in lock["units"]:
        run.checked_receipt(unit, lock_sha, "inner")
    destination = run.PUBLIC / "CORRESPONDENCE_DIAGNOSTIC.json"
    if destination.exists():
        prior = json.loads(destination.read_text(encoding="utf-8"))
        if prior.get("lock_sha256") == lock_sha and prior.get("status") == "COMPLETE":
            print(json.dumps({"diagnostic": "ALREADY_COMPLETE_NO_REPEAT"}))
            return
        raise RuntimeError("EXISTING_DIAGNOSTIC_REQUIRES_REVIEW")
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("FROZEN_CUDA_INFERENCE_REQUIRES_GPU")
    device = torch.device("cuda")
    outputs = []
    for task in run.TASKS:
        data, tr, _, _, _, _, _ = load_task_data(task, phase="source")
        source_features = prefix_features(data["soh_input"][tr], data["cycle_attn_mask"][tr])
        mean = source_features.mean(axis=0)
        scale = np.maximum(source_features.std(axis=0), [1e-6, 1e-8, 1.])
        del data
        sets, _, _, _ = run.get_data(task, "inner", None)
        rows = sets["inner"].rows
        masks = np.stack([row["cycle_mask"].numpy() for row in rows]).astype(bool)
        prefix = np.stack([row["soh_prefix"].numpy() for row in rows])
        identities = [row["battery_id"] for row in rows]
        domains = [row["dataset"] for row in rows]
        features = prefix_features(prefix, masks)
        donors, distance = donor_map(features, masks, identities, mean, scale)
        recipients = np.flatnonzero(donors >= 0)
        local = run.PRIVATE / "correspondence" / run.taskname(task)
        local.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(local / "donor_map.npz", donor=donors, distance=distance,
                            battery_id=np.asarray(identities), features=features,
                            source_mean=mean, source_scale=scale, mask=masks)
        matching = {"task": task, "cohort_count": len(rows),
                    "diagnosable_count": len(recipients), "undiagnosable_count": int((donors < 0).sum()),
                    "success_fraction": float(len(recipients) / len(rows)),
                    "source_train_feature_mean": mean.tolist(), "source_train_feature_scale": scale.tolist(),
                    "donor_map_sha256": run.sha(local / "donor_map.npz")}
        if not len(recipients):
            outputs.append({**matching, "status": "NO_COMPATIBLE_DONOR"})
            continue
        mismatches = features[donors[recipients]] - features[recipients]
        matching.update({"distance_mean": float(np.mean(distance[recipients])),
                         "distance_max": float(np.max(distance[recipients])),
                         "prefix_feature_change_mean": mismatches.mean(axis=0).tolist(),
                         "prefix_feature_change_mean_absolute": np.abs(mismatches).mean(axis=0).tolist()})
        # Same donor map for both formal seeds; deltas retain donor reference.
        for seed in run.SEEDS:
            unit = next(u for u in lock["units"] if u["arm"] == "R3" and u["task"] == task and int(u["seed"]) == seed)
            model, _, _ = run.build("R3", seed, device)
            selected = run.load_checkpoint(run.private_run(unit) / "selected.pt", lock_sha)
            model.load_state_dict(selected["model"], strict=True)
            model.eval()
            deltas = []
            with torch.no_grad():
                for start in range(0, len(rows), 32):
                    batch = rows[start:start + 32]
                    curves = torch.stack([row["curves"] for row in batch]).to(device)
                    valid = torch.stack([row["cycle_mask"] for row in batch]).to(device)
                    delta, _ = model.raw_slots(curves, valid)
                    deltas.extend(delta.cpu().unbind(0))
            altered = []
            with torch.no_grad():
                for start in range(0, len(recipients), 32):
                    indices = recipients[start:start + 32]
                    curves = torch.stack([rows[i]["curves"] for i in indices]).to(device)
                    physical = torch.stack([rows[i]["physical"] for i in indices]).to(device)
                    mask = torch.stack([rows[i]["cycle_mask"] for i in indices]).to(device)
                    anchor = torch.stack([rows[i]["anchor_soh"] for i in indices]).to(device)
                    override = torch.stack([deltas[donors[i]] for i in indices]).to(device)
                    query, _ = model(curves, physical, mask, anchor, delta_override=override)
                    full = run.original.n1a.interpolate_queries(query.float(), model.query_positions.float(), 5000)
                    altered.append(full.cpu().numpy())
            changed = np.concatenate(altered)
            with np.load(run.private_run(unit) / "inner/predictions_labels_masks.npz", allow_pickle=False) as pack:
                assert pack["battery_id"].tolist() == identities
                baseline, target, mask = (pack[key][recipients] for key in ("prediction", "target", "mask"))
            selected_ids = [identities[i] for i in recipients]
            selected_domains = [domains[i] for i in recipients]
            original = subset_metrics(baseline, target, mask, selected_ids, selected_domains)
            mismatched = subset_metrics(changed, target, mask, selected_ids, selected_domains)
            private_predictions = local / f"seed{seed}_paired_predictions.npz"
            np.savez_compressed(private_predictions, original=baseline, mismatched=changed,
                                target=target, mask=mask, battery_id=np.asarray(selected_ids))
            outputs.append({**matching, "seed": seed, "status": "COMPLETE",
                            "original_same_subset": original, "mismatched_same_subset": mismatched,
                            "mismatch_minus_original_mape_pp": mismatched["dataset_macro_mape_percent"] - original["dataset_macro_mape_percent"],
                            "paired_private_prediction_sha256": run.sha(private_predictions),
                            "selected_model_state_sha256": selected["model_state_sha256"]})
            del model
            torch.cuda.empty_cache()
    run.jwrite(destination, {"status": "COMPLETE", "scope": "RETROSPECTIVE_EXISTING_L_ONLY",
                            "lock_sha256": lock_sha, "protocol_sha256": run.sha(PROTOCOL),
                            "optimizer_updates": 0, "matching_salt": SALT,
                            "results": outputs,
                            "interpretation": "Prediction correspondence only; neither retraining ablation nor physical causality. Shared legacy preprocessing risks are not assumed to cancel."})
    print(json.dumps({"diagnostic": "COMPLETE", "task_seed_results": len(outputs), "optimizer_updates": 0}))


if __name__ == "__main__":
    diagnose()
