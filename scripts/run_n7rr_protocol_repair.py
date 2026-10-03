"""N7RR: reuse fixed-epoch N7 MCRM; reproduce A1; restart with N4R.

No pretraining or pretraining validation takes place in this runner. Stage 2
reproduces N7's train_direct and saves its validation-selected full state.
Stage 3 loads that file strictly and calls the same N4R train_cell as B0.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import n4r_common as n4r
import run_n7_pretraining_audit as n7

SEED = n7.SEED
FOLDS = n7.FOLDS
OUT = ROOT / "results/n7rr"
ENCODER_PREFIXES = ("cycle_encoder.", "position", "history_blocks.", "history_norm.")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    import csv
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path):
    return str(path.relative_to(ROOT)).replace("\\", "/")


def digest_ids(ids):
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def state_hash(state):
    return n4r.state_hash(state)


def expected_train_orders(data, indices, epochs=40):
    # An independent generator reproduces DataLoader's base-seed consumption
    # and RandomSampler order without advancing any training RNG.
    loader = DataLoader(list(range(len(indices))), batch_size=32, shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(SEED))
    rows = []
    for epoch in range(1, epochs + 1):
        order = [int(value) for batch in loader for value in batch.tolist()]
        ids = [str(data["file_name"][indices[index]]) for index in order]
        rows.append({"epoch": epoch, "battery_count": len(ids), "battery_order_sha256": digest_ids(ids)})
    return rows


def encoder_sources(folds):
    sources = {}
    for fold in folds:
        path = ROOT / f"results/n7/pretraining/MCRM/{fold}/encoder_state.pt"
        manifest_path = path.parent / "run_manifest.json"
        manifest = read(manifest_path)
        if not (manifest["status"] == "COMPLETE" and manifest["epochs"] == 12
                and manifest["source_split"] == "source_train_only"
                and manifest["seed"] == SEED and not manifest["outer_test_accessed"]
                and not manifest["target_labels_used"] and "selection" not in manifest):
            raise RuntimeError(f"invalid locked N7 encoder provenance: {fold}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state_hash(state) != manifest["encoder_state_hash"]:
            raise RuntimeError(f"N7 encoder hash mismatch: {fold}")
        history = read_csv(path.parent / "training_history.csv")
        if [int(row["epoch"]) for row in history] != list(range(1, 13)):
            raise RuntimeError(f"not fixed 12-epoch N7 pretraining: {fold}")
        sources[fold] = {"path": rel(path), "file_sha256": sha(path),
                         "state_sha256": state_hash(state), "manifest_sha256": sha(manifest_path),
                         "pretrain_epochs": 12, "pretrain_validation_selection": False}
    return sources


def supervised_ft(fold, encoder, loaders, device):
    """Same RNG position, model initialization, loader and loop as N7 A1."""
    _, data, _, train_idx, val_idx, stats, _, _, _ = loaders
    n7.set_seed(SEED)
    model = n7.build_base(device)
    direct_hash = n7.tensor_hash(model, ("direct_head.",))
    model.load_state_dict(encoder, strict=False)
    actual_encoder = {k: v for k, v in model.state_dict().items() if k.startswith(ENCODER_PREFIXES)}
    if state_hash(actual_encoder) != state_hash(encoder):
        raise RuntimeError("encoder transfer was not exact")
    train_ds = n7.n1a.AttributionDataset(data, train_idx, stats, n7.INPUT_VARIANT)
    val_ds = n7.n1a.AttributionDataset(data, val_idx, stats, n7.INPUT_VARIANT)
    train_loader = DataLoader(train_ds, batch_size=n7.n6.BATCH_SIZE, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(val_ds, batch_size=n7.n6.BATCH_SIZE, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n7.n6.LR, weight_decay=n7.n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_metric, best_epoch, stale, best_state = math.inf, -1, 0, None
    histories, order_rows = [], []
    root = OUT / "supervised_ft" / fold
    started = time.time()
    initial = {"full_model_state_sha256": n7.tensor_hash(model),
               "encoder_state_sha256": state_hash(actual_encoder),
               "direct_head_sha256": direct_hash, "new_optimizer_state_entries": len(optimizer.state)}
    for epoch in range(1, int(n7.n6.DIRECT_CONFIG["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        ids = []
        for raw in train_loader:
            ids.extend(str(value) for value in raw["battery_id"])
            batch = n7.n6.batch_to_device(raw, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n7.n1a.query_targets(batch["target"], batch["target_mask"],
                                                      torch.from_numpy(n7.QUERY_INDICES).long().to(device))
                loss = n7.n6.masked_loss(output.trajectory_queries, target_q, mask_q)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n7.n6.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.detach().cpu())
        _, val_metric, _ = n7.n6.evaluate(model, val_loader, device, collect=False)
        current = float(val_metric["dataset_macro_mape_percent"])
        histories.append({"epoch": epoch, "train_loss": train_loss / max(len(train_loader), 1), **val_metric})
        order_rows.append({"epoch": epoch, "battery_count": len(ids), "battery_order_sha256": digest_ids(ids)})
        print(json.dumps({"stage": "N7RR_supervised_ft", "fold": fold, "epoch": epoch, "val_mape": current}), flush=True)
        if current < best_metric:
            best_metric, best_epoch, stale = current, epoch, 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(n7.n6.DIRECT_CONFIG["patience"]):
                break
    if best_state is None:
        raise RuntimeError("no selected stage-2 state")
    model.load_state_dict(best_state, strict=True)
    val_rows, metric, packed = n7.n6.evaluate(model, val_loader, device, collect=True)
    n7.write_csv(root / "training_history.csv", histories)
    n7.write_csv(root / "validation_per_battery.csv", val_rows)
    n7.write_json(root / "validation_metrics.json", metric)
    n7.n1a.save_horizon_and_trajectory(root, val_rows, packed)
    n7.write_csv(root / "train_order.csv", order_rows)
    checkpoint = root / "best_model.pt"
    torch.save(best_state, checkpoint)
    manifest = {"status": "COMPLETE", "fold": fold, "seed": SEED, "stage": "supervised_ft",
                "best_epoch": best_epoch, "epochs_ran": len(histories), "initialization": initial,
                "selected_checkpoint_path": rel(checkpoint), "selected_checkpoint_file_sha256": sha(checkpoint),
                "selected_full_model_state_sha256": state_hash(best_state),
                "validation_selection": "supervised source-validation dataset-macro MAPE",
                "outer_test_accessed": False, "wall_time_seconds": time.time() - started}
    n7.write_json(root / "run_manifest.json", manifest)
    reference = ROOT / f"results/n7/finetune/MCRM_PRETRAINED/{fold}"
    old_history = read_csv(reference / "training_history.csv")
    old_manifest = read(reference / "run_manifest.json")
    max_diff = max(abs(float(a[key]) - float(b[key])) for a, b in zip(histories, old_history)
                   for key in ("train_loss", "dataset_macro_mape_percent"))
    replay = {"fold": fold, "epochs_equal": len(histories) == len(old_history),
              "best_epoch_equal": best_epoch == old_manifest["best_epoch"],
              "direct_head_equal": direct_hash == old_manifest["direct_head_random_hash_before_load"],
              "max_epoch_loss_or_mape_abs_difference": max_diff,
              "old_mape_percent": read(reference / "validation_metrics.json")["dataset_macro_mape_percent"],
              "new_mape_percent": metric["dataset_macro_mape_percent"]}
    replay["pass"] = replay["epochs_equal"] and replay["best_epoch_equal"] and replay["direct_head_equal"] and max_diff <= 1e-8
    n7.write_json(root / "N7_REPLAY_AUDIT.json", replay)
    if not replay["pass"]:
        raise RuntimeError(f"stage 2 did not reproduce exact N7 A1: {replay}")
    del model
    return checkpoint, manifest, replay, order_rows, metric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=list(FOLDS))
    args = parser.parse_args()
    folds = tuple(args.folds)
    if len(set(folds)) != len(folds):
        raise RuntimeError("duplicate folds")
    if OUT.exists():
        raise RuntimeError("N7RR outputs already exist; do not overwrite formal evidence")
    sources = encoder_sources(folds)
    cfg = n4r.config()
    keys = ("learning_rate", "weight_decay", "epochs", "patience", "batch_size", "gradient_clip_norm")
    if any(cfg[key] != n7.n6.DIRECT_CONFIG[key] for key in keys):
        raise RuntimeError("N7/N4R supervised settings disagree")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    lock = {"status": "LOCKED_BEFORE_RUN", "protocol": "N7RR_FIXED_EPOCH_MCRM_PROTOCOL_REPAIR",
            "folds": list(folds), "seed": SEED, "pretraining": "reuse exact N7 fixed epoch 12, source-train only",
            "pretrain_validation_selection": False, "supervised_selection_stage_count_per_track": 2,
            "supervised_hyperparameters": {key: cfg[key] for key in keys}, "optimizer": "new AdamW per supervised stage",
            "restart_trainer": "n4r_common.train_cell", "input_variant": n7.INPUT_VARIANT,
            "backbone": "GlobalConv + four-layer Transformer", "decoder": "unchanged direct SOH trajectory",
            "encoder_sources": sources, "parent_commit": parent, "outer_test_accessed": False,
            "multi_seed": False, "replay_tolerance": 1e-8, "python": platform.python_version(),
            "torch": torch.__version__, "device": str(device),
            "runner_sha256": sha(Path(__file__)), "n7_runner_sha256": sha(Path(n7.__file__)),
            "n4r_common_sha256": sha(Path(n4r.__file__)),
            "restart_train_function_sha256": hashlib.sha256(inspect.getsource(n4r.train_cell).encode()).hexdigest()}
    n7.write_json(ROOT / "configs/N7RR_PROTOCOL_LOCK.json", lock)
    audits, replay_rows, rows = [], [], []
    for fold in folds:
        loaders = n4r.make_loaders(fold)
        expected_orders = expected_train_orders(loaders[1], loaders[3])
        expected_by_epoch = {row["epoch"]: row for row in expected_orders}
        n7.write_csv(OUT / "loader_contract" / fold / "expected_train_order.csv", expected_orders)
        encoder = torch.load(ROOT / sources[fold]["path"], map_location="cpu", weights_only=True)
        checkpoint, stage2_manifest, replay, stage2_orders, stage2_metric = supervised_ft(fold, encoder, loaders, device)
        replay_rows.append(replay)
        selected = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = n4r.new_model("N4-R0_MEAN", cfg, device, base_seed=n4r.SIDE_MODULE_SEED)
        model.core.load_state_dict(selected, strict=True)
        init_hash = state_hash(n4r.full_core_state(model))
        bitwise_equal = all(torch.equal(value, model.core.state_dict()[key].detach().cpu()) for key, value in selected.items())
        if not bitwise_equal or init_hash != stage2_manifest["selected_full_model_state_sha256"]:
            raise RuntimeError("restart init differs from persisted selected stage-2 full state")
        # train_cell resets the loader generator and global RNG after model
        # construction, exactly as N4R B0, then creates a new empty AdamW.
        result, packed, restart_manifest, final_state = n4r.train_cell(
            model, fold, "N7RR_B1_MCRM_RESTART", OUT / "restart_ft", loaders, device, cfg,
            train_only_adapter=False, trace_protocol=True, save_checkpoint=True)
        restart_root = ROOT / result["run_root"]
        trace = read(restart_root / "protocol_trace.json")
        stage3_orders = trace["epoch_orders"]
        order_matches = all(row == expected_by_epoch[row["epoch"]] for row in stage2_orders + stage3_orders)
        b0_root = ROOT / f"results/n4r_checkpoint_start/N4R-C1_H0_RESTART_FT/{fold}/seed{SEED}"
        b0 = read(b0_root / "run_manifest.json")
        hyper_matches = all(b0["hyperparameters"][key] == cfg[key] for key in keys)
        identity = {"fold": fold, "status": "PASS", "encoder_source": sources[fold],
                    "stage2_selected_checkpoint_path": rel(checkpoint),
                    "stage2_selected_checkpoint_file_sha256": sha(checkpoint),
                    "stage2_selected_full_state_sha256": stage2_manifest["selected_full_model_state_sha256"],
                    "restart_initialization_full_state_sha256": init_hash,
                    "restart_trainer_observed_initial_full_state_sha256": trace["initial_full_core_state_hash"],
                    "restart_initialization_bitwise_equal": bitwise_equal,
                    "restart_new_adamw_empty": trace["new_optimizer_state_entries"] == 0,
                    "source_split_sha256_equal_to_b0": restart_manifest["split_sha256"] == b0["split_sha256"],
                    "source_corpus_sha256_equal_to_b0": restart_manifest["corpus_sha256"] == b0["corpus_sha256"],
                    "hyperparameters_equal_to_b0": hyper_matches,
                    "train_rng_seed_equal_to_b0": restart_manifest["initial_train_rng_seed"] == b0["initial_train_rng_seed"],
                    "loader_generator_seed_equal_to_b0": restart_manifest["loader_generator_seed"] == b0["loader_generator_seed"],
                    "every_epoch_order_matches_locked_b0_recipe": order_matches,
                    "order_evidence": "B1 actual batch IDs checked against independent B0 DataLoader recipe replay; historic B0 order logs unavailable",
                    "N7_A1_stage2_replay_pass": replay["pass"], "pretrain_validation_selection": False,
                    "supervised_selection_stages": 2, "outer_test_accessed": False}
        checks = [bitwise_equal, trace["initial_full_core_state_hash"] == init_hash,
                  identity["restart_new_adamw_empty"], identity["source_split_sha256_equal_to_b0"],
                  identity["source_corpus_sha256_equal_to_b0"], hyper_matches, order_matches,
                  identity["train_rng_seed_equal_to_b0"], identity["loader_generator_seed_equal_to_b0"], replay["pass"]]
        identity["status"] = "PASS" if all(checks) else "FAIL"
        n7.write_json(restart_root / "INITIALIZATION_IDENTITY_AUDIT.json", identity)
        if identity["status"] != "PASS":
            raise RuntimeError(f"restart identity/protocol audit failed: {fold}")
        audits.append(identity)
        restart_manifest.update({"stage2_selected_checkpoint_path": rel(checkpoint),
                                 "restart_initialization_full_state_sha256": init_hash,
                                 "selected_checkpoint_path": rel(restart_root / "best_model.pt"),
                                 "selected_checkpoint_file_sha256": sha(restart_root / "best_model.pt"),
                                 "selected_full_model_state_sha256": state_hash(final_state)})
        n7.write_json(restart_root / "run_manifest.json", restart_manifest)
        rows.append({"stage": "A1_REPRODUCED", "fold": fold, "seed": SEED, **stage2_metric})
        rows.append({"stage": "B1_FIXED12_MCRM_RESTART", "fold": fold, "seed": SEED,
                     **read(restart_root / "validation_metrics.json")})
        rows.append({"stage": "B0_EXISTING_RANDOM_RESTART", "fold": fold, "seed": SEED,
                     **read(b0_root / "validation_metrics.json")})
        n7.write_csv(OUT / "per_fold.csv", rows)
        del model, packed, selected, encoder, final_state, loaders
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = [{"stage": stage, "fold_count": len(folds), "mean_mape_percent": float(np.mean(
                [row["dataset_macro_mape_percent"] for row in rows if row["stage"] == stage]))}
               for stage in ("A1_REPRODUCED", "B0_EXISTING_RANDOM_RESTART", "B1_FIXED12_MCRM_RESTART")]
    n7.write_csv(OUT / "comparison_summary.csv", summary)
    n7.write_json(ROOT / "audit/N7RR_PROTOCOL_AUDIT.json", {"status": "PASS", "folds": audits,
                  "pretrain_source_validation_selection_count": 0, "supervised_source_validation_selection_stages_per_track": 2,
                  "outer_test_accessed": False, "N7R_evidence_status": "CONFOUNDED_NOT_MATCHED"})
    n7.write_json(ROOT / "audit/N7RR_N7_REPLAY_AUDIT.json", {"status": "PASS", "folds": replay_rows})
    by_stage = {row["stage"]: row["mean_mape_percent"] for row in summary}
    b0, b1 = by_stage["B0_EXISTING_RANDOM_RESTART"], by_stage["B1_FIXED12_MCRM_RESTART"]
    better = sum(next(row["dataset_macro_mape_percent"] for row in rows if row["fold"] == fold and row["stage"] == "B1_FIXED12_MCRM_RESTART")
                 < next(row["dataset_macro_mape_percent"] for row in rows if row["fold"] == fold and row["stage"] == "B0_EXISTING_RANDOM_RESTART") for fold in folds)
    completion = {"execution_status": "COMPLETE", "status": "N7RR_POSITIVE_MEAN_SINGLE_SEED" if b1 < b0 else "N7RR_NO_POSITIVE_MEAN_SINGLE_SEED",
                  "folds": list(folds), "seed": SEED, "b0_mean_mape_percent": b0, "b1_mean_mape_percent": b1,
                  "relative_mape_reduction": 1 - b1 / b0, "better_fold_count": better, "protocol_audit": "PASS",
                  "N7R_superseded_for_matched_inference": True, "outer_test_accessed": False, "multi_seed": False}
    if folds != tuple(FOLDS):
        completion["execution_status"] = "PARTIAL_FOLDS"
    n7.write_json(ROOT / "results/N7RR_COMPLETION.json", completion)
    report = ["# N7RR fixed-epoch MCRM protocol repair", "", "## Protocol", "",
              "Reuse the exact N7 MCRM encoder: source-train only, fixed final epoch 12, zero pretraining validation selection.",
              "Stage 2 reproduces N7 A1 including initialization and every epoch's loss/MAPE, then saves its source-validation-selected full state.",
              "Stage 3 strictly reloads that file into N4-R0_MEAN and calls n4r_common.train_cell, the B0 restart trainer: new AdamW, LR 3e-4, weight decay 1e-4, 40 epoch cap, patience 10, batch size 32, clip 1.0.",
              "B0 and B1 each have two supervised checkpoint-selection stages. Pretraining adds compute, so only supervised optimization budgets are matched.",
              "", "## Results", "", "| Fold | A1 replay MAPE (%) | B0 MAPE (%) | B1 MAPE (%) | B1 relative reduction |", "|---|---:|---:|---:|---:|"]
    for fold in folds:
        vals = {row["stage"]: row["dataset_macro_mape_percent"] for row in rows if row["fold"] == fold}
        report.append(f"| {fold} | {vals['A1_REPRODUCED']:.6f} | {vals['B0_EXISTING_RANDOM_RESTART']:.6f} | {vals['B1_FIXED12_MCRM_RESTART']:.6f} | {1-vals['B1_FIXED12_MCRM_RESTART']/vals['B0_EXISTING_RANDOM_RESTART']:+.4%} |")
    report += ["", f"Mean B0: {b0:.6f}%; B1: {b1:.6f}%; relative reduction: {1-b1/b0:+.4%}; positive folds: {better}/{len(folds)}.",
               "", "## Evidence and limits", "",
               "Runner: scripts/run_n7rr_protocol_repair.py. Stage-2 selected checkpoints and SHA-256, restart loaded full-state SHA-256, bitwise equality, empty new optimizer, and actual per-epoch train-order hashes are persisted.",
               "Actual B1 order hashes equal the independently replayed B0 DataLoader recipe. Historical B0 did not save per-epoch order traces; no claim of archived-log comparison is made.",
               "N7R was confounded by extra pretraining validation selection and is superseded for matched inference. Its original results are retained for historical audit.",
               "Advantages: exact fixed-epoch encoder and A1 replay; one shared restart implementation; checkpoint handoff is proven from disk.",
               "Risks: single seed, development-fold validation reuse, no outer test, and additional pretraining compute. Do not infer statistical significance or universal gains.",
               "", "## Reproduction", "", "From the repository root, provide the external canonical corpus at data/paper_canonical_data_v1/corpus.npz; then run:",
               "", "```powershell", "D:\\Anaconda\\envs\\tslib\\python.exe scripts/run_n7rr_protocol_repair.py", "```", "",
               f"Parent commit: `{parent}`. Exact N7 encoder sources are recorded in configs/N7RR_PROTOCOL_LOCK.json."]
    (ROOT / "report/N7RR_MAIN_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(completion, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
