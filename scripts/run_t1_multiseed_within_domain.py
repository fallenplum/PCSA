"""T1 multi-seed confirmation and within-domain permutation control.

Seed 2024 A0/A1 artifacts are reused from the completed T1 matched screen.
Seeds 42 and 3407 add the requested A0/A1 fits.  A2 is rerun for all three
seeds because its control is repaired from a global permutation to a separate
within-canonical-dataset derangement in each source split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as base
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6

SEEDS = (42, 2024, 3407)
FOLDS = tuple(base.FOLDS)
CELLS = ("A0_absolute", "A1_true_anchor", "A2_within_domain_permuted_anchor")
OUT = ROOT / "results/t1_multiseed_within_domain"
LOCK = ROOT / "configs/T1_MULTISEED_WITHIN_DOMAIN_LOCK.json"
PRIOR = ROOT / "results/t1_target_coordinate_matched"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stable_domain_seed(seed: int, domain: str) -> int:
    raw = hashlib.sha256(f"{seed}:{domain}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "little") % (2**32)


def within_domain_map(data: dict[str, np.ndarray], indices: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    indices = np.asarray(indices, dtype=np.int64)
    domains = data["canonical_dataset_id"][indices].astype(str)
    donors = indices.copy()
    details: dict[str, Any] = {}
    for domain in sorted(set(domains)):
        positions = np.flatnonzero(domains == domain)
        domain_indices = indices[positions]
        if len(domain_indices) >= 2:
            donor, _ = base.make_derangement(domain_indices, stable_domain_seed(seed, domain))
            donors[positions] = donor
        details[domain] = {
            "count": int(len(domain_indices)),
            "fixed_points": int(np.sum(donors[positions] == domain_indices)),
            "permutation_sha256": hashlib.sha256(donors[positions].astype(np.int64).tobytes()).hexdigest(),
        }
    if any(data["canonical_dataset_id"][donors].astype(str) != domains):
        raise RuntimeError("within-domain permutation crossed a canonical dataset boundary")
    return donors, details


class WithinDomainDataset(base.CoordinateDataset):
    pass


def train_a2(fold: str, seed: int, device: torch.device) -> dict[str, Any]:
    base.set_seed(seed)
    data, train_idx, val_idx, split_path = base.load_fold(fold)
    stats = n1.fit_stats(data, train_idx)
    train_anchor, train_details = within_domain_map(data, train_idx, seed + 81001)
    val_anchor, val_details = within_domain_map(data, val_idx, seed + 81002)
    train_ds = WithinDomainDataset(data, train_idx, stats, train_anchor)
    val_ds = WithinDomainDataset(data, val_idx, stats, val_anchor)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = base.n7.build_base(device)
    initial_hash = base.tensor_state_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_indices = torch.from_numpy(n6.QUERY_INDICES).long().to(device)
    run_root = OUT / "A2_within_domain_permuted_anchor" / fold / f"seed{seed}"
    run_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "status": "RUNNING",
        "protocol": "T1_MULTISEED_TRUE_ANCHOR_AND_WITHIN_DOMAIN_CONTROL",
        "cell": "A2_within_domain_permuted_anchor",
        "fold": fold,
        "seed": seed,
        "backbone": "N1-C0 GlobalConv + 4-layer Transformer",
        "input_variant": base.INPUT_VARIANT,
        "coordinate": "within-canonical-dataset permuted encoded SOH_K + D(H,q)",
        "permutation_scope": "canonical_dataset_id within source train/validation split",
        "loss": "masked query MSE after within-domain coordinate transform; encoded SOH",
        "source_train_count": int(len(train_idx)),
        "source_val_count": int(len(val_idx)),
        "outer_test_accessed": False,
        "target_labels_used": False,
        "split_sha256": sha256_file(split_path),
        "lock_sha256": sha256_file(LOCK),
        "hyperparameters": {"batch_size": n6.BATCH_SIZE, "learning_rate": n6.LR, "weight_decay": n6.WEIGHT_DECAY, "epochs": n6.EPOCHS, "patience": n6.PATIENCE, "gradient_clip_norm": n6.GRAD_CLIP},
        "initial_model_state_hash": initial_hash,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "train_domain_permutations": train_details,
        "val_domain_permutations": val_details,
        "checkpoint_artifact_retained": False,
        "started_at": time.time(),
    }
    write_json(run_root / "run_manifest.json", manifest)
    best_metric = math.inf; best_epoch = -1; stale = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []; order_hashes: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, n6.EPOCHS + 1):
        model.train(); train_loss = 0.0; batches = 0; order: list[int] = []
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device)
            order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(batch["curves"], batch["physical"], batch["cycle_mask"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_indices)
                pred_q = base.final_queries(output.trajectory_queries, batch["anchor_soh"], "A2_permuted_anchor")
                loss = n6.masked_loss(pred_q, target_q, mask_q)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP); scaler.step(optimizer); scaler.update()
            train_loss += float(loss.detach().cpu()); batches += 1
        order_hashes.append({"epoch": epoch, "source_order_sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest(), "sample_count": len(order)})
        _, val_metric = base.evaluate_cell(model, val_loader, device, "A2_permuted_anchor")
        current = float(val_metric["dataset_macro_mape_percent"])
        history.append({"cell": "A2_within_domain_permuted_anchor", "fold": fold, "seed": seed, "epoch": epoch, "train_loss": train_loss / max(batches, 1), **val_metric})
        print(json.dumps({"stage": "T1R", "cell": "A2_within_domain_permuted_anchor", "fold": fold, "seed": seed, "epoch": epoch, "val_mape": current, "best_epoch": best_epoch}, ensure_ascii=False), flush=True)
        if current < best_metric:
            best_metric = current; best_epoch = epoch; stale = 0
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= n6.PATIENCE:
                break
    if best_state is None:
        raise RuntimeError(f"no best state for {fold}/{seed}")
    model.load_state_dict(best_state, strict=True)
    val_rows, val_metric = base.evaluate_cell(model, val_loader, device, "A2_permuted_anchor")
    risk_rows, risk_metrics = base.source_domain_profile(val_rows)
    write_csv(run_root / "training_history.csv", history); write_json(run_root / "training_order_hashes.json", {"epochs": order_hashes, "same_loader_seed": seed})
    write_csv(run_root / "validation_per_battery.csv", val_rows); write_csv(run_root / "source_domain_risk.csv", risk_rows)
    write_json(run_root / "validation_metrics.json", val_metric); write_json(run_root / "risk_profile.json", risk_metrics)
    manifest.update({"status": "COMPLETE", "best_epoch": best_epoch, "epochs_ran": len(history), "best_validation_dataset_macro_mape_percent": best_metric, "selected_model_state_hash": base.tensor_state_hash(model), "finished_at": time.time(), "wall_time_seconds": time.time() - started})
    write_json(run_root / "run_manifest.json", manifest)
    return {"cell": "A2_within_domain_permuted_anchor", "fold": fold, "seed": seed, "status": "COMPLETE", **val_metric, **risk_metrics, "best_epoch": best_epoch, "epochs_ran": len(history), "initial_model_state_hash": initial_hash, "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": False, "run_root": str(run_root.relative_to(ROOT)).replace("\\", "/")}


def patch_base_manifest(path: Path, seed: int, cell: str) -> dict[str, Any]:
    j = json.loads(path.read_text(encoding="utf-8"))
    j["continuation_protocol"] = "T1_MULTISEED_TRUE_ANCHOR_AND_WITHIN_DOMAIN_CONTROL"
    j["parent_t1_protocol"] = "T1_TARGET_COORDINATE_MATCHED_SCREENING"
    j["seed_reused_or_new"] = "new_seed"
    j["permutation_scope"] = "identity for A0/A1"
    j["continuation_lock_sha256"] = sha256_file(LOCK)
    path.write_text(json.dumps(j, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metrics = json.loads(path.parent.joinpath("validation_metrics.json").read_text(encoding="utf-8"))
    risk = json.loads(path.parent.joinpath("risk_profile.json").read_text(encoding="utf-8"))
    return {"cell": cell, "fold": j["fold"], "seed": seed, "status": j["status"], **metrics, **risk, "best_epoch": j["best_epoch"], "epochs_ran": j["epochs_ran"], "initial_model_state_hash": j["initial_model_state_hash"], "selected_model_state_hash": j["selected_model_state_hash"], "outer_test_accessed": j["outer_test_accessed"], "run_root": str(path.parent.relative_to(ROOT)).replace("\\", "/")}


def reuse_prior(seed: int) -> list[dict[str, Any]]:
    rows = []
    for cell in ("A0_absolute", "A1_true_anchor"):
        for fold in FOLDS:
            run = PRIOR / cell / fold / f"seed{seed}"
            manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
            metrics = json.loads((run / "validation_metrics.json").read_text(encoding="utf-8"))
            risk = json.loads((run / "risk_profile.json").read_text(encoding="utf-8"))
            rows.append({"cell": cell, "fold": fold, "seed": seed, "status": "REUSED_COMPLETE", **metrics, **risk, "best_epoch": manifest["best_epoch"], "epochs_ran": manifest["epochs_ran"], "initial_model_state_hash": manifest["initial_model_state_hash"], "selected_model_state_hash": manifest["selected_model_state_hash"], "outer_test_accessed": manifest["outer_test_accessed"], "run_root": str(run.relative_to(ROOT)).replace("\\", "/")})
    return rows


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    write_csv(OUT / "summary_per_fold_seed.csv", rows)
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows: grouped.setdefault((str(row["cell"]), int(row["seed"])), []).append(row)
    summaries = []
    for (cell, seed), vals in sorted(grouped.items()):
        summaries.append({"cell": cell, "seed": seed, "fold_count": len(vals), "mean_dataset_macro_mape_percent": float(np.mean([float(v["dataset_macro_mape_percent"]) for v in vals])), "mean_source_domain_risk_std_percent": float(np.mean([float(v["source_domain_risk_std_percent"]) for v in vals])), "mean_source_domain_risk_max_percent": float(np.mean([float(v["source_domain_risk_max_percent"]) for v in vals])), "outer_test_accessed": any(bool(v["outer_test_accessed"]) for v in vals)})
    write_csv(OUT / "summary_by_cell_seed.csv", summaries)
    across=[]
    for cell in CELLS:
        vals=[x for x in summaries if x["cell"]==cell]
        across.append({"cell":cell,"seed_count":len(vals),"mean_over_seeds_dataset_macro_mape_percent":float(np.mean([x["mean_dataset_macro_mape_percent"] for x in vals])) if vals else float('nan'),"std_over_seeds_dataset_macro_mape_percent":float(np.std([x["mean_dataset_macro_mape_percent"] for x in vals])) if vals else float('nan'),"mean_over_seeds_source_domain_risk_std_percent":float(np.mean([x["mean_source_domain_risk_std_percent"] for x in vals])) if vals else float('nan')})
    write_csv(OUT / "summary_across_seeds.csv", across)
    a0={int(x['seed']):x for x in summaries if x['cell']=='A0_absolute'}; a1={int(x['seed']):x for x in summaries if x['cell']=='A1_true_anchor'}; a2={int(x['seed']):x for x in summaries if x['cell']=='A2_within_domain_permuted_anchor'}
    contrast=[]
    for seed in SEEDS:
        contrast.append({'seed':seed,'a0_mape':a0[seed]['mean_dataset_macro_mape_percent'],'a1_mape':a1[seed]['mean_dataset_macro_mape_percent'],'a2_within_domain_mape':a2[seed]['mean_dataset_macro_mape_percent'],'a1_gain_pp_vs_a0':a0[seed]['mean_dataset_macro_mape_percent']-a1[seed]['mean_dataset_macro_mape_percent'],'a1_beats_a0':a1[seed]['mean_dataset_macro_mape_percent']<a0[seed]['mean_dataset_macro_mape_percent'],'a1_beats_a2':a1[seed]['mean_dataset_macro_mape_percent']<a2[seed]['mean_dataset_macro_mape_percent']})
    write_csv(OUT / "contrasts_by_seed.csv", contrast)
    decision={'a1_beats_a0_seed_count':sum(x['a1_beats_a0'] for x in contrast),'a1_beats_a2_seed_count':sum(x['a1_beats_a2'] for x in contrast),'mean_a0_mape':float(np.mean([x['a0_mape'] for x in contrast])),'mean_a1_mape':float(np.mean([x['a1_mape'] for x in contrast])),'mean_a2_within_domain_mape':float(np.mean([x['a2_within_domain_mape'] for x in contrast])),'status':'A1_MULTI_SEED_SUPPORTED' if all(x['a1_beats_a0'] and x['a1_beats_a2'] for x in contrast) else 'A1_MULTI_SEED_MIXED'}
    write_json(OUT / "T1_MULTI_SEED_DECISION.json", decision)
    completion={'status':'COMPLETE' if len(rows)==36 and all(x['status'] in {'COMPLETE','REUSED_COMPLETE'} for x in rows) else 'INCOMPLETE','protocol':'T1_MULTISEED_TRUE_ANCHOR_AND_WITHIN_DOMAIN_CONTROL','seeds':list(SEEDS),'folds':list(FOLDS),'cells':list(CELLS),'row_count':len(rows),'new_fit_count':28,'reused_fit_count':8,'outer_test_accessed':False,'checkpoint_artifacts_retained':False,'decision':decision['status']}
    write_json(OUT / "T1_MULTI_SEED_COMPLETION.json", completion)
    return completion


def existing_rows() -> list[dict[str, Any]]:
    rows = reuse_prior(2024)
    for seed in (42, 3407):
        for cell in ('A0_absolute', 'A1_true_anchor'):
            for fold in FOLDS:
                rows.append(patch_base_manifest(OUT / cell / fold / f'seed{seed}' / 'run_manifest.json', seed, cell))
    for seed in SEEDS:
        for fold in FOLDS:
            run = OUT / 'A2_within_domain_permuted_anchor' / fold / f'seed{seed}'
            manifest = json.loads((run / 'run_manifest.json').read_text(encoding='utf-8'))
            metrics = json.loads((run / 'validation_metrics.json').read_text(encoding='utf-8'))
            risk = json.loads((run / 'risk_profile.json').read_text(encoding='utf-8'))
            rows.append({'cell': 'A2_within_domain_permuted_anchor', 'fold': fold, 'seed': seed, 'status': manifest['status'], **metrics, **risk, 'best_epoch': manifest['best_epoch'], 'epochs_ran': manifest['epochs_ran'], 'initial_model_state_hash': manifest['initial_model_state_hash'], 'selected_model_state_hash': manifest['selected_model_state_hash'], 'outer_test_accessed': manifest['outer_test_accessed'], 'run_root': str(run.relative_to(ROOT)).replace('\\', '/')})
    return rows


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--aggregate-only',action='store_true'); args=parser.parse_args()
    if args.smoke: raise SystemExit('Smoke runs are intentionally disabled for this formal continuation; use the locked formal command.')
    if args.aggregate_only:
        completion = aggregate(existing_rows()); print(json.dumps(completion, ensure_ascii=False, indent=2), flush=True); return 0
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); rows=[]
    rows.extend(reuse_prior(2024))
    for seed in (42,3407):
        for cell in ('A0_absolute','A1_true_anchor'):
            for fold in FOLDS:
                base.train_cell(fold,cell,seed,device,OUT)
                rows.append(patch_base_manifest(OUT/cell/fold/f'seed{seed}'/'run_manifest.json',seed,cell))
    for seed in SEEDS:
        for fold in FOLDS: rows.append(train_a2(fold,seed,device))
    completion=aggregate(rows); print(json.dumps(completion,ensure_ascii=False,indent=2),flush=True); return 0


if __name__=='__main__': raise SystemExit(main())
