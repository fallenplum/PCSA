"""N9-A: source-domain gradient-surgery audit on the locked H0 model.

This is a matched optimization experiment.  It does not add a feature,
parameter, auxiliary label, or decoder path.  A batch is split by its source
dataset and the per-domain gradients are projected only when they conflict.
The source-validation checkpoint rule remains the original H0 rule.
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
sys.path.insert(0, str(ROOT))
import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7

LOCK = ROOT / "configs/N9A_SOURCE_GRADIENT_SURGERY_LOCK.json"
CFG = json.loads(LOCK.read_text(encoding="utf-8"))
OUT = ROOT / "results/n9a_source_gradient_surgery"
FOLDS = tuple(CFG["folds"])
SEEDS = tuple(CFG["seeds"])
QUERY_INDICES = n6.QUERY_INDICES
HORIZON = n6.HORIZON
BLOCK_PREFIXES = {
    "encoder": ("position", "cycle_encoder"),
    "history": ("history_blocks", "history_norm"),
    "decoder": ("direct_head",),
}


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
        writer.writeheader(); writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode("utf-8")); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def parameter_groups(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    result = {}
    for block, prefixes in BLOCK_PREFIXES.items():
        result[block] = [(name, p) for name, p in model.named_parameters() if p.requires_grad and matches(name, prefixes)]
        if not result[block]:
            raise RuntimeError(f"empty parameter block {block}")
    return result


def masked_loss(pred: torch.Tensor, batch: dict[str, Any], query_idx: torch.Tensor) -> torch.Tensor:
    target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], query_idx)
    predicted_q = pred + batch["anchor_soh"].to(pred.dtype).unsqueeze(-1)
    return n6.masked_loss(predicted_q, target_q, mask_q)


def forward_raw(model, batch):
    out = model(batch["curves"], batch["physical"], batch["cycle_mask"])
    return out.trajectory_queries


def flatten(values, params):
    chunks = []
    for grad, (_, p) in zip(values, params):
        chunks.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1) if grad is None else grad.detach().float().reshape(-1))
    return torch.cat(chunks) if chunks else torch.empty(0, device="cpu")


def project_pcgrad(vectors: list[torch.Tensor], domain_names: list[str]) -> tuple[torch.Tensor, dict[str, Any]]:
    if not vectors:
        raise RuntimeError("no domain gradients")
    work = [v.clone() for v in vectors]
    conflict_count = 0
    pair_count = 0
    for i in range(len(work)):
        for j in range(len(work)):
            if i == j:
                continue
            dot = torch.dot(work[i], vectors[j])
            pair_count += 1
            if float(dot.item()) < 0.0:
                denom = torch.dot(vectors[j], vectors[j]).clamp_min(1e-24)
                work[i] = work[i] - dot / denom * vectors[j]
                conflict_count += 1
    return torch.stack(work, dim=0).mean(0), {
        "domain_count": len(vectors), "pair_count": pair_count,
        "conflict_count": conflict_count,
        "conflict_fraction": conflict_count / max(pair_count, 1),
        "raw_norm": float(torch.stack(vectors).mean(0).norm().item()),
        "projected_norm": float(torch.stack(work).mean(0).norm().item()),
    }


def assign_flat_grad(flat: torch.Tensor, params: list[tuple[str, nn.Parameter]]) -> None:
    cursor = 0
    for _, p in params:
        n = p.numel()
        p.grad = flat[cursor:cursor+n].reshape_as(p).to(device=p.device, dtype=p.dtype).clone()
        cursor += n


def evaluate(model, loader, device):
    model.eval(); rows = []
    with torch.no_grad():
        for raw in loader:
            batch = n1a.batch_to_device(raw, device)
            q = forward_raw(model, batch) + batch["anchor_soh"].to(torch.float32).unsqueeze(-1)
            full = n1a.interpolate_queries(q.float(), model.query_positions.float(), HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
    domains = sorted({r["dataset"] for r in rows})
    by_domain = [float(np.mean([r["mape_percent"] for r in rows if r["dataset"] == d])) for d in domains]
    return rows, {"battery_count": len(rows), "dataset_count": len(domains), "dataset_macro_mape_percent": float(np.mean(by_domain)), "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])), "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])), "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])), "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])), "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows]))}


def fit_cell(cell: str, fold: str, seed: int, device: torch.device, epochs_override: int | None = None, save: bool = True):
    set_seed(seed)
    data, train_idx, val_idx, split_path = t1.load_fold(fold)
    stats = n7.n1.fit_stats(data, train_idx)
    train_ds = t1.CoordinateDataset(data, train_idx, stats, train_idx.copy())
    val_ds = t1.CoordinateDataset(data, val_idx, stats, val_idx.copy())
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = n7.build_base(device); initial = tensor_hash(model)
    groups = parameter_groups(model)
    all_params = [item for block in ("encoder", "history", "decoder") for item in groups[block]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=n6.LR, weight_decay=n6.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    query_idx = torch.as_tensor(QUERY_INDICES, dtype=torch.long, device=device)
    run_epochs = int(epochs_override if epochs_override is not None else n6.EPOCHS)
    patience = min(int(n6.DIRECT_CONFIG["patience"]), run_epochs)
    root = OUT / cell / fold / f"seed{seed}"
    if save: root.mkdir(parents=True, exist_ok=True)
    manifest = {"status":"RUNNING", "protocol":CFG["protocol"], "cell":cell, "fold":fold, "seed":seed, "architecture":CFG["architecture"], "parameter_count":int(sum(p.numel() for p in model.parameters())), "initial_model_state_hash":initial, "split_sha256":sha256_file(split_path), "lock_sha256":sha256_file(LOCK), "outer_test_accessed":False, "target_domain_labels_used":False, "hyperparameters": {"batch_size":n6.BATCH_SIZE,"learning_rate":n6.LR,"weight_decay":n6.WEIGHT_DECAY,"epochs":run_epochs,"patience":patience,"gradient_clip_norm":n6.GRAD_CLIP}, "gradient_scope": CFG["gradient_surgery"]["C1_scope"] if cell == "C1_ENCODER_HISTORY_PCGRAD" else CFG["gradient_surgery"]["C2_scope"], "started_at":time.time()}
    if save: write_json(root/"run_manifest.json", manifest)
    best = math.inf; best_epoch = -1; stale = 0; best_state = None; history = []; order_hashes = []; diag = []; started=time.time()
    for epoch in range(1, run_epochs+1):
        model.train(); loss_sum=0.; batches=0; order=[]
        for raw in train_loader:
            batch = n1a.batch_to_device(raw, device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist())
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                q = forward_raw(model, batch)
                domain_names = sorted(set(map(str, batch["dataset"])))
                domain_masks = [torch.as_tensor([str(d)==name for d in batch["dataset"]], device=device) for name in domain_names]
                domain_losses = []
                for mask in domain_masks:
                    if int(mask.sum()) < 1: continue
                    sub = {k:(v[mask] if torch.is_tensor(v) else v) for k,v in batch.items()}
                    domain_losses.append(masked_loss(q[mask], sub, query_idx))
                loss = masked_loss(q, batch, query_idx)
            # Use the exact same scaled loss convention as T1. Domain gradients
            # are all scaled by one common factor, which leaves projection ratios
            # unchanged; unscale_ occurs before clipping and optimizer.step.
            scale = scaler.get_scale() if device.type == "cuda" else 1.0
            domain_vectors = {"encoder":[], "history":[], "decoder":[]}
            for domain_loss in domain_losses:
                grads = torch.autograd.grad(scaler.scale(domain_loss) if device.type == "cuda" else domain_loss, [p for _,p in all_params], retain_graph=True, allow_unused=True)
                cursor=0
                for block in ("encoder","history","decoder"):
                    params = groups[block]; n=len(params)
                    domain_vectors[block].append(flatten(grads[cursor:cursor+n], params).cpu()); cursor+=n
            block_flat = {}
            block_diag = {}
            for block in ("encoder","history","decoder"):
                if cell == "C1_ENCODER_HISTORY_PCGRAD" and block == "decoder":
                    # ordinary mean decoder gradient from the complete batch
                    grads = torch.autograd.grad(scaler.scale(loss) if device.type == "cuda" else loss, [p for _,p in groups[block]], retain_graph=True, allow_unused=True)
                    projected = flatten(grads, groups[block]).cpu()
                    block_diag[block] = {"domain_count":len(domain_losses),"pair_count":0,"conflict_count":0,"conflict_fraction":0.,"raw_norm":float(projected.norm().item()),"projected_norm":float(projected.norm().item())}
                else:
                    projected, stats_diag = project_pcgrad(domain_vectors[block], domain_names)
                    block_diag[block] = stats_diag
                # Keep the AMP-scaled gradient here.  ``projected`` comes from
                # autograd(scaler.scale(loss)); the single scaler.unscale_
                # call below must perform the only division by the scale.
                # Dividing here as well would silently shrink CUDA updates by
                # scale**2 and invalidate the optimization comparison.
                block_flat[block] = projected
            for block in ("encoder","history","decoder"):
                assign_flat_grad(block_flat[block].to(device), groups[block])
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), n6.GRAD_CLIP)
            scaler.step(optimizer); scaler.update()
            loss_sum += float(loss.detach().cpu()); batches += 1
            diag.append({"fold":fold,"seed":seed,"cell":cell,"epoch":epoch,"batch":batches,"batch_domain_count":len(domain_losses),"domains":"|".join(domain_names), **{f"{block}_{k}":v for block,d in block_diag.items() for k,v in d.items()}})
        order_hashes.append({"epoch":epoch,"source_order_sha256":hashlib.sha256(np.asarray(order,dtype=np.int64).tobytes()).hexdigest(),"sample_count":len(order)})
        rows, metric = evaluate(model,val_loader,device); current=float(metric["dataset_macro_mape_percent"])
        history.append({"cell":cell,"fold":fold,"seed":seed,"epoch":epoch,"train_loss":loss_sum/max(batches,1),**metric})
        print(json.dumps({"stage":"N9A","cell":cell,"fold":fold,"seed":seed,"epoch":epoch,"val_mape":current,"best_epoch":best_epoch}),flush=True)
        if current < best:
            best=current; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=patience: break
    if best_state is None: raise RuntimeError("no selected state")
    model.load_state_dict(best_state,strict=True); rows,metric=evaluate(model,val_loader,device)
    by={}
    for r in rows: by.setdefault(str(r["dataset"]),[]).append(float(r["mape_percent"]))
    risk=np.asarray([np.mean(v) for v in by.values()])
    manifest.update({"status":"COMPLETE","best_epoch":best_epoch,"epochs_ran":len(history),"best_validation_dataset_macro_mape_percent":best,"selected_model_state_hash":tensor_hash(model),"outer_test_accessed":False,"finished_at":time.time(),"wall_time_seconds":time.time()-started})
    if save:
        write_json(root/"run_manifest.json",manifest); write_csv(root/"training_history.csv",history); write_json(root/"training_order_hashes.json",{"epochs":order_hashes,"same_loader_seed":seed}); write_csv(root/"validation_per_battery.csv",rows); write_json(root/"validation_metrics.json",metric); write_csv(root/"gradient_surgery_diagnostics.csv",diag); write_json(root/"risk_profile.json",{"dataset_macro_mape_percent":metric["dataset_macro_mape_percent"],"source_domain_risk_std_percent":float(np.std(risk)),"source_domain_risk_max_percent":float(np.max(risk)),"source_domain_risk_min_percent":float(np.min(risk)),"outer_test_accessed":False})
    return {"cell":cell,"fold":fold,"seed":seed,"status":"COMPLETE",**metric,"best_epoch":best_epoch,"epochs_ran":len(history),"initial_model_state_hash":initial,"selected_model_state_hash":manifest["selected_model_state_hash"],"mean_batch_conflict_fraction":float(np.mean([x["encoder_conflict_fraction"] for x in diag])) if diag else float("nan"),"outer_test_accessed":False}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--cells",nargs="+",default=["C1_ENCODER_HISTORY_PCGRAD","C2_ALL_BLOCK_PCGRAD"]); ap.add_argument("--folds",nargs="+",default=list(FOLDS)); ap.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS)); ap.add_argument("--epochs",type=int,default=None); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args(); torch.set_num_threads(4); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for cell in a.cells:
        for fold in a.folds:
            for seed in a.seeds:
                rows.append(fit_cell(cell,fold,seed,device,epochs_override=a.epochs,save=not a.smoke))
    write_csv(OUT/"summary_per_fold_seed.csv",rows)
    summary=[]
    for cell in ["C1_ENCODER_HISTORY_PCGRAD","C2_ALL_BLOCK_PCGRAD"]:
        rr=[r for r in rows if r["cell"]==cell]
        summary.append({"cell":cell,"count":len(rr),"mean_dataset_macro_mape_percent":float(np.mean([r["dataset_macro_mape_percent"] for r in rr])) if rr else float("nan"),"positive_fold_count_vs_C0_reused":None,"mean_batch_conflict_fraction":float(np.mean([r["mean_batch_conflict_fraction"] for r in rr])) if rr else float("nan"),"outer_test_accessed":False})
    write_csv(OUT/"summary_by_cell.csv",summary); write_json(OUT/"N9A_COMPLETION.json",{"status":"COMPLETE","cells":a.cells,"folds":a.folds,"seeds":a.seeds,"outer_test_accessed":False,"lock_sha256":sha256_file(LOCK)})


if __name__=="__main__": main()
