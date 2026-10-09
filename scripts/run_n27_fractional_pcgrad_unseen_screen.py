"""N27: conservative fractional PCGrad on source-internal unseen domains.

The H0 network and sample-ERM loss are unchanged.  On encoder/history blocks
only, the update interpolates the exact batch ERM gradient and an ordered
source-domain PCGrad estimate.  The decoder remains sample-ERM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n1a_input_attribution as n1a
import run_n6_factorized_decoder as n6
import run_n7_pretraining_audit as n7
import run_n14_source_holdout_coordinates as n14

LOCK_PATH = ROOT / "configs" / "N27_FRACTIONAL_PCGRAD_UNSEEN_SCREEN_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
LOCK_HASH = hashlib.sha256(LOCK_PATH.read_bytes()).hexdigest()
SCRIPT_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
OUT = ROOT / "results" / "n27_fractional_pcgrad_unseen_screen"
TASKS = tuple(LOCK["development_tasks"])
SEEDS = tuple(int(x) for x in LOCK["seeds"])
BASE_CELL = "I0_H0_REUSED"
CELLS = ("I1_ALPHA_025", "I2_ALPHA_050")
ALPHAS = {"I1_ALPHA_025": 0.25, "I2_ALPHA_050": 0.5}
BLOCK_PREFIXES = {
    "encoder": ("position", "cycle_encoder"),
    "history": ("history_blocks", "history_norm"),
    "decoder": ("direct_head",),
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def task_name(task: dict[str, str]) -> str:
    return f"outer_{task['outer_fold']}__inner_{task['inner_holdout']}"


def matches(name: str, prefixes: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def groups(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    out = {b: [(n, p) for n, p in model.named_parameters() if matches(n, prefixes)] for b, prefixes in BLOCK_PREFIXES.items()}
    if any(not v for v in out.values()):
        raise RuntimeError("empty parameter block")
    return out


def flatten(grads: tuple[torch.Tensor | None, ...], params: list[tuple[str, nn.Parameter]]) -> torch.Tensor:
    vals = []
    for grad, (_, p) in zip(grads, params):
        vals.append(torch.zeros_like(p, dtype=torch.float32).reshape(-1) if grad is None else grad.detach().float().reshape(-1))
    return torch.cat(vals) if vals else torch.empty(0, dtype=torch.float32)


def project(vectors: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    if not vectors:
        raise RuntimeError("no domain gradients")
    work = [v.clone() for v in vectors]; conflicts = 0; pairs = 0
    for i in range(len(work)):
        for j in range(len(work)):
            if i == j:
                continue
            dot = torch.dot(work[i], vectors[j]); pairs += 1
            if float(dot.item()) < 0.0:
                denom = torch.dot(vectors[j], vectors[j]).clamp_min(1e-24)
                work[i] = work[i] - dot / denom * vectors[j]; conflicts += 1
    raw = torch.stack(vectors, dim=0).mean(0); pc = torch.stack(work, dim=0).mean(0)
    return pc, {"conflict_fraction": conflicts / max(pairs, 1), "raw_norm": float(raw.norm().item()), "projected_norm": float(pc.norm().item()), "domain_count": len(vectors), "pair_count": pairs}


def assign(flat: torch.Tensor, params: list[tuple[str, nn.Parameter]]) -> None:
    cursor = 0
    for _, p in params:
        n = p.numel(); p.grad = flat[cursor:cursor + n].reshape_as(p).to(device=p.device, dtype=p.dtype).clone(); cursor += n


class H0Model(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__(); self.cell = "N27"; self.base = n7.build_base(device)

    @property
    def query_positions(self) -> torch.Tensor:
        return self.base.query_positions

    def forward(self, curves: torch.Tensor, physical: torch.Tensor, cycle_mask: torch.Tensor, soh_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.base(curves, physical, cycle_mask); return out.trajectory_queries, torch.zeros_like(out.trajectory_queries)


def base_manifest(task: dict[str, str], seed: int) -> tuple[dict[str, Any], Path]:
    path = n14.OUT / "I0_ABSOLUTE_PREFIX" / task_name(task) / f"seed{seed}" / "run_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    m = json.loads(path.read_text(encoding="utf-8"))
    if m.get("status") != "COMPLETE" or m.get("lock_sha256") != n14.LOCK_HASH or m.get("runner_sha256") != n14.SCRIPT_HASH:
        raise RuntimeError(f"stale H0 control: {path}")
    return m, path


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out_root: Path, epochs: int | None = None) -> dict[str, Any]:
    name = task_name(task); alpha = ALPHAS[cell]; base, base_path = base_manifest(task, seed)
    run = out_root / cell / name / f"seed{seed}"; mp = run / "run_manifest.json"
    if mp.is_file():
        old = json.loads(mp.read_text(encoding="utf-8"))
        if old.get("status") == "COMPLETE" and old.get("lock_sha256") == LOCK_HASH and old.get("runner_sha256") == SCRIPT_HASH:
            print(json.dumps({"reused": True, "cell": cell, "task": name, "seed": seed}), flush=True); return old["summary_row"]
        raise RuntimeError(f"stale partial artifact: {run}")
    n14.shared.set_seed(seed); data, train_idx, val_idx, inner_idx, corpus = n14.load_task(task)
    key = (task["outer_fold"], task["inner_holdout"]); stats = n14.STATS_CACHE[key] if key in n14.STATS_CACHE else n14.n1.fit_stats(data, train_idx); n14.STATS_CACHE[key] = stats
    train_ds = n14.CoordinateDataset(data, train_idx, stats, "I0_ABSOLUTE_PREFIX"); val_ds = n14.CoordinateDataset(data, val_idx, stats, "I0_ABSOLUTE_PREFIX")
    loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=n6.BATCH_SIZE, shuffle=True, num_workers=0, generator=loader_gen)
    val_loader = DataLoader(val_ds, batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    model = H0Model(device); initial = n14.shared.tensor_state_hash(model.base); parameter_count = sum(p.numel() for p in model.parameters())
    if initial != str(base["initial_core_hash"]): raise RuntimeError("initial H0 hash mismatch")
    if parameter_count != int(LOCK["parameter_count"]): raise RuntimeError("parameter count mismatch")
    block = groups(model.base); all_params = [item for b in ("encoder", "history", "decoder") for item in block[b]]
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "RUNNING", "protocol": LOCK["protocol"], "cell": cell, "alpha": alpha, "task": task, "seed": seed,
                "lock_sha256": LOCK_HASH, "runner_sha256": SCRIPT_HASH, "parent_runner_sha256": n14.SCRIPT_HASH,
                "baseline_manifest": str(base_path.relative_to(ROOT)).replace("\\", "/"), "initial_core_hash": initial, "parameter_count": parameter_count,
                "source_train_count": len(train_idx), "source_val_count": len(val_idx), "inner_holdout_count": len(inner_idx),
                "outer_target_accessed": False, "inner_holdout_used_for_training": False, "inner_holdout_used_for_epoch_selection": False,
                "checkpoint_retained": False, "raw_gradient_vectors_retained": False, "started_at": time.time()}
    write_json(mp, manifest)
    opt_cfg = LOCK["optimizer"]; optimizer = torch.optim.AdamW(model.parameters(), lr=float(opt_cfg["learning_rate"]), weight_decay=float(opt_cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); qidx = torch.as_tensor(n6.QUERY_INDICES, dtype=torch.long, device=device)
    best, best_epoch, stale, best_state = math.inf, -1, 0, None; history = []; diagnostics = []; started = time.time(); run_epochs = int(epochs or opt_cfg["epochs"])
    for epoch in range(1, run_epochs + 1):
        model.train(); losses = []
        for batch_no, raw in enumerate(train_loader, 1):
            batch = n1a.batch_to_device(raw, device); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                q, _ = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["soh_prefix"])
                target_q, mask_q = n1a.query_targets(batch["target"], batch["target_mask"], qidx)
                full_loss = n6.masked_loss(n14.shared.final_queries(q, batch["anchor_soh"]), target_q, mask_q)
                domain_names = sorted(set(map(str, raw["dataset"])))
                masks = [torch.as_tensor([str(d) == name for d in raw["dataset"]], device=device) for name in domain_names]
                domain_losses = []
                for mask in masks:
                    sub_target = batch["target"][mask]; sub_mask = batch["target_mask"][mask]
                    tq, mq = n1a.query_targets(sub_target, sub_mask, qidx)
                    domain_losses.append(n6.masked_loss(n14.shared.final_queries(q[mask], batch["anchor_soh"][mask]), tq, mq))
            scale = scaler.get_scale() if device.type == "cuda" else 1.0
            # Compute exact batch ERM gradient and domain gradients on the same graph.
            raw_grads = torch.autograd.grad(scaler.scale(full_loss) if device.type == "cuda" else full_loss, [p for _, p in all_params], retain_graph=True, allow_unused=True)
            raw_flat_by_block = {}; cursor = 0
            for b in ("encoder", "history", "decoder"):
                params = block[b]; n = len(params); raw_flat_by_block[b] = flatten(raw_grads[cursor:cursor + n], params); cursor += n
            block_diag = {}
            for b in ("encoder", "history", "decoder"):
                if b == "decoder":
                    blended = raw_flat_by_block[b]; block_diag[b] = {"conflict_fraction": 0.0, "raw_norm": float(blended.norm().item()), "projected_norm": float(blended.norm().item()), "domain_count": len(domain_losses), "pair_count": 0}
                else:
                    vectors = []
                    params = block[b]
                    for dl in domain_losses:
                        dg = torch.autograd.grad(scaler.scale(dl) if device.type == "cuda" else dl, [p for _, p in params], retain_graph=True, allow_unused=True)
                        vectors.append(flatten(dg, params).cpu())
                    pc, diag = project(vectors); blended = raw_flat_by_block[b].cpu() + alpha * (pc - raw_flat_by_block[b].cpu()); block_diag[b] = diag
                assign(blended.to(device), block[b])
            scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), float(opt_cfg["gradient_clip_norm"])); scaler.step(optimizer); scaler.update(); losses.append(float(full_loss.detach().cpu()))
            diagnostics.append({"epoch": epoch, "batch": batch_no, "cell": cell, "alpha": alpha, **{f"{b}_{k}": v for b, d in block_diag.items() for k, v in d.items()}})
        _, metric, _ = n14.shared.evaluate(model, val_loader, device); current = float(metric["dataset_macro_mape_percent"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **metric})
        if current < best: best, best_epoch, stale, best_state = current, epoch, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: stale += 1
        if epoch % 5 == 0 or epoch == 1: print(json.dumps({"stage": "N27", "cell": cell, "task": name, "seed": seed, "epoch": epoch, "best_epoch": best_epoch, "source_val_mape": current}), flush=True)
        if stale >= int(opt_cfg["patience"]): break
    if best_state is None: raise RuntimeError("no selected state")
    model.load_state_dict(best_state, strict=True); selected_hash = n14.shared.tensor_state_hash(model)
    val_rows, val_metric, _ = n14.shared.evaluate(model, val_loader, device); risk_rows, risk = n14.shared.source_profile(val_rows)
    inner_loader = DataLoader(n14.CoordinateDataset(data, inner_idx, stats, "I0_ABSOLUTE_PREFIX"), batch_size=n6.BATCH_SIZE, shuffle=False, num_workers=0)
    inner_rows, inner_metric, _ = n14.shared.evaluate(model, inner_loader, device)
    row = {"cell": cell, "alpha": alpha, "task": name, "outer_fold": task["outer_fold"], "inner_holdout": task["inner_holdout"], "seed": seed,
           "source_val_mape_percent": val_metric["dataset_macro_mape_percent"], "inner_holdout_mape_percent": inner_metric["dataset_macro_mape_percent"], "inner_holdout_battery_count": inner_metric["battery_count"],
           "best_epoch": best_epoch, "epochs_ran": len(history), "parameter_count": parameter_count, "initial_core_hash": initial, "mean_conflict_fraction_encoder": float(np.mean([x["encoder_conflict_fraction"] for x in diagnostics])), "wall_time_seconds": time.time() - started}
    n14.shared.write_csv(run / "training_history.csv", history); n14.shared.write_csv(run / "source_validation_per_battery.csv", val_rows); n14.shared.write_csv(run / "inner_holdout_per_battery.csv", inner_rows); n14.shared.write_csv(run / "source_domain_risk.csv", risk_rows)
    n14.shared.write_json(run / "source_validation_metrics.json", val_metric); n14.shared.write_json(run / "inner_holdout_metrics.json", inner_metric); n14.shared.write_json(run / "source_risk_profile.json", risk); n14.shared.write_csv(run / "gradient_diagnostics.csv", diagnostics)
    manifest.update({"status": "COMPLETE", "selected_model_sha256": selected_hash, "best_epoch": best_epoch, "epochs_ran": len(history), "inner_holdout_evaluated_after_selection": True, "summary_row": row, "finished_at": time.time()}); write_json(mp, manifest)
    print(json.dumps({"stage": "N27_FIT_COMPLETE", **row}), flush=True); return row


def aggregate(out: Path) -> dict[str, Any]:
    rows = []
    for task in TASKS:
        for seed in SEEDS:
            b, _ = base_manifest(task, seed); br = dict(b["summary_row"]); br["cell"] = BASE_CELL; br["reused_from"] = "N14/I0_ABSOLUTE_PREFIX"; rows.append(br)
            for cell in CELLS:
                p = out / cell / task_name(task) / f"seed{seed}" / "run_manifest.json"
                if p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("status") == "COMPLETE": rows.append(json.loads(p.read_text(encoding="utf-8"))["summary_row"])
    n14.shared.write_csv(out / "summary_per_task_seed.csv", rows); by = {(r["cell"], r["task"], int(r["seed"])): r for r in rows}; summaries = []; contrasts = []
    for cell in (BASE_CELL,) + CELLS:
        rr = [r for r in rows if r["cell"] == cell]; summaries.append({"cell": cell, "mean_inner_holdout_mape_percent": float(np.mean([r["inner_holdout_mape_percent"] for r in rr])), "mean_source_validation_mape_percent": float(np.mean([r["source_val_mape_percent"] for r in rr])), "parameter_count": rr[0]["parameter_count"]})
    for cell in CELLS:
        gains = [float(by[(BASE_CELL, task_name(t), s)]["inner_holdout_mape_percent"]) - float(by[(cell, task_name(t), s)]["inner_holdout_mape_percent"]) for t in TASKS for s in SEEDS]
        tg = {task_name(t): float(np.mean([float(by[(BASE_CELL, task_name(t), s)]["inner_holdout_mape_percent"]) - float(by[(cell, task_name(t), s)]["inner_holdout_mape_percent"]) for s in SEEDS])) for t in TASKS}; sg = {str(s): float(np.mean([float(by[(BASE_CELL, task_name(t), s)]["inner_holdout_mape_percent"]) - float(by[(cell, task_name(t), s)]["inner_holdout_mape_percent"]) for t in TASKS])) for s in SEEDS}
        gate = LOCK["promotion_gate"]; passed = bool(np.mean(gains) >= gate["inner_mean_gain_pp_min"] and sum(g > 0 for g in gains) >= gate["positive_pairs_min"] and sum(g > 0 for g in tg.values()) >= gate["positive_task_means_min"] and sum(g > 0 for g in sg.values()) >= gate["positive_seed_means_min"])
        contrasts.append({"cell": cell, "alpha": ALPHAS[cell], "mean_inner_gain_pp": float(np.mean(gains)), "positive_pairs": int(sum(g > 0 for g in gains)), "positive_task_means": int(sum(g > 0 for g in tg.values())), "positive_seed_means": int(sum(g > 0 for g in sg.values())), "task_mean_gain_pp": tg, "seed_mean_gain_pp": sg, "screening_pass": passed})
    n14.shared.write_csv(out / "summary_by_cell.csv", summaries); decision = {"status": "PROMOTE_FRACTIONAL_PCGRAD" if any(c["screening_pass"] for c in contrasts) else "STOP_FRACTIONAL_PCGRAD_NO_STABLE_UNSEEN_GAIN", "contrasts": contrasts, "novel_final_architecture_established": False}; write_json(out / "DECISION.json", decision)
    completion = {"status": "COMPLETE" if len(rows) == 36 else "PARTIAL", "expected_fits": 36, "completed_fits": len(rows), "protocol": LOCK["protocol"], "outer_target_accessed": False, "checkpoints_retained": False, "decision": decision["status"]}; write_json(out / "COMPLETION.json", completion); return completion


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); args = ap.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_float32_matmul_precision("high")
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="n27_smoke_", dir=(ROOT / "cache").resolve()) as temp:
            fit(TASKS[0], SEEDS[0], CELLS[0], device, Path(temp).resolve(), epochs=2); print(json.dumps({"smoke": "PASS", "temporary_outputs_deleted_on_exit": True}), flush=True)
    else:
        for cell in CELLS:
            for task in TASKS:
                for seed in SEEDS:
                    fit(task, seed, cell, device, OUT); write_json(OUT / "PROGRESS.json", {"last_cell": cell, "last_task": task_name(task), "last_seed": seed, "completed_fits": len(list(OUT.rglob("inner_holdout_metrics.json")))})
        print(json.dumps(aggregate(OUT)), flush=True)


if __name__ == "__main__": main()
