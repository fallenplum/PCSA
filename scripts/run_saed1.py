"""SAED-1 phenotype/evolution decomposition audit runner."""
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
from torch.utils.data import DataLoader, Dataset

import _bootstrap  # noqa: F401
import run_t1_target_coordinate_matched as t1  # patches canonical DATA
import run_n1_candidate_screen as n1
import run_n1a_input_attribution as n1a
from src.models.saed1 import SAED1Model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/saed1"
LOCK = ROOT / "configs/SAED1_PHENOTYPE_EVOLUTION_LOCK.json"
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
CELLS = ("P0_RAW_AUX_CONTROL", "P1_GLOBAL_CENTERED_CONTROL", "P2_SELF_RELATIVE_CONTROL", "P3_PHENOTYPE_EVOLUTION")
CONTEXT, HORIZON, QUERY_COUNT = 100, 5000, 128
QUERY_INDICES = np.rint(np.linspace(CONTEXT, HORIZON - 1, QUERY_COUNT)).astype(np.int64)
BATCH_SIZE, LR, WEIGHT_DECAY, EPOCHS, PATIENCE, GRAD_CLIP = 32, 3e-4, 1e-4, 40, 10, 1.0
PARENT_SHA = "69b542daecb01ac0db42a3499fcd0cdc37544647"
PROTOCOL_NAME = "SAED1_PHENOTYPE_EVOLUTION_SCREEN"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    if not rows:
        rows = [{"status": "EMPTY_RESULT"}]
        if not fields:
            fields = ["status"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(array).tobytes(order="C")).hexdigest()


def tensor_state_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SAED1Dataset(Dataset):
    """Canonical A0 tensors plus deterministic phenotype/evolution streams."""

    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], global_reference: np.ndarray, cell: str):
        self.data, self.indices, self.stats = data, np.asarray(indices, dtype=np.int64), stats
        self.global_reference, self.cell = np.asarray(global_reference, dtype=np.float32), cell

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        raw = self.data["cycle_curve_data"][source_index].astype(np.float32, copy=True)
        curves = (raw - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        physical_curves = curves[:, :3, :]
        self_reference = physical_curves[:5].mean(axis=0)
        coordinate = raw[0, 3:4, :]
        if self.cell == "P0_RAW_AUX_CONTROL":
            phenotype, evolution = self_reference, physical_curves
        elif self.cell == "P1_GLOBAL_CENTERED_CONTROL":
            phenotype, evolution = self_reference - self.global_reference, physical_curves - self.global_reference[None]
        elif self.cell == "P2_SELF_RELATIVE_CONTROL":
            phenotype, evolution = np.zeros_like(self_reference), physical_curves - self_reference[None]
        elif self.cell == "P3_PHENOTYPE_EVOLUTION":
            phenotype, evolution = self_reference - self.global_reference, physical_curves - self_reference[None]
        else:
            raise ValueError(f"unknown SAED1 cell: {self.cell}")
        # The locked T1 N1A-V4_SOH_RAW base path receives SOH only in the
        # physical stream.  Its two cycle-feature slots are explicitly zeroed
        # *after* the shared source-train standardization.  Keeping this exact
        # contract is required for the A0 path to be a literal reuse rather
        # than a new input variant.
        raw_physical = np.concatenate([self.data["soh_input"][source_index, :, None], self.data["cycle_features"][source_index]], axis=-1).astype(np.float32)
        physical = (raw_physical - self.stats["physical_mean"]) / self.stats["physical_std"]
        physical[:, 1:] = 0.0
        return {
            "curves": torch.from_numpy(curves.astype(np.float32)),
            "physical": torch.from_numpy(physical.astype(np.float32)),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][source_index].astype(bool)),
            "phenotype_input": torch.from_numpy(phenotype.astype(np.float32)),
            "phenotype_coordinate": torch.from_numpy(coordinate.astype(np.float32)),
            "evolution_input": torch.from_numpy(evolution.astype(np.float32)),
            "evolution_coordinate": torch.from_numpy(np.broadcast_to(coordinate, (CONTEXT, 1, coordinate.shape[-1])).copy().astype(np.float32)),
            "anchor_soh": torch.tensor(float(self.data["soh_input"][source_index, CONTEXT - 1]), dtype=torch.float32),
            "target": torch.from_numpy(self.data["soh_trajectory"][source_index].astype(np.float32)),
            "target_mask": torch.from_numpy(self.data["trajectory_mask"][source_index].astype(bool)),
            "source_index": source_index,
            "battery_id": str(self.data["file_name"][source_index]),
            "dataset": str(self.data["canonical_dataset_id"][source_index]),
        }


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(pred.dtype)
    return ((pred - target).square() * weight).sum() / weight.sum().clamp_min(1.0)


def fold_setup(fold: str):
    corpus, data, split_path = n1.fold_data(fold)
    split = data["split"].astype(str)
    train_idx, val_idx = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    stats = n1.fit_stats(data, train_idx)
    raw_reference = data["cycle_curve_data"][train_idx, :5, :3, :].astype(np.float32).mean(axis=(0, 1))
    global_reference = (raw_reference - stats["curve_mean"][:3, None]) / stats["curve_std"][:3, None]
    return corpus, data, split_path, train_idx, val_idx, stats, global_reference


def metric_profile(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row["dataset"]), []).append(float(row["mape_percent"]))
    domain_rows = [{"domain": name, "battery_count": len(vals), "risk_mape_percent": float(np.mean(vals))} for name, vals in sorted(grouped.items())]
    values = np.asarray([r["risk_mape_percent"] for r in domain_rows], dtype=float)
    return domain_rows, {"source_domain_risk_std_percent": float(values.std()), "source_domain_risk_max_percent": float(values.max()), "source_domain_risk_min_percent": float(values.min())}


def evaluate(model: SAED1Model, loader: DataLoader, device: torch.device, collect: bool = False):
    model.eval(); rows: list[dict[str, Any]] = []; predictions=[]; targets=[]; masks=[]; phen=[]; evo=[]; inter=[]; ids=[]; domains=[]
    query_positions = model.base.query_positions.float()
    with torch.no_grad():
        for raw in loader:
            batch = batch_to_device(raw, device)
            output = model(batch["curves"], batch["physical"], batch["cycle_mask"], batch["phenotype_input"], batch["phenotype_coordinate"], batch["evolution_input"], batch["evolution_coordinate"])
            queries = output.trajectory_queries + batch["anchor_soh"].to(output.trajectory_queries.dtype).unsqueeze(-1)
            full = n1.interpolate_queries(queries.float(), query_positions, HORIZON)
            rows.extend(n1.metric_rows(full.cpu().numpy(), batch["target"].cpu().numpy(), batch["target_mask"].cpu().numpy(), batch["battery_id"], batch["dataset"]))
            if collect:
                predictions.append(full.cpu().numpy()); targets.append(batch["target"].cpu().numpy()); masks.append(batch["target_mask"].cpu().numpy())
                phen.append(output.phenotype.cpu().numpy()); evo.append(output.evolution.cpu().numpy()); inter.append(output.interaction.cpu().numpy())
                ids.extend(str(x) for x in batch["battery_id"]); domains.extend(str(x) for x in batch["dataset"])
    if not rows:
        raise RuntimeError("empty validation rows")
    domain_rows, risk = metric_profile(rows)
    metric = {"battery_count": len(rows), "dataset_count": len(domain_rows), "dataset_macro_mape_percent": float(np.mean([r["risk_mape_percent"] for r in domain_rows])), "battery_macro_mape_percent": float(np.mean([r["mape_percent"] for r in rows])), "mae": float(np.mean([r["mae"] for r in rows])), "rmse": float(np.mean([r["rmse"] for r in rows])), "tau50_mape_percent": float(np.nanmean([r["tau50_mape_percent"] for r in rows])), "tau100_mape_percent": float(np.nanmean([r["tau100_mape_percent"] for r in rows])), "tau200_mape_percent": float(np.nanmean([r["tau200_mape_percent"] for r in rows])), **risk}
    representation = None
    if collect:
        representation = {"prediction": np.concatenate(predictions), "target": np.concatenate(targets), "target_mask": np.concatenate(masks), "phenotype": np.concatenate(phen), "evolution": np.concatenate(evo), "interaction": np.concatenate(inter), "battery_id": np.asarray(ids), "dataset": np.asarray(domains)}
    return rows, domain_rows, metric, representation


def train_cell(fold: str, cell: str, seed: int, device: torch.device, output_root: Path, epochs_override: int | None = None) -> dict[str, Any]:
    set_seed(seed)
    corpus, data, split_path, train_idx, val_idx, stats, global_reference = fold_setup(fold)
    train_ds = SAED1Dataset(data, train_idx, stats, global_reference, cell); val_ds = SAED1Dataset(data, val_idx, stats, global_reference, cell)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    model = SAED1Model().to(device)
    initial_hash = tensor_state_hash(model); base_hash = tensor_state_hash(model.base)
    output = output_root / cell / fold / f"seed{seed}"; output.mkdir(parents=True, exist_ok=True)
    run_epochs = int(epochs_override if epochs_override is not None else EPOCHS); patience = min(PATIENCE, run_epochs)
    manifest = {"status":"RUNNING","protocol":PROTOCOL_NAME,"cell":cell,"fold":fold,"seed":seed,"parent_sha":PARENT_SHA,"input_channels":["V","I","Q","normalized_coordinate"],"base_input_contract":"N1A-V4_SOH_RAW","base_physical_after_standardization":["SOH","0","0"],"auxiliary_arithmetic_channels":["V","I","Q"],"reference_cycles":5,"history_cycles":100,"source_train_count":int(len(train_idx)),"source_val_count":int(len(val_idx)),"outer_test_accessed":False,"target_labels_used":False,"dataset_id_input":False,"eol_input":False,"future_mask_input":False,"split_sha256":sha256_file(split_path),"lock_sha256":sha256_file(LOCK),"global_reference_source":"source-train first-five reference mean only","global_reference_sha256":sha256_array(global_reference),"query_indices_sha256":sha256_array(QUERY_INDICES),"initial_model_state_hash":initial_hash,"a0_base_state_hash":base_hash,"parameter_count":int(sum(p.numel() for p in model.parameters())),"alpha_initial":float(model.alpha.detach().cpu()),"amp_policy":"cuda_fp16_only","source_code_sha256":sha256_file(Path(__file__)),"model_code_sha256":sha256_file(ROOT/"src/models/saed1/model.py"),"parameterization":"A0 path is evaluated before auxiliary branch; auxiliary branch is dropout-free","auxiliary_contract":getattr(sys.modules[__name__], "AUXILIARY_CONTRACT", {}),"optimizer":{"family":"AdamW","learning_rate":LR,"weight_decay":WEIGHT_DECAY,"batch_size":BATCH_SIZE,"epochs":run_epochs,"patience":patience,"gradient_clip_norm":GRAD_CLIP},"started_at":time.time()}
    write_json(output/"run_manifest.json", manifest)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY); scaler=torch.amp.GradScaler("cuda", enabled=device.type=="cuda")
    q=torch.from_numpy(QUERY_INDICES).long().to(device); global_hash=sha256_array(global_reference); best_metric=math.inf; best_epoch=-1; stale=0; best_state=None; history=[]; orders=[]; started=time.time()
    for epoch in range(1, run_epochs+1):
        model.train(); train_loss=0.0; order=[]
        for raw in train_loader:
            batch=batch_to_device(raw,device); order.extend(int(x) for x in batch["source_index"].detach().cpu().tolist()); optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=="cuda"):
                out=model(batch["curves"],batch["physical"],batch["cycle_mask"],batch["phenotype_input"],batch["phenotype_coordinate"],batch["evolution_input"],batch["evolution_coordinate"])
                pred=out.trajectory_queries+batch["anchor_soh"].to(out.trajectory_queries.dtype).unsqueeze(-1); target,mask=n1a.query_targets(batch["target"],batch["target_mask"],q); loss=masked_mse(pred,target,mask)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP); scaler.step(optimizer); scaler.update(); train_loss += float(loss.detach().cpu())
        orders.append({"epoch":epoch,"source_order_sha256":sha256_array(np.asarray(order,dtype=np.int64)),"sample_count":len(order)})
        _,_,metric,_=evaluate(model,val_loader,device,False); current=float(metric["dataset_macro_mape_percent"]); history.append({"epoch":epoch,"train_loss":train_loss/max(len(train_loader),1),**metric}); print(json.dumps({"stage":"SAED1","cell":cell,"fold":fold,"seed":seed,"epoch":epoch,"val_mape":current,"best_epoch":best_epoch},ensure_ascii=False),flush=True)
        if current < best_metric: best_metric=current; best_epoch=epoch; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=patience: break
    if best_state is None: raise RuntimeError(f"no selected state for {cell}/{fold}/{seed}")
    model.load_state_dict(best_state,strict=True); rows,domain_rows,metric,representation=evaluate(model,val_loader,device,True)
    write_csv(output/"training_history.csv",history); write_json(output/"training_order_hashes.json",{"epochs":orders,"loader_seed":seed}); write_csv(output/"validation_per_battery.csv",rows); write_csv(output/"source_domain_risk.csv",domain_rows); write_json(output/"validation_metrics.json",metric)
    prediction_path = output / "validation_predictions.npz"
    np.savez_compressed(prediction_path,prediction=representation["prediction"],target=representation["target"],target_mask=representation["target_mask"],phenotype=representation["phenotype"],evolution=representation["evolution"],interaction=representation["interaction"],battery_id=representation["battery_id"],dataset=representation["dataset"])
    required = ["run_manifest.json", "training_history.csv", "training_order_hashes.json", "validation_metrics.json", "validation_per_battery.csv", "source_domain_risk.csv", "validation_predictions.npz"]
    manifest.update({"status":"COMPLETE","best_epoch":best_epoch,"epochs_ran":len(history),"best_validation_dataset_macro_mape_percent":best_metric,"selected_model_state_hash":tensor_state_hash(model),"finished_at":time.time(),"wall_time_seconds":time.time()-started,"global_reference_sha256":global_hash,"validation_predictions_sha256":sha256_file(prediction_path),"required_artifacts_present":all((output/name).is_file() for name in required[1:]),"done_marker":"COMPLETE"}); write_json(output/"run_manifest.json",manifest)
    write_json(output/"DONE.json", {"status":"COMPLETE", "required_artifacts_present":manifest["required_artifacts_present"], "validation_predictions_sha256":manifest["validation_predictions_sha256"], "selected_model_state_hash":manifest["selected_model_state_hash"]})
    run_root = str(output.relative_to(ROOT)).replace("\\", "/") if output.is_relative_to(ROOT) else str(output)
    return {"cell":cell,"fold":fold,"seed":seed,**metric,"best_epoch":best_epoch,"epochs_ran":len(history),"parameter_count":manifest["parameter_count"],"wall_time_seconds":manifest["wall_time_seconds"],"initial_model_state_hash":initial_hash,"a0_base_state_hash":base_hash,"run_root":run_root,"outer_test_accessed":False,"status":"COMPLETE"}


def load_a0(fold: str, seed: int) -> dict[str, Any]:
    candidates=[OUT.parent/"saed0"/"A0_ANCHOR_BASE"/fold/f"seed{seed}",ROOT/"results/t1_multiseed_within_domain/A1_true_anchor"/fold/f"seed{seed}",ROOT/"results/t1_target_coordinate_matched/A1_true_anchor"/fold/f"seed{seed}"]
    run=next((p for p in candidates if (p/"validation_metrics.json").is_file()),None)
    if run is None: raise FileNotFoundError(f"A0 reuse missing for {fold}/seed{seed}")
    metrics=json.loads((run/"validation_metrics.json").read_text(encoding="utf-8")); meta=json.loads((run/"run_manifest.json").read_text(encoding="utf-8"));
    if meta.get("outer_test_accessed") is not False: raise RuntimeError(f"A0 outer-test audit failed: {run}")
    return {"cell":"A0_ANCHOR_BASE","fold":fold,"seed":seed,**metrics,"parameter_count":int(meta.get("parameter_count",807652)),"wall_time_seconds":meta.get("wall_time_seconds","REUSED"),"run_root":str(run.relative_to(ROOT)).replace("\\","/"),"status":"REUSED_COMPLETE","outer_test_accessed":False}


def read_run_row(cell: str, fold: str, seed: int) -> dict[str, Any]:
    run=OUT/cell/fold/f"seed{seed}"; meta=json.loads((run/"run_manifest.json").read_text(encoding="utf-8")); metrics=json.loads((run/"validation_metrics.json").read_text(encoding="utf-8")); return {"cell":cell,"fold":fold,"seed":seed,**metrics,"parameter_count":meta["parameter_count"],"wall_time_seconds":meta["wall_time_seconds"],"best_epoch":meta["best_epoch"],"epochs_ran":meta["epochs_ran"],"initial_model_state_hash":meta["initial_model_state_hash"],"a0_base_state_hash":meta["a0_base_state_hash"],"run_root":str(run.relative_to(ROOT)).replace("\\","/"),"status":meta["status"],"outer_test_accessed":meta["outer_test_accessed"]}


def placeholder_diagnostics(reason: str) -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ("bootstrap_pairwise.csv","dataset_identifiability.csv","future_residual_probe.csv","interaction_probe.csv","representation_discrepancy.csv","gate_statistics.csv","failure_analysis.csv","horizon_effects.csv"):
        write_csv(OUT/name,[{"status":"NOT_RUN_SCREEN_GATE_FAIL","reason":reason}],fields=["status","reason"])
    fig=OUT/"figures"; fig.mkdir(parents=True,exist_ok=True); (fig/"README.md").write_text(f"SAED1 figures not generated: {reason}.\n",encoding="utf-8")


def aggregate(rows: list[dict[str, Any]], *, screen: bool) -> dict[str, Any]:
    write_csv(OUT/"summary_per_cell_fold_seed.csv",rows)
    grouped: dict[tuple[str,int],list[dict[str,Any]]]={}
    for row in rows: grouped.setdefault((str(row["cell"]),int(row["seed"])),[]).append(row)
    summaries=[]
    for (cell,seed),vals in sorted(grouped.items()):
        summaries.append({"cell":cell,"seed":seed,"fold_count":len(vals),"mean_dataset_macro_mape_percent":float(np.mean([float(v["dataset_macro_mape_percent"]) for v in vals])),"mean_source_domain_risk_std_percent":float(np.mean([float(v.get("source_domain_risk_std_percent",np.nan)) for v in vals])),"mean_source_domain_risk_max_percent":float(np.mean([float(v.get("source_domain_risk_max_percent",np.nan)) for v in vals])),"outer_test_accessed":any(bool(v.get("outer_test_accessed")) for v in vals)})
    write_csv(OUT/"summary_per_cell_seed.csv",summaries); write_csv(OUT/"summary_per_cell_fold.csv",rows)
    risk_rows=[]; parameter_rows=[]; runtime_rows=[]
    for row in rows:
        run_root=ROOT/str(row.get("run_root",""))
        risk_path=run_root/"source_domain_risk.csv"
        if risk_path.is_file():
            with risk_path.open(encoding="utf-8-sig",newline="") as handle:
                for risk in csv.DictReader(handle):
                    risk_rows.append({"cell":row["cell"],"fold":row["fold"],"seed":row["seed"],**risk})
        parameter_rows.append({"cell":row["cell"],"fold":row["fold"],"seed":row["seed"],"parameter_count":row.get("parameter_count","REUSED")})
        runtime_rows.append({"cell":row["cell"],"fold":row["fold"],"seed":row["seed"],"wall_time_seconds":row.get("wall_time_seconds","REUSED")})
    write_csv(OUT/"source_domain_risk.csv",risk_rows,fields=["cell","fold","seed","domain","battery_count","risk_mape_percent"])
    write_csv(OUT/"parameter_counts.csv",parameter_rows)
    write_csv(OUT/"runtime.csv",runtime_rows)
    by_cell={c:[r for r in rows if r["cell"]==c] for c in ("A0_ANCHOR_BASE",)+CELLS}
    summary_by=[]
    for c in ("A0_ANCHOR_BASE",)+CELLS:
        vals=by_cell[c]; summary_by.append({"cell":c,"fold_count":len(vals),"mean_dataset_macro_mape_percent":float(np.mean([float(v["dataset_macro_mape_percent"]) for v in vals])) if vals else float("nan"),"outer_test_accessed":any(bool(v.get("outer_test_accessed")) for v in vals)})
    write_csv(OUT/"summary_by_cell.csv",summary_by)
    means={r["cell"]:float(r["mean_dataset_macro_mape_percent"]) for r in summary_by}; a0={r["fold"]:float(r["dataset_macro_mape_percent"]) for r in by_cell["A0_ANCHOR_BASE"]}
    pmeans={c:float(np.mean([float(r["dataset_macro_mape_percent"]) for r in by_cell[c]])) for c in CELLS}; strongest=min(("P0_RAW_AUX_CONTROL","P1_GLOBAL_CENTERED_CONTROL","P2_SELF_RELATIVE_CONTROL"),key=lambda c:pmeans[c])
    p3={r["fold"]:float(r["dataset_macro_mape_percent"]) for r in by_cell["P3_PHENOTYPE_EVOLUTION"]}; controls={c:{r["fold"]:float(r["dataset_macro_mape_percent"]) for r in by_cell[c]} for c in CELLS[:3]}
    p3_a0={f:a0[f]-p3[f] for f in FOLDS}; p3_ctrl={f:controls[strongest][f]-p3[f] for f in FOLDS}
    gate={"screen_seed":2024,"strongest_matched_control":strongest,"strongest_control_mean_mape_percent":pmeans[strongest],"p3_mean_mape_percent":means.get("P3_PHENOTYPE_EVOLUTION",float("nan")),"a0_mean_mape_percent":means.get("A0_ANCHOR_BASE",float("nan")),"p3_gain_vs_a0_pp":means.get("A0_ANCHOR_BASE",float("nan"))-means.get("P3_PHENOTYPE_EVOLUTION",float("nan")),"p3_gain_vs_strongest_control_pp":pmeans[strongest]-pmeans.get("P3_PHENOTYPE_EVOLUTION",float("nan")),"p3_positive_folds_vs_a0":int(sum(v>0 for v in p3_a0.values())),"p3_positive_folds_vs_strongest_control":int(sum(v>0 for v in p3_ctrl.values())),"p3_fold_gains_vs_a0_pp":p3_a0,"p3_fold_gains_vs_strongest_control_pp":p3_ctrl,"outer_test_accessed":False}
    gate["p3_not_worse_than_p1_or_p2"] = all(p3[f]-controls["P1_GLOBAL_CENTERED_CONTROL"][f] <= 0.03 and p3[f]-controls["P2_SELF_RELATIVE_CONTROL"][f] <= 0.03 for f in FOLDS)
    gate["p3_no_severe_a0_regression"] = min(p3_a0.values()) >= -0.10
    gate["status"]="PASS" if (gate["p3_gain_vs_a0_pp"]>=0.05 and gate["p3_positive_folds_vs_a0"]>=3 and gate["p3_gain_vs_strongest_control_pp"]>=0.02 and gate["p3_positive_folds_vs_strongest_control"]>=3 and gate["p3_not_worse_than_p1_or_p2"] and gate["p3_no_severe_a0_regression"]) else "FAIL"
    write_json(OUT/("SCREEN_DECISION.json" if screen else "CONFIRMATION_DECISION.json"),gate)
    if screen and gate["status"]=="FAIL":
        write_json(OUT/"FINAL_DECISION.json",{"status":"SAED1_NOT_SUPPORTED","screen":gate,"outer_test_accessed":False}); placeholder_diagnostics("SAED1 seed-2024 screening gate failed")
    return gate


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--seed",type=int,default=2024); parser.add_argument("--folds",nargs="*",default=list(FOLDS)); parser.add_argument("--epochs",type=int,default=None); parser.add_argument("--smoke",action="store_true"); args=parser.parse_args()
    if not args.folds or not set(args.folds).issubset(set(FOLDS)): raise SystemExit(f"folds must be subset of {FOLDS}")
    if args.seed!=2024 and (not (OUT/"SCREEN_DECISION.json").is_file() or json.loads((OUT/"SCREEN_DECISION.json").read_text(encoding="utf-8")).get("status")!="PASS"): raise SystemExit("SAED1 confirmation is locked until the seed-2024 screen passes")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="saed1_smoke_") as temp:
            train_cell(args.folds[0],CELLS[0],2024,device,Path(temp),2)
        return 0
    rows=[load_a0(f,args.seed) for f in args.folds]
    for cell in CELLS:
        for fold in args.folds: rows.append(train_cell(fold,cell,args.seed,device,OUT,args.epochs))
    if args.seed==2024: aggregate(rows,screen=True)
    else:
        # Confirmation rows are aggregated together with the already completed screen.
        existing=[]
        for seed in (2024,42,3407):
            existing.extend(load_a0(f,seed) for f in FOLDS)
            if seed==2024:
                existing.extend(read_run_row(c,f,seed) for c in CELLS for f in FOLDS)
            elif seed==args.seed:
                existing.extend(read_run_row(c,f,seed) for c in CELLS for f in FOLDS)
        aggregate(existing,screen=False)
        write_json(OUT/"FINAL_DECISION.json",{"status":"SAED1_CONFIRMATION_REQUIRES_REVIEW","confirmation":json.loads((OUT/"CONFIRMATION_DECISION.json").read_text(encoding="utf-8")),"outer_test_accessed":False})
    return 0


if __name__=="__main__": raise SystemExit(main())
