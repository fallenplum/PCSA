from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from n3_common import FOLDS, ROOT, SEED, full_trajectory, history_from_embeddings, load_fold, load_model, metric_rows, move, val_loader, encode, predict_from_history

CONDITIONS = ("normal", "reverse_content_fixed_position", "reverse_content_and_position", "shuffle_content_fixed_position", "shuffle_content_and_position", "no_position")


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main() -> None:
    rng = np.random.default_rng(3407); permutation = rng.permutation(100).tolist(); out_root = ROOT / "results/n3_order"; out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "shuffle_permutation.json").write_text(json.dumps({"seed":3407,"permutation":permutation}, indent=2), encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); summary=[]; per_battery=[]
    for fold in FOLDS:
        _, data, stats, _, val_idx = load_fold(fold); loader=val_loader(data,stats,val_idx)
        for variant in ("N3-H0_TRANSFORMER","N3-H2_MULTISCALE"):
            model=load_model(variant,fold,device)
            for condition in CONDITIONS:
                rows=[]
                with torch.no_grad():
                    for raw in loader:
                        batch=move(raw,device); encoded=encode(model,batch,device); history=history_from_embeddings(model,encoded,batch["cycle_mask"],condition,np.asarray(permutation)); anchors=predict_from_history(model,history,batch["cycle_mask"]); full=full_trajectory(model,anchors); metric_rows(model,rows,full,batch)
                dataset_means=[float(np.mean([r["mape_percent"] for r in rows if r["dataset"]==d])) for d in sorted({r["dataset"] for r in rows})]
                summary.append({"variant":variant,"fold":fold,"condition":condition,"dataset_macro_mape_percent":float(np.mean(dataset_means)),"battery_macro_mape_percent":float(np.mean([r["mape_percent"] for r in rows]))})
                per_battery.extend({"variant":variant,"fold":fold,"condition":condition,**r} for r in rows)
    write_csv(out_root/"normal.csv",[r for r in summary if r["condition"]=="normal"]); write_csv(out_root/"reverse_content_fixed_position.csv",[r for r in summary if r["condition"]=="reverse_content_fixed_position"]); write_csv(out_root/"reverse_content_and_position.csv",[r for r in summary if r["condition"]=="reverse_content_and_position"]); write_csv(out_root/"shuffle_content_fixed_position.csv",[r for r in summary if r["condition"]=="shuffle_content_fixed_position"]); write_csv(out_root/"shuffle_content_and_position.csv",[r for r in summary if r["condition"]=="shuffle_content_and_position"]); write_csv(out_root/"no_position.csv",[r for r in summary if r["condition"]=="no_position"]); write_csv(out_root/"per_battery.csv",per_battery)
    effects=[]
    for variant in ("N3-H0_TRANSFORMER","N3-H2_MULTISCALE"):
        base={(r["fold"]):r["dataset_macro_mape_percent"] for r in summary if r["variant"]==variant and r["condition"]=="normal"}
        for condition in CONDITIONS[1:]:
            vals={r["fold"]:base[r["fold"]]-r["dataset_macro_mape_percent"] for r in summary if r["variant"]==variant and r["condition"]==condition}; effects.append({"variant":variant,"condition":condition,"mean_gain_pp":float(np.mean(list(vals.values()))),"mean_delta_mape_pp":-float(np.mean(list(vals.values()))),"positive_folds":int(sum(v>0 for v in vals.values())),"fold_gains_pp":json.dumps(vals,sort_keys=True),"fold_delta_mape_pp":json.dumps({k:-v for k,v in vals.items()},sort_keys=True)})
    write_csv(out_root/"order_effects.csv",effects)


if __name__ == "__main__": main()
