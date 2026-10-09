"""Independent FP32 replay of every selected M8 checkpoint."""
import csv, itertools, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "compat"), str(ROOT / "scripts")]
import torch
from torch.utils.data import DataLoader
from m8_common import *
from src.models.m8_cross_architecture import M8Model, VARIANTS


def _rows(model, loader):
    model.eval(); rows=[]
    with torch.no_grad():
        for raw in loader:
            b=batch_device(raw, "cuda")
            output=model(b["curves"],b["physical"],b["cycle_mask"],b["soh_prefix"])
            full=model.full_trajectory(output)
            rows.extend(metric_rows(full.float().cpu().numpy(),b["target"].cpu().numpy(),b["target_mask"].cpu().numpy(),b["battery_id"],b["dataset"]))
    return rows


def main():
    cfg=read_json(LOCK); splits=cv_splits(); checks=[]
    for outer, seed, variant in itertools.product(cfg["cv_folds"],cfg["seeds"],VARIANTS):
        run=run_path(variant,outer,seed); marker=read_json(run/"COMPLETE.json")
        model=M8Model(variant).cuda(); state=torch.load(run/"selected_model.pt",map_location="cpu",weights_only=True); model.load_state_dict(state); model.eval()
        loader=DataLoader(SourceDataset(splits[outer]["data"],splits[outer]["assessment"],splits[outer]["stats"]),batch_size=cfg["batch_size"],shuffle=False,num_workers=0)
        replay=_rows(model,loader); stored={r["battery_id"]:r for r in csv.DictReader((run/"assessment_per_battery.csv").open(encoding="utf-8"))}
        max_abs=max(abs(float(r["mape_percent"])-float(stored[r["battery_id"]]["mape_percent"])) for r in replay)
        checks.append({"outer":outer,"seed":seed,"variant":variant,"battery_count":len(replay),"max_abs_mape_diff":max_abs,"pass":max_abs<=1e-5})
        del model; torch.cuda.empty_cache()
    out={"status":"PASS" if all(x["pass"] for x in checks) else "FAIL","formal_fits":len(checks),"checks":checks,"outer_test":"SEALED_NOT_RUN","lock_sha256":sha(LOCK)}
    write_json(ROOT/"audit/M8_SELECTED_WEIGHT_REPLAY.json",out); print(out)

if __name__ == "__main__": main()
