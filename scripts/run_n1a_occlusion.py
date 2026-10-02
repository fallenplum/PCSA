"""Inference-only modality occlusion for the locked N1A V0 checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import _bootstrap  # noqa: F401
import run_n1_candidate_screen as n1
from paper_bdtf.core import ROOT, read_json, sha256, write_json
from src.models.n1_history_query import N1HistoryQueryModel
from run_n1a_input_attribution import evaluate, write_csv


CONFIG_PATH = ROOT / "configs/N1_CANDIDATE_CONFIG.json"
FOLDS = tuple(read_json(CONFIG_PATH)["development_folds"])
CONTEXT = int(read_json(CONFIG_PATH)["context_cycles"])
HORIZON = int(read_json(CONFIG_PATH)["horizon"])
OCCLUSIONS = {
    "O0_FULL": {"raw": True, "q": True, "cf": True},
    "O1_REMOVE_RAW": {"raw": False, "q": True, "cf": True},
    "O2_REMOVE_Q": {"raw": True, "q": False, "cf": True},
    "O3_REMOVE_CF": {"raw": True, "q": True, "cf": False},
    "O4_REMOVE_RAW_CF": {"raw": False, "q": True, "cf": False},
    "O5_REMOVE_Q_CF": {"raw": True, "q": False, "cf": False},
}


class OcclusionDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, np.ndarray], contract: dict[str, bool]) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.stats = stats
        self.contract = contract

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        index = int(self.indices[item])
        curves = self.data["cycle_curve_data"][index].astype(np.float32, copy=True)
        curves = (curves - self.stats["curve_mean"][None, :, None]) / self.stats["curve_std"][None, :, None]
        if not self.contract["raw"]:
            curves[:, :3, :] = 0.0
        physical_raw = np.concatenate([self.data["soh_input"][index, :, None], self.data["cycle_features"][index]], axis=-1).astype(np.float32)
        physical = (physical_raw - self.stats["physical_mean"]) / self.stats["physical_std"]
        if not self.contract["q"]:
            physical[:, 0] = 0.0
        if not self.contract["cf"]:
            physical[:, 1:] = 0.0
        return {
            "curves": torch.from_numpy(curves),
            "physical": torch.from_numpy(physical.astype(np.float32)),
            "cycle_mask": torch.from_numpy(self.data["cycle_attn_mask"][index].astype(bool)),
            "target": torch.from_numpy(self.data["soh_trajectory"][index].astype(np.float32)),
            "target_mask": torch.from_numpy(self.data["trajectory_mask"][index].astype(bool)),
            "battery_id": str(self.data["file_name"][index]),
            "dataset": str(self.data["canonical_dataset_id"][index]),
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--folds", nargs="*", default=list(FOLDS))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_root = ROOT / "results/n1a_occlusion"
    summary: list[dict[str, Any]] = []
    per_battery: list[dict[str, Any]] = []
    for fold in args.folds:
        corpus, data, split_path = n1.fold_data(fold)
        split = data["split"].astype(str)
        train_indices = np.flatnonzero(split == "train")
        val_indices = np.flatnonzero(split == "val")
        stats = n1.fit_stats(data, train_indices)
        checkpoint = ROOT / "results/n1a_input_attribution/N1A-V0_FULL" / fold / f"seed{args.seed}" / "best_model.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model = N1HistoryQueryModel("N1-C0_DIRECT", d_model=128, history_layers=4, n_heads=8, hidden_dim=256, dropout=0.1, query_count=128, context_cycles=CONTEXT, horizon=HORIZON).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        model.eval()
        for name, contract in OCCLUSIONS.items():
            dataset = OcclusionDataset(data, val_indices, stats, contract)
            loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
            rows, metrics, diagnostics, _ = evaluate(model, loader, device, collect=False)
            run_root = output_root / fold / f"seed{args.seed}" / name
            run_root.mkdir(parents=True, exist_ok=True)
            write_csv(run_root / "per_battery.csv", rows)
            write_json(run_root / "metrics.json", {**metrics, "fold": fold, "occlusion": name, "seed": args.seed, "checkpoint_sha256": sha256(checkpoint), "corpus_sha256": sha256(corpus), "split_sha256": sha256(split_path), "outer_test_accessed": False, "contract": contract, "diagnostics": diagnostics})
            summary.append({"fold": fold, "occlusion": name, "seed": args.seed, **metrics, "outer_test_accessed": False, "checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/")})
            with (run_root / "per_battery.csv").open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    per_battery.append({"fold": fold, "occlusion": name, "seed": args.seed, **row})
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)
    write_csv(output_root / "summary.csv", summary)
    write_csv(output_root / "per_battery.csv", per_battery)
    write_json(output_root / "manifest.json", {"status": "COMPLETE", "protocol": "N1A_INFERENCE_OCCLUSION", "seed": args.seed, "folds": list(args.folds), "occlusions": OCCLUSIONS, "checkpoint_source": "N1A-V0_FULL best_model.pt", "outer_test_accessed": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
