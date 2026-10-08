"""Matched cycle-level state versus signed-transition input attribution.

Reuse N16's unchanged fitting routine to preserve optimizer, sampling and
selection. Record that dependency explicitly; the model and H0 controls are
unchanged N14. Only two existing physical input slots are activated.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n16_capacity_coordinates as engine

n14, shared, n1 = engine.n14, engine.shared, engine.n1
LOCK_PATH = ROOT / "configs" / "N18_STATE_TRANSITION_TOKEN_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text())
LOCK_HASH = shared.sha256_file(LOCK_PATH)
SCRIPT_HASH = shared.sha256_file(Path(__file__))
ENGINE_HASH = shared.sha256_file(Path(engine.__file__))
OUT = ROOT / "results" / "n18_state_transition_tokens"
CELLS = tuple(LOCK["cells"])
STATS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def feature_values(soh_encoded: np.ndarray, cell: str) -> np.ndarray:
    soh = np.asarray(soh_encoded, dtype=np.float64) * .2 + .8
    if cell == CELLS[0]:
        return np.stack([soh ** 2, soh ** 3], axis=-1).astype(np.float32)
    if cell != CELLS[1]:
        raise ValueError(cell)
    values = []
    cycle = np.arange(soh.shape[-1])
    for lag in (5, 20):
        earlier = np.maximum(cycle - lag, 0)
        denominator = np.maximum(cycle - earlier, 1)
        rate = (soh - soh[..., earlier]) / denominator
        values.append(rate)
    return np.stack(values, axis=-1).astype(np.float32)


def fit_input_stats(data: dict[str, np.ndarray], train: np.ndarray, task: dict[str, str]) -> dict[str, Any]:
    key = (task["outer_fold"], task["inner_holdout"])
    if key not in STATS_CACHE:
        by_cell = {}
        for cell in CELLS:
            values = feature_values(data["soh_input"][train], cell)
            means, stds = values.mean(axis=(0, 1)), values.std(axis=(0, 1))
            stds[stds < 1e-8] = 1.0
            by_cell[cell] = {"mean": means.tolist(), "std": stds.tolist()}
        STATS_CACHE[key] = {"original": n1.fit_stats(data, train), "by_cell": by_cell}
    return STATS_CACHE[key]


class TransitionDataset(n14.CoordinateDataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray, stats: dict[str, Any], cell: str):
        super().__init__(data, indices, stats["original"], engine.BASE_CELL)
        self.transition_stats, self.transition_cell = stats["by_cell"][cell], cell

    def __getitem__(self, item: int) -> dict[str, Any]:
        row = super().__getitem__(item)
        index = int(self.indices[item])
        features = feature_values(self.data["soh_input"][index], self.transition_cell)
        values = ((features - np.asarray(self.transition_stats["mean"], dtype=np.float32)) /
                  np.asarray(self.transition_stats["std"], dtype=np.float32)).astype(np.float32)
        row["physical"][:, 1:] = torch.from_numpy(values)
        return row


def patch_engine() -> None:
    # The training implementation is reused without changing its source bytes.
    engine.LOCK, engine.LOCK_PATH, engine.LOCK_HASH = LOCK, LOCK_PATH, LOCK_HASH
    engine.SCRIPT_HASH, engine.OUT, engine.CELLS = SCRIPT_HASH, OUT, CELLS
    engine.fit_input_stats, engine.CapacityDataset = fit_input_stats, TransitionDataset


def causal_feature_audit() -> dict[str, Any]:
    sample = np.linspace(.8, 1.1, 100, dtype=np.float32)[None, :]
    gates = {}
    for cell in CELLS:
        original = feature_values(sample, cell)
        maximum = 0.0
        for cutoff in (1, 10, 25, 50, 75):
            altered = sample.copy()
            altered[:, cutoff:] += 3.0
            difference = np.max(np.abs(original[:, :cutoff] - feature_values(altered, cell)[:, :cutoff]))
            maximum = max(maximum, float(difference))
        gates[cell] = {"future_prefix_change_max_difference": maximum, "causal": maximum == 0}
    if not all(row["causal"] for row in gates.values()):
        raise RuntimeError("feature uses future prefix values")
    return {"status": "PASS", "checks": gates, "future_label_access": False,
            "note": "Synthetic feature-causality check; forecasting utility is assessed separately."}


def fit(task: dict[str, str], seed: int, cell: str, device: torch.device, out: Path, epochs: int = 40) -> dict[str, Any]:
    row = engine.fit(task, seed, cell, device, out, epochs=epochs)
    manifest_path = out / cell / n14.task_name(task) / f"seed{seed}" / "run_manifest.json"
    record = json.loads(manifest_path.read_text())
    prior_dependency = record.get("training_engine_sha256", ENGINE_HASH)
    if prior_dependency != ENGINE_HASH:
        raise RuntimeError("training implementation dependency differs")
    record["training_engine_sha256"] = ENGINE_HASH
    record["activated_physical_slots"] = [1, 2]
    record["extra_observations"] = False
    shared.write_json(manifest_path, record)
    return row


def aggregate(rows: list[dict[str, Any]]) -> None:
    for task in LOCK["development_tasks"]:
        for seed in LOCK["seeds"]:
            base, _ = engine.baseline(task, seed)
            rows.append({**base["summary_row"], "cell": "S0_H0_REUSED", "reused": True})
    shared.write_csv(OUT / "summary_per_task_seed.csv", rows)
    means = {cell: float(np.mean([r["inner_holdout_mape_percent"] for r in rows if r["cell"] == cell]))
             for cell in ("S0_H0_REUSED", *CELLS)}
    contrasts = [engine.contrast(rows, candidate, control) for candidate, control in (
        (CELLS[0], "S0_H0_REUSED"), (CELLS[1], "S0_H0_REUSED"), (CELLS[1], CELLS[0]))]
    decision = {"status": "PROMOTE_STATE_TRANSITION_INPUT_SCREEN" if contrasts[1]["passes"] and contrasts[2]["passes"]
                else "STOP_STATE_TRANSITION_INPUT_NO_STABLE_GAIN",
                "mean_inner_mape_percent": means, "comparisons": contrasts, "outer_target_accessed": False,
                "novel_final_architecture_established": False}
    shared.write_json(OUT / "DECISION.json", decision)
    shared.write_json(OUT / "COMPLETION.json", {"status": "COMPLETE", "expected_new_fits": 24,
                                                "completed_new_fits": len(rows) - 12, "baseline_fits_reused": 12,
                                                "outer_target_accessed": False, "checkpoint_retained": False,
                                                "decision": decision["status"]})
    print(json.dumps(decision), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    patch_engine()
    causality = causal_feature_audit()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        cache = (ROOT / "cache").resolve()
        with tempfile.TemporaryDirectory(prefix="n18_smoke_", dir=cache) as temp:
            out = Path(temp).resolve()
            if not out.is_relative_to(cache):
                raise RuntimeError("temporary directory escaped cache")
            for cell in CELLS:
                fit(LOCK["development_tasks"][0], LOCK["seeds"][0], cell, device, out, epochs=2)
            print(json.dumps({"smoke": "PASS", "feature_causality": causality, "outputs_deleted_on_exit": True}), flush=True)
    else:
        for task in LOCK["development_tasks"]:
            for seed in LOCK["seeds"]:
                engine.baseline(task, seed)
        shared.write_json(OUT / "FEATURE_CAUSALITY_AUDIT.json", causality)
        rows = [fit(task, seed, cell, device, OUT) for task in LOCK["development_tasks"]
                for seed in LOCK["seeds"] for cell in CELLS]
        aggregate(rows)


if __name__ == "__main__":
    main()
