"""Source-only FreeSpectrum runner for the two certified development folds.

Formal training must be launched on the server GPU. Target roles stay closed
until the joint final-validation evaluator has sealed all planned units.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scripts.eo_ddssm_p1a_p2a import common as p1a
from scripts.eo_ddssm_p1b import p1b1_runner as p1b1
from scripts.eo_ddssm_v1 import observer_r2 as obs
from scripts.eo_ddssm_v1 import r1_pipeline as r1
from scripts.eo_ddssm_v1 import training_r3 as training
from scripts.shared_degradation_state_v1.data import ROOT, read, sha, write


RESEARCH = ROOT / "research" / "eo_ddssm_final_validation"
CACHE = ROOT / ".cache" / "eo_ddssm_final_validation"
LOCK = RESEARCH / "FREESPECTRUM_SOURCE_LOCK.json"
FOLDS = ("ISU_ILCC", "MATR")
SEEDS = (2024, 1234)


def _assert_server_gpu() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("BLOCKED_NO_SERVER_GPU: FreeSpectrum training must run on a CUDA server")
    name = torch.cuda.get_device_name(0)
    if "4060" in name:
        raise RuntimeError(f"BLOCKED_LOCAL_GPU: refusing formal training on {name}")


def units() -> list[dict[str, object]]:
    return [
        {
            "name": f"{fold}__Route-10-FreeSpectrum__{seed}",
            "fold": fold,
            "seed": int(seed),
            "arm": "Route-10",
            "learnable_spectrum": True,
            "control": f"{fold}__Route-10__{seed}",
        }
        for fold in FOLDS
        for seed in SEEDS
    ]


def _verify_fixed_controls() -> dict[str, dict[str, object]]:
    """Verify the sealed P1-B1 Route-10 controls without reading targets."""
    verified: dict[str, dict[str, object]] = {}
    for fold in FOLDS:
        for seed in SEEDS:
            name = f"{fold}__Route-10__{seed}"
            fit_dir = p1b1.P1B1_FITS_DIR / name
            required = {
                filename: fit_dir / filename
                for filename in ("selected.pt", "fit.json", "history.json", "drift.json", "source_predictions.npz")
            }
            if any(not path.is_file() for path in required.values()):
                raise FileNotFoundError(f"Missing sealed P1-B1 control artifacts for {name}: {fit_dir}")
            fit = read(required["fit.json"])
            if fit.get("status") != "COMPLETE" or fit.get("target_reads") != 0:
                raise RuntimeError(f"Invalid sealed P1-B1 control receipt for {name}")
            if fit.get("unit", {}).get("arm") != "Route-10" or int(fit.get("parameters_trainable", -1)) != 101459:
                raise RuntimeError(f"P1-B1 control contract mismatch for {name}")
            artifact_shas = {filename: sha(path) for filename, path in required.items()}
            for filename, digest in artifact_shas.items():
                key = {
                    "selected.pt": "selected_checkpoint_sha256",
                    "fit.json": "fit_receipt_sha256",
                    "history.json": "history_sha256",
                    "drift.json": "drift_sha256",
                    "source_predictions.npz": "source_predictions_sha256",
                }[filename]
                if filename != "fit.json" and fit.get(key) != digest:
                    raise RuntimeError(f"P1-B1 control SHA mismatch for {name}: {filename}")
            verified[name] = {
                "fit_dir": str(fit_dir.relative_to(ROOT)),
                "selected_checkpoint_sha256": artifact_shas["selected.pt"],
                "fit_receipt_sha256": artifact_shas["fit.json"],
                "history_sha256": artifact_shas["history.json"],
                "drift_sha256": artifact_shas["drift.json"],
                "source_predictions_sha256": artifact_shas["source_predictions.npz"],
                "best_update": int(fit["best_update"]),
            }
    return verified


def write_lock() -> None:
    r4_lock = read(p1a.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    fixed_controls = _verify_fixed_controls()
    source_ids = {}
    for fold in FOLDS:
        for role in ("train", "val"):
            pack = p1a.load_authenticated_source_role(fold, role, r4_lock)
            source_ids[f"{fold}__{role}"] = pack["identity"]
    payload = {
        "status": "LOCKED_SOURCE_ONLY",
        "spec_version": "eo_ddssm_final_validation_freespectrum_v1",
        "branch_head": p1a.git_head_and_branch(),
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "units": units(),
        "target_reads": 0,
        "training_contract": {
            "optimizer": "AdamW",
            **training.ADAMW_KWARGS,
            "effective_batch": training.EFFECTIVE_BATCH,
            "microbatch": training.MICROBATCH,
            "max_steps": training.MAX_STEPS,
            "validate_every": training.VALIDATE_EVERY,
            "precision": "FP32_TF32_OFF",
        },
        "parameter_count_fixed": 101459,
        "parameter_count_free": 101463,
        "source_identities": source_ids,
        "fixed_controls": fixed_controls,
    }
    RESEARCH.mkdir(parents=True, exist_ok=True)
    write(LOCK, payload)
    print(json.dumps({"status": payload["status"], "lock_sha256": sha(LOCK), "target_reads": 0}, indent=2))


def train_source(units_csv: str | None, device_name: str) -> None:
    lock = read(LOCK)
    if lock.get("status") != "LOCKED_SOURCE_ONLY":
        raise RuntimeError("Run lock first")
    _assert_server_gpu()
    p1b1.P1B1_FITS_DIR = CACHE / "freespectrum_fits"
    requested = {x.strip() for x in units_csv.split(",")} if units_csv else {str(u["name"]) for u in units()}
    planned = {str(u["name"]): u for u in units()}
    missing = requested - set(planned)
    if missing:
        raise KeyError(f"unknown FreeSpectrum unit(s): {sorted(missing)}")
    selected = [planned[name] for name in sorted(requested)]
    r4_lock = read(p1a.R4_RESEARCH_DIR / "R4_SOURCE_EXECUTION_LOCK.json")
    scorer = training.load_certified_scorer()
    device = torch.device(device_name)
    for fold in FOLDS:
        fold_units = [u for u in selected if u["fold"] == fold]
        if not fold_units:
            continue
        cal = obs.load_fold_calibration(fold)
        train_pack = p1a.load_authenticated_source_role(fold, "train", r4_lock)
        val_pack = p1a.load_authenticated_source_role(fold, "val", r4_lock)
        train_masked = r1.load_cache(p1a.resolve_r1_static_cache_path(fold, "train", "masked", r4_lock))
        val_clean = r1.load_cache(p1a.resolve_r1_static_cache_path(fold, "val", "clean", r4_lock))
        for unit in fold_units:
            p1b1.train_p1b1_unit(
                unit,
                lock_sha=sha(LOCK),
                cal=cal,
                train_pack=train_pack,
                val_pack=val_pack,
                train_masked=train_masked,
                val_clean=val_clean,
                scorer=scorer,
                device=device,
            )
        del train_pack, val_pack, train_masked, val_clean
        torch.cuda.empty_cache()
    print(json.dumps({"status": "SOURCE_TRAINING_COMPLETE", "units": [u["name"] for u in selected]}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lock")
    train = sub.add_parser("source")
    train.add_argument("--units")
    train.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "lock":
        write_lock()
    else:
        train_source(args.units, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
