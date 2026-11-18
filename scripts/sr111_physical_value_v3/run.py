"""Bounded physical-value experiment runner with source sealing before new target access."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch

from scripts.sr111_physical_view_v1 import evaluate as scoring
from scripts.signal_only_4lodo_epo.metrics import score as original_score
from . import common as c, io
from .model import initialized_model
from .train import fit


def freeze(device):
    from .prepare import run_acceptance

    if (c.REPORT / "EXPERIMENT_LOCK.json").exists():
        return c.verify_lock()
    acceptance = run_acceptance(device=device)
    local = [
        c.CONFIG / "SPEC.json",
        c.CONFIG / "UNITS.json",
        c.REPORT / "ACCEPTANCE.json",
    ]
    local += [
        c.ROOT / "scripts" / c.NAME / name
        for name in (
            "common.py",
            "io.py",
            "model.py",
            "train.py",
            "prepare.py",
            "run.py",
        )
    ]
    lock = dict(
        status="READY_FOR_24_SOURCE_FITS",
        units=c.units(),
        new_fits=24,
        max_successful_updates=96000,
        initializations=acceptance["initializations"],
        source_role_artifacts=acceptance["source_role_artifacts"],
        local_sha256={
            path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in local
        },
    )
    c.write(c.REPORT / "EXPERIMENT_LOCK.json", lock)
    c.verify_lock()
    print("24_UNIT_EXECUTION_LOCK_SEALED", flush=True)
    return lock


def seal_source():
    c.verify_lock()
    receipts = c.source_receipts(complete=True)
    path = c.REPORT / "SOURCE_SELECTIONS_SEALED.json"
    if path.exists():
        return c.verify_source_seal()
    updates = sum(
        c.read(c.PUBLIC / "fits" / (name + ".json"))["successful_updates"]
        for name in receipts
    )
    if updates > 96000:
        raise ValueError("Registered successful update cap exceeded")
    seal = dict(
        status="ALL_24_SOURCE_SELECTIONS_SEALED",
        lock_sha256=c.sha(c.REPORT / "EXPERIMENT_LOCK.json"),
        fit_receipt_sha256=receipts,
        successful_updates=updates,
        new_target_predictions_before_seal=0,
        sealed_utc=datetime.now(timezone.utc).isoformat(),
    )
    c.write(path, seal)
    return c.verify_source_seal()


def evaluate_unit(unit, device):
    seal = c.verify_source_seal()
    name = unit["name"]
    root = c.PRIVATE / "evaluations" / name
    receipt_path = c.PUBLIC / "evaluation_receipts" / (name + ".json")
    archive_path = root / "target.npz"
    source = c.read(c.PUBLIC / "fits" / (name + ".json"))
    identity = dict(
        unit=unit,
        lock_sha256=seal["lock_sha256"],
        source_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
        selected_checkpoint_sha256=source["selected_checkpoint_sha256"],
    )
    if receipt_path.is_file():
        existing = c.read(receipt_path)
        if any(existing[key] != value for key, value in identity.items()) or (
            c.sha(archive_path) != existing["roles"]["target"]["archive_sha256"]
        ):
            raise ValueError("Existing VALUE evaluation identity mismatch")
        return existing
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    pack = io.load_data(unit["fold"], "test")
    model, _ = initialized_model(unit, c.verify_lock())
    selected = torch.load(
        c.PRIVATE / "fits" / name / "selected.pt",
        map_location="cpu",
        weights_only=False,
    )
    if (
        selected["unit"] != unit
        or selected["lock_sha256"] != seal["lock_sha256"]
        or selected["state"]["update"] != source["selected_update"]
    ):
        raise ValueError("VALUE selected checkpoint metadata mismatch")
    model.load_state_dict(selected["model"], strict=True)
    model = model.to(device).eval()
    source_pack = io.load_data(unit["fold"], "val")
    reproduced = io.predict(model, source_pack, device=device)
    with np.load(
        c.PRIVATE / "fits" / name / "source_validation.npz", allow_pickle=False
    ) as saved:
        source_replay = {}
        for key in ("queries", "anchor", "prediction"):
            source_replay[key] = float(np.max(np.abs(saved[key] - reproduced[key])))
            np.testing.assert_allclose(
                saved[key], reproduced[key], atol=2e-6, rtol=1e-5
            )
    prediction = io.predict(model, pack, device=device)
    arguments = (
        prediction["prediction"],
        pack["target_encoded"],
        pack["score_mask"],
        pack["domains"],
        pack["ids"],
    )
    new, rows = scoring.score_soh(*arguments)
    original, reference_rows = original_score(*arguments)
    support = {
        (row["battery_id"], row["window"]): row["points"]
        for row in rows
        if row["points"]
    }
    assert support == {
        (row["battery_id"], row["window"]): row["points"] for row in reference_rows
    }
    errors = []
    for window, values in new.items():
        for metric in ("MAPE", "MAE", "RMSE"):
            candidate = values["domain_equal"][metric]
            control = original[window][metric]
            if candidate is None or control is None:
                assert candidate is None and control is None
            else:
                errors.append(abs(candidate - control))
    assert max(errors, default=0) <= 1e-12
    fields = dict(
        prediction,
        **{
            key: pack[key]
            for key in (
                "ids",
                "domains",
                "target_encoded",
                "score_mask",
                "loss_mask",
                "anchor_label_encoded",
                "anchor_capacity_state",
                "query_records",
            )
        },
    )
    root.mkdir(parents=True, exist_ok=True)
    scoring._save_arrays(archive_path, fields)
    result = dict(
        status="COMPLETE",
        **identity,
        source_selected_prediction_replay=source_replay,
        roles={
            "target": dict(
                metrics=new,
                archive_sha256=c.sha(archive_path),
                legal_anchor_cells=int((pack["anchor_capacity_state"] == 1).sum()),
                independent_old_evaluator_max_absolute_difference=max(
                    errors, default=0
                ),
            )
        },
        target_used_for_selection=False,
        inference_device=str(device),
        wall_seconds=time.perf_counter() - started,
        additional_optimizer_updates=0,
    )
    c.write(receipt_path, result)
    print("VALUE_TARGET_COMPLETE", name, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("prepare", "source", "seal", "evaluate", "final", "all"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--unit", action="append")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue authenticated existing fit states.",
    )
    options = parser.parse_args()
    units = c.units()
    if options.unit:
        subset = [unit for unit in units if unit["name"] in options.unit]
        if len(subset) != len(options.unit) or options.stage not in (
            "source",
            "evaluate",
        ):
            parser.error(
                "--unit requires unique registered units and source/evaluate stage"
            )
        units = subset
    if options.stage == "prepare" or (
        options.stage == "all" and not (c.REPORT / "EXPERIMENT_LOCK.json").is_file()
    ):
        freeze(options.device)
    if options.stage in ("source", "all"):
        for unit in units:
            print("VALUE_SOURCE_BEGIN", unit["name"], flush=True)
            fit(unit, device=options.device)
            print("VALUE_SOURCE_COMPLETE", unit["name"], flush=True)
    if options.stage in ("seal", "all"):
        print(seal_source()["status"], flush=True)
    if options.stage in ("evaluate", "all"):
        for unit in units:
            evaluate_unit(unit, options.device)
    if options.stage in ("final", "all"):
        from .analysis import run_analysis

        c.verify_source_seal()
        print(run_analysis(c.ORIGINAL, c.PARENT)["status"], flush=True)
        from .residual_off import run_diagnostics

        run_diagnostics(device=options.device, microbatch=8)


if __name__ == "__main__":
    main()
