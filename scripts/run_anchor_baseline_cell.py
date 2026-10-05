"""Run one formal anchor-coordinate baseline cell.

The native BatteryMFormer/CPTransformer architecture and all locked optimizer
settings are reused.  Only the supervised target coordinate changes: the
model predicts future normalized SOH relative to the last visible prefix SOH,
then the evaluator reconstructs absolute SOH before computing metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
from paper_bdtf.core import (
    DATA,
    ROOT,
    read_json,
    sha256,
    split_manifest,
    materialize_fold_corpus,
    write_json,
)

sys.path.insert(0, str(ROOT / "scripts"))
from run_paper_cell import (  # noqa: E402
    baseline_command,
    baseline_config_path,
    checkpoint_file,
    run,
)


MODELS = ("BatteryMFormer", "CPTransformer")
ANCHOR_PROTOCOL = {
    "name": "paper_lodo_anchor_v1",
    "coordinate": "future_normalized_soh_minus_last_visible_normalized_soh",
    "reconstruction": "prediction_plus_last_visible_normalized_soh",
    "architecture_change": "none",
    "optimizer_change": "none",
    "selection": "same_source_validation_mape_as_absolute_baseline",
    "test_policy": "sealed_until_validation_lock_then_one_shot",
}


def anchor_protocol_hash() -> str:
    payload = json.dumps(ANCHOR_PROTOCOL, sort_keys=True, separators=(",", ":"))
    import hashlib

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def output_dir(dataset: str, model: str, seed: int, output_root: Path) -> Path:
    return output_root / dataset / model / f"seed{seed}"


def build_command(
    model: str,
    seed: int,
    corpus: Path,
    output: Path,
    split_path: Path,
    *,
    epochs: int | None,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
    persistent_workers: bool,
) -> list[str]:
    configs = read_json(baseline_config_path(model))
    config = {**configs["common"], **configs[model]}
    if epochs is not None:
        config["train_epochs"] = epochs
        config["patience"] = max(1, min(int(config["patience"]), epochs))
    command = baseline_command(
        model,
        seed,
        corpus,
        output,
        config,
        split_path,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    command.extend(["--target_coordinate", "anchor"])
    return command


def primary_artifact(output: Path) -> Path:
    return output / "test_predictions/per_cell.csv"


def formal_done(output: Path, dataset: str, model: str, seed: int, corpus: Path, split_path: Path, formal: bool) -> bool:
    marker = output / "DONE.json"
    artifact = primary_artifact(output)
    if not marker.is_file() or not artifact.is_file():
        return False
    value = read_json(marker)
    return (
        value.get("status") == "complete"
        and value.get("dataset") == dataset
        and value.get("model") == model
        and int(value.get("seed", -1)) == seed
        and value.get("formal_table_eligible") is formal
        and value.get("data_sha256") == sha256(corpus)
        and value.get("split_sha256") == sha256(split_path)
        and value.get("config_sha256") == sha256(baseline_config_path(model))
        and value.get("anchor_protocol_sha256") == anchor_protocol_hash()
        and value.get("primary_artifact_sha256") == sha256(artifact)
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, choices=(42, 2024, 3407), required=True)
    parser.add_argument("--stage", choices=("li_lodo",), default="li_lodo")
    parser.add_argument("--epochs", type=int, default=None, help="Smoke-only override; formal runs omit it")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/li_lodo_anchor")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")

    corpus = materialize_fold_corpus(args.dataset, ROOT / "cache/fold_corpora")
    split_path = split_manifest(args.dataset)
    output = output_dir(args.dataset, args.model, args.seed, args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    formal = args.epochs is None
    started = time.perf_counter()
    locks = {
        "data_sha256": sha256(corpus),
        "split_sha256": sha256(split_path),
        "config_sha256": sha256(baseline_config_path(args.model)),
        "anchor_protocol_sha256": anchor_protocol_hash(),
    }
    if formal_done(output, args.dataset, args.model, args.seed, corpus, split_path, formal):
        print(f"SKIP complete {args.dataset}/{args.model}/seed{args.seed}")
        return 0

    write_json(output / "run_manifest.json", {
        "status": "running",
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "stage": args.stage,
        "target_coordinate": "anchor",
        "anchor_protocol": ANCHOR_PROTOCOL,
        "anchor_protocol_sha256": anchor_protocol_hash(),
        "locks": locks,
        "epochs_override_smoke_only": args.epochs,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "formal_table_eligible": formal,
    })
    command = build_command(
        args.model,
        args.seed,
        corpus,
        output,
        split_path,
        epochs=args.epochs,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
    )
    log = output / "train.log"
    history = output / "checkpoints/training_history.pkl"
    validation_lock = output / "VALIDATION_LOCK.json"
    if not validation_lock.is_file():
        run(
            command + [
                "--validation_only",
                "--export_validation_predictions_dir",
                str(output / "validation_predictions"),
            ],
            ROOT / "baselines/BatteryMFormer",
            log,
        )
        checkpoint = checkpoint_file(output / "checkpoints")
        import pickle

        with history.open("rb") as handle:
            hist = pickle.load(handle)
        if hist.get("test_access") != "not_accessed_selection_only":
            raise RuntimeError("Anchor validation stage accessed outer test")
        write_json(validation_lock, {
            "status": "VALIDATION_LOCKED",
            "test_accessed": False,
            "target_coordinate": "anchor",
            "checkpoint_sha256": sha256(checkpoint),
            "best_epoch": int(hist["best_epoch"]),
        })

    metrics = output / "test_predictions/metrics.json"
    opened = output / "TEST_OPENED.json"
    if not metrics.is_file():
        if opened.is_file():
            raise RuntimeError(f"Test was previously opened without completion: {opened}")
        write_json(opened, {
            "status": "opened_once_after_validation_lock",
            "selection_frozen": True,
            "target_coordinate": "anchor",
            "opened_at": datetime.now(timezone.utc).isoformat(),
        })
        run(
            command + [
                "--evaluation_only",
                "--resume_existing",
                "--export_predictions_dir",
                str(output / "test_predictions"),
            ],
            ROOT / "baselines/BatteryMFormer",
            output / "test.log",
        )
    artifact = primary_artifact(output)
    if not artifact.is_file():
        raise RuntimeError(f"Anchor test artifact missing: {artifact}")
    try:
        artifact_ref = str(artifact.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        # Smoke runs intentionally use a temporary directory outside the
        # checkout; retain an absolute reference only in the throwaway marker.
        artifact_ref = str(artifact)
    write_json(output / "DONE.json", {
        "status": "complete",
        "dataset": args.dataset,
        "model": args.model,
        "seed": args.seed,
        "stage": args.stage,
        "target_coordinate": "anchor",
        "anchor_protocol": ANCHOR_PROTOCOL,
        "anchor_protocol_sha256": anchor_protocol_hash(),
        **locks,
        "formal_table_eligible": formal,
        "evidence_scope": "formal_table_anchor" if formal else "smoke_only",
        "primary_artifact": artifact_ref,
        "primary_artifact_sha256": sha256(artifact),
        "seconds": time.perf_counter() - started,
    })
    print(json.dumps(read_json(output / "DONE.json"), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
