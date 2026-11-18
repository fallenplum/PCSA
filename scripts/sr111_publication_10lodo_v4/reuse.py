"""Bind the original baselines without rerunning historical snapshots."""
import argparse
import csv
from pathlib import Path

from . import common as c, io
from .model import initialized_model
from .train import configuration


def authenticate_fuse():
    root = c.path_setting("PCSA_V4_BENCHMARK")
    private = c.path_setting("PCSA_V4_FUSE_ARCHIVE")
    public = root / "results/viq_only_10lodo_norm_fuse_v1"
    seal_path = public / "SOURCE_SELECTIONS_SEALED.json"
    seal = c.read(seal_path)
    old_audit = c.read(c.REPORT / "FUSE_HISTORICAL_AUTHENTICATION.json")
    expected = {row["file"]: row for row in old_audit["rows"] if row["file"].startswith("FUSE")}
    matches = {}
    for seed in c.SEEDS:
        model, build = initialized_model(dict(arm="F", seed=seed))
        del model.physical_adapter
        from scripts.signal_only_4lodo_epo.model import parameter_hash
        matches[seed] = (build["original_PM16_initial_state_sha256"], parameter_hash(model))
    units = []
    for fold in c.FOLDS:
        for seed in c.SEEDS:
            name = f"FUSE__outer_{fold}__seed_{seed}"
            receipt = public / "evaluation_receipts" / f"{name}.json"
            fit_path = public / "fits" / receipt.name
            archive = private / "evaluations" / name / "target.npz"
            evaluation, fit = c.read(receipt), c.read(fit_path)
            target = evaluation["outputs"]["target"]
            original = expected[receipt.name]
            cfg = configuration("F")
            config_keys = ("learning_rate", "weight_decay", "eps", "betas", "microbatch",
                           "batch_size", "dropout", "auxiliary_cutoffs", "auxiliary_cutoff_weight",
                           "max_successful_updates", "gradient_clip", "minimum_successful_updates",
                           "full_effective_batch_denominators", "initial_state_eligible_for_selection",
                           "early_stopping")
            assert all(cfg[key] == fit["configuration"][key] for key in config_keys)
            assert all(fit["configuration"][key] == "encoded" for key in ("anchor_loss_scale", "query_loss_scale"))
            assert fit["configuration"]["precision"] == "FP32"
            assert fit["configuration"]["source_selection"] == "full_K100_native_point_weighted_MAPE"
            assert matches[seed] == (fit["build"]["original_PM16_initial_state_sha256"],
                                     fit["build"]["initial_state_sha256"])
            assert fit["build"]["parameters"] == 108781 and fit["build"]["output_scale"] == "encoded"
            assert evaluation["unit"] == fit["unit"] and fit["unit"]["name"] == name
            assert (seal["fit_receipt_sha256"][name] == c.sha(fit_path)
                    and evaluation["source_selection_seal_sha256"] == c.sha(seal_path)
                    and evaluation["selected_checkpoint_sha256"] == fit["selected_checkpoint_sha256"]
                    and evaluation["target_used_for_selection"] is False and not seal["target_scored"])
            assert c.sha(receipt) == original["sha256"] and original["status"] == "COMPLETE"
            assert c.sha(archive) == target["archive_sha256"]
            assert fit["scaler_sha256"] == io.benchmark_metadata()[fold, "scaler.json"]
            assert 0 < fit["selected_update"] <= fit["successful_updates"] <= 4000
            units.append(dict(model="F0", fold=fold, seed=seed, selected_update=fit["selected_update"],
                              selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                              successful_updates=fit["successful_updates"],
                              archive_sha256=target["archive_sha256"], receipt_sha256=c.sha(receipt),
                              source_seal_sha256=c.sha(seal_path), fit_receipt_sha256=c.sha(fit_path),
                              raw_scaler_sha256=fit["scaler_sha256"],
                              reference_scaler_sha256=io.benchmark_metadata()[fold, "reference_scaler.json"],
                              split_role_sha256=io.benchmark_metadata()[fold, "roles.json"],
                              disposition="REUSE", archive=str(archive), receipt=str(receipt)))
    c.write(c.PRIVATE / "FUSE_REUSE_PRIVATE.json", units)
    c.write(c.REPORT / "FUSE_REUSE_CERTIFICATION.json", dict(
        status="ALL_30_FUSE_TARGET_ARCHIVES_CERTIFIED", fits_to_rebuild=0,
        source_target_predictions_decoded=0, evaluations_rerun=0, units=[
            {key: value for key, value in row.items() if key not in ("archive", "receipt")}
            for row in units]))
    print("FUSE_REUSE_30_AUTHENTICATED", flush=True)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, header)
        writer.writeheader()
        writer.writerows(rows)


def authenticate_main_baselines(manifest_path):
    names = {"SR-111": "O", "Mamba3-Direct": "Mamba3-Direct", "TimeMixerPP-VIQ": "TimeV2"}
    rows = []
    for model in c.read(manifest_path)["models"]:
        if model["name"] not in names:
            continue
        assert model["status"] == "CERTIFIED_COMPLETE" and len(model["units"]) == 30
        for unit in model["units"]:
            result = dict(model=names[model["name"]], historical_name=model["name"],
                          fold=unit["fold"], seed=unit["seed"])
            try:
                for key in ("archive", "receipt"):
                    entry = unit[key]
                    path = Path(entry["path"])
                    if c.sha(path) != entry["sha256"]:
                        raise ValueError(f"{key} SHA differs from the certified 390-unit manifest")
                    result[key], result[key + "_sha256"] = str(path), entry["sha256"]
                receipt = c.read(result["receipt"])
                target = receipt["outputs"]["target"]
                assert receipt["target_used_for_selection"] is False
                assert target["archive_sha256"] == result["archive_sha256"]
                assert (receipt["unit"]["arm"], receipt["unit"]["fold"], receipt["unit"]["seed"]) == (
                    model["name"], unit["fold"], unit["seed"])
                for key in ("source_selection_certificate", "source_selection_seal", "fit_receipt"):
                    if key in unit:
                        entry = unit[key]
                        assert c.sha(entry["path"]) == entry["sha256"]
                        result[key + "_sha256"] = entry["sha256"]
                result.update(disposition="REUSE",
                              selected_checkpoint_sha256=receipt["selected_checkpoint_sha256"],
                              selected_update=receipt.get("selected_update"),
                              raw_scaler_sha256=io.benchmark_metadata()[unit["fold"], "scaler.json"],
                              reference_scaler_sha256=io.benchmark_metadata()[unit["fold"], "reference_scaler.json"],
                              split_role_sha256=io.benchmark_metadata()[unit["fold"], "roles.json"],
                              historical_algorithm_sha256=model["algorithm_identity"])
            except (OSError, ValueError, AssertionError, KeyError) as error:
                result.update(disposition="MISSING", failure=type(error).__name__)
            rows.append(result)
    assert len(rows) == 90
    c.write(c.PRIVATE / "BASELINE_REUSE_PRIVATE.json", rows)
    print("BASELINE_REUSE_VERIFIED", sum(row["disposition"] == "REUSE" for row in rows), "/90", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--manifest", type=Path)
    options = parser.parse_args()
    if options.fuse:
        authenticate_fuse()
    else:
        authenticate_main_baselines(options.manifest)
