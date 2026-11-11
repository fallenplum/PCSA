"""Explicit mixed-execution source seal and target adapter over unchanged scorers."""
import argparse
from functools import lru_cache
import importlib
import importlib.util
from pathlib import Path

import torch

from . import common as c


def evaluator(registration):
    package = "scripts.viq10lodo_time_batched_v2" if registration["execution_stage"] == c.v2.STAGE else "scripts.viq10lodo_source_adaptation"
    return importlib.import_module(package + ".evaluate")


def source_rows():
    c.verify_lock()
    rows = {}
    locks = {c.v1.STAGE: c.sha(c.v1.lock_path()), c.v2.STAGE: c.sha(c.v2.lock_path())}
    for registration in c.registrations():
        unit, owner = registration["unit"], c.owner(registration)
        module = evaluator(registration)
        fit = module.fit_receipt(unit, verified_lock_sha=locks[owner.STAGE])
        replay, replay_sha = module.verified_source_replay(unit, fit)
        rows[unit["name"]] = dict(execution_stage=owner.STAGE, lock_sha256=locks[owner.STAGE],
            fit_receipt_sha256=c.sha(owner.PUBLIC / "fits" / (unit["name"] + ".json")),
            source_replay_receipt_sha256=replay_sha, selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
            selected_model_state_sha256=replay["selected_model_state_sha256"],
            source_archive_sha256=replay["outputs"]["source"]["archive_sha256"],
            source_evaluator_sha256=replay["evaluator_sha256"],
            source_execution_adapter_sha256=replay.get("execution_adapter_sha256"))
    c.require(len(rows) == 120 and sum(row["execution_stage"] == c.v1.STAGE for row in rows.values()) == 90
              and sum(row["execution_stage"] == c.v2.STAGE for row in rows.values()) == 30,
              "ALL90_V1_AND30_TIME_V2_SOURCE_REPLAYS_REQUIRED")
    return rows


def seal_all_source():
    with c.process_lock(c.PRIVATE / "source_seal.lock"):
        seal = dict(status="ALL_90_V1_30_TIME_V2_SOURCE_SELECTED", units=source_rows(),
            merged_matrix_lock_sha256=c.sha(c.lock_path()), merged_evaluator_sha256=c.sha(Path(__file__)),
            v1_lock_sha256=c.sha(c.v1.lock_path()), time_v2_lock_sha256=c.sha(c.v2.lock_path()),
            source_units=120, source_v1_units=90, source_time_v2_units=30, target_scored=False, new_optimizer_updates=0)
        path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
        if path.is_file():
            c.require(c.read(path) == seal, "EXISTING_MERGED_SOURCE_SEAL_CHANGED")
        else:
            c.write(path, seal)
        return seal


def verify_all_source_gate():
    c.verify_lock()
    path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = c.read(path)
    c.require(seal.get("status") == "ALL_90_V1_30_TIME_V2_SOURCE_SELECTED"
              and seal.get("target_scored") is False and seal.get("new_optimizer_updates") == 0
              and seal.get("merged_matrix_lock_sha256") == c.sha(c.lock_path())
              and seal.get("merged_evaluator_sha256") == c.sha(Path(__file__))
              and seal.get("v1_lock_sha256") == c.sha(c.v1.lock_path())
              and seal.get("time_v2_lock_sha256") == c.sha(c.v2.lock_path())
              and seal["units"] == source_rows(), "ALL90_V1_AND30_TIME_V2_SOURCE_SEALED_BEFORE_TARGET")
    return c.sha(path)


@lru_cache(maxsize=1)
def v1_target_instance():
    path = c.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py"
    spec = importlib.util.spec_from_file_location("scripts.viq10lodo_source_adaptation._merged_target_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_all_source_gate = verify_all_source_gate
    return module


def eval_one(registration, device="cuda", source_only=False):
    owner, unit = c.owner(registration), registration["unit"]
    source_module = evaluator(registration)
    if source_only:
        return source_module.eval_one(unit, device, True)
    verify_all_source_gate()
    if owner.STAGE == c.v2.STAGE:
        module = source_module.instance()
        module.verify_all_source_gate = verify_all_source_gate
    else:
        module = v1_target_instance()
    result = module.eval_one(unit, device, False)
    result.update(execution_stage=owner.STAGE, merged_source_matrix_lock_sha256=c.sha(c.lock_path()),
                  merged_evaluation_adapter_sha256=c.sha(Path(__file__)))
    if owner.STAGE == c.v2.STAGE:
        result["execution_adapter_sha256"] = c.sha(Path(source_module.__file__))
    owner.write(owner.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=c.v1.ARMS)
    parser.add_argument("--fold", choices=c.v1.FOLDS)
    parser.add_argument("--seed", type=int, choices=c.v1.SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--seal-source", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.seal_source:
        print("ALL90_V1_30_TIME_V2_SOURCE_SEALED", len(seal_all_source()["units"]), flush=True)
        return
    for registration in c.registrations():
        unit = registration["unit"]
        if ((args.arm is None or unit["arm"] == args.arm) and (args.fold is None or unit["fold"] == args.fold)
                and (args.seed is None or unit["seed"] == args.seed)):
            result = eval_one(registration, args.device, args.source_only)
            print("MERGED_ADAPTATION_EVALUATION", unit["name"], registration["execution_stage"], result["status"], flush=True)


if __name__ == "__main__":
    main()
