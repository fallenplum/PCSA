"""Source replay for TimeV2 using a separate instance of the frozen evaluator."""
import argparse
import importlib.util
from functools import lru_cache
from pathlib import Path

import torch

from . import common as c
from .engine import instance as training_instance
from .model import initialized_model


@lru_cache(maxsize=1)
def instance():
    path = c.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py"
    spec = importlib.util.spec_from_file_location(
        "scripts.viq10lodo_source_adaptation._time_batched_v2_private_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.c = c
    module.training = training_instance()
    module.initialized_model = initialized_model
    module._original_verified_source_replay = module.verified_source_replay
    module.verified_source_replay = verified_source_replay
    module.verify_all_source_gate = merged_source_gate
    return module


def merged_source_gate():
    from scripts.viq10lodo_merged_adaptation.evaluate import verify_all_source_gate
    return verify_all_source_gate()


def fit_receipt(unit, verified_lock_sha=None):
    return instance().fit_receipt(unit, verified_lock_sha=verified_lock_sha)


def verified_source_replay(unit, receipt):
    replay, digest = instance()._original_verified_source_replay(unit, receipt)
    c.require(replay.get("execution_adapter_sha256") == c.sha(Path(__file__))
              and receipt["build"].get("model_adapter_sha256") == c.sha(Path(__file__).with_name("model.py"))
              and receipt["build"].get("training_period_routing") == "official_batch_mean_per_microbatch8",
              "TIME_V2_SOURCE_EXECUTION_ADAPTER_NOT_CERTIFIED")
    return replay, digest


def source_rows():
    c.verify_lock()
    c.require(len(c.units()) == 30, "EXACT30_TIME_V2_UNITS_REQUIRED")
    lock_sha = c.sha(c.lock_path())
    rows = {}
    for unit in c.units():
        fit = fit_receipt(unit, verified_lock_sha=lock_sha)
        replay, replay_sha = verified_source_replay(unit, fit)
        rows[unit["name"]] = dict(fit_receipt_sha256=c.sha(c.PUBLIC / "fits" / (unit["name"] + ".json")),
            source_replay_receipt_sha256=replay_sha, selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
            selected_model_state_sha256=replay["selected_model_state_sha256"],
            source_archive_sha256=replay["outputs"]["source"]["archive_sha256"])
    return rows


def seal_all_source():
    with c.process_lock(c.PRIVATE / "locks" / "source_seal.lock"):
        seal = dict(status="ALL_30_TIME_V2_SOURCE_SELECTED", units=source_rows(),
                    lock_sha256=c.sha(c.lock_path()), execution_adapter_sha256=c.sha(Path(__file__)),
                    target_scored=False, new_optimizer_updates=0)
        path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
        if path.is_file():
            c.require(c.read(path) == seal, "EXISTING_TIME_V2_SOURCE_SEAL_CHANGED")
        else:
            c.write(path, seal)
        return seal


def eval_one(unit, device="cuda", source_only=False):
    result = instance().eval_one(unit, device, source_only)
    result["execution_adapter_sha256"] = c.sha(Path(__file__))
    folder = "source_replay_receipts" if source_only else "evaluation_receipts"
    c.write(c.PUBLIC / folder / (unit["name"] + ".json"), result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", choices=c.FOLDS)
    parser.add_argument("--seed", type=int, choices=c.SEEDS)
    parser.add_argument("--arm", choices=c.ARMS)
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
        print("ALL30_TIME_SOURCE_SEALED", len(seal_all_source()["units"]), flush=True)
        return
    for unit in c.units():
        if (args.fold is None or unit["fold"] == args.fold) and (args.seed is None or unit["seed"] == args.seed):
            result = eval_one(unit, args.device, args.source_only)
            print("TIME_V2_EVALUATION", unit["name"], result["status"], flush=True)


if __name__ == "__main__":
    main()
