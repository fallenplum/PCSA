"""Freeze the finite 120-unit matrix without opening target data."""
import argparse
from pathlib import Path

from . import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    c.require(len(c.units()) == 120, "EXACTLY_120_SOURCE_ADAPTATION_UNITS_REQUIRED")
    for arm in c.ARMS:
        c.old.verify_lock(arm)
    prefix = "scripts/viq10lodo_source_adaptation/"
    code_names = ("__init__.py", "common.py", "model.py", "prepare.py", "train.py", "run_unit.py")
    code = {prefix + name: c.sha(c.ROOT / prefix / name) for name in code_names}
    artifacts = {}
    for arm in c.ARMS:
        path = c.old.arm_lock_path(arm)
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    for unit in c.units():
        original, path = c.original_fit(unit)
        c.require(isinstance(original.get("initial_state_sha256"), str), "SOURCE_ADAPT_INITIALIZATION_IDENTITY_MISSING")
        artifacts[path.relative_to(c.ROOT).as_posix()] = c.sha(path)
    spec = dict(stage=c.STAGE, units=c.units(), new_fits=120, successful_update_upper_bound=480000,
                configurations={arm: c.configuration(arm) for arm in c.ARMS},
                initialization="same certified original untrained parameters and heads",
                input="unchanged first100 provided_records VIQ_and_point_mask",
                source_split="unchanged prior 576-battery tenfold LODO",
                target_access="only_after_all120_source_selections_and_independent_source_replays_sealed",
                rationale="source-only budget truncation and unstable optimization; old native-budget results retained",
                target_hyperparameter_search=False)
    c.write(c.CONFIG / "SPEC.json", spec)
    artifacts[(c.CONFIG / "SPEC.json").relative_to(c.ROOT).as_posix()] = c.sha(c.CONFIG / "SPEC.json")
    lock = dict(spec, status="SOURCE_ADAPTATION_LOCKED", code_sha256=code, artifact_sha256=artifacts)
    if c.lock_path().exists():
        c.require(c.read(c.lock_path()) == lock, "EXISTING_SOURCE_ADAPT_LOCK_CHANGED")
    else:
        c.write(c.lock_path(), lock)
    c.verify_lock()
    print("SOURCE_ADAPTATION_LOCKED", len(c.units()), c.sha(c.lock_path()), flush=True)


if __name__ == "__main__":
    main()
