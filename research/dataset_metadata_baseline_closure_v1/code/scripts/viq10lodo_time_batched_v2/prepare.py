"""Seal the30-unit training-period revision after its single source probe."""
import argparse
from pathlib import Path
import time

from . import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    c.base.verify_lock()
    probe_path = c.PUBLIC / "SOURCE_PROBE.json"
    probe = c.read(probe_path)
    c.require(probe["status"] == "PASS_SOURCE_ONLY_DISCARDED_UPDATE"
              and probe["configuration"] == c.configuration(c.ARMS[0])
              and probe["base_v1_lock_sha256"] == c.sha(c.base.lock_path())
              and probe["model_adapter_sha256"] == c.sha(Path(__file__).with_name("model.py"))
              and probe["probe_code_sha256"] == c.sha(Path(__file__).with_name("probe.py"))
              and probe["debug_optimizer_updates"] == 1 and probe["formal_optimizer_updates"] == 0
              and probe["debug_weights_discarded"] is True
              and probe["target_inputs_read"] is False and probe["target_labels_read"] is False,
              "TIME_V2_REGISTERED_DISCARDED_PROBE_REQUIRED")
    prefix = "scripts/viq10lodo_time_batched_v2/"
    names = ("__init__.py", "common.py", "model.py", "engine.py", "prepare.py", "probe.py", "run_unit.py", "evaluate.py")
    code = {prefix + name: c.sha(c.ROOT / prefix / name) for name in names}
    code["scripts/viq10lodo_source_adaptation/train.py"] = c.sha(c.ROOT / "scripts/viq10lodo_source_adaptation/train.py")
    code["scripts/viq10lodo_source_adaptation/evaluate.py"] = c.sha(c.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py")
    artifacts = {c.base.lock_path().relative_to(c.ROOT).as_posix(): c.sha(c.base.lock_path()),
                 probe_path.relative_to(c.ROOT).as_posix(): c.sha(probe_path)}
    lock = dict(status="TIME_BATCHED_V2_LOCKED", units=c.units(), configuration=c.configuration(c.ARMS[0]),
                base_v1_lock_sha256=c.sha(c.base.lock_path()), code_sha256=code, artifact_sha256=artifacts,
                new_formal_units=30, successful_update_upper_bound=120000,
                training_dependency_change="one official batch-mean FFT period set for each microbatch8",
                deployment_dependency="each cell independently evaluated with internal batch1",
                original_architecture_and_untrained_state=True, batchnorm_modules=0,
                old_Time_V1_attempts_reused=False, old_Time_V1_attempt_costs_reported_separately=True,
                target_hyperparameter_search=False)
    if c.lock_path().is_file():
        c.require(c.read(c.lock_path()) == lock, "EXISTING_TIME_V2_EXECUTION_LOCK_CHANGED")
    else:
        c.write(c.lock_path(), lock)
    c.verify_lock()
    acceptance = dict(status="PASS", arm=c.ARMS[0], lock_sha256=c.sha(c.lock_path()),
        formal_optimizer_updates=0, debug_optimizer_updates=1, debug_weights_discarded=True,
        source_probe_receipt_sha256=c.sha(probe_path), source_unit=probe["unit"], source_batteries=32,
        evaluation_batch_invariance_maximum_difference=probe["evaluation_batch_invariance_maximum_difference"],
        target_labels_read=False, unix=time.time())
    acceptance_path = c.PUBLIC / "acceptance" / (c.ARMS[0] + ".json")
    if acceptance_path.is_file():
        previous = c.read(acceptance_path)
        acceptance["unix"] = previous["unix"]
        c.require(previous == acceptance, "EXISTING_TIME_V2_ACCEPTANCE_CHANGED")
    else:
        c.write(acceptance_path, acceptance)
    print("TIME_V2_LOCKED", len(c.units()), c.sha(c.lock_path()), flush=True)


if __name__ == "__main__":
    main()
