"""Target-only launch adapter for the explicit90-V1/30-TimeV2 source gate.

The original FP64 runtime, numerical rule and thirty source receipts retain
their bytes. Only this isolated process temporarily binds its imported source
gate to the registered merged gate. No model operator is replaced here.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib
import importlib.util
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_runtime(project):
    sys.path.insert(0, str(Path(project).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    path = Path(__file__).with_name("runtime.py")
    spec = importlib.util.spec_from_file_location("_pcsa_samba_fp64_original_target_runtime", path)
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    require(runtime.old.ROOT.resolve() == Path(project).resolve(), "EXACT_SAMBA_PROJECT_REQUIRED")
    return runtime


def gate_identity(runtime):
    from scripts.viq10lodo_merged_adaptation import common as merged
    merged.verify_lock()
    lock = runtime.verify_execution()
    path = runtime.PUBLIC / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = runtime.read(path)
    require(seal.get("status") == "ALL_30_SOURCE_FP64_EVALUATIONS_SEALED"
            and seal.get("execution_lock_sha256") == runtime.sha(runtime.PUBLIC / "EXECUTION_LOCK.json")
            and seal.get("rule_sha256") == lock["rule_sha256"]
            and seal.get("target_scored") is False
            and seal["units"] == runtime.source_seal_units(lock), "ALL30_FP64_SOURCE_SEALED_REQUIRED")
    return dict(status="MERGED_SOURCE_GATE_ADAPTER_LOCKED",
        adapter_sha256=runtime.sha(Path(__file__)),
        original_runtime_sha256=runtime.sha(Path(__file__).with_name("runtime.py")),
        original_FP64_execution_lock_sha256=runtime.sha(runtime.PUBLIC / "EXECUTION_LOCK.json"),
        original_FP64_worker_code_sha256=lock["worker_code_sha256"],
        original_samba30_source_seal_sha256=runtime.sha(path),
        merged_matrix_lock_sha256=merged.sha(merged.lock_path()),
        merged_evaluator_sha256=merged.sha(merged.ROOT / "scripts/viq10lodo_merged_adaptation/evaluate.py"),
        original_v1_evaluator_sha256=merged.sha(merged.ROOT / "scripts/viq10lodo_source_adaptation/evaluate.py"),
        adapted_source_matrix=dict(original_V1_units=90, TimeV2_units=30, total_units=120),
        original_source_receipts_rewritten=False, numerical_rule_changed=False,
        selected_checkpoints_reselected=False, new_training_jobs=0, new_optimizer_updates=0,
        replacement_scope="source_gate_function_binding_in_this_launcher_process_only")


def prepare(runtime):
    expected = gate_identity(runtime)
    path = runtime.PUBLIC / "MERGED_TARGET_GATE_ADAPTER.json"
    if path.is_file():
        require(runtime.read(path) == expected, "EXISTING_SAMBA_TARGET_GATE_ADAPTER_CHANGED")
    else:
        runtime.write(path, expected)
    return expected


def verify_adapter(runtime):
    path = runtime.PUBLIC / "MERGED_TARGET_GATE_ADAPTER.json"
    require(path.is_file() and runtime.read(path) == gate_identity(runtime),
            "REGISTERED_SAMBA_TARGET_GATE_ADAPTER_REQUIRED")
    return runtime.sha(path)


@contextmanager
def bound_merged_gate(runtime):
    from scripts.viq10lodo_merged_adaptation import evaluate as merged
    original = importlib.import_module("scripts.viq10lodo_source_adaptation.evaluate")
    previous = original.verify_all_source_gate

    def replacement():
        verify_adapter(runtime)
        return merged.verify_all_source_gate()

    original.verify_all_source_gate = replacement
    try:
        yield
    finally:
        original.verify_all_source_gate = previous


def run_one(runtime, name, device):
    certificate_sha = verify_adapter(runtime)
    from scripts.viq10lodo_merged_adaptation.evaluate import verify_all_source_gate
    merged_source_sha = verify_all_source_gate()
    unit = next(unit for unit in runtime.units() if unit["name"] == name)
    with bound_merged_gate(runtime):
        result = runtime.run_unit(unit, "target", device)
    require(result["target_release_seals"]["adapted120_source_seal_sha256"] == merged_source_sha,
            "SAMBA_TARGET_NOT_BOUND_TO_MERGED_SOURCE_SEAL")
    result = dict(result, merged_target_gate_adapter_sha256=certificate_sha,
                  merged_target_launcher_sha256=runtime.sha(Path(__file__)))
    runtime.write(runtime.PUBLIC / "target_receipts" / (name + ".json"), result)
    runtime.verify_completed(unit, "target", runtime.verify_execution())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--name")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    runtime = load_runtime(args.project)
    if args.prepare:
        result = prepare(runtime)
    else:
        import torch
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        result = run_one(runtime, args.name, args.device)
    print("SAMBA_MERGED_TARGET", result["status"], flush=True)


if __name__ == "__main__":
    main()
