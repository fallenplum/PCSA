"""One registered same-fit checkpoint continuation; frozen numerical body reused."""
from __future__ import annotations

import copy
import hashlib
import inspect
import random

import numpy as np
import torch

import run_reference_transfer as original


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def resume_epoch_start(checkpoint):
    epoch, best = checkpoint["epoch"], checkpoint["best_epoch"]
    need(isinstance(epoch, int) and isinstance(best, int) and 1 <= best <= epoch <= 40, "INVALID_SAVED_EPOCH_OR_SELECTION_CURSOR")
    # The failing call precedes the original patience check, so execute it now.
    return 41 if epoch-best >= 10 else epoch+1


def restore_training_state(model, optimizer, generator, checkpoint):
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    rng = checkpoint["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    generator.set_state(rng["shuffle_generator"])
    result = {"model_state_exact": equal_state(model.state_dict(), checkpoint["model_state"]),
              "optimizer_state_exact": equal_state(optimizer.state_dict(), checkpoint["optimizer_state"]),
              "python_rng_exact": equal_state(random.getstate(), rng["python"]),
              "numpy_rng_exact": equal_state(np.random.get_state(), rng["numpy"]),
              "torch_rng_exact": torch.equal(torch.get_rng_state(), rng["torch"]),
              "shuffle_rng_exact": torch.equal(generator.get_state(), rng["shuffle_generator"]),
              "model_state_sha256": original.c.old.state_sha(model),
              "checkpoint_epoch": checkpoint["epoch"], "checkpoint_optimizer_updates": checkpoint["attempt"]["optimizer_updates"],
              "next_epoch": resume_epoch_start(checkpoint), "optimizer_steps_replayed": 0}
    need(all(result[k] for k in ("model_state_exact", "optimizer_state_exact", "python_rng_exact", "numpy_rng_exact", "torch_rng_exact", "shuffle_rng_exact")),
         "CHECKPOINT_STATE_RESTORE_NOT_EXACT")
    need(result["model_state_sha256"] == checkpoint["model_state_sha256"], "RESTORED_WEIGHT_HASH_CHANGED")
    return result


def numerical_batch_body(source):
    first = source.index("            for start in range(0, len(order), 32):")
    last = source.index("            assessed = c.old.evaluate_model(model, validation)")
    return source[first:last]


def splice_once(source, old, new):
    need(source.count(old) == 1, "FROZEN_RESUME_SOURCE_SPLICE_NOT_UNIQUE")
    return source.replace(old, new, 1)


def build_resume_source():
    frozen = inspect.getsource(original.train_neural)
    source = splice_once(frozen, "def train_neural(", "def resume_neural(")
    source = splice_once(source,
        '    if directory.exists() and any(directory.iterdir()):\n        raise RuntimeError("EXISTING_PARTIAL_ATTEMPT_NO_AUTOMATIC_RETRY")',
        '    _assert_resume_cursor(unit, directory, _resume_checkpoint, lock_sha)')
    source = splice_once(source, '(directory / "CLAIM.json").open("x"', '(directory / "ENGINEERING_RESUME_CLAIM.json").open("x"')
    first = source.index('    attempt = dict(unit_attempts=1, formal_fit_attempts=0, completed_formal_fits=0,')
    last = source.index('    started = time.monotonic()', first)
    old = source[first:last]
    source = splice_once(source, old,
        '    attempt = copy.deepcopy(_resume_checkpoint["attempt"])\n'
        '    attempt.update(engineering_continuations=1, execution_segments=2, replayed_optimizer_updates=0)\n'
        '    history, orders = copy.deepcopy(_resume_checkpoint["history"]), copy.deepcopy(_resume_checkpoint["orders"])\n'
        '    best_score, best_epoch = _resume_checkpoint["best_score"], _resume_checkpoint["best_epoch"]\n')
    source = splice_once(source, '    current_epoch = 0', '    current_epoch = _resume_checkpoint["epoch"]')
    source = splice_once(source, '        generator = torch.Generator().manual_seed(unit["seed"])',
        '        generator = torch.Generator().manual_seed(unit["seed"])\n'
        '        _resume_need(initial == _resume_checkpoint["initial_state_sha256"] and\n'
        '                     head_initial == _resume_checkpoint["common_head_initial_sha256"],\n'
        '                     "CONTINUATION_INITIALIZATION_IDENTITY_CHANGED")\n'
        '        _restored = _restore_training_state(model, optimizer, generator, _resume_checkpoint)\n'
        '        c.jwrite(directory / "ENGINEERING_RESTORE_CHECK.json", _restored)')
    source = splice_once(source, '        for epoch in range(1, 41):', '        for epoch in range(_resume_epoch_start(_resume_checkpoint), 41):')
    source = splice_once(source, '        gradient = _gradient_report(parameters, seen, nonzero)',
        '        gradient = _gradient_report(parameters, seen, nonzero)\n'
        '        gradient.update(evidence_scope="resumed_segment_lower_bound_of_full_fit",\n'
        '                        prefix_gradient_accumulation_not_saved=True,\n'
        '                        evidence_start_epoch=_resume_checkpoint["epoch"]+1,\n'
        '                        evidence_stop_epoch=attempt["completed_epochs"],\n'
        '                        prefix_optimizer_updates=_resume_checkpoint["attempt"]["optimizer_updates"])')
    source = splice_once(source,
        '        if (gradient["connected_parameter_tensors"] != gradient["parameter_tensors"] or\n'
        '                gradient["ever_nonzero_parameter_tensors"] != gradient["parameter_tensors"]):',
        '        if (attempt["optimizer_updates"] > _resume_checkpoint["attempt"]["optimizer_updates"] and\n'
        '                (gradient["connected_parameter_tensors"] != gradient["parameter_tensors"] or\n'
        '                 gradient["ever_nonzero_parameter_tensors"] != gradient["parameter_tensors"])):')
    source = splice_once(source,
        '                 nonzero_scalar_scope="empirical_gradients_under_fixed_query_mask_not_effective_capacity",',
        '                 nonzero_scalar_scope="resumed_segment_lower_bound_prefix_not_saved",\n'
        '                 historical_IO_interruptions=1, engineering_continuations=1, replayed_optimizer_updates=0,')
    source = splice_once(source, '        c.jwrite(receipt_path, receipt)',
        '        receipt.update(engineering_continuation=_resume_provenance, historical_IO_interruptions=1,\n'
        '                       elapsed_seconds_scope="resumed_execution_segment_only", replayed_optimizer_updates=0)\n'
        '        c.jwrite(receipt_path, receipt)')
    need(numerical_batch_body(frozen) == numerical_batch_body(source), "NUMERICAL_BATCH_BODY_MUST_REMAIN_LITERAL_IDENTICAL")
    return frozen, source


def generated_identity():
    frozen, generated = build_resume_source()
    return {"frozen_training_function_sha256": hashlib.sha256(frozen.encode()).hexdigest(),
            "generated_resume_function_sha256": hashlib.sha256(generated.encode()).hexdigest(),
            "unchanged_numerical_batch_body_sha256": hashlib.sha256(numerical_batch_body(frozen).encode()).hexdigest(),
            "batch_body_literal_equal": True}


def create_resumer(checkpoint, provenance, assert_cursor):
    _, source = build_resume_source()
    namespace = dict(vars(original))
    namespace.update(copy=copy, _resume_checkpoint=checkpoint, _resume_provenance=provenance,
                     _assert_resume_cursor=assert_cursor, _restore_training_state=restore_training_state,
                     _resume_epoch_start=resume_epoch_start, _resume_need=need)
    exec(compile(source, "<registered same-fit exact-cursor continuation>", "exec"), namespace)
    return namespace["resume_neural"]
