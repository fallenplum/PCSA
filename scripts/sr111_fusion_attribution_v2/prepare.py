"""Authenticate the F0 comparison on source data before any fit."""
from copy import deepcopy
import inspect

import numpy as np
import torch

from scripts.signal_only_4lodo_epo.train import seed_training
from scripts.sr111_physical_view_v1.train import configuration as parent_configuration
from . import common as c, io
from .model import initialized_model, matched_models
from .train import configuration


def prepare(device):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    old = c.parent_lock()
    units = c.units()
    lock_path = c.REPORT / "EXPERIMENT_LOCK.json"
    if lock_path.exists():
        c.verify_lock()
        raise ValueError("F0 lock already exists. Use resume.")
    verified_sources = {}
    for fold in c.FOLDS:
        for role in ("train", "val"):
            base = c.PARENT_PRIVATE / "data" / fold / role
            for suffix in (".json", ".npz"):
                path = base.with_suffix(suffix)
                name = path.relative_to(c.PARENT).as_posix()
                digest = c.sha(path)
                if old["artifact_sha256"][name] != digest:
                    raise ValueError(f"Frozen source role artifact changed: {name}")
                verified_sources[name] = digest
    control_cfg = parent_configuration("F")
    expected = deepcopy(control_cfg)
    expected.update(arm="F0", diagnostic_forward="disabled")
    assert configuration("F0") == expected

    acceptance, inits = [], {}
    for seed in c.SEEDS:
        unit = next(unit for unit in units if unit["seed"] == seed)
        f0, init = initialized_model(unit)
        original, _ = matched_models(seed)
        state0 = f0.state_dict()
        state1 = original.state_dict()
        assert set(state1) - set(state0) == {"physical_adapter.weight"}
        assert all(torch.equal(value, state1[name]) for name, value in state0.items())
        assert torch.count_nonzero(f0.fusion.weight).item() == 0
        assert torch.count_nonzero(f0.fusion.bias).item() == 0
        for method in (f0.forward, f0.forward_physical):
            assert not {"physical_features", "physical_mask"}.intersection(inspect.signature(method).parameters)
        inits[str(seed)] = init
        f0, original = f0.to(device), original.to(device)
        for fold in c.FOLDS:
            pack = io.load_data(fold, "val")
            inputs = io.inputs(pack, slice(0, 2), device)
            shape = inputs["point_mask"].shape
            perturbation = torch.linspace(-1, 1, inputs["point_mask"].numel() * 2,
                                          device=device).reshape(*shape, 2)
            physical = dict(physical_features=perturbation,
                            physical_mask=inputs["point_mask"].clone())
            with torch.no_grad():
                f0.eval()
                original.eval()
                for cutoff in (40, 60, 80, 100):
                    actual = f0(**inputs, cutoff=cutoff)
                    reference = original(**inputs, **physical, cutoff=cutoff)
                    for key in ("queries", "anchor"):
                        torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
                try:
                    f0(**inputs, **physical)
                except TypeError:
                    pass
                else:
                    raise RuntimeError("F0 unexpectedly accepted the new physical input")
            acceptance.append(dict(fold=fold, seed=seed, role="source_validation",
                fixed_cells=2, cutoffs=[40, 60, 80, 100],
                max_forward_absolute_error=0, physical_fields_rejected=True))
        f0.train()
        original.train()
        seed_training(seed)
        f0_result = [f0(**inputs, cutoff=cutoff) for cutoff in (100, 40)]
        seed_training(seed)
        reference_result = [original(**inputs, **physical, cutoff=cutoff) for cutoff in (100, 40)]
        for left, right in zip(f0_result, reference_result):
            for key in ("queries", "anchor"):
                torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
        for model, outputs in ((f0, f0_result), (original, reference_result)):
            objective = sum(item["queries"].square().mean() + item["anchor"].square().mean()
                            for item in outputs)
            objective.backward()
        old_named = dict(original.named_parameters())
        for name, p in f0.named_parameters():
            q = old_named[name]
            if p.grad is None:
                assert q.grad is None
            else:
                torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)
        del f0, original, f0_result, reference_result
    c.write(c.REPORT / "F0_ACCEPTANCE.json", dict(status="PASS", device=str(device),
        rows=acceptance, initializations=inits, source_role_artifacts=verified_sources,
        same_old_F_fusion_and_PM16_state=True, uses_original_R_N_FUSE_class=True,
        stochastic_forward_main_then_aux_exact=True, shared_parameter_gradients_exact=True,
        original_training_contract_matched=True, optimizer_updates=0, target_arrays_read=False))
    local = [c.CONFIG / "SPEC.json", c.CONFIG / "UNITS.json", c.REPORT / "F0_ACCEPTANCE.json"]
    local += [c.ROOT / "scripts" / c.NAME / name for name in
              ("common.py", "io.py", "model.py", "train.py", "prepare.py", "run.py")]
    lock = dict(status="F0_READY_FOR_SOURCE_ONLY_TRAINING", units=units,
        new_fits=12, max_successful_updates=48000, initializations=inits,
        source_role_artifacts=verified_sources, previous_scientific_lock_sha256=
        c.read(c.CONFIG / "SPEC.json")["parent_lock_sha256"],
        local_sha256={path.relative_to(c.ROOT).as_posix(): c.sha(path) for path in local})
    c.write(lock_path, lock)
    c.verify_lock()
    print(lock["status"], c.sha(lock_path), flush=True)
