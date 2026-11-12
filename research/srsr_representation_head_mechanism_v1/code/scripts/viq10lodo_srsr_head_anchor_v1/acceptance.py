"""Finite source-only model acceptance, with zero optimizer updates."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch import nn

from . import common as c
from . import head_model
from . import anchor_model
from .model import build
from scripts.signal_only_4lodo_epo.model import _seed, parameter_hash
from scripts.signal_only_4lodo_epo.train import state_hash
from scripts.self_reference_selection.views import reference_scale
from scripts.viq10lodo_factorial_extension import model as original
from src.models.battery_mamba_prefix_future.model import isolated_cpu_seed


CUTOFFS = (40, 60, 80, 100)
QUERY_LOCK = Path("references/head_identity/SR111_QUERY_EXPERIMENT_LOCK.json")
EXPECTED_PARAMETERS = {
    "SR111-DIRECT": 114285,
    "SR000-DIRECT": 114285,
    "SR000-QUERY": 100517,
    "RLinear-VIQ": 16630,
    "SR111-AnchorRaw": 101070,
    "SR111-AnchorDeep": 101070,
}


def _close(left, right, *, exact=False):
    tolerance = 0.0 if exact else 1e-6
    torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)
    return float((left - right).abs().max()) if left.numel() else 0.0


def _gradient_norm(module):
    squares = [parameter.grad.detach().square().sum()
               for parameter in module.parameters() if parameter.grad is not None]
    return float(torch.stack(squares).sum().sqrt()) if squares else 0.0


def _atomic_torch_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _arguments(pack, arm, device, count):
    result = c.inputs_for(pack, slice(0, count), arm=arm, device=device)
    if not {"raw", "point_mask"} <= set(result) <= {"raw", "point_mask", "reference"}:
        raise AssertionError("DEPLOYMENT_INPUT_BOUNDARY_MISMATCH")
    return result


def _identity_checks():
    expected = c.read(c.ROOT / QUERY_LOCK)["initializations"]
    initializations = {}
    checks = []
    for seed in c.SEEDS:
        models = {}
        for arm in c.NEW_ARMS:
            model, metadata = build(arm, seed)
            actual = parameter_hash(model)
            assert actual == metadata["initial_state_sha256"], (arm, seed, "BUILDER_HASH_MISMATCH")
            count = sum(parameter.numel() for parameter in model.parameters())
            assert count == EXPECTED_PARAMETERS[arm], (arm, count)
            assert all(parameter.requires_grad for parameter in model.parameters())
            initializations[arm + "/" + str(seed)] = dict(metadata)
            models[arm] = model
        query_hash = parameter_hash(models["SR000-QUERY"])
        assert query_hash == expected["SR111-QUERY/" + str(seed)]["initial_state_sha256"], (
            "QUERY_MUST_EXACTLY_RESTORE_PRIOR_LINUX_INITIALIZATION", seed)
        direct_left = models["SR111-DIRECT"]
        direct_right = models["SR000-DIRECT"]
        assert state_hash(head_model.common_state(direct_left)) == state_hash(head_model.common_state(direct_right))
        with isolated_cpu_seed(_seed(seed, head_model.DIRECT_HEAD_SEED_TAG)):
            registered_direct = nn.Linear(128, 128)
        assert parameter_hash(direct_left.direct_head) == parameter_hash(registered_direct)
        assert parameter_hash(direct_right.direct_head) == parameter_hash(registered_direct)
        raw, deep = models["SR111-AnchorRaw"], models["SR111-AnchorDeep"]
        assert raw.sr_arm == deep.sr_arm == "SR-111"
        assert parameter_hash(raw.anchor_residual) == parameter_hash(deep.anchor_residual)
        for model in (raw, deep):
            assert bool((model.anchor_residual[-1].weight == 0).all())
            assert bool((model.anchor_residual[-1].bias == 0).all())
        checks.append(dict(
            seed=int(seed), query_matches_prior_full_Linux_state=True,
            direct_common_state_and_registered_head_exact=True,
            raw_deep_545_parameter_initialization_exact=True,
            all_declared_parameters_jointly_trainable=True))
        del models
    return initializations, checks


def _reference_window_check():
    physical = np.zeros((100, 2, 150, 3), dtype=np.float32)
    physical[..., 2] = np.linspace(0.0, 1.0, 150, dtype=np.float32)
    mask = np.ones(physical.shape[:-1], dtype=bool)
    before = reference_scale(physical, mask)
    assert before["valid"]
    physical[20:, ..., 2] = np.nan
    assert reference_scale(physical, mask) == before
    return dict(reference_first20_Q_locality=True, scope="synthetic_physical_array_original_reference_function")


def _raw_restore_check(arguments, device, seed):
    raw, _ = original.build("SR-000", seed, require_canonical=True)
    pm16, _ = original.build("PM16", seed, require_canonical=True)
    assert parameter_hash(raw) == parameter_hash(pm16)
    raw, pm16 = raw.to(device).eval(), pm16.to(device).eval()
    differences = []
    with torch.no_grad():
        for cutoff in CUTOFFS:
            left = raw(**arguments, cutoff=cutoff)
            right = pm16(**arguments, cutoff=cutoff)
            differences.append(_close(left["queries"], right["queries"], exact=True))
            _close(left["anchor"], right["anchor"], exact=True)
    return dict(SR000_restores_original_PM16_forward=True, maximum_difference=max(differences))


def _module_gradients(model, arm):
    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    assert not missing, (arm, "MISSING_GRADIENT_PATH", missing)
    assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())
    names = ["frontend", "local", "condition_blocks", "condition_pool", "state_projection", "anchor_head"]
    if arm == "RLinear-VIQ":
        names = ["core", "soh_readout"]
    elif arm.endswith("DIRECT"):
        names.append("direct_head")
    else:
        names.extend(("generator_f", "decoder"))
    norms = {name: _gradient_norm(getattr(model, name)) for name in names}
    assert all(value > 0 for value in norms.values()), (arm, "ZERO_MODULE_GRADIENT", norms)
    if hasattr(model, "anchor_residual"):
        norms["anchor_residual_output"] = _gradient_norm(model.anchor_residual[-1])
        norms["anchor_residual_first_initial"] = _gradient_norm(model.anchor_residual[0])
        assert norms["anchor_residual_output"] > 0
        assert norms["anchor_residual_first_initial"] == 0
    return norms


def _arm_checks(arm, pack, count, device, seed):
    arguments = _arguments(pack, arm, device, count)
    network, metadata = build(arm, seed)
    network = network.to(device).eval()
    initial_hash = parameter_hash(network)
    prefix_checks = []
    with torch.no_grad():
        for cutoff in CUTOFFS:
            output = network(**arguments, cutoff=cutoff)
            assert output["queries"].shape == (count, 128)
            assert output["anchor"].shape == (count,)
            assert bool(torch.isfinite(output["queries"]).all() and torch.isfinite(output["anchor"]).all())
            damaged = {key: value.clone() for key, value in arguments.items()}
            for key in ("raw", "reference"):
                if key in damaged:
                    damaged[key][~damaged["point_mask"]] = torch.nan
                    damaged[key][:, cutoff:] = torch.nan
            isolated = network(**damaged, cutoff=cutoff)
            _close(output["queries"], isolated["queries"], exact=True)
            _close(output["anchor"], isolated["anchor"], exact=True)
            prefix_checks.append(dict(cutoff=cutoff, finite=True, prefix_and_invalid_nan_isolation=True))
        output = network(**arguments, return_context=True)
        order = torch.arange(128, device=device).flip(0)
        permuted = network(**arguments, query_records=network.query_records[order])["queries"]
        permutation_difference = _close(output["queries"][:, order], permuted)
        chunks = [network(**arguments, query_records=chunk)["queries"]
                  for chunk in network.query_records.split(37)]
        chunk_difference = _close(output["queries"], torch.cat(chunks, dim=1))
        single = torch.cat([network(**{key: value[index:index+1] for key, value in arguments.items()})["queries"]
                            for index in range(count)])
        torch.testing.assert_close(output["queries"], single, rtol=1e-4, atol=2e-5)
        if arm.endswith("DIRECT"):
            residual = network.direct_head(output["context"]["summary"])
            _close(output["queries"], output["anchor"][:, None] + residual, exact=True)
            anchor_check = "direct_prediction_equals_anchor_plus_single_registered_residual"
        else:
            at_cutoff = network(**arguments, query_records=torch.tensor([100], device=device))
            _close(at_cutoff["queries"][:, 0], at_cutoff["anchor"], exact=True)
            anchor_check = "query_at_cutoff_equals_single_anchor"

        missing_arguments = {key: value.clone() for key, value in arguments.items()}
        missing_arguments["point_mask"].zero_()
        for key in ("raw", "reference"):
            if key in missing_arguments:
                missing_arguments[key].fill_(torch.nan)
        missing_output = network(**missing_arguments)
        assert bool(torch.isfinite(missing_output["queries"]).all() and torch.isfinite(missing_output["anchor"]).all())
        invalid = {key: value.clone() for key, value in arguments.items()}
        location = invalid["point_mask"].nonzero()[0].tolist()
        invalid["raw"][tuple(location) + (0,)] = torch.nan
        try:
            network(**invalid)
        except (ValueError, AssertionError):
            pass
        else:
            raise AssertionError((arm, "SUPPORTED_NAN_MUST_FAIL"))

    # Probe the existing computation graph. Targets are not used or optimized.
    network.zero_grad(set_to_none=True)
    output = network(**arguments)
    (output["queries"].square().mean() + output["anchor"].square().mean()).backward()
    gradients = _module_gradients(network, arm)
    assert parameter_hash(network) == initial_hash, (arm, "BACKWARD_ALTERED_MODEL_STATE")
    restore_path = c.PRIVATE / "acceptance" / (arm + "_restore.pt")
    _atomic_torch_save(restore_path, dict(model=network.state_dict(), initial_state_sha256=initial_hash))
    restored, _ = build(arm, seed)
    saved = torch.load(restore_path, map_location="cpu", weights_only=True)
    restored.load_state_dict(saved["model"], strict=True)
    assert parameter_hash(restored) == initial_hash
    restored = restored.to(device).eval()
    with torch.no_grad():
        replay = restored(**arguments)
        _close(output["queries"], replay["queries"], exact=True)
        _close(output["anchor"], replay["anchor"], exact=True)

    anchor_recovery = None
    if hasattr(network, "anchor_residual"):
        baseline, _ = original.build("SR-111", seed, require_canonical=True)
        baseline = baseline.to(device).eval()
        with torch.no_grad():
            for cutoff in CUTOFFS:
                query = torch.cat((torch.tensor([cutoff], device=device), network.query_records))
                before = baseline(**arguments, cutoff=cutoff, query_records=query)
                after = network(**arguments, cutoff=cutoff, query_records=query, return_context=True)
                _close(before["queries"], after["queries"], exact=True)
                _close(before["anchor"], after["anchor"], exact=True)
                _close(after["anchor"], after["anchor_base"] + after["anchor_delta"], exact=True)
                assert bool((after["anchor_delta"] == 0).all())
        network.zero_grad(set_to_none=True)
        with torch.no_grad():
            network.anchor_residual[-1].weight.fill_(0.1)
            network.anchor_residual[-1].bias.fill_(0.01)
        activated = network(**arguments)
        (activated["queries"].square().mean() + activated["anchor"].square().mean()).backward()
        activated_norm = _gradient_norm(network.anchor_residual[0])
        assert activated_norm > 0
        assert all(bool(torch.isfinite(parameter.grad).all()) for parameter in network.parameters())
        anchor_recovery = dict(
            four_cutoffs_129_queries_and_anchor_bitwise_original=True,
            activated_first_layer_gradient_norm=activated_norm,
            activation_probe="manual_synthetic_last_layer_assignment_no_optimizer_update_discarded")
    return dict(
        arm=arm, parameters=metadata["parameters"], initial_state_sha256=initial_hash,
        prefix_checks=prefix_checks, all_missing_finite=True, supported_nonfinite_rejected=True,
        query_permutation_max_abs=permutation_difference, query_chunking_max_abs=chunk_difference,
        single_batch_consistency=dict(rtol=1e-4, atol=2e-5), anchor_check=anchor_check,
        initial_module_gradient_norms=gradients, independent_checkpoint_restore=True,
        restore_archive_sha256=c.sha(restore_path), anchor_zero_initialization=anchor_recovery)


def run_acceptance(device=None):
    """Return and save a source-only acceptance receipt for the execution lock."""
    started = time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    report = dict(
        status="RUNNING", optimizer_updates=0, debug_optimizer_updates=0,
        target_arrays_read=False, selected_weights_loaded=False,
        probe_models_discarded=True, acceptance_device=str(device),
        torch=str(torch.__version__), source_fold="HUST", source_role="val",
        output_units="encoded_SOH", native_transform="0.8+0.2*encoded",
        raw_cycle_certification=False)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        initializations, initialization_checks = _identity_checks()
        report.update(initializations=initializations, initialization_checks=initialization_checks,
                      old_query_lock_sha256=c.sha(c.ROOT / QUERY_LOCK))
        pack = c.load_data("HUST", "val", arm="SR111-DIRECT", include_aux_anchors=False)
        count = min(2, len(pack["ids"]))
        assert count > 0, "NONEMPTY_SOURCE_VALIDATION_REQUIRED"
        if "domains" in pack:
            assert "HUST" not in np.asarray(pack["domains"]).astype(str), "HELDOUT_HUST_IN_SOURCE_PACK"
        arguments = _arguments(pack, "SR111-DIRECT", device, count)
        report["source_samples"] = count
        report["SR000_restore"] = _raw_restore_check(arguments, device, c.SEEDS[0])
        report["reference_window"] = _reference_window_check()
        report["model_checks"] = [_arm_checks(arm, pack, count, device, c.SEEDS[0]) for arm in c.NEW_ARMS]
        report["status"] = "PASS"
        report["successful_models"] = len(report["model_checks"])
    except Exception as error:
        report.update(status="FAILED", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["wall_seconds"] = time.time() - started
        c.write(c.REPORT / "ENGINEERING_ACCEPTANCE.json", report)
    return report


if __name__ == "__main__":
    run_acceptance()
