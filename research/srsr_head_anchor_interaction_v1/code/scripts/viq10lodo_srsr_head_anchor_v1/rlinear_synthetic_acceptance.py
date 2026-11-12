"""Source-free CPU checks for the authenticated RLinear task wrapper."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch

from .rlinear_model import PARAMETER_COUNT, build, prefix_features
from .rlinear_official import verify_sources


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def run_acceptance():
    original_threads = torch.get_num_threads()
    original_rng = torch.random.get_rng_state().clone()
    torch.set_num_threads(2)
    try:
        generator = torch.Generator(device="cpu").manual_seed(113)
        raw = torch.randn(2, 100, 2, 150, 3, generator=generator)
        mask = torch.rand(2, 100, 2, 150, generator=generator) > 0.1
        model = build(31415).eval()
        assert torch.equal(torch.random.get_rng_state(), original_rng)
        twin = build(31415).eval()
        assert state_hash(model) == state_hash(twin)
        assert sum(p.numel() for p in model.parameters()) == PARAMETER_COUNT
        assert all(p.requires_grad for p in model.parameters())

        # Parity against the original author's complete forward, whose dummy y
        # contributes only an unused native-feature loss in this check.
        features = prefix_features(raw, mask, 100)
        with torch.no_grad():
            original_prediction, _ = model.core(features, torch.zeros(2, 129, 1200))
            wrapped_features = model.feature_prediction(features)
            torch.testing.assert_close(original_prediction, wrapped_features, rtol=0, atol=0)
            expected = model.soh_readout(original_prediction).squeeze(-1)
            result = model(raw, mask)
            torch.testing.assert_close(result["anchor"], expected[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(result["queries"], expected[:, 1:], rtol=0, atol=0)

        errors = {}
        with torch.no_grad():
            for cutoff in (40, 60, 80, 100):
                base = model(raw, mask, cutoff=cutoff)
                perturbed = raw.clone()
                perturbed[~mask] = float("nan")
                perturbed[:, cutoff:] = float("nan")
                changed = model(perturbed, mask, cutoff=cutoff)
                torch.testing.assert_close(base["anchor"], changed["anchor"], rtol=0, atol=0)
                torch.testing.assert_close(base["queries"], changed["queries"], rtol=0, atol=0)
                features_at_cutoff = prefix_features(perturbed, mask, cutoff)
                assert bool(torch.isfinite(features_at_cutoff).all())
                assert not bool(features_at_cutoff[:, cutoff:].any())
                errors[str(cutoff)] = 0.0

            missing = model(torch.full_like(raw, float("nan")), torch.zeros_like(mask))
            assert bool(torch.isfinite(missing["queries"]).all())
            assert bool(torch.isfinite(missing["anchor"]).all())
            altered = raw.clone()
            altered[:, :40] = torch.where(mask[:, :40, ..., None],
                                           raw[:, :40] + 0.5, raw[:, :40])
            changed = model(altered, mask)
            input_effect = float((changed["queries"] - result["queries"]).abs().max())
            assert input_effect > 0

            indices = torch.tensor([127, 0, 45, 3, 45])
            requested = torch.cat((model.query_records[indices], torch.tensor([100])))
            reordered = model(raw, mask, query_records=requested)
            expected_queries = torch.cat((result["queries"][:, indices],
                                          result["anchor"][:, None]), dim=1)
            torch.testing.assert_close(reordered["queries"], expected_queries, rtol=0, atol=0)
            batched = [model(raw[index:index + 1], mask[index:index + 1])
                       for index in range(len(raw))]
            batch_difference = float((result["queries"] - torch.cat(
                [part["queries"] for part in batched], dim=0)).abs().max())
            torch.testing.assert_close(result["queries"], torch.cat(
                [part["queries"] for part in batched], dim=0), rtol=1e-5, atol=1e-6)

        supported_nan = raw.clone()
        supported_nan[0, 0, 0, 0, 0] = float("nan")
        supported_mask = mask.clone()
        supported_mask[0, 0, 0, 0] = True
        try:
            model(supported_nan, supported_mask)
        except ValueError as exc:
            assert str(exc) == "RLINEAR_FINITE_SUPPORTED_PREFIX_VIQ_REQUIRED"
        else:
            raise AssertionError("SUPPORTED_NAN_WAS_NOT_REJECTED")

        # All output slots have synthetic support here. No optimizer or data is
        # used. The one backward call checks every declared trainable tensor.
        model.train()
        output = model(raw, mask)
        synthetic_loss = output["queries"].square().mean() + output["anchor"].square().mean()
        synthetic_loss.backward()
        gradient_norms = {}
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert bool(torch.isfinite(parameter.grad).all()), name
            magnitude = float(parameter.grad.abs().sum())
            assert magnitude > 0, name
            gradient_norms[name] = magnitude

        model.eval()
        before = state_hash(model)
        restored = build(2024).eval()
        restored.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
        assert state_hash(restored) == before
        with torch.no_grad():
            current = model(raw, mask)
            replay = restored(raw, mask)
            torch.testing.assert_close(current["queries"], replay["queries"], rtol=0, atol=0)
            torch.testing.assert_close(current["anchor"], replay["anchor"], rtol=0, atol=0)

        return {
            "status": "PASS_SOURCE_FREE_CPU_SYNTHETIC_ACCEPTANCE",
            "source_identity": verify_sources(),
            "parameters": PARAMETER_COUNT,
            "output_space": model.output_space,
            "source_or_target_battery_arrays_read": False,
            "optimizer_updates": 0,
            "backward_calls": 1,
            "initialization_key": model.initialization_key,
            "initialization_seed": model.initialization_seed,
            "state_sha256": before,
            "original_forward_parity_max_abs": 0.0,
            "invalid_and_post_cutoff_max_abs": errors,
            "supported_input_effect_max_abs": input_effect,
            "all_missing_finite": True,
            "query_permutation_and_duplicate_parity": True,
            "batch_partition_max_abs": batch_difference,
            "all_parameter_tensors_have_nonzero_finite_gradient": True,
            "gradient_absolute_sums": gradient_norms,
            "independent_restore_max_abs": 0.0,
            "torch_version": str(torch.__version__),
        }
    finally:
        torch.random.set_rng_state(original_rng)
        torch.set_num_threads(original_threads)


if __name__ == "__main__":
    report = run_acceptance()
    destination = Path(__file__).resolve().parents[2] / "acceptance" / "RLINEAR_SYNTHETIC.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
