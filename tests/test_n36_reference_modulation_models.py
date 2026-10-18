"""CPU synthetic engineering checks; no data cache or selected weights read.

Three explicitly counted SGD steps use artificial tensors only. They validate
delayed gradient opening after the zero-initialized up projection is updated;
they are not source-data debugging, formal training, or usable checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import n36_common as original
from src.models.n36_change_context.encoders import public_soh, reference_change
from src.models.n36_mechanism_attribution import build as build_r3
from src.models.n36_reference_modulation import ARMS, build, condition_raw


def tensor_hash(state):
    return original.thash(state)


def parameter_hash(model):
    return tensor_hash(dict(model.named_parameters()))


def structure_hash(model):
    items = [(name, list(tensor.shape), str(tensor.dtype)) for name, tensor in model.state_dict().items()]
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def sample():
    generator = torch.Generator().manual_seed(623417)
    curves = torch.randn(2, 100, 4, 300, generator=generator)
    physical = torch.randn(2, 100, 3, generator=generator)
    mask = torch.ones(2, 100, dtype=torch.bool)
    mask[0, [1, 11, 75]] = False
    mask[1, [3, 19, 61]] = False
    return curves, physical, mask, torch.tensor([0.9, 0.4])


def scaler():
    return (torch.tensor([-.3, 1.5, .02]), torch.tensor([.4, 2., .7]),
            torch.linspace(-.7, .6, 53), torch.linspace(.5, 1.5, 53))


class ReferenceModulationAcceptance(unittest.TestCase):
    evidence = {
        "scope": "CPU synthetic tensors only; no source/inner/outer records or selected checkpoints read",
        "formal_optimizer_updates": 0, "source_data_debug_optimizer_updates": 0,
        "synthetic_optimizer_updates": 0, "synthetic_optimizer_update_arms": [],
        "initialization": [], "gradient_paths": {}, "source_scaler_fit": False,
        "missing_first_slot": "conditioned B/C/D fail closed; exact original A path retained",
    }

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.models = {}
        for seed in (42, 3407):
            for arm in ARMS:
                model, initial, common = build(arm, seed, torch.device("cpu"))
                model.eval()
                cls.models[(arm, seed)] = model
                cls.evidence["initialization"].append({
                    "arm": arm, "seed": seed,
                    "parameters_total": sum(p.numel() for p in model.parameters()),
                    "structure_sha256": structure_hash(model),
                    "parameter_sha256": parameter_hash(model),
                    "default_state_sha256": tensor_hash(model.state_dict()),
                    "original_base_sha256": initial, "common_history_head_sha256": common,
                })

    def test_01_initialization_shared_graph_and_rng(self):
        for seed in (42, 3407):
            a = self.models[("A", seed)]
            old, old_base, old_common = build_r3("R3", seed, torch.device("cpu"))
            self.assertEqual(tensor_hash(a.state_dict()), tensor_hash(old.state_dict()))
            expected_rng = torch.get_rng_state().clone()
            rows = [r for r in self.evidence["initialization"] if r["seed"] == seed]
            self.assertEqual({r["original_base_sha256"] for r in rows}, {old_base})
            self.assertEqual({r["common_history_head_sha256"] for r in rows}, {old_common})
            conditioned = [r for r in rows if r["arm"] != "A"]
            for key in ("structure_sha256", "parameter_sha256", "default_state_sha256", "parameters_total"):
                self.assertEqual(len({r[key] for r in conditioned}), 1, key)
            self.assertEqual(sum(p.numel() for p in a.parameters()), 803204)
            self.assertEqual(conditioned[0]["parameters_total"], 807244)
            for arm in ARMS:
                rebuilt, _, _ = build(arm, seed, torch.device("cpu"))
                torch.testing.assert_close(torch.get_rng_state(), expected_rng, atol=0, rtol=0)
                for key, expected in a.state_dict().items():
                    torch.testing.assert_close(rebuilt.state_dict()[key], expected, atol=0, rtol=0)

    def test_02_zero_initialization_exact_original_prediction(self):
        curves, physical, mask, anchor = sample()
        for seed in (42, 3407):
            old, _, _ = build_r3("R3", seed, torch.device("cpu"))
            old.eval()
            with torch.no_grad():
                expected, old_reps = old(curves, physical, mask, anchor)
                for arm in ARMS:
                    model = self.models[(arm, seed)]
                    actual, reps = model(curves, physical, mask, anchor)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    torch.testing.assert_close(reps["fused"], old_reps["fused"], atol=0, rtol=0)
                    self.assertEqual(int(torch.count_nonzero(reps["context_input"])), 0)
                    if arm != "A":
                        self.assertEqual(int(torch.count_nonzero(reps["modulation_residual"])), 0)
                        self.assertEqual(tuple(reps["condition_coefficients"].shape), (2, 8))
                        self.assertEqual(tuple(reps["interaction_projected"].shape), (2, 100, 8))

    def test_03_condition_definition_units_and_fixed_reference(self):
        curves, physical, mask, _ = sample()
        pm, ps, _, _ = scaler()
        actual = condition_raw(curves, physical, mask, pm, ps)
        safe = curves.masked_fill(~mask[:, :, None, None], 0)
        reference, _ = reference_change(safe, mask)
        expected_reference = reference.reshape(2, 3, 15, 20).mean(-1).flatten(1)
        y = (physical[:, :, 0] * ps[0] + pm[0]).masked_fill(~mask, 0)
        torch.testing.assert_close(actual[:, :45], expected_reference, atol=0, rtol=0)
        torch.testing.assert_close(actual[:, 45:], public_soh(y, mask), atol=0, rtol=0)
        self.assertEqual(actual.dtype, torch.float32)
        changed = curves.clone()
        changed[:, 5:100, :3] += 10
        changed_raw = condition_raw(changed, physical, mask, pm, ps)
        torch.testing.assert_close(changed_raw, actual, atol=0, rtol=0)
        fixed = torch.zeros(1, 100, 4, 300)
        fixed[:, :5, :3] = torch.tensor([1., 2., 100., 4., 5.])[None, :, None, None]
        fixed_raw = condition_raw(fixed, torch.zeros(1, 100, 3), torch.ones(1, 100, dtype=torch.bool), torch.zeros(3), torch.ones(3))
        torch.testing.assert_close(fixed_raw[:, :45], torch.full((1, 45), 3.6), atol=5e-7, rtol=0)

    def test_04_scalers_do_not_change_parameters_and_b_reference_is_zero(self):
        curves, physical, mask, _ = sample()
        params = {}
        for arm in ARMS:
            model = copy.deepcopy(self.models[(arm, 42)])
            before = parameter_hash(model)
            rng = torch.get_rng_state().clone()
            model.set_condition_stats(*scaler())
            self.assertEqual(before, parameter_hash(model))
            torch.testing.assert_close(rng, torch.get_rng_state(), atol=0, rtol=0)
            params[arm] = before
            if arm == "A":
                self.assertEqual(tensor_hash(model.state_dict()), tensor_hash(self.models[(arm, 42)].state_dict()))
            else:
                raw, normalized = model.condition_inputs(curves, physical, mask)
                expected = (raw - scaler()[2]) / scaler()[3]
                if arm == "B":
                    self.assertEqual(int(torch.count_nonzero(normalized[:, :45])), 0)
                    torch.testing.assert_close(normalized[:, 45:], expected[:, 45:], atol=0, rtol=0)
                else:
                    torch.testing.assert_close(normalized, expected, atol=0, rtol=0)
        self.assertEqual(len({params[a] for a in ("B", "C", "D")}), 1)
        for bad in (torch.zeros(53), torch.full((53,), float("nan"))):
            args = list(scaler())
            args[3] = bad
            with self.assertRaises(ValueError):
                self.models[("D", 42)].set_condition_stats(*args)

    def test_05_suffix_and_missing_mask_safety(self):
        curves, physical, mask, anchor = sample()
        pm, ps, _, _ = scaler()
        original_raw = condition_raw(curves, physical, mask, pm, ps)
        c = torch.cat([curves, torch.full((2, 20, 4, 300), float("nan"))], 1)
        p = torch.cat([physical, torch.full((2, 20, 3), float("nan"))], 1)
        m = torch.cat([mask, torch.zeros(2, 20, dtype=torch.bool)], 1)
        torch.testing.assert_close(condition_raw(c, p, m, pm, ps), original_raw, atol=0, rtol=0)
        ignored_nan_curves = curves.masked_fill(~mask[:, :, None, None], float("nan"))
        ignored_nan_physical = physical.masked_fill(~mask[:, :, None], float("nan"))
        for arm in ARMS:
            model = self.models[(arm, 42)]
            with torch.no_grad():
                expected, _ = model(curves, physical, mask, anchor)
                actual, _ = model(ignored_nan_curves, ignored_nan_physical, mask, anchor)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(actual).all())
        first_missing = mask.clone()
        first_missing[:, 0] = False
        for arm in ("B", "C", "D"):
            with self.assertRaisesRegex(ValueError, "MISSING_SOH_FIRST_SLOT_0"):
                self.models[(arm, 42)](curves, physical, first_missing, anchor)
        last_missing = mask.clone()
        last_missing[:, 99] = False
        with self.assertRaisesRegex(ValueError, "MISSING_ANCHOR_SLOT_99"):
            condition_raw(curves, physical, last_missing, pm, ps)
        observed_nan = physical.clone()
        observed_nan[0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "NONFINITE_OBSERVED_PHYSICAL"):
            condition_raw(curves, observed_nan, mask, pm, ps)

    def test_06_single_support_soh_statistics(self):
        # Required first/last slots remain valid. The last-ten regression has
        # only one supported observation and must have slope exactly zero.
        curves = torch.zeros(1, 100, 4, 300)
        physical = torch.zeros(1, 100, 3)
        physical[0, 0, 0] = 1
        physical[0, 99, 0] = 3
        mask = torch.zeros(1, 100, dtype=torch.bool)
        mask[:, [0, 99]] = True
        raw = condition_raw(curves, physical, mask, torch.zeros(3), torch.ones(3))
        torch.testing.assert_close(raw[0, 45:50], torch.tensor([1., 3., 2., 1., 3.]), atol=0, rtol=0)
        self.assertAlmostEqual(float(raw[0, 50]), 2 / 99, places=8)
        self.assertEqual(float(raw[0, 51]), 0)
        self.assertEqual(float(raw[0, 52]), 2)

    def test_07_actual_interaction_formula_and_condition_influence(self):
        curves, physical, mask, anchor = sample()
        changed = curves.clone()
        changed[:, :, :3] += torch.tensor([.4, -.2, .3])[None, None, :, None]
        results = {}
        for arm in ("B", "C", "D"):
            model = copy.deepcopy(self.models[(arm, 42)])
            model.set_condition_stats(*scaler())
            with torch.no_grad():
                model.interaction_up.weight.copy_(torch.linspace(-.05, .05, 1024).reshape(128, 8))
                original_prediction, reps = model(curves, physical, mask, anchor)
                shifted_prediction, shifted_reps = model(changed, physical, mask, anchor)
            expected_low_rank = (reps["interaction_projected"] + reps["condition_coefficients"][:, None]
                                 if arm == "C" else reps["interaction_projected"] * reps["condition_coefficients"][:, None])
            torch.testing.assert_close(reps["interaction_low_rank"], expected_low_rank, atol=0, rtol=0)
            expected_residual = model.interaction_up(expected_low_rank).masked_fill(~mask[:, :, None], 0)
            torch.testing.assert_close(reps["modulation_residual"], expected_residual, atol=0, rtol=0)
            self.assertEqual(int(torch.count_nonzero(reps["modulation_residual"][~mask])), 0)
            torch.testing.assert_close(reps["delta_input"], shifted_reps["delta_input"], atol=8e-7, rtol=0)
            results[arm] = float((original_prediction - shifted_prediction).abs().max())
            if arm == "B":
                torch.testing.assert_close(original_prediction, shifted_prediction, atol=3e-7, rtol=0)
            else:
                self.assertGreater(results[arm], 1e-7)
        self.evidence["synthetic_reference_shift_prediction_max_abs_difference"] = results

    def test_08_zero_initialization_then_gradient_opening(self):
        curves, physical, mask, anchor = sample()
        for arm in ("B", "C", "D"):
            model = copy.deepcopy(self.models[(arm, 42)])
            model.set_condition_stats(*scaler())
            model.eval()
            optimizer = torch.optim.SGD(model.parameters(), lr=.02)
            prediction, _ = model(curves, physical, mask, anchor)
            (prediction.square().mean() + prediction.mean()).backward()
            initially_zero = []
            for name, value in model.named_parameters():
                if name.startswith(("condition_mlp.", "interaction_down.")):
                    self.assertIsNotNone(value.grad, name)
                    self.assertTrue(torch.isfinite(value.grad).all(), name)
                    self.assertEqual(int(torch.count_nonzero(value.grad)), 0, name)
                    initially_zero.append(name)
            self.assertGreater(int(torch.count_nonzero(model.interaction_up.weight.grad)), 0)
            optimizer.step()
            self.evidence["synthetic_optimizer_updates"] += 1
            self.evidence["synthetic_optimizer_update_arms"].append(arm)
            optimizer.zero_grad(set_to_none=True)
            prediction, _ = model(curves, physical, mask, anchor)
            (prediction.square().mean() + prediction.mean()).backward()
            after = {}
            for prefix in ("condition_mlp.", "interaction_down.", "interaction_up.", "delta_encoder.", "fusion.", "soh_projection.", "base.history_blocks.", "base.direct_head."):
                count = sum(int(torch.count_nonzero(p.grad)) for n, p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)
                self.assertGreater(count, 0, (arm, prefix))
                after[prefix] = count
            if arm == "B":
                self.assertEqual(int(torch.count_nonzero(model.condition_mlp[0].weight.grad[:, :45])), 0)
            self.evidence["gradient_paths"][arm] = {
                "zero_initialized_up_weight": True,
                "upstream_initial_zero_gradients": initially_zero,
                "nonzero_gradient_elements_after_one_synthetic_update": after,
                "synthetic_optimizer_updates": 1,
            }

    def test_09_anchor_added_once_and_checkpoint_roundtrip(self):
        curves, physical, mask, anchor = sample()
        for arm in ARMS:
            model = copy.deepcopy(self.models[(arm, 3407)])
            model.set_condition_stats(*scaler())
            with torch.no_grad():
                expected, _ = model(curves, physical, mask, anchor)
                shifted, _ = model(curves, physical, mask, anchor + .125)
            torch.testing.assert_close(shifted - expected, torch.full_like(expected, .125), atol=2e-7, rtol=0)
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            stream.seek(0)
            restored, _, _ = build(arm, 3407, torch.device("cpu"))
            restored.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True), strict=True)
            restored.eval()
            with torch.no_grad():
                actual, _ = restored(curves, physical, mask, anchor)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceModulationAcceptance))
    if args.report:
        payload = dict(ReferenceModulationAcceptance.evidence)
        payload.update(
            status="PASS" if result.wasSuccessful() else "FAIL",
            acceptance_pass=result.wasSuccessful(), tests_run=result.testsRun,
            failures=len(result.failures), errors=len(result.errors),
            source_sha256={str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (ROOT / "src/models/n36_reference_modulation/model.py", ROOT / "src/models/n36_reference_modulation/__init__.py", Path(__file__))},
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
