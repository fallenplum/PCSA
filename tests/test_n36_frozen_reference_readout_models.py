"""Artificial-tensor engineering checks; no legacy data, fitting or GPU.

Exactly one SGD update per new arm occurs in setUpClass (three total per
complete test invocation). All other checks inspect those states or assign
artificial final-layer values without optimizer steps. These checks do not
consume a formal training unit or establish scientific effectiveness.
"""
from __future__ import annotations

import copy
import io
import sys
from pathlib import Path
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.n36_frozen_reference_readout.model import (
    ARMS, FrozenBackboneReadout, build_head, fixed_horizon_features,
    reference_tokens_from_condition, trainable_parameter_count,
)


class FakeA(nn.Module):
    """Small stand-in with dropout/batchnorm, to audit the freeze boundary."""

    def __init__(self, query_count):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(3, 128), nn.BatchNorm1d(128), nn.Dropout(0.7))
        self.direct_head = nn.Linear(128, query_count)

    def forward(self, curves, physical, mask, anchor):
        pooled = self.history(physical[:, :100].mean(1))
        prediction = self.direct_head(pooled) + anchor[:, None]
        return prediction, {"history_pooled": pooled}


class FrozenReferenceReadoutChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(1919)
        cls.positions = torch.tensor([99., 100., 149., 199., 299., 499., 4999.])
        cls.pooled = torch.randn(4, 128, generator=generator)
        cls.soh = torch.randn(4, 8, generator=generator)
        cls.reference = torch.randn(4, 15, 3, generator=generator)
        cls.target = torch.randn(4, len(cls.positions), generator=generator) + 0.5
        cls.updated = {}
        cls.initial_gradients = {}
        cls.updated_gradients = {}
        cls.synthetic_optimizer_updates = 0
        for arm in ARMS:
            head = build_head(arm, 42, cls.positions)
            optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
            prediction = head(cls.pooled, cls.soh, cls.reference)
            (prediction - cls.target).square().mean().backward()
            cls.initial_gradients[arm] = {
                name: parameter.grad.detach().clone() if parameter.grad is not None else None
                for name, parameter in head.named_parameters()
            }
            optimizer.step()
            cls.synthetic_optimizer_updates += 1
            optimizer.zero_grad(set_to_none=True)
            prediction = head(cls.pooled, cls.soh, cls.reference)
            (prediction - cls.target).square().mean().backward()
            cls.updated_gradients[arm] = {
                name: parameter.grad.detach().clone() if parameter.grad is not None else None
                for name, parameter in head.named_parameters()
            }
            cls.updated[arm] = copy.deepcopy(head).eval()

    def fresh(self, arm):
        return build_head(arm, 42, self.positions)

    def test_actual_parameter_counts_exactly_match_without_padding(self):
        for arm in ARMS:
            head = self.fresh(arm)
            self.assertEqual(trainable_parameter_count(head), 12033)
            self.assertEqual(sum(value.numel() for value in head.parameters()), 12033)
            self.assertFalse(any("padding" in key or "dummy" in key for key in head.state_dict()))

    def test_initial_correction_is_exactly_zero(self):
        for arm in ARMS:
            prediction = self.fresh(arm)(self.pooled, self.soh, self.reference)
            self.assertTrue(torch.equal(prediction, torch.zeros_like(prediction)))

    def test_initial_upstream_zero_then_all_parameter_tensors_gain_gradients(self):
        self.assertEqual(self.synthetic_optimizer_updates, 3)
        for arm in ARMS:
            initial = self.initial_gradients[arm]
            for name, gradient in initial.items():
                self.assertIsNotNone(gradient, (arm, name))
                if not name.startswith("readout.2."):
                    self.assertEqual(torch.count_nonzero(gradient).item(), 0, (arm, name))
            for name, gradient in self.updated_gradients[arm].items():
                self.assertIsNotNone(gradient, (arm, name))
                self.assertTrue(torch.isfinite(gradient).all(), (arm, name))
                self.assertGreater(torch.count_nonzero(gradient).item(), 0, (arm, name))

    def test_no_scalar_is_permanently_inactive_in_random_probe(self):
        # This is an engineering reachability check at a synthetic state, not
        # a statement about equal effective capacity or learned data use.
        for arm in ARMS:
            for name, gradient in self.updated_gradients[arm].items():
                self.assertEqual(torch.count_nonzero(gradient).item(), gradient.numel(), (arm, name))

    def test_shared_modules_have_identical_initial_values(self):
        heads = [self.fresh(arm) for arm in ARMS]
        for module in ("query_mlp", "readout"):
            states = [getattr(head, module).state_dict() for head in heads]
            for key in states[0]:
                self.assertTrue(torch.equal(states[0][key], states[1][key]))
                self.assertTrue(torch.equal(states[0][key], states[2][key]))
        for key, value in heads[1].reference_projection.state_dict().items():
            self.assertTrue(torch.equal(value, heads[2].reference_projection.state_dict()[key]))

    def test_building_any_arm_preserves_callers_rng(self):
        torch.manual_seed(719)
        state = torch.get_rng_state().clone()
        for arm in ARMS:
            self.fresh(arm)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_r1_does_not_read_raw_reference(self):
        head = self.updated["R1"]
        baseline = head(self.pooled, self.soh, self.reference)
        self.assertTrue(torch.equal(baseline, head(self.pooled, self.soh, self.reference * 100)))
        self.assertTrue(torch.equal(baseline, head(self.pooled, self.soh, None)))
        self.assertTrue(torch.equal(baseline, head(self.pooled, self.soh, torch.full_like(self.reference, float("nan")))))
        self.assertFalse(hasattr(head, "reference_projection"))

    def test_r2_reference_branch_is_shared_across_horizons(self):
        head = self.updated["R2"]
        _, details = head.forward_with_details(self.pooled, self.soh, self.reference)
        branch = details["readout_branch"]
        self.assertTrue(torch.equal(branch, branch[:, :1].expand_as(branch)))
        _, changed = head.forward_with_details(self.pooled * 3, self.soh - 5, self.reference)
        self.assertTrue(torch.equal(branch, changed["readout_branch"]))
        self.assertNotIn("attention_weights", details)
        self.assertFalse(hasattr(head, "reference_attention"))

    def test_shared_reference_frontend_and_fixed_position_coordinates(self):
        r2, r3 = self.fresh("R2"), self.fresh("R3")
        _, d2 = r2.forward_with_details(self.pooled, self.soh, self.reference)
        _, d3 = r3.forward_with_details(self.pooled, self.soh, self.reference)
        self.assertTrue(torch.equal(d2["reference_tokens"], d3["reference_tokens"]))
        self.assertEqual(tuple(d2["reference_tokens"].shape), (4, 15, 32))
        self.assertFalse(r3.reference_position.requires_grad)
        self.assertFalse(torch.equal(r3.reference_position[0], r3.reference_position[1]))

    def test_r3_reads_fifteen_tokens_with_two_heads(self):
        _, details = self.updated["R3"].forward_with_details(self.pooled, self.soh, self.reference)
        attention = details["attention_weights"]
        self.assertEqual(tuple(attention.shape), (4, 2, len(self.positions), 15))
        self.assertTrue(torch.allclose(attention.sum(-1), torch.ones_like(attention.sum(-1)), atol=1e-6))
        self.assertGreater((attention[:, :, 0] - attention[:, :, -1]).abs().max().item(), 1e-7)

    def test_reference_and_known_horizon_affect_learned_heads(self):
        for arm in ("R2", "R3"):
            head = self.updated[arm]
            original = head(self.pooled, self.soh, self.reference)
            changed = head(self.pooled, self.soh, self.reference + 3)
            self.assertGreater((original - changed).abs().max().item(), 1e-8)
        for arm in ARMS:
            head = self.updated[arm]
            output = head(self.pooled, self.soh, self.reference)
            self.assertGreater((output[:, 0] - output[:, -1]).abs().max().item(), 1e-8)

    def test_horizon_fixed_scale_is_not_future_length_normalization(self):
        features = fixed_horizon_features(torch.tensor([99., 100., 4999., 9899.]))
        self.assertTrue(torch.equal(features[:, 0], torch.tensor([0., 1. / 4900., 1., 2.])))
        subset = fixed_horizon_features(torch.tensor([100., 4999.]))
        self.assertTrue(torch.equal(subset, features[[1, 2]]))
        self.assertTrue(torch.equal(features[:, -1], torch.ones(4)))
        with self.assertRaises(ValueError):
            fixed_horizon_features(torch.tensor([98.]))

    def test_old_channel_major_normalization_is_only_permuted(self):
        normalized = torch.arange(106, dtype=torch.float32).reshape(2, 53)
        reference, soh = reference_tokens_from_condition(normalized)
        for batch in range(2):
            for token in range(15):
                for channel in range(3):
                    self.assertEqual(reference[batch, token, channel], normalized[batch, 15 * channel + token])
        self.assertTrue(torch.equal(soh, normalized[:, 45:]))

    def test_cached_inputs_are_not_gradient_paths_to_frozen_a(self):
        for arm in ARMS:
            pooled = self.pooled.clone().requires_grad_()
            soh = self.soh.clone().requires_grad_()
            reference = self.reference.clone().requires_grad_()
            head = copy.deepcopy(self.updated[arm])
            head(pooled, soh, reference).sum().backward()
            self.assertIsNone(pooled.grad)
            self.assertIsNone(soh.grad)
            self.assertIsNone(reference.grad)

    def test_frozen_wrapper_initial_equality_anchor_and_eval_state(self):
        torch.manual_seed(481)
        backbone = FakeA(len(self.positions))
        wrapper = FrozenBackboneReadout(backbone, self.fresh("R3"))
        curves = torch.zeros(4, 100, 4, 300)
        physical = torch.randn(4, 100, 3)
        mask = torch.ones(4, 100, dtype=torch.bool)
        anchor = torch.randn(4)
        condition = torch.randn(4, 53)
        before = {name: value.clone() for name, value in backbone.state_dict().items()}
        wrapper.train()
        self.assertFalse(backbone.training)
        self.assertFalse(backbone.history[1].training)
        self.assertFalse(backbone.history[2].training)
        output, details = wrapper(curves, physical, mask, anchor, condition)
        self.assertTrue(torch.equal(output, details["baseline_prediction"]))
        with torch.no_grad():
            cached = wrapper.head(details["history_pooled"], condition[:, 45:],
                                  reference_tokens_from_condition(condition)[0])
        self.assertTrue(torch.equal(output, details["baseline_prediction"] + cached))
        output.square().mean().backward()
        for parameter in backbone.parameters():
            self.assertFalse(parameter.requires_grad)
            self.assertIsNone(parameter.grad)
        for key, value in backbone.state_dict().items():
            self.assertTrue(torch.equal(before[key], value))
        shifted, _ = wrapper(curves, physical, mask, anchor + 0.125, condition)
        self.assertTrue(torch.allclose(shifted - output, torch.full_like(output, 0.125), atol=1e-7))

    def test_head_checkpoint_roundtrip_has_identical_predictions(self):
        for arm in ARMS:
            head = self.updated[arm]
            state_file = io.BytesIO()
            torch.save(head.state_dict(), state_file)
            state_file.seek(0)
            restored = self.fresh(arm)
            restored.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=True), strict=True)
            self.assertTrue(torch.equal(head(self.pooled, self.soh, self.reference),
                                        restored(self.pooled, self.soh, self.reference)))

    def test_validation_fails_closed_for_used_inputs(self):
        with self.assertRaises(ValueError):
            build_head("R4", 42, self.positions)
        for arm in ARMS:
            head = self.fresh(arm)
            with self.assertRaises(ValueError):
                head(self.pooled[:, :-1], self.soh, self.reference)
            with self.assertRaises(ValueError):
                head(self.pooled, self.soh[:, :-1], self.reference)
            broken = self.pooled.clone()
            broken[0, 0] = float("nan")
            with self.assertRaises(ValueError):
                head(broken, self.soh, self.reference)
            if arm != "R1":
                with self.assertRaises(ValueError):
                    head(self.pooled, self.soh, None)
                with self.assertRaises(ValueError):
                    head(self.pooled, self.soh, self.reference[:, :-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
