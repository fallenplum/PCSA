"""Synthetic prefix-only checks: no research data, optimizer or training fit."""
from __future__ import annotations

import inspect
import unittest

import numpy as np
import torch

from src.models.causal_delta_bridge import (
    ARMS, FORWARD_PARAMETER_COUNT, REGISTERED_PARAMETER_COUNT, build,
    prepare_raw_slots, query_cycles, state_hash,
)
from src.models.causal_delta_bridge.model import UNUSED_BASE_PREFIXES


def synthetic():
    generator = torch.Generator().manual_seed(7823)
    raw = torch.randn(1, 100, 2, 3, 150, generator=generator)
    physical = torch.zeros(1, 100, 3)
    physical[:, :, 0] = torch.linspace(.1, -.2, 100)
    soh_mask = torch.ones(1, 100, dtype=torch.bool)
    point_mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)
    anchor = torch.tensor([.8])
    return raw, physical, soh_mask, anchor, point_mask


class CausalDeltaBridgeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_same_full_state_graph_and_common_initialization(self):
        for seed in (42, 3407):
            entries = [build(arm, seed) for arm in ARMS]
            self.assertEqual(len({state_hash(model) for model, _, _ in entries}), 1)
            self.assertEqual(len({base for _, base, _ in entries}), 1)
            self.assertEqual(len({shared for _, _, shared in entries}), 1)
            for model, _, _ in entries:
                self.assertEqual(sum(p.numel() for p in model.parameters()), REGISTERED_PARAMETER_COUNT)
                active = sum(p.numel() for name, p in model.named_parameters()
                             if not name.startswith(UNUSED_BASE_PREFIXES))
                self.assertEqual(active, FORWARD_PARAMETER_COUNT)

    def test_original_parameter_initialization_and_lineage_hashes(self):
        from src.models.n36_mechanism_attribution import build as old_build
        old, old_base, old_shared = old_build("R3", 42, torch.device("cpu"))
        new, new_base, new_shared = build("D", 42)
        self.assertEqual(old_base, new_base)
        self.assertEqual(old_shared, new_shared)
        self.assertEqual(set(dict(old.named_parameters())), set(dict(new.named_parameters())))
        for name, value in old.named_parameters():
            self.assertTrue(torch.equal(value, dict(new.named_parameters())[name]), name)

    def test_phase_channel_order_is_not_a_plain_reshape(self):
        raw, _, _, _, point_mask = synthetic()
        for phase in range(2):
            for channel in range(3):
                raw[:, :, phase, channel] = 10 * phase + channel + torch.arange(150) / 1000
        slots = prepare_raw_slots(raw, point_mask, "A")
        for channel in range(3):
            self.assertTrue(torch.equal(slots["absolute"][:, :, channel, :150], raw[:, :, 0, channel]))
            self.assertTrue(torch.equal(slots["absolute"][:, :, channel, 150:], raw[:, :, 1, channel]))

    def test_reference_matches_original_linear_winsor_definition_with_holes(self):
        raw, _, _, _, point_mask = synthetic()
        point_mask[:, 1, 0, 4:17] = False
        point_mask[:, 3, 1, 11:90] = False
        slots = prepare_raw_slots(raw, point_mask, "D")
        flat = raw.permute(0, 1, 3, 2, 4).reshape(1, 100, 3, 300)
        valid = point_mask.reshape(1, 100, 300)
        first = flat[:, :5].masked_fill(~valid[:, :5, None], float("nan"))
        low = torch.nanquantile(first, .25, dim=1, keepdim=True)
        high = torch.nanquantile(first, .75, dim=1, keepdim=True)
        expected = torch.nanmean(torch.maximum(torch.minimum(first, high), low), 1, keepdim=True)
        torch.testing.assert_close(slots["reference"], expected, rtol=1e-6, atol=2e-7)

    def test_first_five_slots_are_fixed_and_missing_reference_not_replaced(self):
        raw, _, _, _, point_mask = synthetic()
        point_mask[:, :5, 0, 7] = False
        first = prepare_raw_slots(raw, point_mask, "D")
        changed = raw.clone()
        changed[:, 5:] += 1000
        second = prepare_raw_slots(changed, point_mask, "D")
        self.assertTrue(torch.equal(first["reference"], second["reference"]))
        self.assertFalse(first["reference_mask"][0, 0, 7])
        self.assertFalse(first["Mstar"][0, :, 7].any())
        self.assertTrue(torch.equal(first["content"][0, :, :, 7], torch.zeros(100, 3)))
        self.assertTrue(torch.equal(first["context"][0, :, :, 7], -torch.ones(100, 3)))

    def test_null_absolute_delta_share_support_and_context(self):
        raw, _, _, _, point_mask = synthetic()
        point_mask[:, :, 0, :13] = False
        slots = {arm: prepare_raw_slots(raw, point_mask, arm) for arm in ARMS}
        self.assertEqual(int(torch.count_nonzero(slots["N"]["content"])), 0)
        for arm in ARMS:
            self.assertTrue(torch.equal(slots[arm]["Mstar"], slots["N"]["Mstar"]))
            self.assertTrue(torch.equal(slots[arm]["context"], slots["N"]["context"]))
        expected = torch.where(slots["D"]["Mstar"][:, :, None],
                               slots["A"]["content"] - slots["D"]["reference"],
                               torch.zeros_like(slots["A"]["content"]))
        self.assertTrue(torch.equal(slots["D"]["content"], expected))

    def test_invalid_raw_is_cleared_and_supported_nan_rejected(self):
        raw, _, _, _, point_mask = synthetic()
        point_mask[:, :, 0, 19] = False
        clean = prepare_raw_slots(raw, point_mask, "D")
        raw[:, :, 0, :, 19] = float("nan")
        safe = prepare_raw_slots(raw, point_mask, "D")
        for name in clean:
            self.assertTrue(torch.equal(clean[name], safe[name]), name)
        point_mask[:, 0, 0, 19] = True
        with self.assertRaisesRegex(ValueError, "NONFINITE_SUPPORTED_RAW"):
            prepare_raw_slots(raw, point_mask, "D")

    def test_soh_and_raw_masks_are_independent_and_anchor_added_once(self):
        raw, physical, soh_mask, anchor, point_mask = synthetic()
        model, _, _ = build("D", 42)
        model.eval()
        point_mask.zero_()
        raw.fill_(float("nan"))
        soh_mask[:, 3] = False
        physical[:, 3] = float("nan")
        with torch.no_grad():
            first, reps = model(raw, physical, soh_mask, anchor, point_mask)
            second, _ = model(raw, physical, soh_mask, anchor + 2, point_mask)
        self.assertTrue(torch.isfinite(first).all())
        self.assertFalse(reps["Mstar"].any())
        self.assertTrue(torch.isfinite(reps["shared_soh"]).all())
        torch.testing.assert_close(second - first, torch.full_like(first, 2.), rtol=0, atol=3e-7)
        soh_mask[:, 99] = False
        with self.assertRaisesRegex(ValueError, "BLOCKED_MISSING_SOH100"):
            model(raw, physical, soh_mask, anchor, point_mask)

    def test_query_cycles_indices_and_interpolation_buffer_are_one_grid(self):
        expected = np.rint(np.linspace(101, 5000, 128, dtype=np.float64)).astype(np.int64)
        self.assertTrue(np.array_equal(query_cycles().numpy(), expected))
        for arm in ARMS:
            model, _, _ = build(arm, 42)
            self.assertEqual(model.query_cycles.dtype, torch.int64)
            self.assertTrue(torch.equal(model.query_cycles - 1, model.query_indices))
            self.assertTrue(torch.equal(model.query_positions, model.query_indices.float()))
            self.assertEqual(int(model.query_indices[0]), 100)
            self.assertEqual(int(model.query_indices[-1]), 4999)
            self.assertEqual(int(torch.unique(model.query_indices).numel()), 128)

    def test_nonzero_content_changes_output_and_active_graph_has_gradients(self):
        raw, physical, soh_mask, anchor, point_mask = synthetic()
        point_mask[:, 0, 0, 8:11] = False
        model, _, _ = build("D", 42)
        model.eval()
        first, _ = model(raw, physical, soh_mask, anchor, point_mask)
        changed = raw.clone()
        changed[:, 70:, 1, 0] += 2
        second, _ = model(changed, physical, soh_mask, anchor, point_mask)
        self.assertGreater(float((first - second).abs().max()), 1e-7)
        second.square().mean().backward()
        active = 0
        for name, parameter in model.named_parameters():
            if name.startswith(UNUSED_BASE_PREFIXES):
                self.assertIsNone(parameter.grad, name)
            else:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                active += parameter.numel()
        self.assertEqual(active, FORWARD_PARAMETER_COUNT)

    def test_state_restore_preserves_outputs_without_optimizer(self):
        raw, physical, soh_mask, anchor, point_mask = synthetic()
        model, _, _ = build("A", 42)
        restored, _, _ = build("A", 3407)
        restored.load_state_dict(model.state_dict(), strict=True)
        model.eval()
        restored.eval()
        with torch.no_grad():
            expected, _ = model(raw, physical, soh_mask, anchor, point_mask)
            actual, _ = restored(raw, physical, soh_mask, anchor, point_mask)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(state_hash(model), state_hash(restored))

    def test_forward_has_no_target_identity_or_lifetime_argument(self):
        model, _, _ = build("N", 42)
        arguments = list(inspect.signature(model.forward).parameters)
        self.assertEqual(arguments, ["raw", "physical", "soh_mask", "anchor", "point_mask"])
        raw, physical, soh_mask, anchor, point_mask = synthetic()
        physical[:, 2, 1] = 1
        with self.assertRaisesRegex(ValueError, "CE_EE_MUST_BE_ZERO"):
            model(raw, physical, soh_mask, anchor, point_mask)
        with self.assertRaisesRegex(ValueError, "RAW_REQUIRES_B_100_2_3_150"):
            prepare_raw_slots(raw.reshape(1, 100, 6, 150), point_mask, "D")


if __name__ == "__main__":
    unittest.main()
