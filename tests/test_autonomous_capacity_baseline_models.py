"""Artificial-input model checks only; zero optimizer updates and no data IO.

Backward passes inspect computational paths without constructing an optimizer,
changing parameters, or fitting a synthetic/real dataset. No legacy cache,
selected weight, validation label, or outer-test material is accessed.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.autonomous_capacity_baselines import (
    ARMS, SUPPORTED_ARMS, build_model, real_parameter_count,
    trainable_parameter_count,
)


def state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class AutonomousCapacityBaselineChecks(unittest.TestCase):
    synthetic_optimizer_updates = 0

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(20002026)
        cls.S = torch.randn(3, 100, generator=generator)
        cls.anchor = torch.tensor([0.8, 0.7, 0.6], dtype=torch.float32)
        cls.grid = torch.linspace(100.0, 4999.0, 128, dtype=torch.float32)
        cls.soh_std = 0.035

    def make(self, arm: str, seed: int = 42):
        return build_model(arm, seed, self.grid, self.soh_std).eval()

    def test_shapes_finiteness_and_explicit_anchor_added_once(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = self.make(arm)
                with torch.no_grad():
                    before = model(self.S, self.anchor)
                    after = model(self.S, self.anchor + 0.75)
                self.assertEqual(tuple(before.shape), (3, 128))
                self.assertEqual(before.dtype, torch.float32)
                self.assertTrue(torch.isfinite(before).all())
                torch.testing.assert_close(after - before, torch.full_like(before, 0.75),
                                           atol=2e-6, rtol=0)
                self.assertTrue(torch.equal(model.query_positions, self.grid))

    def test_parameter_counts_and_complex_count_convention(self):
        self.assertEqual(ARMS, SUPPORTED_ARMS)
        expected = {
            "BS_MLP": (29440, 29440),
            "SOH_TCN": (82560, 82560),
            "SOH_TRANSFORMER": (108416, 108416),
            "FITS_CORE": (3600, 7200),
        }
        for arm in ARMS:
            model = self.make(arm)
            self.assertEqual((trainable_parameter_count(model), real_parameter_count(model)),
                             expected[arm])
            self.assertFalse(any("dummy" in name or "padding" in name
                                 for name, _ in model.named_parameters()))

    def test_historical_bs_mlp_architecture_and_initialization_parity(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            historical_net = nn.Sequential(
                nn.Linear(100, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 128),
            ).eval()
        model = self.make("BS_MLP")
        for name, tensor in historical_net.state_dict().items():
            self.assertTrue(torch.equal(tensor, model.net.state_dict()[name]), name)
        torch.testing.assert_close(model(self.S, self.anchor),
                                   historical_net(self.S) + self.anchor[:, None],
                                   atol=0, rtol=0)

    def test_same_seed_hash_distinct_seed_and_caller_rng_preserved(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                state_before = torch.random.get_rng_state().clone()
                a = self.make(arm, seed=42)
                self.assertTrue(torch.equal(state_before, torch.random.get_rng_state()))
                b = self.make(arm, seed=42)
                c = self.make(arm, seed=3407)
                self.assertEqual(state_hash(a), state_hash(b))
                self.assertNotEqual(state_hash(a), state_hash(c))

    def test_checkpoint_round_trip_eval_prediction_exact(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = self.make(arm)
                with torch.no_grad():
                    before = model(self.S, self.anchor)
                data = io.BytesIO()
                torch.save(model.state_dict(), data)
                data.seek(0)
                restored = self.make(arm, seed=3407)
                restored.load_state_dict(torch.load(data, map_location="cpu", weights_only=True))
                with torch.no_grad():
                    after = restored(self.S, self.anchor)
                self.assertTrue(torch.equal(before, after))
                self.assertEqual(state_hash(model), state_hash(restored))

    def test_backward_paths_are_finite_and_do_not_modify_parameters(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = self.make(arm)
                initial_hash = state_hash(model)
                prefix = self.S.clone().requires_grad_(True)
                output = model(prefix, self.anchor)
                # Nonuniform query weights ensure the spectral loss is not a
                # complete-period sum that analytically cancels frequencies.
                weights = torch.linspace(0.2, 1.4, 128)[None]
                ((output - weights).square() * weights).mean().backward()
                self.assertIsNotNone(prefix.grad)
                self.assertTrue(torch.isfinite(prefix.grad).all())
                self.assertGreater(torch.count_nonzero(prefix.grad).item(), 0)
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, (arm, name))
                    self.assertTrue(torch.isfinite(parameter.grad).all(), (arm, name))
                    self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0, (arm, name))
                self.assertEqual(initial_hash, state_hash(model))
        self.assertEqual(self.synthetic_optimizer_updates, 0)

    def test_model_structures_fixed_prefix_mixing(self):
        tcn = self.make("SOH_TCN")
        self.assertEqual(len(tcn.blocks), 3)
        for block, dilation in zip(tcn.blocks, (1, 2, 4)):
            convolutions = [module for module in block.modules() if isinstance(module, nn.Conv1d)]
            self.assertEqual(len(convolutions), 2)
            for conv in convolutions:
                self.assertEqual(conv.kernel_size, (3,))
                self.assertEqual(conv.dilation, (dilation,))
                self.assertEqual(conv.padding, (dilation,))
        transformer = self.make("SOH_TRANSFORMER")
        self.assertEqual(len(transformer.layers), 2)
        self.assertEqual(tuple(transformer.position_encoding.shape), (100, 64))
        self.assertFalse(transformer.position_encoding.requires_grad)
        for layer in transformer.layers:
            self.assertEqual(layer.self_attn.num_heads, 4)
            self.assertEqual(layer.linear1.out_features, 256)
        self.assertFalse(torch.equal(transformer.layers[0].linear1.weight,
                                     transformer.layers[1].linear1.weight))

    def test_fits_known_fourier_mode_phase_energy_and_query_interpolation(self):
        model = self.make("FITS_CORE")
        phase = math.pi / 4
        with torch.no_grad():
            model.frequency_interpolation.weight.zero_()
            model.frequency_interpolation.bias.zero_()
            # A period-100 input has bin 1; a length-5000 continuation has bin
            # 50. A complex phase rotation must rotate the output sinusoid.
            model.frequency_interpolation.weight[50, 1] = complex(math.cos(phase), math.sin(phase))
        slots = np.arange(100, dtype=np.float64)
        S = torch.tensor(np.cos(2 * math.pi * slots / 100)[None], dtype=torch.float32)
        anchor = torch.tensor([0.9])
        with torch.no_grad():
            joint = model.forecast_standardized_soh(S)
            actual = model(S, anchor)
        full_expected = np.cos(2 * math.pi * np.arange(5000, dtype=np.float64) / 100 + phase)
        np.testing.assert_allclose(joint.numpy()[0], full_expected, atol=2e-6, rtol=0)
        sampled = np.interp(self.grid.numpy(), np.arange(5000), full_expected)
        expected = anchor.item() + (sampled - S[0, -1].item()) * self.soh_std / 0.2
        np.testing.assert_allclose(actual.numpy()[0], expected, atol=8e-7, rtol=0)

    def test_fits_independent_numpy_complex_formula(self):
        model = self.make("FITS_CORE", seed=3407)
        x = self.S.numpy().astype(np.float64)
        mean = x.mean(axis=1, keepdims=True)
        scale = np.sqrt(x.var(axis=1, ddof=1, keepdims=True) + 1e-5)
        retained = np.fft.rfft((x - mean) / scale, axis=1)[:, :8]
        weight = model.frequency_interpolation.weight.detach().numpy()
        bias = model.frequency_interpolation.bias.detach().numpy()
        mapped = retained @ weight.T + bias
        padded = np.zeros((3, 2501), dtype=np.complex128)
        padded[:, :400] = mapped
        expected = np.fft.irfft(padded, n=5000, axis=1) * 50 * scale + mean
        with torch.no_grad():
            actual = model.forecast_standardized_soh(self.S).numpy()
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=2e-6)

    def test_fits_constant_prefix_is_finite_without_persistence_override(self):
        model = self.make("FITS_CORE")
        constant = torch.tensor([1.5, -2.0, 0.0])[:, None].expand(3, 100).clone()
        with torch.no_grad():
            ordinary = model(constant, self.anchor)
        self.assertTrue(torch.isfinite(ordinary).all())
        # With zero map and zero complex bias, the spectral core reconstructs
        # each constant exactly and therefore contributes zero anchored delta.
        with torch.no_grad():
            model.frequency_interpolation.weight.zero_()
            model.frequency_interpolation.bias.zero_()
            zero_map = model(constant, self.anchor)
        self.assertTrue(torch.equal(zero_map, self.anchor[:, None].expand(-1, 128)))

    def test_fits_instance_shift_cancels_in_shared_anchor_coordinate(self):
        model = self.make("FITS_CORE")
        with torch.no_grad():
            before = model(self.S, self.anchor)
            after = model(self.S + 4.0, self.anchor)
        torch.testing.assert_close(before, after, atol=8e-7, rtol=2e-6)

    def test_invalid_inputs_fail_closed(self):
        for arm in ARMS:
            model = self.make(arm)
            for bad_prefix, bad_anchor in (
                (self.S[:, :99], self.anchor),
                (self.S, self.anchor[:, None]),
                (self.S, self.anchor[:2]),
                (torch.empty(0, 100), torch.empty(0)),
            ):
                with self.subTest(arm=arm, shape=tuple(bad_prefix.shape)):
                    with self.assertRaises(ValueError):
                        model(bad_prefix, bad_anchor)
            bad = self.S.clone()
            bad[0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "NONFINITE"):
                model(bad, self.anchor)
            bad_anchor = self.anchor.clone()
            bad_anchor[0] = float("inf")
            with self.assertRaisesRegex(ValueError, "NONFINITE"):
                model(self.S, bad_anchor)
        for bad_std in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "SOH_STD"):
                build_model("BS_MLP", 42, self.grid, bad_std)
        with self.assertRaisesRegex(ValueError, "UNKNOWN"):
            build_model("UNREGISTERED", 42, self.grid, self.soh_std)
        for bad_grid in (self.grid[:127], self.grid.flip(0), self.grid - 1.0):
            with self.assertRaises(ValueError):
                build_model("BS_MLP", 42, bad_grid, self.soh_std)


if __name__ == "__main__":
    unittest.main(verbosity=2)
