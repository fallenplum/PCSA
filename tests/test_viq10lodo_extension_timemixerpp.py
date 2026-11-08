"""Synthetic TimeMixer++ adapter checks with zero optimizer updates."""
from __future__ import annotations

import ast
import inspect
import numpy as np
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.viq10lodo_extension import timemixerpp


class TimeMixerPPVIQTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = timemixerpp.build(seed=3407)
        generator = torch.Generator().manual_seed(781)
        cls.raw = torch.randn(1, 100, 2, 150, 3, generator=generator)
        cls.mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)

    def test_author_identity_and_fixed_budget(self):
        identity = timemixerpp.verify_vendored_core()
        self.assertEqual(identity["model"], "TimeMixer++")
        self.assertEqual(identity["license"], "Apache-2.0")
        self.assertEqual(self.model.config["e_layers"], 3)
        self.assertEqual(self.model.config["top_k"], 3)
        self.assertEqual(self.model.config["global_batch_size"], 512)
        self.assertEqual(self.model.config["learning_rate"], 1e-3)
        self.assertEqual(self.model.config["precision"], "fp32")
        self.assertIn("task_adaptation", self.model.config["budget_origin"])
        self.assertEqual(tuple(inspect.signature(self.model.forward).parameters), ("raw", "point_mask"))

    def test_native_soh_shapes_and_query_coordinates(self):
        self.model.eval()
        with torch.no_grad():
            result = self.model(self.raw, self.mask)
            scales = self.model.representations(self.raw, self.mask)
        self.assertEqual([tuple(value.shape) for value in scales], [(1, 100, 64), (1, 50, 64), (1, 25, 64)])
        self.assertEqual(result["anchor"].shape, (1,))
        self.assertEqual(result["queries"].shape, (1, 128))
        self.assertEqual(result["queries"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(result["queries"]).all())
        expected = torch.linspace(101, 5000, 128, dtype=torch.float64).round().long()
        torch.testing.assert_close(self.model.query_records.cpu(), expected, rtol=0, atol=0)

    def test_masked_nan_isolation_and_explicit_support_channels(self):
        self.model.eval()
        mask = self.mask.clone()
        mask[:, 40:] = False
        changed = self.raw.clone()
        changed[:, 40:] = torch.nan
        with torch.no_grad():
            first = self.model(self.raw, mask)
            second = self.model(changed, mask)
        for name in ("anchor", "queries"):
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        features = timemixerpp._record_features(changed, mask)
        self.assertEqual(features.shape, (1, 100, 1200))
        self.assertTrue(torch.equal(features[0, :40, 900:], torch.ones(40, 300)))
        self.assertTrue(torch.equal(features[0, 40:], torch.zeros(60, 1200)))

    def test_all_missing_and_constant_fft_are_finite(self):
        self.model.eval()
        with torch.no_grad():
            result = self.model(torch.full_like(self.raw, torch.nan), torch.zeros_like(self.mask))
        self.assertTrue(torch.isfinite(result["anchor"]).all())
        self.assertTrue(torch.isfinite(result["queries"]).all())
        periods, weights, indices = timemixerpp._fft_nonzero_periods(torch.zeros(1, 25, 64), 3)
        self.assertTrue((indices > 0).all())
        self.assertTrue((periods > 0).all())
        self.assertTrue(torch.isfinite(weights).all())

    def test_cell_outputs_ignore_other_batteries_and_batch_permutation(self):
        self.model.eval()
        other = 20.0 * torch.sin(torch.arange(100).float()[None, :, None, None, None] * 1.7)
        other = other.expand_as(self.raw).contiguous()
        with torch.no_grad():
            alone = self.model(self.raw, self.mask)
            together = self.model(torch.cat((self.raw, other)), self.mask.repeat(2, 1, 1, 1))
            reverse = self.model(torch.cat((other, self.raw)), self.mask.repeat(2, 1, 1, 1))
        for name in ("anchor", "queries"):
            torch.testing.assert_close(alone[name][0], together[name][0], rtol=0, atol=0)
            torch.testing.assert_close(alone[name][0], reverse[name][1], rtol=0, atol=0)
            torch.testing.assert_close(together[name][1], reverse[name][0], rtol=0, atol=0)

    def test_dc_fix_matches_author_for_nonconstant_signals(self):
        source = timemixerpp.DIRECTORY / "_timemixerpp_official.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        original = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "FFT_for_Period")
        namespace = {"torch": torch, "np": np}
        exec(compile(ast.Module(body=[original], type_ignores=[]), str(source), "exec"), namespace)
        generator = torch.Generator().manual_seed(49)
        values = torch.randn(1, 25, 64, generator=generator)
        expected = namespace["FFT_for_Period"](values, 3)
        actual = timemixerpp._fft_nonzero_periods(values, 3)
        np.testing.assert_array_equal(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        np.testing.assert_array_equal(actual[2], expected[2])

    def test_all_129_rows_and_both_native_axes_receive_gradients(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        mask = self.mask.clone()
        mask[:, 70:] = False
        raw = self.raw.clone().requires_grad_(True)
        result = self.model(raw, mask)
        result["anchor"].sum().add(result["queries"].sum()).backward()
        for projection in self.model.soh_projection:
            rows = projection.weight.grad.abs().sum(-1)
            self.assertTrue((rows > 0).all())
        self.assertGreater(float(self.model.down_pool.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(self.model.enc_embedding.value_embedding.tokenConv.weight.grad.abs().sum()), 0.)
        for block in self.model.encoder_model:
            for axis in (block.row_attn_2d_trend, block.col_attn_2d_season):
                self.assertIsNotNone(axis.gamma.grad)
                self.assertTrue(torch.isfinite(axis.gamma.grad).all())
                self.assertGreater(float(axis.gamma.grad.abs().sum()), 0.)
        self.assertTrue(torch.equal(raw.grad[~mask], torch.zeros_like(raw.grad[~mask])))
        self.assertTrue(all(parameter.grad is not None for parameter in self.model.parameters()))
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in self.model.parameters()))
        self.model.zero_grad(set_to_none=True)


if __name__ == "__main__":
    unittest.main()
