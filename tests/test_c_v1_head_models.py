"""Synthetic-only zero-optimizer-step head qualification."""
import io
import random
import unittest

import numpy as np
import torch

from src.models.c_v1_head_controls_20261027 import (
    ARMS, PARAMETER_COUNTS, MatchedHead, build_head, query_positions)
from scripts.c_v1_head_controls_20261027 import train


class MatchedHeadTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(12345)
        self.H = torch.randn(3, 100, 64, generator=generator)
        self.anchor = torch.tensor([.8, .6, .9], dtype=torch.float32)

    def test_registered_parameter_counts_shapes_and_fp32(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_head(arm, 42).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETER_COUNTS[arm])
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertTrue(all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters()))
                prediction = model(self.H, self.anchor)
                self.assertEqual(prediction.shape, (3, 128))
                self.assertEqual(prediction.dtype, torch.float32)
                self.assertTrue(torch.isfinite(prediction).all())

    def test_anchor_added_exactly_once(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_head(arm, 42).eval()
                residual = model.residual(self.H)
                torch.testing.assert_close(model(self.H, self.anchor), residual + self.anchor[:, None], rtol=0, atol=0)
                shifted = model(self.H, self.anchor + .2) - model(self.H, self.anchor)
                torch.testing.assert_close(shifted, torch.full_like(shifted, .2), rtol=0, atol=2e-7)

    def test_history_and_explicit_time_responses(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_head(arm, 42).eval()
                first = model(self.H, self.anchor)
                altered = self.H.clone()
                altered[:, 3:11, :9] += .7
                self.assertGreater(float((model(altered, self.anchor) - first).abs().max()), 1e-6)
                if arm != "POOL_NODES":
                    features = model.time_features()
                    self.assertEqual(features.shape, (128, 2))
                    self.assertGreater(float((features[0] - features[-1]).abs().max()), .9)
                    # The actual scalar outputs respond to the fixed query coordinate.
                    fixed_history = self.H[:1].expand(3, -1, -1)
                    output = model(fixed_history, torch.zeros(3))
                    self.assertGreater(float((output[:, 0] - output[:, -1]).abs().max()), 1e-6)

    def test_every_parameter_tensor_has_finite_nonzero_gradient_path(self):
        # Tensor-level path checks do not claim every coordinate identifiable;
        # standard attention K-bias has a known softmax translation symmetry.
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_head(arm, 3407).train()
                output = model(self.H, self.anchor)
                target = torch.linspace(.9, -.4, 128)[None, :].expand_as(output)
                (output - target).square().mean().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, (arm, name))
                    self.assertTrue(torch.isfinite(parameter.grad).all(), (arm, name))
                    self.assertGreater(float(parameter.grad.abs().sum()), 0., (arm, name))

    def test_same_arm_seed_and_state_roundtrip_prediction_replay(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_head(arm, 42).eval()
                same = build_head(arm, 42).eval()
                first = model(self.H, self.anchor)
                torch.testing.assert_close(first, same(self.H, self.anchor), rtol=0, atol=0)
                memory = io.BytesIO()
                torch.save(model.state_dict(), memory)
                memory.seek(0)
                fresh = build_head(arm, 3407).eval()
                fresh.load_state_dict(torch.load(memory, map_location="cpu", weights_only=True), strict=True)
                torch.testing.assert_close(first, fresh(self.H, self.anchor), rtol=0, atol=0)

    def test_frozen_features_are_not_head_parameters_or_mutated(self):
        original = self.H.clone()
        for arm in ARMS:
            model = build_head(arm, 42).eval()
            model(self.H, self.anchor).sum().backward()
            self.assertIsNone(self.H.grad)
            self.assertFalse(any(name.startswith("encoder") for name, _ in model.named_parameters()))
        torch.testing.assert_close(self.H, original, rtol=0, atol=0)

    def test_labels_masks_domain_and_future_lengths_are_not_forward_arguments(self):
        model = build_head("POOL_NODES", 42)
        with self.assertRaises(TypeError):
            model(self.H, self.anchor, target=torch.zeros(3, 128))
        with self.assertRaises(TypeError):
            model(self.H, self.anchor, mask=torch.ones(3, 128))

    def test_input_grid_dtype_shape_and_finiteness_guards(self):
        with self.assertRaises(ValueError):
            MatchedHead("POOL_NODES", query_positions() + .01)
        model = build_head("TOKEN_QUERY", 42)
        with self.assertRaises(ValueError):
            model(self.H.double(), self.anchor)
        with self.assertRaises(ValueError):
            model(self.H[:, :99], self.anchor)
        with self.assertRaises(ValueError):
            model(self.H, self.anchor[:, None])
        bad = self.H.clone()
        bad[0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            model(bad, self.anchor)


class TrainingHelperZeroStepTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    @staticmethod
    def feature_pack():
        n = 3
        prefix = np.tile(np.linspace(1., .98, 100, dtype=np.float32), (n, 1))
        target = np.tile(np.linspace(1., -.3, 5000, dtype=np.float32), (n, 1))
        target[:, :100] = prefix
        mask = np.zeros((n, 5000), dtype=bool)
        mask[:, 100:350] = True
        return dict(H=np.random.default_rng(23).normal(size=(n, 100, 64)).astype(np.float32),
                    z100=prefix[:, 99].copy(), target=target, original_mask=mask,
                    ids=np.array([f"synthetic-{i}" for i in range(n)]),
                    domains=np.array(["SYNTHETIC", "SYNTHETIC", "SECOND_SYNTHETIC"]),
                    soh_encoded=prefix, query_positions=query_positions().numpy())

    def test_loss_uses_point_denominator_and_masks_nan_before_arithmetic(self):
        prediction = torch.tensor([[1., 3., float("nan")]], requires_grad=True)
        target = torch.tensor([[0., 1., float("nan")]])
        valid = torch.tensor([[True, True, False]])
        loss, square_sum, count = train.masked_query_mse(prediction, target, valid)
        self.assertEqual(count, 2)
        self.assertEqual(float(square_sum), 5.)
        self.assertEqual(float(loss), 2.5)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[1., 2., 0.]]), rtol=0, atol=0)
        with self.assertRaises(RuntimeError):
            train.masked_query_mse(prediction, target, torch.zeros_like(valid))

    def test_source_evaluation_preserves_legacy_nine_keys_and_observed_prefix(self):
        values = train._validate_pack(self.feature_pack(), "SYNTHETIC")
        head = build_head("POOL_FUNCTION", 42).eval()
        assessment = train.evaluate(head, values)
        self.assertEqual(set(assessment["archive"]), train.metrics.PREDICTION_KEYS)
        self.assertEqual(assessment["model_forward_calls"], 1)
        self.assertEqual(set(assessment["summary"]), set(train.metrics.WINDOWS))
        np.testing.assert_array_equal(assessment["archive"]["prediction"][:, :100], values["soh_encoded"])
        np.testing.assert_array_equal(assessment["archive"]["prediction"][:, 99], values["z100"])
        self.assertEqual(assessment["summary"]["full"]["points"], 750)
        self.assertIsNone(assessment["summary"]["500_5000"]["mae"])
        self.assertGreaterEqual(assessment["summary"]["full"]["mae"], 0.)

    def test_visible_anchor_and_supported_targets_are_validated(self):
        values = self.feature_pack()
        values["target"][0, 1000] = np.nan
        train._validate_pack(values, "SYNTHETIC")
        values["target"][0, 110] = np.nan
        with self.assertRaisesRegex(RuntimeError, "NONFINITE_SUPPORTED_LABEL"):
            train._validate_pack(values, "SYNTHETIC")
        values = self.feature_pack()
        values["z100"][0] += .01
        with self.assertRaisesRegex(RuntimeError, "ANCHOR_NOT_OWN_OBSERVED_RECORD99"):
            train._validate_pack(values, "SYNTHETIC")

    def test_full_checkpoint_and_nonempty_adam_state_roundtrip_without_step(self):
        head = build_head("TOKEN_QUERY", 42).eval()
        optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
        # Populate a synthetic optimizer STATE, not a training update.  This
        # checks moment tensors survive serialization; optimizer.step is never called.
        for parameter in head.parameters():
            optimizer.state[parameter] = dict(step=torch.tensor(7.),
                exp_avg=torch.full_like(parameter, .01), exp_avg_sq=torch.full_like(parameter, .003))
        generator = torch.Generator().manual_seed(42)
        payload = train._checkpoint_payload(head, optimizer, generator, {"epoch": 7})
        memory = io.BytesIO()
        torch.save(payload, memory)
        memory.seek(0)
        restored = torch.load(memory, map_location="cpu", weights_only=False)
        fresh = build_head("TOKEN_QUERY", 3407).eval()
        fresh.load_state_dict(restored["model_state"], strict=True)
        fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=3e-4, weight_decay=1e-4)
        fresh_optimizer.load_state_dict(restored["optimizer_state"])
        self.assertEqual(train.state_sha(fresh), restored["model_state_sha256"])
        self.assertEqual(train.state_sha(fresh_optimizer.state_dict()), restored["optimizer_state_sha256"])
        random.random()
        np.random.random()
        torch.rand(2)
        torch.randperm(5, generator=generator)
        fresh_generator = torch.Generator()
        train.restore_rng(restored["rng"], fresh_generator)
        self.assertEqual(train.state_sha(train.rng_state(fresh_generator)), restored["rng_state_sha256"])
        H = torch.from_numpy(self.feature_pack()["H"])
        z100 = torch.from_numpy(self.feature_pack()["z100"])
        torch.testing.assert_close(head(H, z100), fresh(H, z100), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
