"""Artificial feature/gradient acceptance: no data, fitting, or optimizer steps."""
from __future__ import annotations

import io
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kim_operation_baseline_core as legacy
import kim_information_features as features


def fixture(n=4):
    rng = np.random.default_rng(281)
    static = rng.normal(size=(n, 46)).astype(np.float32)
    static[:, 5:10] = 1.0
    static[:, 10:20] = 0.0
    static[:, 20:30] = 1.0
    past = np.repeat(np.arange(n)[:, None] % 4, 4, axis=1)
    static[:, 30:46] = np.eye(4, dtype=np.float32)[past].reshape(n, 16)
    plan = (np.arange(20)[None, :] + np.arange(n)[:, None]) % 4
    anchor = np.linspace(.85, .95, n).astype(np.float32)
    return static, plan.astype(np.int64), anchor


def unlocked_model(information, seed=42):
    model = features.build_model(seed, information)
    # A fixed fixture assignment, not a fit or optimizer update.
    with torch.no_grad():
        model.head.weight.fill_(.03)
        model.head.bias.fill_(.015)
    return model


def recipe_pair():
    static, _, anchor = fixture(2)
    static[1] = static[0]
    anchor[1] = anchor[0]
    static[:, 30:46] = np.eye(4, dtype=np.float32)[np.zeros((2, 4), dtype=int)].reshape(2, 16)
    plans = [np.repeat(order, 6)[4:] for order in ((0, 1, 2, 3), (0, 2, 1, 3))]
    return static, np.asarray(plans, dtype=np.int64), anchor


class InformationFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_input_guards_and_no_di_values(self):
        static, plan, _ = fixture()
        for information in features.INFORMATION_ARMS:
            bad = static.copy()
            bad[0, 10] = .01
            with self.assertRaisesRegex(ValueError, "ZERO_DI"):
                features.build_query_features(bad, plan, information)
            with self.assertRaisesRegex(ValueError, "ZERO_DI"):
                features.build_model(42, information).residuals(torch.tensor(bad), torch.tensor(plan))
        with self.assertRaisesRegex(ValueError, "INFORMATION"):
            features.build_query_features(static, plan, "HDI")
        with self.assertRaisesRegex(ValueError, "INFORMATION"):
            features.build_model(42, "UNKNOWN")
        with self.assertRaises(ValueError):
            features.build_query_features(static[:, :45], plan, "HF")
        bad_plan = plan.copy()
        bad_plan[0, 0] = 4
        with self.assertRaises(ValueError):
            features.build_query_features(static, bad_plan, "HF")

    def test_exact_feature_slots_dtype_and_input_immutability(self):
        static, plan, _ = fixture()
        saved_static, saved_plan = static.copy(), plan.copy()
        old = legacy.build_query_features(static, plan)
        for information in features.INFORMATION_ARMS:
            expected = old.copy()
            if information == "HF":
                expected[:, :, 30:46] = 0
            if information != "HO":
                expected[:, :, 46:126] = 0
            if information in ("HF", "HP"):
                expected[:, :, 126:130] = 0
            elif information == "HC":
                expected[:, :, 122:126] = np.eye(4, dtype=np.float32)[plan]
            actual = features.build_query_features(static, plan, information)
            self.assertEqual(actual.shape, (4, 20, 133))
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(static, saved_static)
        np.testing.assert_array_equal(plan, saved_plan)

    def test_hf_invariant_to_past_and_future_hp_invariant_to_future(self):
        static, plan, anchor = fixture()
        changed_static, changed_plan = static.copy(), (plan + 1) % 4
        changed_static[:, 30:46] = np.roll(static[:, 30:46].reshape(4, 4, 4), 1, axis=2).reshape(4, 16)
        for information in ("HF", "HP"):
            allowed_static = changed_static if information == "HF" else static
            np.testing.assert_array_equal(
                features.build_query_features(static, plan, information),
                features.build_query_features(allowed_static, changed_plan, information))
            model = unlocked_model(information)
            before = model(torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
            after = model(torch.tensor(allowed_static), torch.tensor(changed_plan), torch.tensor(anchor))
            self.assertTrue(torch.equal(before, after))
        self.assertFalse(np.array_equal(features.build_query_features(static, plan, "HP"),
                                        features.build_query_features(changed_static, plan, "HP")))

    def test_hc_middle_swap_invariance_only_in_ambiguous_slots(self):
        static, plan, anchor = recipe_pair()
        hc = features.build_query_features(static, plan, "HC")
        ho = features.build_query_features(static, plan, "HO")
        np.testing.assert_array_equal(hc[0, 14:], hc[1, 14:])
        self.assertFalse(np.array_equal(ho[0, 14:], ho[1, 14:]))
        self.assertFalse(np.array_equal(hc[0, 2:14], hc[1, 2:14]))
        model = unlocked_model("HC")
        prediction = model(torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
        self.assertTrue(torch.equal(prediction[0, 14:], prediction[1, 14:]))

    def test_recipe_metadata_identifiability_and_twelve_ambiguous_pairs(self):
        orders = list(itertools.permutations(range(4)))
        for h in range(1, 21):
            summaries = {}
            for order in orders:
                prefix = tuple(np.repeat(order, 6)[4:4 + h])
                signature = (order[0], tuple(prefix.count(c) for c in range(4)), prefix[-1])
                summaries.setdefault(signature, set()).add(prefix)
            if h <= 14:
                self.assertTrue(all(len(prefixes) == 1 for prefixes in summaries.values()))
            else:
                self.assertEqual(len(summaries), 12)
                self.assertTrue(all(len(prefixes) == 2 for prefixes in summaries.values()))

    def test_query_suffix_is_invisible_in_every_arm_numpy_and_torch(self):
        static, plan, anchor = fixture()
        changed = plan.copy()
        changed[:, 7:] = (changed[:, 7:] + 1) % 4
        for information in features.INFORMATION_ARMS:
            np.testing.assert_array_equal(features.build_query_features(static, plan, information)[:, :7],
                                          features.build_query_features(static, changed, information)[:, :7])
            model = unlocked_model(information)
            before = model(torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
            after = model(torch.tensor(static), torch.tensor(changed), torch.tensor(anchor))
            self.assertTrue(torch.equal(before[:, :7], after[:, :7]))

    def test_same_complete_initial_state_count_and_rng_preservation(self):
        for seed in (42, 3407):
            old = legacy.build_model("MLP", seed)
            for information in features.INFORMATION_ARMS:
                before_rng = torch.random.get_rng_state().clone()
                model = features.build_model(seed, information)
                self.assertTrue(torch.equal(before_rng, torch.random.get_rng_state()))
                self.assertIsInstance(model, legacy.QueryMLP)
                self.assertEqual(legacy.parameter_count(model), 53458)
                self.assertEqual(set(model.state_dict()), set(old.state_dict()))
                self.assertEqual(legacy.state_dict_sha256(model), legacy.state_dict_sha256(old))

    def test_ho_bitwise_legacy_numpy_and_torch_with_nonzero_random_head(self):
        static, plan, anchor = fixture()
        np.testing.assert_array_equal(features.build_query_features(static, plan, "HO"),
                                      legacy.build_query_features(static, plan))
        old = legacy.build_model("MLP", 3407)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(103)
            with torch.no_grad():
                old.head.weight.copy_(torch.randn_like(old.head.weight) * .03)
                old.head.bias.copy_(torch.randn_like(old.head.bias) * .01)
        new = features.build_model(42, "HO")
        new.load_state_dict(old.state_dict())
        args = (torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
        self.assertTrue(torch.equal(old.residuals(*args[:2]), new.residuals(*args[:2])))
        self.assertTrue(torch.equal(old(*args), new(*args)))

    def test_numpy_torch_control_features_match_at_legacy_precision(self):
        static, plan, _ = fixture()
        for information in features.INFORMATION_ARMS:
            model = unlocked_model(information)
            numpy_path = model.head(model.hidden(torch.tensor(
                features.build_query_features(static, plan, information)))).squeeze(-1)
            torch_path = model.residuals(torch.tensor(static), torch.tensor(plan))
            # The frozen NumPy query basis uses float64 before FP32 casting;
            # the frozen Torch basis computes directly in FP32.
            torch.testing.assert_close(numpy_path, torch_path, atol=1e-7, rtol=1e-6)

    def test_zero_head_anchor_and_upstream_paths_after_fixture_head_change(self):
        static, plan, anchor = fixture()
        for information in features.INFORMATION_ARMS:
            model = features.build_model(42, information)
            args = (torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
            prediction = model(*args)
            self.assertTrue(torch.equal(prediction, args[2][:, None].expand(4, 20)))
            prediction.sum().backward()
            self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
            for name, parameter in model.named_parameters():
                if not name.startswith("head."):
                    self.assertEqual(parameter.grad.abs().sum().item(), 0, name)
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                model.head.weight.fill_(.03)
            model(*args).sum().backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
            columns = features.build_query_features(static, plan, information)
            always_zero = ~np.any(columns != 0, axis=(0, 1))
            self.assertEqual(model.hidden[0].weight.grad[:, always_zero].abs().sum().item(), 0)

    def test_potential_path_counts_and_checkpoint_restore(self):
        static, plan, anchor = fixture()
        orders = list(itertools.permutations(range(4)))
        all_static, _, _ = fixture(24)
        for i, order in enumerate(orders):
            all_static[i, 30:46] = np.eye(4, dtype=np.float32)[[order[0]] * 4].reshape(16)
        all_plan = np.asarray([np.repeat(order, 6)[4:] for order in orders], dtype=np.int64)
        for information in features.INFORMATION_ARMS:
            table = features.build_query_features(all_static, all_plan, information)
            nonzero_columns = int(np.any(table != 0, axis=(0, 1)).sum())
            self.assertEqual(nonzero_columns, features.NONZERO_CAPABLE_INPUT_COLUMNS[information])
            path_count = 53458 - (133 - nonzero_columns) * 173
            self.assertEqual(path_count, features.POTENTIAL_GRADIENT_PATH_PARAMETERS[information])
            model = unlocked_model(information)
            args = (torch.tensor(static), torch.tensor(plan), torch.tensor(anchor))
            before = model(*args)
            stream = io.BytesIO()
            torch.save(model.state_dict(), stream)
            stream.seek(0)
            restored = features.build_model(3407, information)
            restored.load_state_dict(torch.load(stream, weights_only=True))
            self.assertEqual(legacy.state_dict_sha256(model), legacy.state_dict_sha256(restored))
            self.assertTrue(torch.equal(before, restored(*args)))


if __name__ == "__main__":
    result = unittest.main(exit=False)
    print("ACTUAL_FITS=0; SCALER_FITS=0; OPTIMIZER_UPDATES=0; ARTIFICIAL_FORWARD_BACKWARD_ONLY")
    sys.exit(0 if result.result.wasSuccessful() else 1)
