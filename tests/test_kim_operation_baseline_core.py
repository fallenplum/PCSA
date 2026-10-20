"""Synthetic-only core acceptance: zero sklearn fits and zero optimizer steps."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import kim_operation_baseline_core as core


def fixture(n: int = 4) -> core.PrefixInputs:
    rng = np.random.default_rng(153)
    q = 3.15 - np.arange(5)[None, :] * .025 + rng.normal(0, .006, (n, 5))
    di = rng.normal(0, 30, (n, 10))
    return core.PrefixInputs(q, np.ones_like(q, bool), di, np.ones_like(di, bool),
                             np.tile(np.arange(4), (n, 1)),
                             np.stack([np.arange(20) % 4 for _ in range(n)]))


def replacement(inputs: core.PrefixInputs, **changes) -> core.PrefixInputs:
    data = {k: getattr(inputs, k) for k in
            ("q_history", "q_mask", "di", "di_mask", "past_plan", "future_plan")}
    data.update(changes)
    return core.PrefixInputs(**data)


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_population_masked_moments_one_row_per_cell(self):
        data = fixture()
        qm = data.q_mask.copy()
        qm[0, 0] = False
        di_mask = data.di_mask.copy()
        di_mask[:, 3] = False
        q = data.q_history.copy()
        q[0, 0] = np.nan
        di = data.di.copy()
        di[:, 3] = np.inf
        data = replacement(data, q_history=q, q_mask=qm, di=di, di_mask=di_mask)
        scaler = core.PrefixScaler.fit(data, cell_ids=["a", "b", "c", "d"])
        self.assertAlmostEqual(scaler.means_[0], np.mean(q[1:, 0] / 3.2))
        self.assertEqual(scaler.counts_[0], 3)
        self.assertEqual(scaler.counts_[8], 0)
        self.assertEqual(scaler.means_[8], 0)
        self.assertEqual(scaler.scales_[8], 1)
        static = scaler.transform_static(data)
        self.assertEqual(static[0, 0], 0)
        np.testing.assert_array_equal(static[:, 13], 0)
        self.assertTrue(np.isfinite(static).all())

    def test_unique_fitting_cells_required(self):
        with self.assertRaisesRegex(ValueError, "UNIQUE_FITTING_CELL"):
            core.PrefixScaler().fit(fixture(), cell_ids=["a", "a", "c", "d"])
        with self.assertRaisesRegex(ValueError, "UNIQUE_FITTING_CELL"):
            core.PrefixScaler().fit(fixture(), cell_ids=["a"])

    def test_fitting_only_no_query_replication_no_target_interface(self):
        data = fixture()
        fitting = data.subset([0, 2])
        scaler = core.PrefixScaler().fit(fitting, cell_ids=["a", "c"])
        expected = (fitting.q_history / core.Q_SCALE).mean(axis=0)
        np.testing.assert_allclose(scaler.means_[:5], expected)
        self.assertEqual(scaler.n_fit_cells_, 2)
        before = json.dumps(scaler.to_state(), sort_keys=True)
        held = replacement(data.subset([1, 3]), q_history=data.q_history[[1, 3]] + 100)
        scaler.transform_static(held)
        self.assertEqual(before, json.dumps(scaler.to_state(), sort_keys=True))
        fp = (fitting.future_plan + 1) % 4
        other = core.PrefixScaler().fit(replacement(fitting, future_plan=fp), cell_ids=["a", "c"])
        self.assertEqual(scaler.to_state(), other.to_state())
        with self.assertRaises(TypeError):
            core.PrefixScaler().fit(fitting, cell_ids=["a", "c"], future_targets=np.ones((2, 20)))

    def test_h_has_zero_di_but_shared_support_and_inputs_unmodified(self):
        data = fixture()
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b", "c", "d"])
        changed = replacement(data, di=data.di + 12345)
        h = scaler.transform_static(data, "H")
        h_changed = scaler.transform_static(changed, "H")
        hdi = scaler.transform_static(data, "HDI")
        np.testing.assert_array_equal(h, h_changed)
        np.testing.assert_array_equal(h[:, 10:20], 0)
        np.testing.assert_array_equal(h[:, 20:30], hdi[:, 20:30])
        np.testing.assert_array_equal(h[:, :10], hdi[:, :10])
        self.assertFalse(np.array_equal(hdi, scaler.transform_static(changed, "HDI")))
        self.assertFalse(data.di.flags.writeable)

    def test_scaler_restore_and_bad_state_rejected(self):
        data = fixture()
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b", "c", "d"])
        state = json.loads(json.dumps(scaler.to_dict()))
        restored = core.PrefixScaler.from_dict(state)
        np.testing.assert_array_equal(scaler.transform_static(data), restored.transform_static(data))
        state["scales"][0] = 0
        with self.assertRaisesRegex(ValueError, "INVALID_SCALER_VALUES"):
            core.PrefixScaler.from_state(state)

    def test_missing_anchor_and_bad_categories_rejected(self):
        data = fixture()
        qm = data.q_mask.copy()
        qm[0, 4] = False
        with self.assertRaisesRegex(ValueError, "ANCHOR_REQUIRED"):
            replacement(data, q_mask=qm)
        fp = data.future_plan.copy()
        fp[0, 0] = 4
        with self.assertRaises(ValueError):
            replacement(data, future_plan=fp)
        bad_di = data.di.copy()
        bad_di[0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "OBSERVED_DI"):
            replacement(data, di=bad_di)

    def test_query_features_keep_order_and_hide_tail(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = scaler.transform_static(data)
        base = core.build_query_features(x, data.future_plan)
        ridge = core.build_ridge_features(x, data.future_plan)
        self.assertEqual(base.shape, (2, 20, 133))
        self.assertEqual(ridge.shape, (2, 20, 1378))
        np.testing.assert_array_equal(ridge[:, :, :133], base)
        np.testing.assert_allclose(base[0, :, 126:130].sum(axis=-1), np.arange(1, 21) / 20)
        np.testing.assert_array_equal(base[:, 0, 50:126], 0)
        edited = data.future_plan.copy()
        edited[:, 7:] = (edited[:, 7:] + 1) % 4
        np.testing.assert_array_equal(base[:, :7], core.build_query_features(x, edited)[:, :7])
        np.testing.assert_array_equal(ridge[:, :7], core.build_ridge_features(x, edited)[:, :7])
        swapped = data.future_plan.copy()
        swapped[:, [0, 1]] = swapped[:, [1, 0]]
        other = core.build_query_features(x, swapped)
        np.testing.assert_array_equal(base[:, 1, 126:130], other[:, 1, 126:130])
        self.assertFalse(np.array_equal(base[:, 1, 46:126], other[:, 1, 46:126]))

    def test_ridge_interaction_definition_and_h_di_zero(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = scaler.transform_static(data, "H")
        base = core.build_query_features(x, data.future_plan)
        ridge = core.build_ridge_features(x, data.future_plan)
        inter = ridge[:, :, 133:].reshape(2, 20, 15, 83)
        np.testing.assert_array_equal(inter[:, :, 5:], 0)
        np.testing.assert_allclose(inter[0, :, 0, :3], x[0, 0] * base[0, :, -3:])
        np.testing.assert_allclose(inter[0, :, 0, 3:], x[0, 0] * base[0, :, 46:126])

    def test_exact_parameter_counts_and_shared_complete_initialization(self):
        for family, count in (("MLP", 53458), ("GRU", 53505)):
            h = core.build_model(family, 42)
            torch.rand(100)
            hdi = core.build_model(family, 42)
            self.assertEqual(core.parameter_count(h), count)
            self.assertEqual(core.state_dict_sha256(h), core.state_dict_sha256(hdi))
            self.assertNotEqual(core.state_dict_sha256(h), core.state_dict_sha256(core.build_model(family, 3407)))
        self.assertLess(abs(53505 - 53458) / 53458, .01)

    def test_zero_head_anchor_exactly_once_and_units(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = scaler.transform_static(data)
        a = core.anchor_scaled(data)
        for family in ("MLP", "GRU"):
            model = core.build_model(family, 42)
            y = model(torch.tensor(x), torch.tensor(data.future_plan), torch.tensor(a))
            self.assertTrue(torch.equal(y, torch.tensor(a)[:, None].expand(2, 20)))
            np.testing.assert_allclose(core.predict_capacity_ah(model, x, data.future_plan, a),
                                       np.broadcast_to(data.q_history[:, -1:], (2, 20)), atol=5e-7)
            with torch.no_grad():
                model.head.bias.fill_(.125)
            actual = core.predict_capacity_ah(model, x, data.future_plan, a)
            np.testing.assert_allclose(actual, np.broadcast_to(data.q_history[:, -1:] + .4, (2, 20)), atol=5e-7)

    def test_unlocked_head_di_sensitivity_gradients_and_batch_two(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = scaler.transform_static(data)
        changed = scaler.transform_static(replacement(data, di=data.di + 70))
        plan = torch.tensor(data.future_plan)
        a = torch.tensor(core.anchor_scaled(data))
        for family in ("MLP", "GRU"):
            model = core.build_model(family, 42)
            # Fixed fixture assignment, not an optimizer update or learned fit.
            with torch.no_grad():
                model.head.weight.fill_(.03)
            inp = torch.tensor(x, requires_grad=True)
            y = model(inp, plan, a)
            y.square().mean().backward()
            self.assertGreater(inp.grad[:, 10:20].abs().sum().item(), 0)
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(p.grad.abs().sum().item(), 0, name)
            self.assertFalse(torch.allclose(y, model(torch.tensor(changed), plan, a)))
            single = torch.cat([model(torch.tensor(x[i:i+1]), plan[i:i+1], a[i:i+1]) for i in range(2)])
            torch.testing.assert_close(y, single, atol=2e-6, rtol=2e-6)
            h1 = torch.tensor(scaler.transform_static(data, "H"))
            h2 = torch.tensor(scaler.transform_static(replacement(data, di=data.di + 500), "H"))
            self.assertTrue(torch.equal(model(h1, plan, a), model(h2, plan, a)))

    def test_zero_initialization_first_gradient_behavior(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        for family in ("MLP", "GRU"):
            model = core.build_model(family, 42)
            y = model(torch.tensor(scaler.transform_static(data)), torch.tensor(data.future_plan),
                      torch.tensor(core.anchor_scaled(data)))
            y.sum().backward()
            self.assertGreater(model.head.weight.grad.abs().sum().item(), 0)
            for name, p in model.named_parameters():
                if not name.startswith("head."):
                    self.assertIsNotNone(p.grad)
                    self.assertEqual(p.grad.abs().sum().item(), 0, name)

    def test_both_models_prefix_causal_and_checkpoint_replay(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = torch.tensor(scaler.transform_static(data))
        p = torch.tensor(data.future_plan)
        changed = p.clone()
        changed[:, 7:] = (changed[:, 7:] + 1) % 4
        a = torch.tensor(core.anchor_scaled(data))
        for family in ("MLP", "GRU"):
            model = core.build_model(family, 42)
            with torch.no_grad():
                model.head.weight.fill_(.03)
            before = model(x, p, a)
            torch.testing.assert_close(before[:, :7], model(x, changed, a)[:, :7], atol=0, rtol=0)
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            buf.seek(0)
            restored = core.build_model(family, 3407)
            restored.load_state_dict(torch.load(buf, weights_only=True))
            self.assertEqual(core.state_dict_sha256(model), core.state_dict_sha256(restored))
            torch.testing.assert_close(before, restored(x, p, a), atol=0, rtol=0)

    def test_numpy_features_match_torch_mlp_path(self):
        data = fixture(2)
        scaler = core.PrefixScaler().fit(data, cell_ids=["a", "b"])
        x = scaler.transform_static(data)
        model = core.build_model("MLP", 42)
        with torch.no_grad():
            model.head.weight.fill_(.03)
        direct = model.head(model.hidden(torch.tensor(core.build_query_features(x, data.future_plan)))).squeeze(-1)
        actual = model.residuals(torch.tensor(x), torch.tensor(data.future_plan))
        torch.testing.assert_close(direct, actual, atol=1e-7, rtol=1e-6)


if __name__ == "__main__":
    result = unittest.main(exit=False)
    print("ACTUAL_SKLEARN_FITS=0; ACTUAL_OPTIMIZER_UPDATES=0; SYNTHETIC_FORWARD_BACKWARD_ONLY")
    sys.exit(0 if result.result.wasSuccessful() else 1)
