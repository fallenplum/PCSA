"""Synthetic denominator and exact journal checks. No battery training/data."""
from __future__ import annotations

from copy import deepcopy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.viq10lodo_extension import common as c
from scripts.viq10lodo_extension.train_native import (
    batch_denominators, materialize_intent, native_batch_objective,
    source_arrays, source_supervision, _buffer_snapshot,
)
from scripts.mamba_flow_fair_confirmation.journal import pack_gradients
from scripts.signal_only_4lodo_epo.train import rng_state, state_hash


class SyntheticAuxiliary(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 129)

    def forward(self, values):
        output = self.linear(values)
        return dict(queries=output[:, 1:], anchor=output[:, 0])

    def training_auxiliary(self, output, supervision):
        return {}


class NativeDenominatorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2339)
        self.values = torch.randn(5, 3)
        self.arrays = {
            "query_target": np.ones((5, 128), np.float32),
            "query_mask": np.zeros((5, 128), bool),
            "anchor_target": np.full(5, .9, np.float32),
            "anchor_mask": np.asarray([True, False, True, True, False]),
            "history_soh": np.ones((5, 100), np.float32),
            "history_mask": np.zeros((5, 100), bool),
            "rul": np.arange(5, dtype=np.float32),
            "rul_mask": np.asarray([False, True, False, True, False]),
        }
        for i, count in enumerate([0, 1, 25, 94, 128]):
            self.arrays["query_mask"][i, :count] = True
        for i, count in enumerate([100, 0, 32, 4, 89]):
            self.arrays["history_mask"][i, :count] = True

    def test_all_native_component_gradients_match_full_effective_batch(self):
        full = SyntheticAuxiliary()
        split = deepcopy(full)
        denominator = batch_denominators(self.arrays, np.arange(5))
        full_loss, _, _ = native_batch_objective(
            full, full(self.values), source_supervision(self.arrays, np.arange(5), "cpu"), denominator)
        full_loss.backward()
        split_value = 0.
        for indices in (np.asarray([0, 1]), np.asarray([2, 3]), np.asarray([4])):
            loss, _, _ = native_batch_objective(
                split, split(self.values[indices]), source_supervision(self.arrays, indices, "cpu"), denominator)
            split_value += float(loss)
            loss.backward()
        self.assertAlmostEqual(float(full_loss), split_value, places=4)
        for first, second in zip(full.parameters(), split.parameters()):
            torch.testing.assert_close(first.grad, second.grad, rtol=3e-6, atol=3e-5)

    def test_zero_support_contributes_finite_differentiable_zero(self):
        arrays = deepcopy(self.arrays)
        for name in ("query_mask", "anchor_mask", "history_mask", "rul_mask"):
            arrays[name][...] = False
        model = SyntheticAuxiliary()
        indices = np.arange(5)
        loss, _, _ = native_batch_objective(
            model, model(self.values), source_supervision(arrays, indices, "cpu"),
            batch_denominators(arrays, indices))
        self.assertEqual(float(loss), 0.)
        loss.backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertEqual(float(parameter.grad.abs().sum()), 0.)

    def test_source_arrays_keep_only_frozen_legal_query_and_anchor_labels(self):
        target = np.full((2, 5000), np.nan, np.float32)
        mask = np.zeros((2, 5000), bool)
        mask[0, c.QUERY[:5] - 1] = True
        target[mask] = 0.25
        pack = dict(query_records=c.QUERY.copy(), target_encoded=target,
            loss_mask=mask, anchor_label_encoded=np.asarray([0.25, np.nan], np.float32),
            anchor_capacity_state=np.asarray([1, 2]),
            aux_life_remaining=np.asarray([100, 200]),
            capacity_state=np.ones((2, 5000)))
        for arm in c.ARMS:
            arrays = source_arrays(pack, arm)
            self.assertEqual(set(arrays), {"query_target", "query_mask", "anchor_target", "anchor_mask"})
            self.assertEqual(int(arrays["query_mask"].sum()), 5)
            np.testing.assert_array_equal(arrays["anchor_mask"], [True, False])
            self.assertTrue(np.isfinite(arrays["query_target"]).all())
            self.assertTrue(np.isfinite(arrays["anchor_target"]).all())
            self.assertEqual(set(batch_denominators(arrays, np.arange(2))), {"query", "anchor"})
        with self.assertRaisesRegex(RuntimeError, "ARM_UNREGISTERED"):
            source_arrays(pack, "IC2ML-VIQ")


class NativeRecoveryTests(unittest.TestCase):
    def test_gradient_intent_restores_adam_and_mutable_batchnorm_buffers(self):
        torch.manual_seed(271)
        original = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 2))
        restored = deepcopy(original)
        first_optimizer = torch.optim.Adam(original.parameters(), lr=1e-4)
        second_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
        initial_optimizer = deepcopy(first_optimizer.state_dict())
        first_scaler = torch.amp.GradScaler("cuda", enabled=False)
        second_scaler = torch.amp.GradScaler("cuda", enabled=False)
        original.train()
        loss = original(torch.randn(4, 3)).square().mean()
        loss.backward()
        payload = dict(
            gradients=pack_gradients(original), buffers_after_forward=_buffer_snapshot(original),
            finite=True, scaler_after={}, rng_after_forward=rng_state(),
            next_state={"attempt": 1, "update": 1, "epoch": 1, "cursor": 4},
        )
        first_optimizer.step()
        second_optimizer.load_state_dict(initial_optimizer)
        state = materialize_intent(restored, second_optimizer, second_scaler, payload)
        self.assertEqual(state["update"], 1)
        self.assertEqual(state_hash(original.state_dict()), state_hash(restored.state_dict()))
        self.assertEqual(int(restored[0].num_batches_tracked), 1)
        for p1, p2 in zip(original.parameters(), restored.parameters()):
            for key, value in first_optimizer.state[p1].items():
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, second_optimizer.state[p2][key], rtol=0, atol=0)
                else:
                    self.assertEqual(value, second_optimizer.state[p2][key])

    def test_nonfinite_record_keeps_optimizer_and_copies_forward_buffers(self):
        original = nn.Sequential(nn.BatchNorm1d(3), nn.Linear(3, 1))
        restored = deepcopy(original)
        optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        initial_parameters = [p.detach().clone() for p in restored.parameters()]
        original(torch.randn(3, 3)).sum().backward()
        payload = dict(
            gradients=pack_gradients(original), buffers_after_forward=_buffer_snapshot(original),
            finite=False, scaler_after={}, rng_after_forward=rng_state(),
            next_state={"attempt": 1, "update": 0, "skips": 1},
        )
        state = materialize_intent(restored, optimizer, scaler, payload)
        self.assertEqual(state["update"], 0)
        self.assertEqual(len(optimizer.state), 0)
        for actual, expected in zip(restored.parameters(), initial_parameters):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(int(restored[0].num_batches_tracked), 1)


class NativeFitIntegrationTests(unittest.TestCase):
    def test_source_only_fit_matches_recovery_after_uncommitted_step(self):
        import tempfile
        from contextlib import contextmanager
        from types import ModuleType
        from unittest.mock import patch
        from scripts.viq10lodo_extension import train_native as trainer

        class TinyNative(nn.Module):
            native_output = True

            def __init__(self):
                super().__init__()
                self.network = nn.Sequential(nn.Linear(3, 16), nn.Dropout(.25), nn.Linear(16, 129))

            def forward(self, raw, point_mask):
                clean = torch.where(point_mask[..., None], raw, 0.)
                value = clean[:, :, 0, 0].mean(1)
                result = self.network(value)
                return dict(anchor=result[:, 0], queries=result[:, 1:])

            def training_auxiliary(self, result, supervision):
                return {}

        def initialized(unit):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(unit["seed"])
                model = TinyNative()
            return model, {"synthetic_constructor": True}

        rng = np.random.default_rng(6321)
        raw = rng.normal(size=(5, 100, 2, 150, 3)).astype(np.float32)
        target = np.full((5, 5000), .25, np.float32)
        support = np.zeros_like(target, dtype=bool)
        support[:, 100:500] = True
        pack = dict(
            raw=raw, point_mask=np.ones(raw.shape[:-1], bool),
            query_records=c.QUERY.copy(), target_encoded=target,
            loss_mask=support, score_mask=support, legacy_score_mask=support,
            anchor_label_encoded=np.full(5, .25, np.float32),
            anchor_capacity_state=np.ones(5, np.int8),
            capacity_state=np.ones((5, 5000), np.int8),
            ids=np.asarray(["synthetic_" + str(i) for i in range(5)]),
            domains=np.full(5, "synthetic_source"), scaler_sha256=np.asarray("synthetic"),
        )
        unit = dict(name="synthetic_native_unit", arm="CPMLP-VIQ",
                    fold="HUST", seed=3407, action="new_train")
        config = dict(
            optimizer="Adam", learning_rate=1e-4, betas=[.9, .999], eps=1e-8,
            weight_decay=0., effective_batch=2, microbatch=1,
            train_epochs=2, patience=10, precision="FP32", scheduler="constant",
        )
        module = ModuleType("scripts.viq10lodo_extension.model")
        module.initialized_model = initialized

        @contextmanager
        def source_model_module():
            name = "scripts.viq10lodo_extension.model"
            previous = sys.modules.get(name)
            sys.modules[name] = module
            try:
                yield
            finally:
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

        test_cache = c.PRIVATE / "synthetic_native_tests"
        test_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fit_", dir=test_cache) as temporary:
            directory = Path(temporary).resolve()
            self.assertTrue(directory.is_relative_to(test_cache.resolve()))
            final = []
            for branch, interrupted in (("uninterrupted", False), ("recovered", True)):
                private = directory / branch / "private"
                public = directory / branch / "public"
                report = directory / branch / "report"
                report.mkdir(parents=True)
                (report / "EXPERIMENT_LOCK.json").write_text('{"synthetic_lock":true}', encoding="utf-8")
                with patch.multiple(c, PRIVATE=private, PUBLIC=public, REPORT=report), \
                     patch.object(c, "units", return_value=[unit]), \
                     patch.object(c, "verify_lock", return_value={}), \
                     patch.object(c, "configurations", return_value={unit["arm"]: config}), \
                     patch.object(c, "load_data", return_value=pack) as loader, \
                     source_model_module():
                    if interrupted:
                        with patch.object(trainer, "_commit_record", side_effect=RuntimeError("synthetic_after_step")):
                            with self.assertRaisesRegex(RuntimeError, "synthetic_after_step"):
                                trainer.fit(unit, device="cpu")
                    receipt = trainer.fit(unit, device="cpu")
                    self.assertEqual(receipt["successful_updates"], 6)
                    self.assertEqual(receipt["attempts"], 6)
                    self.assertEqual(receipt["epochs_completed"], 2)
                    self.assertFalse(receipt["target_scored"])
                    self.assertFalse(receipt["update0_eligible"])
                    self.assertTrue(all(call.args[1] in ("train", "val")
                                        for call in loader.call_args_list))
                    fit_root = private / "fits" / unit["name"]
                    self.assertEqual(len(list((fit_root / "journal").glob("*.pt"))), 0)
                    if interrupted:
                        self.assertEqual(receipt["recovery_events"][0]["uncommitted_intents"], 1)
                        self.assertEqual(receipt["recovery_events"][0]["new_model_forwards"], 0)
                    state = torch.load(fit_root / "last.pt", map_location="cpu", weights_only=False)
                    final.append(state_hash(state["model"]))
            self.assertEqual(final[0], final[1])


if __name__ == "__main__":
    unittest.main()
