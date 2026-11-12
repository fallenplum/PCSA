"""Finite CPU checks with constructor-only SR111 and generated tensors."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import torch

import parameter_groups as p


TASK = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = (TASK.parent / "_srsr_representation_head_mechanism_v1" / "repository" /
                  "research/srsr_representation_head_mechanism_v1/code")
OBSERVED = {}


class ParameterGroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        sys.path.insert(0, str(REFERENCE_ROOT))
        from scripts.viq10lodo_factorial_extension.model import SelfReferenceFlow
        from scripts.common_flow_state_encoder_factorial import model as base
        # Test the actual source class without loading canonical initializers,
        # selected checkpoints, data, or any other private serialized tensor.
        with mock.patch.object(base, "restore_canonical_initializer", return_value={}), \
             mock.patch.object(torch, "load", side_effect=AssertionError("Private weights are prohibited in QA")):
            cls.model = SelfReferenceFlow(backbone="M", seed=3407, require_canonical=False)
        cls.model.sr_arm = "SR-111"
        cls.model.capture_selection = False
        cls.model.eval()
        cls.layout = p.canonical_layout()
        OBSERVED["actual_source_model_schema"] = p.validate_model(cls.model)

    def test_actual_SR111_complete_partition_and_buffers(self):
        proof = p.validate_model(self.model, self.layout)
        self.assertEqual(proof["total_parameters"], 100525)
        self.assertEqual(proof["group_counts"], dict(content=8512, selection=812, shared_local=15688,
            history=56560, state_condition=15112, anchor=1089, future=2752))
        self.assertEqual(proof["excluded_buffer_scalars"], 7488)
        self.assertEqual(set(proof["excluded_buffers"]), set(p.BUFFER_SHAPES))
        manifest = p.layout_manifest(self.layout)
        projection = next(row for row in manifest["parameters"] if row["parameter"] == "local.mixer.in_proj.weight")
        self.assertEqual([(row["component"], row["axis0_start"], row["axis0_stop"]) for row in projection["slices"]],
                         [("z", 0, 64), ("x", 64, 128), ("B", 128, 132), ("C", 132, 136), ("delta", 136, 140)])
        self.assertNotIn("frontend.patch_position", {row["parameter"] for row in manifest["parameters"]})

    def test_manual_content_and_selection_vector_slices(self):
        state = self.model.state_dict()
        vectors, receipt = p.state_vectors(state)
        expected_content = torch.cat((state["local.mixer.conv1d.bias"][:64].flatten(),
            state["local.mixer.conv1d.weight"][:64].flatten(), state["local.mixer.in_proj.weight"][:128].flatten())).double()
        expected_selection = torch.cat((state["local.mixer.conv1d.bias"][64:].flatten(),
            state["local.mixer.conv1d.weight"][64:].flatten(), state["local.mixer.dt_bias"].flatten(),
            state["local.mixer.in_proj.weight"][128:].flatten())).double()
        torch.testing.assert_close(vectors["content"], expected_content, rtol=0, atol=0)
        torch.testing.assert_close(vectors["selection"], expected_selection, rtol=0, atol=0)
        self.assertEqual(sum(value.numel() for value in vectors.values()), 100525)
        self.assertTrue(receipt["buffers_excluded"])

    def test_matched_rows_counts_determinism_and_coordinate_guard(self):
        before_rng = torch.get_rng_state().clone()
        first, second = p.matched_random_layout(20261113), p.matched_random_layout(20261113)
        other = p.matched_random_layout(20261114)
        self.assertEqual(p.layout_manifest(first), p.layout_manifest(second))
        self.assertNotEqual(p.layout_manifest(first)["layout_sha256"], p.layout_manifest(other)["layout_sha256"])
        self.assertEqual(p.tensor_group_counts(first), p.tensor_group_counts(self.layout))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        channel_sets = {}
        for name in ("local.mixer.conv1d.weight", "local.mixer.conv1d.bias"):
            stride = 4 if name.endswith("weight") else 1
            channel_sets[name] = {index for part in first.slices if part.parameter == name and part.group == "selection"
                                 for index in range(part.start // stride, part.stop // stride)}
        self.assertEqual(channel_sets["local.mixer.conv1d.weight"], channel_sets["local.mixer.conv1d.bias"])
        self.assertEqual(len(channel_sets["local.mixer.conv1d.bias"]), 8)
        self.assertEqual(sum(part.scalars for part in first.slices if part.parameter == "local.mixer.dt_bias"
                             and part.group == "selection"), 4)
        original, original_receipt = p.state_vectors(self.model.state_dict())
        matched, matched_receipt = p.state_vectors(self.model.state_dict(), first)
        with self.assertRaisesRegex(ValueError, "COSINE_PARAMETER_COORDINATES_CHANGED"):
            p.group_cosines(original, matched, original_receipt, matched_receipt)

    def test_snapshot_update_vectors_and_alias_receipt(self):
        before = p.parameter_snapshot(self.model)
        after = {name: value.clone() for name, value in before.items()}
        for part in self.layout.slices:
            if part.group == "selection":
                after[part.parameter].reshape(-1)[part.start:part.stop] += .125
        updates, receipt = p.update_vectors(before, after)
        torch.testing.assert_close(updates["selection"], torch.full((812,), .125, dtype=torch.float64), rtol=0, atol=1e-7)
        self.assertEqual(receipt["shared_storage_snapshot_parameter_names"], [])
        for group in p.GROUPS:
            if group != "selection":
                self.assertEqual(int(torch.count_nonzero(updates[group])), 0)
        for name, value in self.model.named_parameters():
            self.assertTrue(torch.equal(value.detach().cpu(), before[name]))
        zero, aliases = p.update_vectors(before, before)
        self.assertEqual(len(aliases["shared_storage_snapshot_parameter_names"]), len(p.PARAMETER_SHAPES))
        self.assertTrue(all(torch.count_nonzero(value) == 0 for value in zero.values()))

    def test_synthetic_SR111_backward_gradients_and_no_parameter_update(self):
        before = p.parameter_snapshot(self.model)
        before_buffers = {name: value.clone() for name, value in self.model.named_buffers()}
        self.model.zero_grad(set_to_none=True)
        generator = torch.Generator(device="cpu").manual_seed(1234)
        raw = torch.randn(1, 100, 2, 150, 3, generator=generator) * .1
        reference = raw * .75 + torch.randn(raw.shape, generator=generator) * .02
        mask = torch.ones(raw.shape[:-1], dtype=torch.bool)
        output = self.model(raw=raw, point_mask=mask, reference=reference,
                            cutoff=40, query_records=torch.tensor([40, 140, 1000]))
        loss = output["queries"].square().mean() + .1 * output["anchor"].square().mean()
        loss.backward()
        vectors, receipt = p.gradient_vectors(self.model)
        for group in p.GROUPS:
            self.assertEqual(vectors[group].numel(), p.EXPECTED_GROUP_COUNTS[group])
            self.assertTrue(bool(torch.isfinite(vectors[group]).all()))
            self.assertGreater(receipt["groups"][group]["L2_norm"], 0)
        self.assertEqual(sum(value["defined_source_scalars"] for value in receipt["groups"].values()), 100525)
        cosines = p.group_cosines(vectors, vectors, receipt, receipt)
        self.assertTrue(all(abs(value["cosine"] - 1) < 1e-12 for value in cosines.values()))
        for name, value in self.model.named_parameters():
            self.assertTrue(torch.equal(value.detach().cpu(), before[name]))
        for name, value in self.model.named_buffers():
            self.assertTrue(torch.equal(value, before_buffers[name]))
        OBSERVED["synthetic_gradient_receipt"] = receipt
        OBSERVED["synthetic_forward_calls"] = 1
        OBSERVED["synthetic_backward_calls"] = 1

    def test_zero_missing_nonfinite_and_large_vector_cosines(self):
        self.model.zero_grad(set_to_none=True)
        vectors, receipt = p.gradient_vectors(self.model)
        self.assertEqual(sum(row["missing_source_scalars"] for row in receipt["groups"].values()), 100525)
        cosines = p.group_cosines(vectors, vectors, receipt, receipt)
        self.assertTrue(all(value["cosine"] is None for value in cosines.values()))
        self.assertIsNone(p.vector_cosine(torch.zeros(2), torch.ones(2)))
        self.assertEqual(p.vector_cosine(torch.tensor([1., 0.]), torch.tensor([0., 1.])), 0.)
        self.assertEqual(p.vector_cosine(torch.tensor([1., 0.]), torch.tensor([-1., 0.])), -1.)
        self.assertAlmostEqual(p.vector_cosine(torch.tensor([1e300, 2e300], dtype=torch.float64),
                                             torch.tensor([1e300, 2e300], dtype=torch.float64)), 1.)
        with self.assertRaisesRegex(ValueError, "FINITE_COSINE_VECTORS_REQUIRED"):
            p.vector_cosine(torch.tensor([float("nan")]), torch.ones(1))

    def test_gap_overlap_unknown_keys_and_shape_changes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "PARAMETER_SCALAR_GAP_OR_OVERLAP"):
            p.validate_layout(replace(self.layout, slices=self.layout.slices[1:]))
        with self.assertRaisesRegex(ValueError, "PARAMETER_SCALAR_GAP_OR_OVERLAP"):
            p.validate_layout(replace(self.layout, slices=self.layout.slices + (self.layout.slices[0],)))
        values = p.parameter_snapshot(self.model)
        values["decoder.2.weight"] = torch.zeros(1, 63)
        with self.assertRaisesRegex(ValueError, "VECTOR_SOURCE_PARAMETER_SHAPE_OR_DTYPE_CHANGED"):
            p.state_vectors(values)
        values = p.parameter_snapshot(self.model)
        values["unexpected.parameter"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "UNREGISTERED_STATE_VECTOR_KEYS"):
            p.state_vectors(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    args = parser.parse_args()
    REFERENCE_ROOT = args.reference_root.resolve()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ParameterGroupTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(status="PASS" if outcome.wasSuccessful() else "FAIL", tests=outcome.testsRun,
        errors=len(outcome.errors), failures=len(outcome.failures), actual_source_schema=OBSERVED.get("actual_source_model_schema"),
        synthetic_forward_calls=OBSERVED.get("synthetic_forward_calls", 0),
        synthetic_backward_calls=OBSERVED.get("synthetic_backward_calls", 0),
        synthetic_gradient_receipt=OBSERVED.get("synthetic_gradient_receipt"),
        actual_training_or_selected_checkpoints_loaded=0, actual_battery_inputs_read=0,
        actual_labels_read=0, actual_optimizer_updates=0, source_model_code_modified=False,
        actual_model_parameters_or_buffers_updated=False, server_calls=0,
        canonical_initializer_identity_claim=False,
        grouping_code_sha256=hashlib.sha256((TASK / "scripts/parameter_groups.py").read_bytes()).hexdigest())
    directory = TASK / "report"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "PARAMETER_GROUPS_SYNTHETIC_ACCEPTANCE.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (directory / "PARAMETER_GROUP_LAYOUT.json").write_text(
        json.dumps(p.layout_manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "MATCHED_PARAMETER_GROUP_LAYOUT_SEED20261113.json").write_text(
        json.dumps(p.layout_manifest(p.matched_random_layout(20261113)), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
