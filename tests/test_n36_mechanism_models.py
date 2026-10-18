"""CPU engineering acceptance only: no data files and no optimizer updates."""
from __future__ import annotations

import argparse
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
from src.models.n36_change_context.encoders import reference_change
from src.models.n36_mechanism_attribution import ARMS, build


def structure_hash(model):
    serial = [(name, list(value.shape), str(value.dtype))
              for name, value in model.state_dict().items()]
    return hashlib.sha256(json.dumps(serial, separators=(",", ":")).encode()).hexdigest()


def sample():
    generator = torch.Generator().manual_seed(290417)
    curves = torch.randn(2, 100, 4, 300, generator=generator)
    physical = torch.randn(2, 100, 3, generator=generator)
    mask = torch.ones(2, 100, dtype=torch.bool)
    mask[0, [1, 11, 75]] = False
    mask[1, [3, 19, 61]] = False
    anchor = torch.tensor([0.9, 0.4])
    return curves, physical, mask, anchor


class ModelAcceptance(unittest.TestCase):
    evidence = {"scope": "CPU synthetic tensors only; no optimizer step or real cohort read",
                "optimizer_updates": 0, "debug_updates": 0, "initialization": [],
                "legacy_equivalence": [], "gradient_paths": {}}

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
                    "initial_state_sha256": original.thash(model.state_dict()),
                    "original_base_sha256": initial,
                    "common_history_head_sha256": common})

    def test_01_matched_initialization(self):
        for seed in (42, 3407):
            rows = [r for r in self.evidence["initialization"] if r["seed"] == seed]
            self.assertEqual(len({r["common_history_head_sha256"] for r in rows}), 1)
            self.assertEqual(len({r["original_base_sha256"] for r in rows}), 1)
            a2 = [r for r in rows if r["arm"] != "R0"]
            for key in ("structure_sha256", "initial_state_sha256", "parameters_total"):
                self.assertEqual(len({r[key] for r in a2}), 1, key)

    def test_02_original_a1_a2_equivalence_with_missing_slots(self):
        curves, physical, mask, anchor = sample()
        for seed in (42, 3407):
            for arm, cell in (("R0", "A1"), ("R3", "A2")):
                model = self.models[(arm, seed)]
                old, _, _ = original.build(cell, seed, torch.device("cpu"))
                old.eval()
                self.assertEqual(original.thash(model.state_dict()), original.thash(old.state_dict()))
                with torch.no_grad():
                    expected, old_reps = old(curves, physical, mask, anchor)
                    actual, reps = model(curves, physical, mask, anchor)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(reps["fused"][mask], old_reps["fused"][mask], atol=0, rtol=0)
                self.evidence["legacy_equivalence"].append({
                    "seed": seed, "arm": arm, "original_cell": cell,
                    "prediction_max_abs_difference": float((actual - expected).abs().max()),
                    "valid_fused_max_abs_difference": float((reps["fused"][mask] - old_reps["fused"][mask]).abs().max()),
                    "scope": "finite standardized synthetic inputs; missing interior cycle slots"})

    def test_03_slots_and_fixed_first_five_reference(self):
        curves, physical, mask, anchor = sample()
        expected_x = curves[:, :, :3].masked_fill(~mask[:, :, None, None], 0)
        expected_ref, expected_delta = reference_change(curves, mask)
        for arm in ("R1", "R2", "R3"):
            with torch.no_grad():
                _, reps = self.models[(arm, 42)](curves, physical, mask, anchor)
            self.assertEqual(int(torch.count_nonzero(reps["context_input"])), 0)
            self.assertEqual(int(torch.count_nonzero(reps["delta_input"][~mask])), 0)
            wanted = {"R1": torch.zeros_like(expected_x), "R2": expected_x, "R3": expected_delta}[arm]
            torch.testing.assert_close(reps["delta_input"], wanted, atol=0, rtol=0)
        changed = curves.clone()
        changed[:, 5, :3] += 100
        changed_ref, _ = reference_change(changed, mask)
        torch.testing.assert_close(changed_ref, expected_ref, atol=0, rtol=0)
        no_early = mask.clone()
        no_early[:, :5] = False
        with self.assertRaisesRegex(ValueError, "NO_VALID_EARLY_REFERENCE"):
            self.models[("R3", 42)](curves, physical, no_early, anchor)

    def test_04_anchor_once_and_raw_input_influence(self):
        curves, physical, mask, anchor = sample()
        changed = curves.clone()
        changed[:, 80, 0] += 2
        influences = {}
        for arm in ARMS:
            model = self.models[(arm, 42)]
            with torch.no_grad():
                pred, _ = model(curves, physical, mask, anchor)
                anchored, _ = model(curves, physical, mask, anchor + 0.125)
                modified, _ = model(changed, physical, mask, anchor)
            torch.testing.assert_close(anchored - pred, torch.full_like(pred, 0.125), atol=2e-7, rtol=0)
            influences[arm] = float((pred - modified).abs().max())
            if arm in ("R0", "R1"):
                torch.testing.assert_close(pred, modified, atol=0, rtol=0)
            else:
                self.assertGreater(influences[arm], 0)
        self.evidence["raw_input_perturbation_max_abs_output_difference"] = influences

    def test_05_nonfinite_and_all_missing_fail_closed(self):
        curves, physical, mask, anchor = sample()
        bad_curves = curves.masked_fill(~mask[:, :, None, None], float("nan"))
        bad_physical = physical.masked_fill(~mask[:, :, None], float("nan"))
        for arm in ARMS:
            model = self.models[(arm, 42)]
            with torch.no_grad():
                original_pred, _ = model(curves, physical, mask, anchor)
                ignored_nan_pred, _ = model(bad_curves, bad_physical, mask, anchor)
            self.assertTrue(torch.isfinite(ignored_nan_pred).all())
            torch.testing.assert_close(ignored_nan_pred, original_pred, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "MISSING_ANCHOR_SLOT_99"):
                model(curves, physical, torch.zeros_like(mask), anchor)
            bad_active = physical.clone()
            bad_active[0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "NONFINITE_OBSERVED_PHYSICAL"):
                model(curves, bad_active, mask, anchor)
        for arm in ("R2", "R3"):
            bad_active = curves.clone()
            bad_active[0, 0, 0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "NONFINITE_OBSERVED_CURVES"):
                self.models[(arm, 42)](bad_active, physical, mask, anchor)

    def test_06_gradient_paths_and_constant_branch_disclosure(self):
        curves, physical, mask, anchor = sample()
        for arm in ARMS:
            model = self.models[(arm, 42)]
            model.zero_grad(set_to_none=True)
            pred, _ = model(curves, physical, mask, anchor)
            (pred.square().mean() + pred.mean()).backward()
            none_names, zero_names, positive_names = [], [], []
            for name, value in model.named_parameters():
                if value.grad is None:
                    none_names.append(name)
                else:
                    self.assertTrue(torch.isfinite(value.grad).all(), name)
                    (positive_names if torch.count_nonzero(value.grad) else zero_names).append(name)
            for prefix in ("base.history_blocks.", "base.history_norm.", "base.direct_head."):
                self.assertTrue(any(n.startswith(prefix) for n in positive_names), (arm, prefix))
            if arm == "R0":
                self.assertTrue(any(n.startswith("base.cycle_encoder.") for n in positive_names))
            else:
                for prefix in ("delta_encoder.", "context_encoder.", "fusion.", "soh_projection."):
                    self.assertTrue(any(n.startswith(prefix) for n in positive_names), (arm, prefix))
                self.assertIn("context_encoder.projection.weight", zero_names)
                self.assertIn("context_encoder.projection.bias", positive_names)
                if arm == "R1":
                    self.assertIn("delta_encoder.projection.weight", zero_names)
                    self.assertIn("delta_encoder.projection.bias", positive_names)
                else:
                    self.assertIn("delta_encoder.projection.weight", positive_names)
            allowed_unused = ("base.time_embedding.", "base.query_attention.", "base.query_norm.",
                              "base.absolute_head.", "base.semantic_heads.")
            self.assertTrue(none_names)
            self.assertTrue(all(n.startswith(allowed_unused) for n in none_names), none_names)
            self.evidence["gradient_paths"][arm] = {
                "nonzero_gradient_parameters": len(positive_names),
                "zero_gradient_parameters": zero_names,
                "registered_unused_base_parameters": none_names,
                "note": "zero slots retain trainable constants; zero input projection weights have zero data gradient"}
            model.zero_grad(set_to_none=True)

    def test_07_checkpoint_roundtrip(self):
        curves, physical, mask, anchor = sample()
        for arm in ARMS:
            model = self.models[(arm, 3407)]
            state = io.BytesIO()
            torch.save(model.state_dict(), state)
            state.seek(0)
            restored, _, _ = build(arm, 3407, torch.device("cpu"))
            restored.load_state_dict(torch.load(state, map_location="cpu", weights_only=True), strict=True)
            restored.eval()
            with torch.no_grad():
                expected, _ = model(curves, physical, mask, anchor)
                actual, _ = restored(curves, physical, mask, anchor)
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        self.evidence["checkpoint_scope"] = "synthetic initial-state roundtrip; selected trained-checkpoint replay remains runner acceptance"

    def test_08_delta_override_is_r3_only(self):
        curves, physical, mask, anchor = sample()
        model = self.models[("R3", 42)]
        with torch.no_grad():
            expected, reps = model(curves, physical, mask, anchor)
            same, replacement_reps = model(curves, physical, mask, anchor,
                                           delta_override=reps["delta_input"])
        torch.testing.assert_close(expected, same, atol=0, rtol=0)
        torch.testing.assert_close(reps["shared_soh"], replacement_reps["shared_soh"], atol=0, rtol=0)
        self.assertEqual(int(torch.count_nonzero(replacement_reps["context_input"])), 0)
        for arm in ("R0", "R1", "R2"):
            with self.assertRaisesRegex(ValueError, "DELTA_MISMATCH_IS_R3_ONLY"):
                self.models[(arm, 42)](curves, physical, mask, anchor,
                                      delta_override=reps["delta_input"])
        self.evidence["delta_override_scope"] = "R3 only; receiver physical/anchor/mask retained; donor support must be checked by caller"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ModelAcceptance)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report:
        payload = dict(ModelAcceptance.evidence)
        payload.update(status="PASS" if result.wasSuccessful() else "FAIL",
                       acceptance_pass=result.wasSuccessful(),
                       tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                       source_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (ROOT / "src/models/n36_mechanism_attribution/model.py", Path(__file__))})
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
