"""Synthetic saved-array diagnostics, without study arrays or neural updates."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import anchor_readout_diagnostics as diagnostic
import score_interactions as score


def fixture(path, *, role="target", fold="HUST", corrupt_anchor=False):
    ids = np.array(["synthetic_b", "synthetic_a"])
    domains = np.array([fold, fold] if role == "target" else ["MATR", "RWTH"])
    queries = np.full((2, 128), 1.0, dtype=np.float32)
    dense = np.stack([np.interp(np.arange(1, 5001), score.QUERY, row) for row in queries])
    target = np.ones((2, 5000), dtype=np.float32)
    mask = np.ones_like(target, dtype=bool)
    mask[:, :100] = False
    mask[1, 200:] = False
    target[1, 200:] = np.nan
    target[0, 150] = -4.0  # Native SOH zero is outside the frozen >0.01 support.
    base = np.array([0.5, 0.25], dtype=np.float32)
    delta = np.array([0.25, -0.125], dtype=np.float32)
    learned = (base + delta).astype(np.float64)
    if corrupt_anchor:
        learned[0] += 0.01
    np.savez_compressed(path, ids=ids, domains=domains, queries=queries, prediction=dense,
        query_records=score.QUERY, target_encoded=target, score_mask=mask,
        scaler_sha256=np.array("synthetic_scaler"), learned_anchor=learned,
        anchor_base_encoded=base.astype(np.float64), anchor_delta_encoded=delta.astype(np.float64),
        anchor_label_encoded=np.array([0.5, np.nan], dtype=np.float32),
        anchor_capacity_state=np.array([1, 0], dtype=np.int64))


class AnchorReadoutSyntheticChecks(unittest.TestCase):
    def setUp(self):
        self.test_parent = Path(__file__).resolve().parents[1] / "private"
        self.test_parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="qa_anchor_", dir=self.test_parent)
        self.root = Path(self.temporary.name).resolve()
        self.path = self.root / "synthetic.npz"
        fixture(self.path)

    def tearDown(self):
        self.assertEqual(self.root.parent, self.test_parent.resolve())
        self.assertTrue(self.root.name.startswith("qa_anchor_"))
        self.temporary.cleanup()

    def test_fp32_units_anchor_and_native_fixed_change(self):
        data = diagnostic.load_saved_arrays(self.path, "target", "HUST", ["synthetic_a", "synthetic_b"])
        expected = data["prediction"] - data["anchor_prediction"][:, None] + data["anchor_base"][:, None]
        np.testing.assert_array_equal(expected, data["off_prediction"])
        np.testing.assert_allclose(data["off_prediction"] - data["anchor_base"][:, None],
                                   data["prediction"] - data["anchor_prediction"][:, None], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(data["delta_effective"], data["anchor_prediction"] - data["anchor_base"])
        self.assertTrue(np.max(np.abs(data["delta_effective"] - data["delta_linear"])) < 1e-6)
        _, anchors, _, checks = diagnostic.cell_tables(data, diagnostic.ARMS[0], "HUST", 2024, "target")
        self.assertEqual(len(anchors), 2)  # One legal anchor, two diagnostic readouts.
        self.assertLess(checks["maximum_native_relative_change_absolute_difference"], 1e-12)

    def test_corrupt_saved_anchor_addition_is_rejected(self):
        fixture(self.path, corrupt_anchor=True)
        with self.assertRaises(AssertionError):
            diagnostic.load_saved_arrays(self.path, "target", "HUST", ["synthetic_a", "synthetic_b"])

    def test_masks_near_tail_and_centered_error(self):
        data = diagnostic.load_saved_arrays(self.path, "target", "HUST", ["synthetic_a", "synthetic_b"])
        rows, _, _, checks = diagnostic.cell_tables(data, diagnostic.ARMS[0], "HUST", 2024, "target")
        full_b = next(row for row in rows if row["id"] == "synthetic_b" and row["window"] == "full"
                      and row["readout"] == "original")
        self.assertEqual(full_b["points"], 4899)
        full_a = next(row for row in rows if row["id"] == "synthetic_a" and row["window"] == "full"
                      and row["readout"] == "original")
        self.assertEqual(full_a["points"], 100)
        self.assertFalse(any(row["id"] == "synthetic_a" and row["window"] == "tail" for row in rows))
        self.assertLess(checks["maximum_centered_MSE_absolute_difference"], 1e-12)
        pairs = diagnostic.paired_removal(rows)
        b = next(row for row in pairs if row["id"] == "synthetic_b" and row["window"] == "full")
        self.assertEqual(b["fraction_worsened_when_removed_MAE"], 1.0)

    def test_source_domain_boundary(self):
        fixture(self.path, role="source")
        data = diagnostic.load_saved_arrays(self.path, "source", "HUST")
        self.assertEqual(set(data["domains"]), {"MATR", "RWTH"})
        with self.assertRaisesRegex(ValueError, "HELDOUT_DOMAIN_PRESENT"):
            diagnostic.load_saved_arrays(self.path, "source", "MATR")

    def test_source_seed_average_preserves_cell_context(self):
        rows = []
        for fold in ("HUST", "CALCE"):
            for seed in score.SEEDS:
                rows.append(dict(role="source", model=diagnostic.ARMS[0], evaluation_fold=fold,
                    domain="RWTH", id="same_synthetic_cell", seed=seed,
                    window="full", readout="original", points=10,
                    **{key: 0.1 for key in diagnostic.RISK_VALUES}))
        average, incomplete = diagnostic.seed_average(rows, diagnostic.RISK_VALUES, ("window", "readout"))
        self.assertEqual(len(average), 2)
        self.assertFalse(incomplete)
        partial = [row for row in rows if not (row["evaluation_fold"] == "CALCE" and row["seed"] == 1234)]
        average, incomplete = diagnostic.seed_average(partial, diagnostic.RISK_VALUES, ("window", "readout"))
        self.assertEqual(len(average), 1)
        self.assertEqual(len(incomplete), 1)

    def test_source_public_context_counts_and_private_ids(self):
        units = []
        for fold in ("HUST", "CALCE"):
            for seed in score.SEEDS:
                path = self.root / (fold + str(seed) + ".npz")
                fixture(path, role="source", fold=fold)
                units.append(dict(model=diagnostic.ARMS[0], fold=fold, seed=seed,
                    archive_path=str(path), archive=dict(sha256=score.sha256(path))))
        public, private = self.root / "public", self.root / "private"
        summary = diagnostic.output_role("source", units, None, public, private)
        self.assertEqual(summary["three_seed_averaged_model_cell_context_records"], 4)
        with (public / "source/RISKS_FOLD_EQUAL.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        row = next(value for value in rows if value["window"] == "full" and value["readout"] == "original")
        self.assertEqual(int(row["cell_context_pairs"]), 4)
        for path in (public / "source").glob("*.csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                fields = csv.DictReader(stream).fieldnames or []
            self.assertNotIn("id", fields)
        self.assertIn("synthetic_a", (private / "source/CELL_SEED_RISKS.csv").read_text(encoding="utf-8-sig"))
        self.assertFalse(summary["bootstrap_intervals_computed"])

    def test_incomplete_global_target_gate_is_rejected_before_arrays(self):
        seal = self.root / "seal.json"
        matrix = self.root / "matrix.json"
        score.write_json(seal, dict(status="ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED",
            fit_receipt_sha256={str(index): "x" for index in range(176)},
            source_replay_sha256={str(index): "x" for index in range(176)}))
        score.write_json(matrix, dict(status="COMPLETE", new_fits=176, source_replays=176,
            target_evaluations=175, target_used_for_selection=False))
        manifest = dict(final_candidate_pool_sealed=True, pending_artifacts=[], source_gate=dict(
            status="PASS", source_fits=176, source_replays=176, reused_units=94,
            source_selection_seal=dict(path=str(seal), sha256=score.sha256(seal)),
            matrix_complete=dict(path=str(matrix), sha256=score.sha256(matrix))))
        with patch.object(score, "verify_manifest", return_value=(manifest, [], {}, 0)):
            with self.assertRaisesRegex(ValueError, "ALL176_NEW_TARGETS"):
                diagnostic.authenticate_target_units(self.root / "unused_manifest.json")

    def test_source_requires_frozen_receipt_selected_and_array_sha(self):
        project = self.root / "project"
        stage = diagnostic.STAGE
        units = [dict(name=model + "__" + fold + "__seed" + str(seed), arm=model,
                      fold=fold, seed=seed, action="new_train")
                 for model in diagnostic.ARMS for fold in score.DOMAINS for seed in score.SEEDS]
        spec_path = project / "configs" / stage / "SPEC.json"
        score.write_json(spec_path, dict(new_units=units))
        cfg = dict(loss="synthetic_original_BOTH", precision="FP32")
        lock_path = project / "report" / stage / "EXPERIMENT_LOCK.json"
        score.write_json(lock_path, dict(status="IMMUTABLE_SOURCE_TRAIN_LOCK", source_only_selection=True,
            artifact_sha256={spec_path.relative_to(project).as_posix(): score.sha256(spec_path)},
            configurations={model: cfg for model in diagnostic.ARMS}))
        unit = next(row for row in units if row["fold"] == "HUST" and row["seed"] == 2024)
        selected = project / ".cache" / stage / "fits" / unit["name"] / "selected.pt"
        selected.parent.mkdir(parents=True)
        selected.write_bytes(b"synthetic-selected-identity")
        array = project / ".cache" / stage / "evaluations" / unit["name"] / "source.npz"
        array.parent.mkdir(parents=True)
        fixture(array, role="source")
        fit_path = project / "results" / stage / "fits" / (unit["name"] + ".json")
        fit = dict(status="COMPLETE", unit=unit, lock_sha256=score.sha256(lock_path),
            selected_checkpoint_sha256=score.sha256(selected), selected_update=100,
            successful_updates=2500, configuration=cfg, validation_count=25)
        score.write_json(fit_path, fit)
        replay = dict(status="COMPLETE_SOURCE_ONLY", unit=unit, lock_sha256=score.sha256(lock_path),
            fit_receipt_sha256=score.sha256(fit_path), selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
            selected_update=100, target_scored=False, target_used_for_selection=False,
            validation_candidates_replayed=25, outputs=dict(source=dict(archive_sha256=score.sha256(array))))
        score.write_json(project / "results" / stage / "source_replay_receipts" / (unit["name"] + ".json"), replay)
        completed, pending = diagnostic.completed_source_units(project)
        self.assertEqual(len(completed), 1)
        self.assertEqual(len(pending), 59)
        selected.write_bytes(b"modified-synthetic-selected")
        with self.assertRaisesRegex(ValueError, "SOURCE_SELECTED_CHECKPOINT_CHANGED"):
            diagnostic.completed_source_units(project)

    def test_original_risks_equal_primary_saved_array_scorer(self):
        identities = ["synthetic_a", "synthetic_b"]
        data = diagnostic.load_saved_arrays(self.path, "target", "HUST", identities)
        rows, _, _, _ = diagnostic.cell_tables(data, diagnostic.ARMS[0], "HUST", 2024, "target")
        canonical = score.load_archive(dict(archive_path=str(self.path), fold="HUST"), identities)
        reference, _ = score.score_arrays(canonical, diagnostic.ARMS[0], "HUST", 2024)
        observed = {(row["id"], row["window"]): row for row in rows if row["readout"] == "original"}
        for row in reference:
            for metric in ("MAPE", "MAE", "RMSE", "bias", "mse"):
                self.assertEqual(observed[(row["id"], row["window"])][metric], row[metric])


if __name__ == "__main__":
    unittest.main()
