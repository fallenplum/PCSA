"""Only real remaining risks: weighting, interpolation, pairing and exit logic."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.condition_generalization import metrics as m, readout as r, decision as d, report
from scripts.target_observation_validity.scoring import score_archive as old_score


def cell_rows(*, metadata=True, reverse=False):
    rows = []
    for split in ("R", "G1", "G2"):
        for source in ("s1", "s2"):
            for seed in r.SEEDS:
                models = ("N", "A", "N+M", "A+M") if metadata and split != "R" else ("N", "A")
                for model in models:
                    risk = {"N": .1, "A": .08, "N+M": .07, "A+M": .05}[model]
                    if reverse and model == "A" and split == "G2":
                        risk = .12
                    for group in range(6):
                        # Unequal cell counts within protocols expose flattening.
                        for cell in range(group+1):
                            for population in r.POPULATIONS:
                                for window in m.WINDOWS:
                                    rows.append(dict(split=split, source_dataset=source, seed=seed,
                                        model=model, split_group_id=f"{source}/{split}/{group}",
                                        battery_id=f"{source}/{split}/{group}/{cell}", points=3,
                                        window=window, population=population, in_population=True,
                                        mae=risk, rmse=risk, mse=risk*risk, bias=risk,
                                        train_group_seen=group % 2 == 0))
    return rows


class StatisticsTests(unittest.TestCase):
    def test_actual_group_then_source_weighting_and_old_fp64_parity(self):
        prediction = np.zeros((5, 5000), dtype=np.float32)
        target = np.zeros_like(prediction)
        mask = np.zeros_like(prediction, dtype=bool)
        mask[:, (100, 199, 200, 499, 500, 4999)] = True
        # source x has group a with 3 cells and group b with 1 cell.
        prediction[:, :] = np.asarray([1, 1, 1, 5, 10])[:, None]
        ids, sources, groups = list("abcde"), ["x"]*4+["y"], ["a"]*3+["b", "c"]
        summary, rows = m.score(prediction, target, mask, ids, sources, groups)
        # x: (.2 + 1)/2=.6; y=2; source macro=1.3.
        self.assertAlmostEqual(summary["full"]["mae"], 1.3)
        self.assertAlmostEqual(summary["full"]["cell_macro_mae"], 1.2)
        self.assertAlmostEqual(summary["full"]["cell_pooled_mae"], .72)
        self.assertEqual(summary["near"]["points"], 10)
        old = old_score(dict(prediction=prediction, target_encoded=target,
            target_mask=mask, ids=ids, domains=sources), mask.astype(np.uint8), "V")
        old = {(row["battery_id"], row["window"]): row for row in old}
        for row in rows:
            previous = old[row["battery_id"], row["window"]]
            self.assertEqual(row["points"], previous["points"])
            for metric in m.METRICS:
                self.assertEqual(row[metric], previous[metric])
        queries = np.random.default_rng(7).normal(size=(5, 128)).astype(np.float32)
        from scripts.target_observation_validity.scoring import dense_from_queries
        self.assertTrue(np.array_equal(m.dense_from_queries(queries), dense_from_queries(queries)))

    def test_seed_risks_are_not_prediction_ensembles_and_bootstrap_is_paired(self):
        rows = cell_rows()
        # Opposite signed errors still have positive MAE; risk averages survive.
        for row in rows:
            row["bias"] *= -1 if row["seed"] == 3407 else 1
        summaries, groups = r.paired_contrasts(rows, expected_sources=("s1", "s2"))
        boot = r.bootstrap_pairs(groups)
        raw = d._find(summaries, candidate="A", baseline="N")
        self.assertAlmostEqual(raw["gain_abs"], .02)
        self.assertEqual(raw["tested_groups"], 24)
        ci = d._find(boot, candidate="A", baseline="N")["gain_abs_ci95"]
        np.testing.assert_allclose(ci, [.02, .02], atol=1e-16)
        result = d.decide(summaries, boot, expected_sources=("s1", "s2"))
        self.assertEqual(result["primary_contrast_status"], "PASS")
        self.assertEqual(result["research_exit"], "BOTH_RAW_CONTRASTS_PASS")
        self.assertTrue(all(row["pass_gate"] for row in result["contrasts"]["A+M - N+M"]["gates"].values()))

    def test_missing_candidate_seed_cannot_shrink_pairs_or_override_primary(self):
        rows = [row for row in cell_rows() if not (
            row["split"] == "G2" and row["model"] == "A+M" and row["seed"] == 3407)]
        summaries, groups = r.paired_contrasts(rows, expected_sources=("s1", "s2"))
        result = d.decide(summaries, r.bootstrap_pairs(groups), expected_sources=("s1", "s2"))
        self.assertEqual(result["primary_contrast_status"], "EXECUTION_LIMITED")
        self.assertFalse(result["primary_stable_gain_pass"])
        self.assertEqual(result["contrasts"]["A - N"]["status"], "PASS")
        self.assertEqual(result["research_exit"], "RAW_TRANSFER_WITHOUT_METADATA")
        self.assertIn("EXECUTION_LIMITED", result["conclusion_tags"])

    def test_near_gate_uses_its_own_baseline_and_pilot_never_passes(self):
        rows = cell_rows()
        for row in rows:
            if row["model"] == "A+M" and row["window"] == "near":
                row["mae"] = .08  # better than N=.1, worse than N+M=.07.
        summaries, groups = r.paired_contrasts(rows, expected_sources=("s1", "s2"))
        result = d.decide(summaries, r.bootstrap_pairs(groups), expected_sources=("s1", "s2"))
        gate = result["contrasts"]["A+M - N+M"]["gates"]["6_near_degradation"]
        self.assertFalse(gate["pass_gate"])
        self.assertAlmostEqual(gate["candidate_minus_baseline_abs"], .01)
        self.assertEqual(gate["comparison_baseline"], "N+M")
        summaries, groups = r.paired_contrasts(rows, expected_splits=("G1",), expected_sources=("s1", "s2"))
        pilot = d.decide(summaries, r.bootstrap_pairs(groups), expected_splits=("G1",), expected_sources=("s1", "s2"))
        self.assertEqual(pilot["primary_contrast_status"], "PILOT_ONLY")
        self.assertFalse(pilot["primary_stable_gain_pass"])

    def test_split_direction_reversal_is_preserved(self):
        summaries, groups = r.paired_contrasts(cell_rows(reverse=True), expected_sources=("s1", "s2"))
        result = d.decide(summaries, r.bootstrap_pairs(groups), expected_sources=("s1", "s2"))
        self.assertEqual(result["contrasts"]["A - N"]["status"], "SPLIT_SENSITIVE")

    def test_secondary_metadata_on_RAW_gain_is_not_reported_as_no_information_gain(self):
        rows = cell_rows()
        for row in rows:
            row["mae"] = {"N": .1, "A": .12, "N+M": .1, "A+M": .11}[row["model"]]
        summaries, groups = r.paired_contrasts(rows, expected_sources=("s1", "s2"))
        result = d.decide(summaries, r.bootstrap_pairs(groups), expected_sources=("s1", "s2"))
        self.assertEqual(result["primary_contrast_status"], "NO_STABLE_GAIN")
        self.assertEqual(result["research_exit"], "SECONDARY_METADATA_GAIN_ON_RAW_ONLY")
        self.assertTrue(result["any_information_gain_pass"])
        self.assertFalse(result["primary_stable_gain_pass"])

    def test_same_information_Ridge_competition_and_single_source_scope(self):
        rows = [row for row in cell_rows() if row["source_dataset"] == "s1"]
        summaries, groups = r.paired_contrasts(rows, expected_sources=("s1",))
        overall = [dict(scope="G", model=model, population="all", window="full", seed="mean",
            status="COMPLETE", mae=value) for model, value in (
                ("A", .08), ("A+M", .05), ("Ridge-A", .07), ("Ridge-A+M", .06))]
        result = d.decide(summaries, r.bootstrap_pairs(groups), expected_sources=("s1",), overall=overall)
        self.assertEqual(result["primary_contrast_status"], "PASS")
        self.assertIn("SCOPE_RESTRICTED", result["conclusion_tags"])
        self.assertEqual(result["ridge_information_controls"][0]["status"], "SIMPLE_BASELINE_COMPETITIVE")
        self.assertEqual(result["ridge_information_controls"][1]["status"], "NEURAL_LOWER_TEST_MAE")
        self.assertFalse(result["next_stage"]["simple_baseline_competitive"])
        self.assertEqual(result["primary_ridge_information_control"]["ridge"], "Ridge-A+M")

    def test_barrier_precedes_archive_open(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory)/"SELECTION_COMPLETE.json"
            path.write_text(json.dumps(dict(status="COMPLETE", units=[dict(status="RUNNING")])))
            with self.assertRaisesRegex(RuntimeError, "UNFINISHED_SELECTION"):
                r.run_readout([dict(path="must_not_open.npz")], selection_path=path,
                    selection_sha256=r.sha(path), output_dir=Path(directory)/"public",
                    private_dir=Path(directory)/"private", expected_sources=("s1", "s2"))

    def test_spec_must_match_successful_sealed_matrix_before_archive_open(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory)/"SELECTION_COMPLETE.json"
            units = [dict(split=split, model=model, seed=seed,
                status="COMPLETE" if (split, model, seed) == ("R", "N", 42) else "FAILED")
                for split, model, seed in r.registered_units()]
            path.write_text(json.dumps(dict(status="COMPLETE", units=units)))
            with self.assertRaisesRegex(RuntimeError, "ALL_AND_ONLY_SEALED_SUCCESSFUL"):
                r.run_readout([], selection_path=path, selection_sha256=r.sha(path),
                    output_dir=Path(directory)/"public", private_dir=Path(directory)/"private",
                    expected_sources=("s1", "s2"))

    def test_same_count_but_different_V1_1_support_changes_identity(self):
        target = np.zeros((1, 5000), dtype=np.float32)
        mask = np.zeros((1, 5000), dtype=bool)
        mask[:, 100:102] = True
        archive = dict(prediction=target, target_encoded=target, target_mask=mask,
            ids=np.asarray(["cell"]), sources=np.asarray(["source"]), split_groups=np.asarray(["group"]))
        first = dict(archive, capacity_state=np.where(np.arange(5000)[None] == 100, 1, 0))
        second = dict(archive, capacity_state=np.where(np.arange(5000)[None] == 101, 1, 0))
        self.assertNotEqual(r.support_identity(first), r.support_identity(second))

    def test_failed_readout_preserves_matrix_and_complete_secondary_contrast(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            base = Path(directory)
            units, specs = [], []
            target = np.zeros((6, 5000), dtype=np.float32)
            mask = np.zeros_like(target, dtype=bool)
            mask[:, (100, 300, 500)] = True
            for split, model, seed in sorted(r.registered_units()):
                has_prediction = split in ("G1", "G2") and model in ("N", "A")
                failed_prediction = (split, model, seed) == ("G2", "A+M", 3407)
                status = "COMPLETE" if has_prediction or failed_prediction else "FAILED"
                units.append(dict(split=split, model=model, seed=seed, status=status))
                if failed_prediction:
                    # No path/sha are supplied; opening any archive here is a bug.
                    specs.append(dict(split=split, model=model, seed=seed, status="READOUT_FAILED",
                        failure_reason="synthetic inference failure"))
                elif has_prediction:
                    path = base/(split+model+".npz")
                    if not path.exists():
                        np.savez_compressed(path, prediction=np.full_like(target, .5 if model == "N" else .4),
                            target_encoded=target, target_mask=mask,
                            ids=np.asarray([f"{split}/cell{i}" for i in range(6)]),
                            sources=np.asarray(["source"]*6), split_groups=np.asarray([f"{split}/group{i}" for i in range(6)]),
                            target_support=np.asarray("V1.1"))
                    specs.append(dict(split=split, model=model, seed=seed, path=str(path), sha256=r.sha(path)))
            seal = base/"SELECTION_COMPLETE.json"
            seal.write_text(json.dumps(dict(status="COMPLETE", units=units)))
            result = r.run_readout(specs, selection_path=seal, selection_sha256=r.sha(seal),
                output_dir=base/"public", private_dir=base/"private", expected_sources=("source",))
            decision = json.loads((base/"public"/"RESEARCH_DECISION.json").read_text())
            self.assertEqual(result["readout_status"], "PARTIAL")
            self.assertEqual(result["scored_readout_units"], 8)
            self.assertEqual(len(result["readout_failures"]), 1)
            self.assertEqual(decision["primary_contrast_status"], "EXECUTION_LIMITED")
            self.assertEqual(decision["contrasts"]["A - N"]["status"], "PASS")
            receipt = report.generate({}, result, decision, [], [], public_dir=base/"public", report_dir=base/"report")
            self.assertEqual(receipt["readout_status"], "PARTIAL")
            text = (base/"report"/"MAIN_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("synthetic inference failure", text)
            self.assertIn("EXECUTION_LIMITED", text)


if __name__ == "__main__":
    unittest.main()
