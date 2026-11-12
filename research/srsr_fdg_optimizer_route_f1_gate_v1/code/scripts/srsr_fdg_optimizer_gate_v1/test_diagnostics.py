"""Synthetic checks for source gradient energies, sampling and gate decisions."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
torch.set_num_threads(2)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


d = load("fdg_repeated_diagnostics_tested", HERE / "diagnostics.py")
g = load("fdg_original_groups_test_dependency", HERE.parents[1] /
         "_srsr_federated_domain_generalization_f0_v1/scripts/parameter_groups.py")


class DiagnosticChecks(unittest.TestCase):
    def test_01_weighted_direction_and_energy_are_distinct_and_exact(self):
        vectors = dict(A=torch.tensor([2., 0.]), B=torch.tensor([-1., 1.]))
        output = d.alignment_summary(vectors, dict(A=.25, B=.75))
        self.assertAlmostEqual(output["aggregate_squared_norm"], .625)
        self.assertAlmostEqual(output["weighted_squared_norm_sum"], 2.5)
        self.assertAlmostEqual(output["weighted_self_energy"], 1.375)
        self.assertAlmostEqual(output["weighted_cross_energy"], -.75)
        self.assertAlmostEqual(output["jensen_energy_fraction"], .25)
        self.assertAlmostEqual(output["weighted_gradient_variance"], 1.875)
        self.assertAlmostEqual(output["weighted_pair_cosine"], -1 / math.sqrt(2))
        self.assertAlmostEqual(output["cancellation_fraction"],
                               1 - math.sqrt(.625) / (.5 + .75 * math.sqrt(2)))

    def test_02_zero_norms_and_invalid_weights_remain_explicit(self):
        zero = torch.zeros(2)
        output = d.alignment_summary(dict(A=zero, B=zero), dict(A=.5, B=.5))
        self.assertIsNone(output["weighted_pair_cosine"])
        self.assertIsNone(output["cancellation_fraction"])
        self.assertIsNone(output["jensen_energy_fraction"])
        self.assertEqual(output["undefined_zero_norm_pairs"], 1)
        with self.assertRaisesRegex(ValueError, "UNIT_SUM"):
            d.alignment_summary(dict(A=zero, B=zero), dict(A=.5, B=.6))
        with self.assertRaisesRegex(ValueError, "FINITE_NONEMPTY"):
            d.alignment_summary(dict(A=zero, B=torch.tensor([float("nan"), 0.])), dict(A=.5, B=.5))

    def test_03_twenty_random_partitions_four_batches_and_structural_identity(self):
        first = {name: torch.ones(shape) for name, shape in g.PARAMETER_SHAPES.items()}
        batches = [dict(A=first, B={name: -(index + 1) * value for name, value in first.items()})
                   for index in range(4)]
        context = dict(source_only=True, auxiliary_cutoff=40, dropout_disabled=True,
                       target_data_reads=0, seed=2024, fold="SOURCE_ONLY_SYNTHETIC")
        result = d.analyze_context(batches, dict(A=.25, B=.75), g, context=context)
        self.assertEqual(result["batches"], 4)
        self.assertEqual(len(result["matched_random"]), 20)
        self.assertEqual(set(result["unchanged_random_control_groups"]),
                         {"shared_local", "history", "state_condition", "anchor", "future"})
        self.assertAlmostEqual(result["groups"]["selection"][0]["client_L2_norms"]["A"], math.sqrt(812))
        for group in ("content", "selection"):
            self.assertAlmostEqual(result["semantic_random_contrasts"][group]["mean_excess_pair_cosine"], 0)
            self.assertTrue(result["semantic_random_contrasts"][group]["unchanged_parameter_groups_excluded"])
        with self.assertRaisesRegex(ValueError, "SOURCE_ONLY"):
            d.analyze_context(batches, dict(A=.25, B=.75), g, context=dict(context, target_data_reads=1))
        with self.assertRaisesRegex(ValueError, "FOUR_BATCHES"):
            d.analyze_context(batches[:3], dict(A=.25, B=.75), g, context=context)

    def test_04_eval_probe_keeps_model_state_and_restores_training_flags(self):
        model = torch.nn.Sequential(torch.nn.Linear(1, 2), torch.nn.Dropout(.5), torch.nn.Linear(2, 1))
        model.train()
        model[0].eval()
        flags = [module.training for module in model.modules()]
        original = d.state_hash(model)
        def gradient_fn(active, client, index, auxiliary_cutoff):
            self.assertFalse(any(module.training for module in active.modules()))
            active(torch.ones((len(index), 1))).sum().backward()
            return ({name: parameter.grad for name, parameter in active.named_parameters()},
                    dict(auxiliary_cutoff=auxiliary_cutoff, sample_presentations=len(index)))
        args = dict(model=model, client_indices=dict(A=np.arange(2), B=np.arange(3)),
                    gradient_fn=gradient_fn, sampling_seed=20261113)
        gradients, support = d.collect_eval_gradients(**args)
        self.assertEqual(len(gradients), 4)
        self.assertEqual(support[0]["A"]["sample_presentations"], 32)
        self.assertEqual(original, d.state_hash(model))
        self.assertEqual(flags, [module.training for module in model.modules()])
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        original_value = gradients[0]["A"]["0.weight"].clone()
        gradients[1]["A"]["0.weight"].zero_()
        self.assertTrue(torch.equal(gradients[0]["A"]["0.weight"], original_value))
        def opens_train(active, client, index, auxiliary_cutoff):
            gradient, counts = gradient_fn(active, client, index, auxiliary_cutoff)
            active.train()
            return gradient, counts
        with self.assertRaisesRegex(ValueError, "REOPENED_TRAIN"):
            d.collect_eval_gradients(**dict(args, gradient_fn=opens_train))
        self.assertEqual(flags, [module.training for module in model.modules()])

    def records(self):
        rows = []
        for seed in (2024, 3407):
            for index, source in enumerate(("A", "B", "C", "D")):
                rows.append(dict(source_only=True, seed=seed, source_context=source,
                                 pseudo_unseen_source=source, strong_federated_gap_mape_pp=.4,
                                 federation_penalty_mape_pp=4 - index,
                                 selection_excess_cosine=.1 * (index + 1), selection_batch_SD=.01,
                                 fedprox_residual_gap_mape_pp=.3, scaffold_residual_gap_mape_pp=.3))
        return rows

    def test_05_source_association_preserves_overlap_and_does_not_treat_as_independent(self):
        rows = self.records()
        result = d.source_risk_association(rows + copy.deepcopy(rows))
        self.assertEqual(result["original_contexts"], 16)
        self.assertEqual(len(result["collapsed_records"]), 8)
        self.assertTrue(result["overlapping_training_contexts_remain_dependent"])
        self.assertIsNone(result["inferential_p_value"])
        for seed in ("2024", "3407"):
            self.assertAlmostEqual(result["per_seed"][seed]["spearman"], -1)
            self.assertTrue(all(value < 0 for value in result["per_seed"][seed]["leave_one_source_out"].values()))

    def test_06_gate_requires_strong_gap_noise_margin_cross_seed_and_generic_controls(self):
        rows = self.records()
        association = d.source_risk_association(rows)
        self.assertTrue(d.f1_gate(rows, association)["passed"])
        missing = copy.deepcopy(rows)
        missing[0]["fedprox_residual_gap_mape_pp"] = None
        missing[1]["fedprox_residual_gap_mape_pp"] = None
        self.assertFalse(d.f1_gate(missing, association)["passed"])
        noisy = copy.deepcopy(rows)
        for row in noisy:
            row["selection_batch_SD"] = .5
        self.assertFalse(d.f1_gate(noisy, association)["passed"])
        solved = copy.deepcopy(rows)
        for row in solved:
            row["scaffold_residual_gap_mape_pp"] = .01
        self.assertFalse(d.f1_gate(solved, association)["passed"])
        flipped = copy.deepcopy(rows)
        for row in flipped:
            if row["seed"] == 3407:
                row["selection_excess_cosine"] *= -1
        self.assertFalse(d.f1_gate(flipped, association)["passed"])
        bad = copy.deepcopy(rows)
        bad[0]["selection_batch_SD"] = float("nan")
        with self.assertRaisesRegex(ValueError, "FINITE_F1"):
            d.f1_gate(bad, association)
        disjoint = copy.deepcopy(rows)
        for row in disjoint:
            if (row["seed"] == 2024 and row["source_context"] == "A") or (row["seed"] == 3407 and row["source_context"] == "D"):
                row["strong_federated_gap_mape_pp"] = 0
        self.assertFalse(d.f1_gate(disjoint, association)["passed"])

    def test_07_three_sources_leave_two_points_and_do_not_supply_false_confirmation(self):
        rows = [row for row in self.records() if row["pseudo_unseen_source"] != "D"]
        association = d.source_risk_association(rows)
        self.assertIsNone(association["per_seed"]["2024"]["leave_one_source_out"]["A"])
        self.assertFalse(d.f1_gate(rows, association)["passed"])

    def test_08_pseudo_unseen_alignment_uses_weighted_training_gradient_and_shared_layouts(self):
        positive = {name: torch.ones(shape) for name, shape in g.PARAMETER_SHAPES.items()}
        negative = {name: -value for name, value in positive.items()}
        train = [dict(A=positive, B=negative) for _ in range(4)]
        heldout = [dict(U=positive, V=negative) for _ in range(4)]
        context = dict(source_only=True, target_data_reads=0, auxiliary_cutoff=40, dropout_disabled=True)
        result = d.heldout_alignment(heldout, train, dict(A=.25, B=.75), g, context=context)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["pseudo_unseen_gradients_used_for_training"])
        self.assertEqual(len(result["random_partition_seeds"]), 20)
        for source, expected in (("U", -1), ("V", 1)):
            entry = result["sources"][source]
            self.assertAlmostEqual(entry["semantic"]["selection"][0]["cosine"], expected)
            self.assertAlmostEqual(entry["semantic"]["selection"][0]["training_aggregate_L2_norm"], math.sqrt(812) / 2)
            self.assertAlmostEqual(entry["semantic_random_affinity_contrasts"]["selection"]["mean_affinity_excess"], 0)
        overlap = [dict(A=positive) for _ in range(4)]
        with self.assertRaisesRegex(ValueError, "DISJOINT"):
            d.heldout_alignment(overlap, train, dict(A=.25, B=.75), g, context=context)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticChecks))
    receipt = dict(status="PASS" if result.wasSuccessful() else "FAIL", tests_run=result.testsRun,
                   failures=len(result.failures), errors=len(result.errors), real_gradients_or_labels_read=0,
                   real_model_training_or_target_evaluation=0, synthetic_parameter_coordinates=100525,
                   diagnostics_sha256=hashlib.sha256((HERE / "diagnostics.py").read_bytes()).hexdigest(),
                   tests_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   original_groups_dependency_sha256=hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest())
    destination = HERE.parent / "private/DIAGNOSTICS_SYNTHETIC_ACCEPTANCE.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(0 if result.wasSuccessful() else 1)
