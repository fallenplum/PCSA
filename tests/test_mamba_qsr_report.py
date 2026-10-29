"""Synthetic sealed-report checks; no battery data, forwards or optimizer."""
import csv
from itertools import product

import pytest

from scripts.mamba_query_observability import report


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    c = report.c
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "PUBLIC", tmp_path / "results")
    monkeypatch.setattr(c, "REPORT", tmp_path / "report")
    monkeypatch.setattr(c, "LOCK", tmp_path / "report" / "EXPERIMENT_LOCK.json")
    monkeypatch.setattr(c, "load_npz", lambda *a, **k: pytest.fail("report must not decode arrays"))
    lock = {"schema": "synthetic_report_lock", "units": []}
    c.write(c.LOCK, lock)
    c.write(c.PUBLIC / "SYNTHETIC_TESTS.json", {"status": "PASS", "tests_passed": 7,
            "tests_failed": 0, "new_full_model_synthetic_optimizer_updates": 0})
    return lock


def gate(approved=False):
    return {"status": "APPROVED" if approved else "NOT_APPROVED",
            "source_validation_only": True, "population": "all",
            "test_results_used": False, "budget": "A" if approved else None,
            "gates": {"source_risk_check": approved}}


def phase(phase_name, budget="A", supported=False):
    c = report.c
    source = "MATR" if phase_name == "P3" else "ISU_ILCC"
    splits = ("MG1", "MG2") if source == "MATR" else ("G1", "G2")
    receipts = []
    for split, mode, seed in product(splits, ("FULL", "PROJECTED", "BYPASS"), (42, 3407)):
        arm = f"QSR_{mode}_{budget}"
        receipts.append({"unit_id": f"{phase_name}_{split}_{arm}_{seed}", "phase": phase_name,
                         "split": split, "arm": arm, "seed": seed, "status": "COMPLETE",
                         "lock_sha256": c.sha(c.LOCK), "effective_successful_updates": 200,
                         "physical_charged_updates": 201, "physical_step_attempts": 201,
                         "physical_successful_updates": 200, "physical_uncertain_or_abandoned_updates": 1,
                         "source_validation": {"full": {"mae": .017}}, "best_step": 175,
                         "registered_parameters": 170768, "forward_gradient_parameters": 170256,
                         "nonzero_gradient_parameters": 170256, "seconds": 2.,
                         "training_peak_vram_bytes": 1024})
    full, projected = f"QSR_FULL_{budget}", f"QSR_PROJECTED_{budget}"
    overall, paired, intervals = [], [], []
    for population, window in product(("all", "B_joint"), ("full", "near", "mid", "far")):
        for model in (full, projected, f"QSR_FULL_CFIX_{budget}", f"Ridge_RAW_{budget}"):
            overall.append({"model": model, "seed": "mean", "subset": "all",
                            "population": population, "window": window, "mae": .021, "rmse": .025,
                            "bias": -.002, "batteries": 8, "groups": 4, "points": 80, "status": "COMPLETE"})
        gain = -.001 if window == "far" else .001
        values = {s: {"candidate_mae": .021, "baseline_mae": .021 + gain,
                      "gain_abs": gain, "gain_rel": gain / (.021 + gain)} for s in splits}
        row = {"candidate": full, "baseline": projected, "contrast": full + " - " + projected,
               "population": population, "window": window, "subset": "all", "gain_abs": gain,
               "gain_rel": gain / (.021 + gain), "candidate_mae": .021, "baseline_mae": .021 + gain,
               "improved_battery_fraction": .5, "improved_group_fraction": .5,
               "paired_batteries": 8, "tested_groups": 4, "points": 80,
               "status": "COMPLETE", "by_split": __import__("json").dumps(values),
               "by_seed": __import__("json").dumps({str(s): next(iter(values.values())) for s in (42, 3407)})}
        paired.append(row)
        intervals.append({k: row[k] for k in ("candidate", "baseline", "population", "window", "subset")})
        intervals[-1]["gain_abs_ci95"] = [-.002, .003]
    directory = c.PUBLIC / phase_name
    write_csv(directory / "TEST_OVERALL.csv", overall)
    write_csv(directory / "PAIRED_CONTRASTS.csv", paired)
    write_csv(directory / "PAIRED_PROTOCOL_GROUPS.csv",
              [{"candidate": full, "baseline": projected, "gain_abs": .001, "groups": 4}])
    c.write(directory / "BOOTSTRAP.json", {"intervals": intervals, "resamples": 2000})
    native = {k: paired[0][k] for k in ("candidate", "baseline", "gain_abs", "gain_rel")}
    decision = {"status": "COMPLETE", "phase": phase_name, "source": source, "budget": budget,
                "finding": "ORTHOGONAL_STATE_INCREMENT_SUPPORTED" if supported else "QUERY_OBSERVABILITY_NOT_SUPPORTED",
                "orthogonal_increment": {"paired": native, "pass": supported},
                "explicit_state_increment": {"paired": native, "pass": supported},
                "strongest_matching_reference": f"Ridge_RAW_{budget}",
                "development_resource_pass": supported, "novelty": "NOVELTY_NOT_YET_ESTABLISHED"}
    c.write(directory / "RESEARCH_DECISION.json", decision)
    readout = {"status": "COMPLETE", "phase": phase_name, "source": source, "readout_status": "COMPLETE",
               "registered_units": 20, "new_test_driven_selection": False, "readout_identity_sha256": phase_name,
               "public_sha256": {name: c.sha(directory / name) for name in report.REQUIRED_TABLES}}
    return receipts, readout


def test_report_gated_counts_cfix_support_and_real_test_count(evidence):
    receipts, readout = phase("P1")
    done = report.generate(evidence, {"P1": receipts}, {"P1": readout}, {"P2": gate(), "P3": gate()})
    assert done["status"] == "COMPLETE" and done["scientific_execution_complete"]
    assert done["counts"]["started"] == done["counts"]["completed"] == 12
    assert done["counts"]["conditional_not_started"] == 24
    assert done["counts"]["effective_successful_updates"] == 2400
    assert done["counts"]["physical_charged_updates"] == 2412
    assert done["counts"]["new_Ridge_fits"] == 0
    assert done["counts"]["synthetic_tests_passed"] == 7
    assert "CLOSE_FIXED_C_TO_QUERY_C_CANDIDATE" in done["labels"]
    text = (report.c.REPORT / "MAIN_REPORT.md").read_text(encoding="utf-8")
    assert "QSR_FULL_CFIX_A" in text and "near" in text and "mid" in text and "far" in text
    assert "保留反例" in text and "额外 C100 正交信息" in text and "显式真实状态接口" in text
    assert "NOT_TESTED_GATED" in text and "B_joint" in text and "-0.002" in text
    assert b"\r" not in (report.c.REPORT / "MAIN_REPORT.md").read_bytes()
    assert done["public_sha256"]["MAIN_REPORT.md"] == report.c.sha(report.c.REPORT / "MAIN_REPORT.md")


def test_report_rejects_changed_aggregate(evidence):
    receipts, readout = phase("P1")
    with (report.c.PUBLIC / "P1" / "TEST_OVERALL.csv").open("a", encoding="utf-8") as stream:
        stream.write("changed\n")
    with pytest.raises(RuntimeError, match="AGGREGATE_BYTES_CHANGED"):
        report.generate(evidence, {"P1": receipts}, {"P1": readout}, {"P2": gate(), "P3": gate()})
    assert not (report.c.REPORT / "REPORT_COMPLETE.json").exists()


def test_report_rejects_test_driven_authorization(evidence):
    receipts, readout = phase("P1")
    bad = gate()
    bad["test_results_used"] = True
    with pytest.raises(RuntimeError, match="GATE_MUST_BE_SOURCE_VALIDATION_ONLY"):
        report.generate(evidence, {"P1": receipts}, {"P1": readout}, {"P2": bad, "P3": gate()})


def test_authorized_missing_phase_is_partial_without_scientific_verdict(evidence):
    receipts, readout = phase("P1", supported=True)
    done = report.generate(evidence, {"P1": receipts}, {"P1": readout},
                           {"P2": gate(True), "P3": gate()})
    assert done["status"] == "PARTIAL" and not done["scientific_execution_complete"]
    assert done["counts"]["authorized_not_started"] == 12
    assert "EXECUTION_INCOMPLETE_NO_EFFECTIVENESS_VERDICT" in done["labels"]
    assert "CLOSE_FIXED_C_TO_QUERY_C_CANDIDATE" not in done["labels"]


def test_all_three_phases_count_36_without_counting_cfix(evidence):
    ledgers, readouts = {}, {}
    for name, budget in (("P1", "A"), ("P2", "B"), ("P3", "A")):
        ledgers[name], readouts[name] = phase(name, budget, supported=True)
    done = report.generate(evidence, ledgers, readouts, {"P2": gate(True), "P3": gate(True)})
    assert done["counts"]["started"] == done["counts"]["completed"] == 36
    assert done["counts"]["conditional_not_started"] == 0
    assert done["counts"]["effective_successful_updates"] == 7200
    assert "CONTROLLED_DEVELOPMENT_CANDIDATE_NOT_PUBLICATION_PROOF" in done["labels"]


def test_failed_and_not_started_keep_counts_distinct(evidence):
    receipts, readout = phase("P1")
    receipts[0].update(status="FAILED", source_validation=None, effective_successful_updates=10,
                       physical_charged_updates=11, physical_step_attempts=11)
    receipts[1].update(status="NOT_STARTED", fit_started=False,
                       effective_successful_updates=0, physical_charged_updates=0, physical_step_attempts=0)
    done = report.generate(evidence, {"P1": receipts}, {"P1": readout}, {"P2": gate(), "P3": gate()})
    assert done["counts"]["started"] == 11 and done["counts"]["completed"] == 10
    assert done["counts"]["failed_or_limited"] == 1 and done["counts"]["authorized_not_started"] == 1
    assert done["counts"]["effective_successful_updates"] == 2010
    assert "EXECUTION_INCOMPLETE_NO_EFFECTIVENESS_VERDICT" in done["labels"]


def test_budget_B_cannot_replace_A_for_cross_source_promotion():
    decisions = {"P1": {"budget": "A", "development_resource_pass": False},
                 "P2": {"budget": "B", "development_resource_pass": True},
                 "P3": {"budget": "A", "development_resource_pass": True}}
    label, _ = report._followup(decisions, {"authorized_not_started": 0, "failed_or_limited": 0})
    assert label == "LIMITED_ISU_SIGNAL_NO_CROSS_SOURCE_PROMOTION"
