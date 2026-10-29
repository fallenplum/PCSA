"""Finite QSR study: source-only gates, immutable selections, then test readout."""
from __future__ import annotations

from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch import nn

from . import common as c, data, train, readout, gates, references, engineering
from .model import build
from .publication import publish
from scripts.condition_generalization import readout as archive_api

TRAINING = {
    "max_successful_updates": 800, "max_attempts": 1000, "eval_every": 25,
    "minimum_updates": 200, "patience": 6, "batch_size": 32, "evaluation_batch_size": 32,
    "lr": .0003, "weight_decay": .0001, "clip_norm": 1.,
    "loss": "original_masked_query_MSE_encoded_V1.1",
    "precision": "CUDA_BF16_training_scan_flow_FP32_FP32_evaluation",
    "effective_total": 9600, "physical_total_including_recovery": 9800,
    "per_phase_effective_total": 9600, "per_phase_physical_total": 9800,
    "maximum_all_phases_effective_total": 28800, "maximum_all_phases_physical_total": 29400,
    "numerical_backend_policy": {"cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False,
                                 "float32_matmul_precision": "highest"},
}
DOCS = ("BASELINE_AND_PROVENANCE.json", "METHOD_AND_PRIOR_ART.md",
        "OBSERVABILITY_AND_EQUIVALENCE.md", "INFORMATION_AND_GATE_CONTRACT.md",
        "SELECTED_STATE_AUDIT_PROTOCOL.json")
ACCEPTANCE = ("SOURCE_TRAIN_INTERFACE_CHECK.json", "MODEL_ACCEPTANCE_AND_PROFILE.json",
              "SYNTHETIC_TESTS.json", "ENGINEERING_HELPER_TESTS.json")
PHASES = ("P1", "P2", "P3")
INPUT_ROOTS = ("PRIVATE", "V1_PRIVATE", "V2_PRIVATE", "COND_PRIVATE", "KERNEL_PRIVATE")


def _publish(message):
    # A transport/publication failure never changes scientific fit accounting.
    try:
        return publish(message)
    except Exception as error:
        record = {"status": "PUBLICATION_FAILED_RETAINED_LOCALLY", "error_type": type(error).__name__,
                  "message": message, "no_alternative_push_path": True}
        c.write(c.PRIVATE / "publication_failures" / (str(time.time_ns()) + ".json"),
                dict(record, private_error=str(error), private_traceback=traceback.format_exc()))
        print("PUBLICATION_FAILED_RETAINED_LOCALLY", type(error).__name__, flush=True)
        return record


def frozen_paths():
    paths = list((c.ROOT / "scripts/mamba_query_observability").glob("*.py"))
    paths += list((c.ROOT / "src/models/mamba_query_observability").glob("*.py"))
    paths += list((c.ROOT / "tests").glob("test_mamba_qsr*.py"))
    paths += [c.ROOT / "scripts/run_mamba_query_observability.py"]
    inherited = c.read(c.V2_LOCK)["code_sha256"]
    for name, digest in inherited.items():
        path = c.ROOT / name
        c.require(c.sha(path) == digest, "INHERITED_V2_SOURCE_CHANGED_" + name)
        paths.append(path)
    return sorted(set(paths))


def unit(split, arm, seed, phase):
    metadata_dim = 3 if phase == "P3" else 2
    model, identity = build(arm, seed, "cpu", metadata_dim=metadata_dim)
    del model
    return dict(identity, unit_id=f"{split}__{arm}__seed{seed}", split=split, arm=arm, model=arm,
                source="MATR" if phase == "P3" else "ISU_ILCC",
                budget=arm.rsplit("_", 1)[-1], seed=seed, phase=phase, stage=phase,
                metadata_dim=metadata_dim)


def _matched_initialization(values):
    for split in sorted({u["split"] for u in values}):
        for seed in c.SEEDS:
            at = [u for u in values if u["split"] == split and u["seed"] == seed]
            c.require(len(at) == 3, "EXACT_THREE_MATCHED_ARMS_REQUIRED")
            for key in ("initial_state_sha256", "shared_initial_sha256", "encoder_initial_sha256",
                        "head_initial_sha256", "state_driver_initial_sha256",
                        "query_projection_initial_sha256", "registered_parameters"):
                c.require(len({u[key] for u in at}) == 1, "MATCHED_INITIALIZATION_CHANGED_" + key)


def prepare():
    train.configure_numerics()
    if c.LOCK.exists():
        lock = c.read(c.LOCK)
        for name, digest in lock["code_sha256"].items():
            c.require(c.sha(c.ROOT / name) == digest, "FROZEN_SOURCE_CHANGED_" + name)
        for name, digest in lock["pretraining_document_sha256"].items():
            c.require(c.sha(c.REPORT / name) == digest, "PRETRAINING_DOCUMENT_CHANGED_" + name)
        for name, digest in lock["acceptance_sha256"].items():
            c.require(c.sha(c.PUBLIC / name) == digest, "ACCEPTANCE_CHANGED_" + name)
        c.require(c.sha(c.CONFIG) == lock["config_sha256"], "FROZEN_CONFIG_CHANGED")
        c.require(c.sha(c.PRIVATE / "DATA_MANIFEST.json") == lock["data_manifest_sha256"], "DATA_MANIFEST_CHANGED")
        c.require(c.sha(c.PRIVATE / "OLD_BASELINE_REFERENCE_INVENTORY.json") == lock["reference_inventory_sha256"],
                  "REFERENCE_INVENTORY_CHANGED")
        c.require(c.sha(c.V2_LOCK) == lock["inherited_V2_lock_sha256"], "INHERITED_V2_LOCK_CHANGED")
        c.require(c.sha(c.PUBLIC / "PRIOR_ART_SOURCES.json") == lock["prior_art_sources_sha256"], "PRIOR_ART_CHANGED")
        data.prepare()
        return lock
    data.prepare()
    c.require(torch.cuda.is_available(), "REGISTERED_CUDA_BACKEND_NOT_AVAILABLE")
    for name in DOCS:
        c.require((c.REPORT / name).exists(), "REQUIRED_PRETRAINING_DOCUMENT_MISSING_" + name)
    for name in ACCEPTANCE:
        value = c.read(c.PUBLIC / name)
        c.require(value.get("status") in ("PASS", "COMPLETE"), "ACCEPTANCE_NOT_COMPLETE_" + name)
    synthetic = c.read(c.PUBLIC / "SYNTHETIC_TESTS.json")
    c.require(synthetic.get("tests_failed", 0) == 0, "SYNTHETIC_FAILURE_BLOCKS_FREEZE")
    live_code = {p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in frozen_paths()}
    c.require(synthetic.get("code_sha256") == live_code, "SYNTHETIC_ACCEPTANCE_LIVE_CODE_MISMATCH")
    c.require(c.read(c.REPORT / "SELECTED_STATE_AUDIT_PROTOCOL.json")["status"] == "FROZEN_BEFORE_ANY_NEW_QSR_FIT",
              "SELECTED_AUDIT_PROTOCOL_MUST_PRECEDE_FITS")
    mandatory = [unit(s, a, k, "P1") for s in c.SPLITS for a in c.P1_ARMS for k in c.SEEDS]
    p2 = [unit(s, a, k, "P2") for s in c.SPLITS for a in c.P2_ARMS for k in c.SEEDS]
    p3 = [unit(s, a, k, "P3") for budget in ("A", "B") for s in ("MG1", "MG2")
          for a in (c.P1_ARMS if budget == "A" else c.P2_ARMS) for k in c.SEEDS]
    for values in (mandatory, p2, p3[:12], p3[12:]):
        _matched_initialization(values)
    c.require(len(mandatory) == len(p2) == 12 and len(p3) == 24, "FROZEN_MATRIX_COUNTS_CHANGED")
    config = {
        "base_commit": c.BASE, "branch": c.BRANCH, "units": mandatory,
        "p2_unit_templates": p2, "p3_unit_templates": p3, "training": TRAINING, "seeds": list(c.SEEDS),
        "maximum_new_neural_fits": 36, "mandatory_new_neural_fits": 12,
        "new_Ridge_fits": 0, "outer_evaluations": 0, "real_data_debug_optimizer_updates": 0,
        "new_full_model_synthetic_optimizer_updates": 0,
        "information_budget": "A_main; B_metadata_only_in_new_U_projection",
        "P2_entry": "source_validation_only_FULL_vs_PROJECTED_and_BYPASS_eachG_positive_3of4; projected_2pct_0.0005; near_le5pct",
        "P3_entry": "source_validation_only_all_preregistered_same_budget_references_resource_gates; A_priority_then_B",
        "conditional_B_not_rescue_when_A_gate_fails": True,
        "all_new_test_scoring_after_all_authorized_source_selections_and_gates": True,
        "CFIX": "frozen_FULL_selected_weight_intervention_only_zero_new_fits; after_all_gates",
        "query_C": {"amplitude": .25, "basis": ["v", "v^2"], "U_smooth_epsilon": 1e-6,
                    "C_projection_epsilon": None, "C_zero_branch": "exact_zero_only",
                    "observable_values_entire_query_family_upper_bound": 384, "full_state_entries": 2048},
        "bootstrap": {"resamples": 2000, "seed": 20261029, "unit": "protocol_group_within_G",
                      "average_paired_seeds_first": True, "CI_is_gate": False},
        "dense_SSD_complexity": "O(L^2)_not_official_fused_efficiency",
        "missing_recurrence_update_semantics_changed": False, "old_negative_results_preserved": True,
        "historical_development_exposure_retained": True, "stop_after_finite_matrix": True,
    }
    c.write(c.CONFIG, config)
    lock = dict(config, status="FROZEN_BEFORE_NEW_NEURAL_TRAINING", device="cuda",
                config_sha256=c.sha(c.CONFIG), data_manifest_sha256=c.sha(c.PRIVATE / "DATA_MANIFEST.json"),
                reference_inventory_sha256=c.sha(c.PRIVATE / "OLD_BASELINE_REFERENCE_INVENTORY.json"),
                inherited_V2_lock_sha256=c.sha(c.V2_LOCK),
                code_sha256=live_code,
                pretraining_document_sha256={name: c.sha(c.REPORT / name) for name in DOCS},
                acceptance_sha256={name: c.sha(c.PUBLIC / name) for name in ACCEPTANCE},
                prior_art_sources_sha256=c.sha(c.PUBLIC / "PRIOR_ART_SOURCES.json"),
                task_sha256=c.sha(c.ROOT.parent / "CODEX_TASK_PCSA_MAMBA_QUERY_OBSERVABILITY_20261029.md"),
                frozen_time_unix=time.time())
    c.write(c.LOCK, lock, exclusive=True)
    return lock


def anonymize(value):
    """Public protocol groups are opaque aliases; individual cell rows stay private."""
    def clean(item):
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, dict):
            return {key: ([str(v).split(":", 1)[0] + ":" + c.canonical_sha(str(v))[:16] for v in val]
                          if key == "issues" and isinstance(val, list) else clean(val))
                    for key, val in item.items() if not key.startswith("_private")}
        return item
    return readout.v1.anonymous(clean(value))


def public_receipt(receipt):
    out = {k: v for k, v in receipt.items() if k not in ("validation", "source_validation")}
    for key in ("validation", "source_validation"):
        if isinstance(receipt.get(key), dict):
            out[key] = {w: {k: v for k, v in values.items() if not isinstance(v, (dict, list))}
                        for w, values in receipt[key].items()}
    c.public_guard(out)
    return out


def _contract(phase, budget):
    source = "MATR" if phase == "P3" else "ISU_ILCC"
    splits = ("MG1", "MG2") if phase == "P3" else c.SPLITS
    arms = tuple("QSR_" + mode + "_" + budget for mode in ("FULL", "PROJECTED", "BYPASS", "FULL_CFIX"))
    arms += references.neural_models(source, budget)
    return readout.contract_for(source, splits, arms, ("Ridge_RAW_" + budget, "Ridge_S_" + budget))


def _phase_budget(receipts):
    budgets = {r["budget"] for r in receipts}
    c.require(len(budgets) == 1, "PHASE_INFORMATION_BUDGET_CHANGED")
    return next(iter(budgets))


def phase_selection_rows(receipts, phase):
    budget = _phase_budget(receipts)
    result = []
    for r in receipts:
        base = {k: r.get(k) for k in ("source", "split", "model", "seed", "budget", "status", "unit_id",
                                     "selected_checkpoint_sha256", "selected_state_sha256", "best_step")}
        result.append(dict(base, kind="trained_QSR", new_fit=True))
        if r["model"] == "QSR_FULL_" + budget:
            result.append(dict(base, model="QSR_FULL_CFIX_" + budget, kind="FROZEN_INTERVENTION",
                               parent_model=r["model"], parent_unit_id=r["unit_id"],
                               effective_capacity_matched_to_trained_control=False, new_fit=False))
    for spec in references.test_specs("MATR" if phase == "P3" else "ISU_ILCC", budget):
        result.append({**{k: spec.get(k) for k in ("source", "split", "model", "seed", "budget", "status")},
                       "kind": "frozen_reference", "context_only": spec.get("context_only", False),
                       "frozen_reference_archive_sha256": spec["sha256"]})
    return result


def _validate_receipt_artifacts(receipt):
    directory = c.PRIVATE / "runs" / receipt["unit_id"]
    for name, digest in receipt.get("private_artifact_sha256", {}).items():
        c.require(c.sha(directory / name) == digest, "TERMINAL_UNIT_ARTIFACT_CHANGED")
    for point in receipt.get("validation_checkpoints", []):
        c.authenticated(c.PRIVATE, point)


def _authorize_phase(lock, units, phase):
    c.require(phase in PHASES and len(units) == 12 and len({u["unit_id"] for u in units}) == 12,
              "EXACT_TWELVE_TRAINING_UNITS_REQUIRED")
    if phase == "P1":
        c.require(units == lock["units"], "MANDATORY_MATRIX_CHANGED")
        return
    gate = c.read(c.PUBLIC / (phase + "_GATE.json"))
    templates = lock["p2_unit_templates" if phase == "P2" else "p3_unit_templates"]
    c.require(gate["status"] == "APPROVED" and gate["lock_sha256"] == c.sha(c.LOCK)
              and gate["source_validation_only"] is True and gate["test_results_used"] is False,
              "CONDITIONAL_PHASE_REQUIRES_SOURCE_ONLY_GATE")
    c.require(units == gate["selected_units"] and gate["selected_units_sha256"] == c.canonical_sha(units)
              and all(u in templates for u in units), "CONDITIONAL_MATRIX_CHANGED")


def seal_phase(receipts, phase):
    c.require(len(receipts) == 12, "EXACT_TWELVE_TERMINAL_RECEIPTS_REQUIRED")
    ledger_path = c.PRIVATE / (phase + "_TRAINING_RECEIPTS.json")
    c.require(c.read(ledger_path) == receipts, "SEAL_RECEIPTS_MUST_MATCH_DURABLE_PRIVATE_LEDGER")
    c.require(all(r["status"] in ("COMPLETE", "FAILED", "EXECUTION_LIMITED", "NO_QUERY_SUPERVISION")
                  for r in receipts), "SEAL_REQUIRES_ALL_TERMINAL_RECEIPTS")
    budget = _phase_budget(receipts)
    contract = _contract(phase, budget)
    rows = phase_selection_rows(receipts, phase)
    expected = {(contract["source"], s, a, k) for s in contract["splits"] for a in contract["arms"] for k in c.SEEDS}
    expected |= {(contract["source"], s, a, None) for s in contract["splits"] for a in contract["baselines"]}
    actual = [readout.identity(r) for r in rows]
    c.require(len(actual) == len(set(actual)) and set(actual) == expected, "EXACT_PHASE_READOUT_ROSTER_REQUIRED")
    path = c.PUBLIC / (phase + "_SELECTION_COMPLETE.json")
    value = {"status": "COMPLETE", "phase": phase, "budget": budget, "lock_sha256": c.sha(c.LOCK),
             "readout_units": rows, "training_receipts_sha256": c.sha(ledger_path),
             "source_validation_only": True, "all_registered_selections_terminal": True,
             "CFIX_new_fits": 0, "new_test_scoring_before_all_source_selections": False}
    existing = path.exists()
    if existing:
        c.require(c.read(path) == value, "SEALED_SELECTION_CHANGED")
    # A crash may commit private receipt 12 before public ledger 12. Repair
    # only these aggregate views, after authenticating any existing seal.
    public = [public_receipt(r) for r in receipts]
    c.write(c.PUBLIC / (phase + "_TRAINING_LEDGER.json"), {
        "registered": 12, "units": public, "complete": sum(r["status"] == "COMPLETE" for r in receipts),
        "failed_or_limited": sum(r["status"] != "COMPLETE" for r in receipts),
        "not_started": 0, "lock_sha256": c.sha(c.LOCK)})
    readout.csv_write(c.PUBLIC / (phase + "_TRAINING_LEDGER.csv"),
                      [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in public])
    if not existing:
        c.write(path, value, exclusive=True)
        _publish("seal " + phase + " QSR source selections")
    return path


def _failure_receipt(u, budget, error):
    directory = c.PRIVATE / "runs" / u["unit_id"]
    c.write(c.PRIVATE / "failures" / (u["unit_id"] + ".json"),
            {"error_type": type(error).__name__, "private_error": str(error),
             "private_traceback": traceback.format_exc(), "unit": u, "no_rescue_training": True})
    counts = budget.unit_counts(u["unit_id"])
    state = {}
    if (directory / "resume.pt").exists():
        try:
            saved = torch.load(directory / "resume.pt", map_location="cpu", weights_only=False)
            c.require(saved.get("unit") == u and saved.get("lock_sha256") == c.sha(c.LOCK), "FAILED_RESUME_IDENTITY_CHANGED")
            state = saved
        except Exception:
            pass  # Unknown effective state remains explicitly flagged.
    names = ("resume.pt", "last.pt", "selected.pt", "history.json", "orders.json", "replay.json", "INTERRUPTION.json")
    return dict(u, status="FAILED", fit_started=True, error_type=type(error).__name__, lock_sha256=c.sha(c.LOCK),
                effective_successful_updates=state.get("successful_updates", 0),
                effective_update_count_known=bool(state) or counts["attempted"] == 0,
                physical_step_attempts=counts["attempted"], physical_charged_updates=counts["charged_updates"],
                physical_successful_updates=counts["successful"], physical_amp_skips=counts["amp_skipped"],
                physical_uncertain_or_abandoned_updates=counts["uncertain_or_abandoned"],
                selected_checkpoint_sha256=None, best_step=state.get("best_step"),
                private_artifact_sha256={name: c.sha(directory / name) for name in names if (directory / name).exists()})


def fit_phase(lock, units, phase):
    _authorize_phase(lock, units, phase)
    seal_path = c.PUBLIC / (phase + "_SELECTION_COMPLETE.json")
    ledger_path = c.PRIVATE / (phase + "_TRAINING_RECEIPTS.json")
    if seal_path.exists():
        seal, receipts = c.read(seal_path), c.read(ledger_path)
        c.require(seal["lock_sha256"] == c.sha(c.LOCK)
                  and seal["training_receipts_sha256"] == c.sha(ledger_path), "SEALED_TRAINING_LEDGER_CHANGED")
        c.require([r["unit_id"] for r in receipts] == [u["unit_id"] for u in units], "SEALED_TRAINING_ROSTER_CHANGED")
        c.require(seal["readout_units"] == phase_selection_rows(receipts, phase), "SEALED_SELECTION_CHANGED")
        for receipt in receipts:
            _validate_receipt_artifacts(receipt)
        return receipts
    previous_list = c.read(ledger_path) if ledger_path.exists() else []
    c.require([r["unit_id"] for r in previous_list] == [u["unit_id"] for u in units[:len(previous_list)]],
              "PARTIAL_LEDGER_ORDER_CHANGED")
    # Validate the complete durable prefix before doing any work. Replaying a
    # shorter prefix must never overwrite later terminal failure receipts.
    for receipt in previous_list:
        c.require(receipt.get("lock_sha256") == c.sha(c.LOCK), "TERMINAL_RECEIPT_LOCK_CHANGED")
        c.require(receipt.get("status") in ("COMPLETE", "FAILED", "EXECUTION_LIMITED", "NO_QUERY_SUPERVISION"),
                  "PARTIAL_LEDGER_MUST_CONTAIN_TERMINAL_RECEIPTS_ONLY")
        _validate_receipt_artifacts(receipt)
    receipts = list(previous_list)
    if len(receipts) == len(units):
        return receipts
    budget = train.UpdateBudget(c.PRIVATE / ("optimizer_updates_" + phase + ".jsonl"),
                                c.sha(c.LOCK), [u["unit_id"] for u in units])
    for u in units[len(previous_list):]:
        try:
            receipt = train.fit(u, lock, resume=True, budget=budget)
        except Exception as error:
            receipt = _failure_receipt(u, budget, error)
        receipt = dict(receipt, phase=phase, budget=u["budget"], model=u["model"], source=u["source"])
        receipts.append(receipt)
        c.write(ledger_path, receipts)
        public = [public_receipt(r) for r in receipts]
        c.write(c.PUBLIC / (phase + "_TRAINING_LEDGER.json"), {
            "registered": 12, "units": public, "complete": sum(r["status"] == "COMPLETE" for r in receipts),
            "failed_or_limited": sum(r["status"] != "COMPLETE" for r in receipts),
            "not_started": 12 - len(receipts), "lock_sha256": c.sha(c.LOCK)})
        readout.csv_write(c.PUBLIC / (phase + "_TRAINING_LEDGER.csv"),
                          [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in public])
        _publish("save " + phase + " " + u["unit_id"])
        print("NEURAL_UNIT", phase, len(receipts), "/ 12", u["unit_id"], receipt["status"], flush=True)
    return receipts


def _descriptor(path, expected_sha):
    path = Path(path).resolve()
    c.require(c.sha(path) == expected_sha, "SOURCE_VALIDATION_ARCHIVE_CHANGED")
    for name in INPUT_ROOTS:
        root = getattr(c, name).resolve()
        if path.is_relative_to(root):
            return {"root": name, "path": path.relative_to(root).as_posix(), "sha256": expected_sha}
    raise RuntimeError("SOURCE_VALIDATION_INPUT_ROOT_NOT_REGISTERED")


def source_validation_groups(lock, receipts, phase):
    """Only saved source-validation predictions and real selected Ridge groups."""
    c.require(phase in ("P1", "P2"), "ISU_SOURCE_GATE_PHASE_ONLY")
    budget = _phase_budget(receipts)
    seal = seal_phase(receipts, phase)
    specs = []
    for r in receipts:
        if r["status"] == "COMPLETE":
            path = c.PRIVATE / "runs" / r["unit_id"] / "source_val.npz"
            specs.append({**{k: r[k] for k in ("source", "split", "model", "seed", "budget")},
                          "path": str(path), "sha256": r["private_artifact_sha256"]["source_val.npz"],
                          "selected_checkpoint_sha256": r["selected_checkpoint_sha256"]})
    specs.extend(references.source_validation_neural_specs(budget))
    inputs = [{**_descriptor(s["path"], s["sha256"]),
               **{k: s.get(k) for k in ("source", "split", "model", "seed", "budget", "selected_checkpoint_sha256")}}
              for s in specs]
    ridge = references.source_validation_ridge_groups(budget)
    identity = {"lock_sha256": c.sha(c.LOCK), "phase": phase, "budget": budget,
                "selection_sha256": c.sha(seal), "source_validation_inputs": inputs,
                "reference_inventory_sha256": lock["reference_inventory_sha256"],
                "failed_unit_ids": [r["unit_id"] for r in receipts if r["status"] != "COMPLETE"],
                "role": "source_validation", "test_results_used": False}
    path = c.PRIVATE / "source_validation" / (phase + "_GROUP_EVIDENCE.json")
    public_path = c.PUBLIC / (phase + "_SOURCE_VALIDATION_GROUP_RISKS.csv")
    if path.exists():
        out = c.read(path)
        c.require(out["identity"] == identity, "SOURCE_VALIDATION_CACHE_IDENTITY_CHANGED")
        c.require(out["groups_sha256"] == c.canonical_sha(out["groups"]), "SOURCE_GROUP_CACHE_CHANGED")
        c.require(c.sha(public_path) == out["public_group_csv_sha256"], "PUBLIC_SOURCE_GROUP_CACHE_CHANGED")
        return out
    rows, supports = [], {}
    for spec in specs:
        values = c.load_npz(spec["path"])
        signature = c.canonical_sha({"support": archive_api.support_identity(values),
                                    "anchor": c.array_sha({"anchor": np.asarray(values["anchor"], np.float64)})})
        c.require(supports.setdefault(spec["split"], signature) == signature, "SOURCE_VALIDATION_PAIRED_SUPPORT_CHANGED")
        rows.extend(readout.score_archive(values, spec, "ISU_ILCC"))
    _, grouped, _ = readout.aggregate_rows(rows)
    grouped += ridge
    for row in grouped:
        row.update(role="source_validation", status="COMPLETE", test_results_used=False)
    out = {"identity": identity, "groups": grouped, "groups_sha256": c.canonical_sha(grouped),
           "paired_source_validation_support": supports, "cell_rows_private": True}
    c.write(c.PRIVATE / "source_validation" / (phase + "_NEURAL_CELL_RISKS.json"), rows)
    public_groups = anonymize(grouped)
    c.public_guard(public_groups)
    readout.csv_write(public_path, public_groups)
    out["public_group_csv_sha256"] = c.sha(public_path)
    c.write(path, out)
    return out


def _gate_binding(lock, evidence, audits, upstream):
    return {"lock_sha256": c.sha(c.LOCK), "reference_inventory_sha256": lock["reference_inventory_sha256"],
            "source_selection_sha256": {phase: c.sha(c.PUBLIC / (phase + "_SELECTION_COMPLETE.json")) for phase in evidence},
            "source_evidence_sha256": {phase: c.sha(c.PRIVATE / "source_validation" / (phase + "_GROUP_EVIDENCE.json"))
                                      for phase in evidence},
            "source_validation_inputs": {phase: value["identity"]["source_validation_inputs"] for phase, value in evidence.items()},
            "paired_source_validation_support": {phase: value["paired_source_validation_support"] for phase, value in evidence.items()},
            "selected_engineering_sha256": {phase: c.sha(c.PUBLIC / (phase + "_SELECTED_ENGINEERING_AUDIT.json"))
                                           for phase in audits},
            "upstream_gate_sha256": {phase: c.sha(c.PUBLIC / (phase + "_GATE.json")) for phase in upstream}}


def record_gate(lock, phase, evidence, audits):
    c.require(phase in ("P2", "P3"), "REGISTERED_CONDITIONAL_GATE_REQUIRED")
    c.require(c.sha(c.PRIVATE / "OLD_BASELINE_REFERENCE_INVENTORY.json") == lock["reference_inventory_sha256"],
              "GATE_REFERENCE_INVENTORY_CHANGED")
    if phase == "P2":
        raw = gates.budget_B_gate(evidence["P1"]["groups"])
        templates = lock["p2_unit_templates"]
    else:
        rows = {"A": evidence["P1"]["groups"]}
        if "P2" in evidence:
            previous = c.read(c.PUBLIC / "P2_GATE.json")
            c.require(previous["status"] == "APPROVED", "B_SOURCE_ROWS_WITHOUT_AUTHORIZATION")
            rows["B"] = evidence["P2"]["groups"]
        raw = gates.matr_gate(rows)
        templates = [u for u in lock["p3_unit_templates"] if u["budget"] == raw.get("budget")]
    critical = any(value.get("critical_semantic_failure") for value in audits.values())
    if critical:
        raw.update(status="NOT_APPROVED", budget=None, critical_semantic_failure_blocks_further_training=True)
    selected = templates if raw["status"] == "APPROVED" else []
    raw.update(_gate_binding(lock, evidence, audits, ("P2",) if phase == "P3" else ()))
    raw.update(selected_units=selected, selected_units_sha256=c.canonical_sha(selected),
               new_neural_units_authorized=len(selected), source_validation_only=True, test_results_used=False)
    private_path = c.PRIVATE / (phase + "_GATE_RAW.json")
    path = c.PUBLIC / (phase + "_GATE.json")
    public = anonymize(raw)
    c.public_guard(public)
    existed = path.exists()
    if private_path.exists():
        c.require(c.read(private_path) == raw, "SEALED_SOURCE_GATE_CHANGED")
    else:
        c.write(private_path, raw, exclusive=True)
    if path.exists():
        c.require(c.read(path) == public, "SEALED_SOURCE_GATE_CHANGED")
    else:
        c.write(path, public, exclusive=True)
    if not existed:
        _publish("record source-validation-only " + phase + " gate")
    print(phase + "_GATE", raw["status"], "new_units", len(selected), flush=True)
    return public


def seal_all_sources(lock, ledgers, gates_by_phase, audits):
    expected = {"P1"} | {p for p in ("P2", "P3") if gates_by_phase[p]["status"] == "APPROVED"}
    c.require(set(ledgers) == expected, "ALL_AUTHORIZED_SOURCE_PHASES_MUST_FINISH_BEFORE_TEST")
    for phase, values in ledgers.items():
        seal_phase(values, phase)
    value = {"status": "COMPLETE", "lock_sha256": c.sha(c.LOCK),
             "source_selection_sha256": {p: c.sha(c.PUBLIC / (p + "_SELECTION_COMPLETE.json")) for p in ledgers},
             "source_gate_sha256": {p: c.sha(c.PUBLIC / (p + "_GATE.json")) for p in ("P2", "P3")},
             "selected_engineering_sha256": {p: c.sha(c.PUBLIC / (p + "_SELECTED_ENGINEERING_AUDIT.json")) for p in audits},
             "all_authorized_source_fits_terminal": True, "new_test_inference_before_this_marker": False}
    path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_COMPLETE.json"
    if path.exists():
        c.require(c.read(path) == value, "ALL_SOURCE_SELECTION_SEAL_CHANGED")
    else:
        c.write(path, value, exclusive=True)
    return path


def _require_all_sources(phase):
    path = c.PUBLIC / "ALL_SOURCE_SELECTIONS_COMPLETE.json"
    c.require(path.exists(), "ALL_SOURCE_SELECTIONS_REQUIRED_BEFORE_NEW_INFERENCE")
    value = c.read(path)
    c.require(value["status"] == "COMPLETE" and value["lock_sha256"] == c.sha(c.LOCK)
              and phase in value["source_selection_sha256"], "GLOBAL_SELECTION_IDENTITY_CHANGED")
    for name, digest in value["source_selection_sha256"].items():
        c.require(c.sha(c.PUBLIC / (name + "_SELECTION_COMPLETE.json")) == digest, "GLOBAL_PHASE_SELECTION_CHANGED")
    for name, digest in value["source_gate_sha256"].items():
        c.require(c.sha(c.PUBLIC / (name + "_GATE.json")) == digest, "GLOBAL_SOURCE_GATE_CHANGED")
    for name, digest in value["selected_engineering_sha256"].items():
        c.require(c.sha(c.PUBLIC / (name + "_SELECTED_ENGINEERING_AUDIT.json")) == digest, "GLOBAL_ENGINEERING_CHANGED")
    return path


class FixedC(nn.Module):
    """Same selected FULL weights, fixed-C forward only; never a training arm."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.arm = model.arm.replace("QSR_FULL_", "QSR_FULL_CFIX_")
        self.query_cycles = model.query_cycles
        self.evaluation_batch_size = getattr(model, "evaluation_batch_size", 32)

    def forward(self, *args):
        return self.model(*args, fixed_C=True)


def prediction_spec(lock, u, receipt, phase, *, role="test", fixed_C=False, critical=False):
    global_seal = _require_all_sources(phase)
    model_name = u["model"].replace("QSR_FULL_", "QSR_FULL_CFIX_") if fixed_C else u["model"]
    spec = {k: u[k] for k in ("source", "split", "seed", "budget")}
    spec.update(model=model_name, kind="FROZEN_INTERVENTION" if fixed_C else "trained_QSR",
                parent_model=u["model"] if fixed_C else None,
                selected_checkpoint_sha256=receipt.get("selected_checkpoint_sha256"))
    if receipt["status"] != "COMPLETE" or critical:
        return dict(spec, status="READOUT_FAILED", failure_reason="CRITICAL_ENGINEERING_FAILURE" if critical else receipt["status"])
    path = c.PRIVATE / ("test_predictions" if role == "test" else "source_val_cfix") / phase / u["split"] / (model_name + "__" + str(u["seed"]) + ".npz")
    side, failure = path.with_suffix(".identity.json"), path.with_suffix(".failure.json")
    identity = {"lock_sha256": c.sha(c.LOCK), "all_source_selection_sha256": c.sha(global_seal),
                "phase_selection_sha256": c.sha(c.PUBLIC / (phase + "_SELECTION_COMPLETE.json")),
                "unit": u, "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"],
                "kind": spec["kind"], "role": role, "fixed_C": fixed_C}
    try:
        c.require(c.sha(c.PRIVATE / "runs" / u["unit_id"] / "selected.pt") == receipt["selected_checkpoint_sha256"],
                  "SELECTED_CHECKPOINT_CHANGED")
        if failure.exists():
            old = c.read(failure)
            c.require(old["identity"] == identity, "FAILED_INFERENCE_IDENTITY_CHANGED")
            return dict(spec, status="READOUT_FAILED", failure_reason=old["error_type"])
        if path.exists():
            old = c.read(side)
            c.require(old["identity"] == identity and old["sha256"] == c.sha(path), "CACHED_PREDICTION_CHANGED")
        else:
            pack = data.load_pack(u["split"], role, phase=phase if role == "test" else None)
            model, _ = train.load_selected(u, lock)
            model = FixedC(model) if fixed_C else model
            queries, dense, _, _ = train.evaluate_model(model, pack, torch.device(lock["device"]))
            del model
            train.save_evaluation(path, queries, dense, pack)
            c.write(side, {"identity": identity, "sha256": c.sha(path)})
        return dict(spec, path=str(path), sha256=c.sha(path), status="COMPLETE", target_support="V1.1")
    except Exception as error:
        c.write(failure, {"identity": identity, "error_type": type(error).__name__,
                         "_private_error": str(error), "_private_traceback": traceback.format_exc()})
        return dict(spec, status="READOUT_FAILED", failure_reason=type(error).__name__)


def source_cfix_table(lock, units, receipts, phase, *, critical=False):
    _require_all_sources(phase)
    source = "MATR" if phase == "P3" else "ISU_ILCC"
    budget = _phase_budget(receipts)
    specs = []
    for u, receipt in zip(units, receipts):
        c.require(u["unit_id"] == receipt["unit_id"], "CFIX_PARENT_ROSTER_CHANGED")
        if u["model"] != "QSR_FULL_" + budget:
            continue
        specs.append(prediction_spec(lock, u, receipt, phase, role="val", fixed_C=True, critical=critical))
        if receipt["status"] == "COMPLETE" and not critical:
            path = c.PRIVATE / "runs" / u["unit_id"] / "source_val.npz"
            c.require(c.sha(path) == receipt["private_artifact_sha256"]["source_val.npz"], "PARENT_SOURCE_VAL_CHANGED")
            specs.append({**{k: u[k] for k in ("source", "split", "model", "seed", "budget")},
                          "path": str(path), "sha256": c.sha(path), "status": "COMPLETE",
                          "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"], "kind": "trained_parent"})
    rows = []
    for spec in specs:
        if spec["status"] == "COMPLETE":
            rows.extend(readout.score_archive(c.load_npz(spec["path"]), spec, source))
    _, _, grouped = readout.aggregate_rows(rows)
    contract = readout.contract_for(source, ("MG1", "MG2") if phase == "P3" else c.SPLITS,
                                   ("QSR_FULL_" + budget, "QSR_FULL_CFIX_" + budget), ())
    overall = readout.overall_rows(grouped, contract)
    for row in overall:
        row.update(role="source_validation", selection_or_gate_input=False,
                   kind="frozen_intervention" if "_CFIX_" in row["model"] else "trained_parent")
    output = c.PUBLIC / phase / "FROZEN_CFIX_SOURCE_VALIDATION.csv"
    private = c.PRIVATE / (phase + "_CFIX_SOURCE_VALIDATION_IDENTITY.json")
    identity = {"lock_sha256": c.sha(c.LOCK), "global_selection_sha256": c.sha(_require_all_sources(phase)),
                "phase_selection_sha256": c.sha(c.PUBLIC / (phase + "_SELECTION_COMPLETE.json")),
                "specs": [{k: s.get(k) for k in ("split", "model", "seed", "sha256", "selected_checkpoint_sha256", "status", "kind")}
                          for s in specs], "new_fits": 0, "gate_input": False}
    if private.exists():
        old = c.read(private)
        c.require(old["identity"] == identity and old["csv_sha256"] == c.sha(output), "CFIX_SOURCE_SUMMARY_CHANGED")
    else:
        readout.csv_write(output, anonymize(overall))
        c.write(private, {"identity": identity, "csv_sha256": c.sha(output)})
    return output


def run_readout(lock, units, receipts, phase, *, audit):
    _require_all_sources(phase)
    seal = seal_phase(receipts, phase)
    budget, critical = _phase_budget(receipts), bool(audit.get("critical_semantic_failure"))
    cfix_path = source_cfix_table(lock, units, receipts, phase, critical=critical)
    specs = references.test_specs("MATR" if phase == "P3" else "ISU_ILCC", budget)
    for u, receipt in zip(units, receipts):
        c.require(u["unit_id"] == receipt["unit_id"], "READOUT_UNIT_ORDER_CHANGED")
        specs.append(prediction_spec(lock, u, receipt, phase, critical=critical))
        if u["model"] == "QSR_FULL_" + budget:
            specs.append(prediction_spec(lock, u, receipt, phase, fixed_C=True, critical=critical))
    c.write(c.PRIVATE / (phase + "_TEST_ARCHIVE_MANIFEST.json"), specs)
    contract = _contract(phase, budget)
    done = readout.run_readout(
        specs, phase=phase, selection_path=seal, output_dir=c.PUBLIC / phase,
        private_dir=c.PRIVATE / "readout" / phase, source=contract["source"], splits=contract["splits"],
        arms=contract["arms"], baseline_models=contract["baselines"],
        execution_flags={"new_neural_units": 12, "CFIX_new_fits": 0,
                         "complete_units": sum(r["status"] == "COMPLETE" for r in receipts),
                         "critical_semantic_failure": critical,
                         "effective_successful_updates": sum(r.get("effective_successful_updates", 0) for r in receipts)},
        scope={"historically_exposed_development": True, "same_V1_1_population": True,
               "all_authorized_source_selections_precede_new_test": True,
               "frozen_reference_same_split_seed_only": True, "B_MATR_Flow_A_context_only": phase == "P3" and budget == "B"})
    digest = c.sha(cfix_path)
    c.require(done["public_sha256"].get(cfix_path.name, digest) == digest, "CFIX_READOUT_BINDING_CHANGED")
    done["public_sha256"][cfix_path.name] = digest
    c.write(c.PUBLIC / phase / "READOUT_COMPLETE.json", done)
    return done


def run_all():
    train.configure_numerics()
    torch.set_num_threads(4)
    lock = prepare()
    _publish("freeze finite query-state observability study")
    ledgers, audits, evidence = {}, {}, {}
    ledgers["P1"] = fit_phase(lock, lock["units"], "P1")
    seal_phase(ledgers["P1"], "P1")
    audits["P1"] = engineering.run_selected_audit(lock, lock["units"], ledgers["P1"], "P1")
    evidence["P1"] = source_validation_groups(lock, ledgers["P1"], "P1")
    p2 = record_gate(lock, "P2", evidence, audits)
    if p2["status"] == "APPROVED":
        ledgers["P2"] = fit_phase(lock, p2["selected_units"], "P2")
        seal_phase(ledgers["P2"], "P2")
        audits["P2"] = engineering.run_selected_audit(lock, p2["selected_units"], ledgers["P2"], "P2")
        evidence["P2"] = source_validation_groups(lock, ledgers["P2"], "P2")
    p3 = record_gate(lock, "P3", evidence, audits)
    if p3["status"] == "APPROVED":
        ledgers["P3"] = fit_phase(lock, p3["selected_units"], "P3")
        seal_phase(ledgers["P3"], "P3")
        audits["P3"] = engineering.run_selected_audit(lock, p3["selected_units"], ledgers["P3"], "P3")
    stage_gates = {"P2": p2, "P3": p3}
    seal_all_sources(lock, ledgers, stage_gates, audits)
    readouts = {}
    for phase, receipts in ledgers.items():
        units = lock["units"] if phase == "P1" else stage_gates[phase]["selected_units"]
        readouts[phase] = run_readout(lock, units, receipts, phase, audit=audits[phase])
        _publish("complete unified " + phase + " QSR readout")
    from .report import generate
    report = generate(lock, ledgers, readouts, stage_gates)
    c.write(c.PUBLIC / "COMPLETE.json", {
        "status": report["status"], "scientific_execution_complete": report["scientific_execution_complete"],
        "lock_sha256": c.sha(c.LOCK), "counts": report["counts"],
        "new_neural_units_started": report["counts"]["started"], "complete": report["counts"]["completed"],
        "failed": report["counts"]["failed_or_limited"], "conditional_not_started": report["counts"]["conditional_not_started"],
        "effective_successful_updates": report["counts"]["effective_successful_updates"],
        "P2_status": "COMPLETE" if "P2" in ledgers else "NOT_TESTED_GATED",
        "P3_status": "COMPLETE" if "P3" in ledgers else "NOT_TESTED_GATED",
        "P2_gate_sha256": c.sha(c.PUBLIC / "P2_GATE.json"), "P3_gate_sha256": c.sha(c.PUBLIC / "P3_GATE.json"),
        "all_source_selections_sha256": c.sha(c.PUBLIC / "ALL_SOURCE_SELECTIONS_COMPLETE.json"),
        "phase_readout_sha256": {phase: c.sha(c.PUBLIC / phase / "READOUT_COMPLETE.json") for phase in readouts},
        "report_sha256": c.sha(c.REPORT / "REPORT_COMPLETE.json"), "new_Ridge_fits": 0, "outer_evaluations": 0,
        "additional_training_started": False})
    _publish("complete finite QSR mechanism research and final decision")
    print("STUDY_COMPLETE", report["counts"]["started"], "P2", p2["status"], "P3", p3["status"], flush=True)
    return report
