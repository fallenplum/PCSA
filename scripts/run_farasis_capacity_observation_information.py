"""V2 observation-product information runner; no I/O or fits on import.

Numerical feature, fit, split, prediction and scoring algorithms are copied from
run_farasis_capacity_information.py unchanged. Only product qualification,
namespace, legacy-plan exclusion and execution provenance differ. The original
192-fit plan NEVER_START; this successor inherits, rather than adds, that cap.

prepare certifies support and freezes artifacts, without fitting. run-next performs
one of twelve predeclared units (15 inner fits + one refit), never opening that
unit's held-out TARGETS. score reads labels only after all frozen grids and an
external publication attestation. This program never invokes Git or raw readers.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import farasis_capacity_information_core as core
from scripts import prepare_farasis_provided_capacity_prefixes as builder

PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/provided_capacity_observation_information_v2"
PUBLIC = ROOT / "results/autonomous_research_20261020/farasis_capacity_observation_information_v2"
PROTOCOL = builder.PUBLIC / "observation_product_v2/INFORMATION_PROTOCOL.md"
LEGACY_CORE_PROTOCOL = builder.PUBLIC / "PROVIDED_CAPACITY_INFORMATION_PROTOCOL.md"
ORIGINAL_PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract/provided_capacity_information"
ORIGINAL_PUBLIC = ROOT / "results/autonomous_research_20261020/farasis_capacity_information"
NAMESPACE = "provided_capacity_observation_information_v2"
CORE_ACCEPTANCE = builder.PUBLIC / "INFORMATION_CORE_ACCEPTANCE.json"
RUNNER_ACCEPTANCE = builder.PUBLIC / "observation_product_v2/INFORMATION_RUNNER_ACCEPTANCE.json"
RAW_NAME = "RAW_rpt_missing_observations.arrow"
FIT_BUDGET = 192
UNIT_FITS = 16


class InformationBlocked(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def identity():
    return dict(namespace=NAMESPACE, runner_sha256=sha(__file__), core_sha256=sha(core.__file__),
                protocol_sha256=sha(PROTOCOL), builder_identity=builder.identity(),
                python=sys.version, dependencies={name: version(name) for name in
                    ("numpy", "scipy", "scikit-learn", "joblib", "pyarrow")})


def artifact_path(directory, name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise InformationBlocked("NONFLAT_ARTIFACT_NAME")
    path = Path(directory) / name
    if path.resolve().parent != Path(directory).resolve():
        raise InformationBlocked("ARTIFACT_OUTSIDE_UNIT")
    return path


def verify_artifacts(directory, artifacts):
    if not isinstance(artifacts, dict) or not artifacts:
        raise InformationBlocked("EMPTY_ARTIFACT_MANIFEST")
    for name, expected in artifacts.items():
        if sha(artifact_path(directory, name)) != expected:
            raise InformationBlocked("ARTIFACT_HASH_CHANGED")


def group_order(groups):
    return sorted(set(groups), key=lambda g: hashlib.sha256((builder.FOLD_SALT + g).encode()).hexdigest())


def acceptance_binding():
    receipts, counts = {}, {}
    runner_acceptance = read_json(RUNNER_ACCEPTANCE)
    if runner_acceptance.get("historical_core_acceptance_sha256") != sha(CORE_ACCEPTANCE):
        raise InformationBlocked("HISTORICAL_CORE_ACCEPTANCE_BINDING_CHANGED")
    for name, path in (("core", CORE_ACCEPTANCE), ("runner", RUNNER_ACCEPTANCE)):
        receipt = read_json(path)
        if not receipt["status"].startswith("PASS") or receipt["tests_failed"] != 0:
            raise InformationBlocked("SYNTHETIC_ACCEPTANCE_NOT_PASSED")
        for relative, expected in receipt["source_sha256"].items():
            source = ROOT / relative
            if not source.resolve().is_relative_to(ROOT.resolve()):
                raise InformationBlocked("SYNTHETIC_ACCEPTANCE_SOURCE_CHANGED")
            if name == "core" and source.resolve() == LEGACY_CORE_PROTOCOL.resolve():
                # Preserve the completed core acceptance as historical evidence.
                # A clarified runner protocol is separately checked by the new
                # runner acceptance; do not rewrite the old test's provenance.
                if runner_acceptance.get("historical_core_protocol_sha256") != expected:
                    raise InformationBlocked("HISTORICAL_CORE_PROTOCOL_BINDING_CHANGED")
            elif sha(source) != expected:
                raise InformationBlocked("SYNTHETIC_ACCEPTANCE_SOURCE_CHANGED")
        attempted = int(receipt["synthetic_sklearn_fit_attempts"])
        completed = int(receipt["synthetic_sklearn_fits_completed"])
        if not 0 <= completed <= attempted <= 16 or receipt["real_training_fits"] != 0:
            raise InformationBlocked("SYNTHETIC_ACCEPTANCE_FIT_ACCOUNTING_INVALID")
        receipts[name] = sha(path)
        counts[name] = dict(attempted=attempted, completed=completed)
    total = sum(v["attempted"] for v in counts.values())
    if total > 16:
        raise InformationBlocked("GLOBAL_SYNTHETIC_FIT_BUDGET_EXCEEDED")
    return dict(receipt_sha256=receipts, synthetic_sklearn_fits=counts,
                historical_core_protocol_sha256=runner_acceptance["historical_core_protocol_sha256"],
                current_runner_protocol_sha256=sha(PROTOCOL),
                stage_total_synthetic_fit_attempts=total,
                stage_total_synthetic_fits_completed=sum(v["completed"] for v in counts.values()),
                runner_mock_fit_calls_per_acceptance_suite=16, runner_actual_sklearn_fits=counts["runner"]["completed"])


def original_plan_guard(*, private=None, public=None):
    """Metadata-only exclusion of the original, permanently stopped fit plan."""
    private = ORIGINAL_PRIVATE if private is None else Path(private)
    public = ORIGINAL_PUBLIC if public is None else Path(public)
    if (private / "LOCK.json").exists() or (public / "INFORMATION_LOCK.json").exists():
        raise InformationBlocked("ORIGINAL_192_FIT_PLAN_MUST_NEVER_START")
    if private.exists() and any(private.glob("*/TRAINING_LEDGER.json")):
        raise InformationBlocked("ORIGINAL_PLAN_TRAINING_LEDGER_PRESENT")
    return dict(original_192_fit_plan="NEVER_START", original_formal_lock_present=False,
                original_training_ledger_count=0, successor_cumulative_actual_fit_attempt_cap=192,
                inherited_allocation_not_additional=True)


def qualification_artifact_paths(prefix_public):
    prefix_public = Path(prefix_public)
    base = builder.PRIVATE.parent
    return {
        "certificate": prefix_public / "observation_product_v2/QUALIFICATION.json",
        "qualification_public_lock": prefix_public / "observation_product_v2/EXECUTION_LOCK.json",
        "old_STOP_certificate": prefix_public / "PRODUCT_CONTRACT_QUALIFICATION.json",
        "old_qualification_public_lock": prefix_public / "PRODUCT_CONTRACT_QUALIFICATION_LOCK.json",
        "first_technical_failure_public": prefix_public / "structural_empty_adjudication/ENGINEERING_FAILURE.json",
        "first_technical_failure_private": base / "structural_empty_adjudication/FAILURE.json",
        "technical_v2_result": prefix_public / "structural_empty_adjudication_v2/ADJUDICATION.json",
        "technical_v2_public_lock": prefix_public / "structural_empty_adjudication_v2/EXECUTION_LOCK.json",
        "technical_v2_private_lock": base / "structural_empty_adjudication_v2/LOCK.json",
        "technical_v2_private_done": base / "structural_empty_adjudication_v2/DONE.json",
        "technical_v2_private_evidence": base / "structural_empty_adjudication_v2/RAW_CELL_EVIDENCE.json",
    }


def qualification_binding(prefix_public, prefix_binding):
    # This verifies an actually completed V2 qualification. It cannot execute
    # qualification or substitute a prepared lock for real technical evidence.
    from scripts import qualify_farasis_capacity_observations as qualifier
    qualifier.verify_public_certificate_binding(Path(prefix_public))
    paths = qualification_artifact_paths(prefix_public)
    certificate = read_json(paths["certificate"])
    expected = dict(source_lock_sha=prefix_binding["public_lock_sha256"],
                    source_private_lock_sha=prefix_binding["private_lock_sha256"],
                    source_completion_sha=prefix_binding["completion_sha256"])
    if any(certificate.get(key) != value for key, value in expected.items()):
        raise InformationBlocked("QUALIFICATION_SOURCE_BINDING_CHANGED")
    if certificate.get("unit_targets_sha256") != {
            key: values["artifacts"]["TARGETS.json"] for key, values in prefix_binding["units"].items()}:
        raise InformationBlocked("QUALIFICATION_TARGET_HASH_MAP_CHANGED")
    if certificate.get("unit_done_sha256") != {
            key: values["done_sha256"] for key, values in prefix_binding["units"].items()}:
        raise InformationBlocked("QUALIFICATION_DONE_HASH_MAP_CHANGED")
    if (certificate.get("namespace") != qualifier.NAMESPACE
        or certificate.get("identity") != qualifier.identity()
        or certificate.get("original_192_fit_plan") != "NEVER_START"
        or certificate.get("successor_cumulative_actual_fit_attempt_cap") != 192
        or certificate.get("training_matrix_generated") is not False):
        raise InformationBlocked("V2_QUALIFICATION_SCOPE_NOT_CONFIRMED")
    proofs = certificate.get("structural_proofs")
    if not isinstance(proofs, list) or len(proofs) != 1:
        raise InformationBlocked("ACTUAL_TECHNICAL_V2_PROOF_REQUIRED")
    p = proofs[0]
    hashes = dict(
        certificate=sha(paths["certificate"]),
        qualification_public_lock=sha(paths["qualification_public_lock"]),
        old_STOP_certificate=certificate["old_STOP_certificate_sha"],
        old_qualification_public_lock=certificate["old_qualification_public_lock_sha"],
        first_technical_failure_public=p["first_technical_failure_public_sha"],
        first_technical_failure_private=p["first_technical_failure_private_sha"],
        technical_v2_result=p["adjudication_result_sha256"],
        technical_v2_public_lock=p["adjudication_public_lock_sha"],
        technical_v2_private_lock=p["adjudication_private_lock_sha"],
        technical_v2_private_done=p["adjudication_private_done_sha"],
        technical_v2_private_evidence=p["adjudication_private_evidence_sha"])
    binding = dict(namespace=qualifier.NAMESPACE, qualifier_identity=qualifier.identity(),
                   artifact_sha256=hashes,
                   independent_qualification_role_previously_read_saved_target_products=True,
                   information_prepare_decodes_TARGETS=False,
                   original_STOP_and_first_FAILED_preserved=True,
                   actual_technical_v2_EMPTY_required=True)
    verify_frozen_qualification(binding, prefix_public)
    return binding


def verify_frozen_qualification(binding, prefix_public):
    # Only byte identity of completed evidence is rechecked during each unit.
    # No TARGETS values, workbook, Arrow columns or cell evidence JSON decoded.
    from scripts import qualify_farasis_capacity_observations as qualifier
    if binding.get("namespace") != qualifier.NAMESPACE or binding.get("qualifier_identity") != qualifier.identity():
        raise InformationBlocked("FROZEN_V2_QUALIFICATION_IDENTITY_CHANGED")
    paths = qualification_artifact_paths(prefix_public)
    if set(binding.get("artifact_sha256", {})) != set(paths):
        raise InformationBlocked("COMPLETE_V2_QUALIFICATION_PROOF_BINDING_REQUIRED")
    if any(sha(path) != binding["artifact_sha256"][key] for key, path in paths.items()):
        raise InformationBlocked("FROZEN_QUALIFICATION_IDENTITY_CHANGED")


@contextmanager
def exclusive(private, action):
    """Crash leaves a claim; neither a stale claim nor HALT is retried."""
    private = Path(private)
    private.mkdir(parents=True, exist_ok=True)
    if (private / "HALT.json").exists():
        raise InformationBlocked("PREVIOUS_FAILURE_NO_AUTOMATIC_RETRY")
    claim = private / "EXECUTION_CLAIM.json"
    try:
        with claim.open("x", encoding="utf-8") as handle:
            json.dump(dict(pid=os.getpid(), action=action), handle)
    except FileExistsError as error:
        raise InformationBlocked("EXISTING_EXECUTION_CLAIM_NO_RETRY") from error
    try:
        yield
    except BaseException as error:
        write_json(private / "EXECUTION_FAILURE.json", dict(action=action,
                   error_class=type(error).__name__, error_message=str(error),
                   traceback=traceback.format_exc(), automatic_retry=False))
        write_json(private / "HALT.json", dict(action=action, error_class=type(error).__name__,
                   reason=str(error) if isinstance(error, InformationBlocked) else "SEE_PRIVATE_FAILURE_LEDGER",
                   automatic_retry=False))
        raise
    else:
        claim.unlink()


class PrefixStore:
    """Inputs and labels have distinct readers; labels require a unit whitelist."""
    def __init__(self, directory, units):
        self.directory = Path(directory)
        self.units = {u["unit"]: u for u in units}

    def inputs(self, unit):
        if unit not in self.units:
            raise InformationBlocked("UNREGISTERED_INPUT_UNIT")
        return read_json(self.directory / unit / "INPUT.json")

    def raw(self, unit):
        # Only the numeric candidate cache is opened; never audit_sensor_prefix.
        import pyarrow as pa
        if unit not in self.units:
            raise InformationBlocked("UNREGISTERED_RAW_UNIT")
        path = self.directory / unit / RAW_NAME
        with pa.memory_map(str(path), "r") as handle:
            table = pa.ipc.open_file(handle).read_all()
            return {name: table.column(name).to_numpy(zero_copy_only=False)
                    for name in table.schema.names}

    def targets(self, unit, *, allowed):
        if unit not in self.units or unit not in allowed:
            raise InformationBlocked("TARGET_NOT_IN_EXPLICIT_FITTING_OR_SCORING_SCOPE")
        return read_json(self.directory / unit / "TARGETS.json")

    def support_certificate(self, unit):
        """Prepare uses already hash-bound builder counters, not TARGETS decoding."""
        done = read_json(self.directory / unit / "DONE.json")
        result = dict(valid_points=int(done["valid_future_records"]),
                    distinct_future_times=int(done["valid_future_distinct_times"]),
                    available_history_count=int(done["valid_available_history_count"]))
        if min(result.values()) < 0 or result["distinct_future_times"] > result["valid_points"]:
            raise InformationBlocked("INVALID_BOUND_SUPPORT_COUNTER")
        return result


def verify_prefix_stage(prefix_private, prefix_public):
    prefix_private, prefix_public = Path(prefix_private), Path(prefix_public)
    private_lock = read_json(prefix_private / "LOCK.json")
    public_lock = read_json(prefix_public / "PROVIDED_CAPACITY_PREFIX_LOCK.json")
    if sha(prefix_private / "LOCK.json") != public_lock["private_lock_sha256"]:
        raise InformationBlocked("PREFIX_PRIVATE_LOCK_HASH_CHANGED")
    if private_lock["identity"] != builder.identity() or public_lock["identity"] != builder.identity():
        raise InformationBlocked("PREFIX_IDENTITY_CHANGED")
    builder.check_helpers()
    units = private_lock["units"]
    if len(units) != 32 or len({u["unit"] for u in units}) != 32:
        raise InformationBlocked("FIXED_32_SOURCE_UNITS_REQUIRED")
    if {u["unit"] for u in units} != {f"F{i:02}" for i in range(1, 33)}:
        raise InformationBlocked("FIXED_UNIT_NAMES_CHANGED")
    ordered_groups = group_order(u["record"]["mapping"]["group"] for u in units)
    if len(ordered_groups) != 18:
        raise InformationBlocked("FIXED_18_GROUP_COHORT_REQUIRED")
    expected_folds = {g: i % 4 for i, g in enumerate(ordered_groups)}
    hashes = {}
    for unit in units:
        mapping = unit["record"]["mapping"]
        if mapping["audit_role"] != "source" or unit["fold"] != expected_folds[mapping["group"]]:
            raise InformationBlocked("SOURCE_ONLY_OR_FIXED_FOLD_CONTRACT_CHANGED")
        builder.assert_selected(unit)
        directory = prefix_private / unit["unit"]
        done = read_json(directory / "DONE.json")
        if done["unit"] != unit["unit"] or done["fold"] != unit["fold"]:
            raise InformationBlocked("PREFIX_DONE_UNIT_MISMATCH")
        verify_artifacts(directory, done["artifacts"])
        required = {"INPUT.json", "TARGETS.json", "PROVENANCE.json"}
        if not required.issubset(done["artifacts"]):
            raise InformationBlocked("MISSING_PREFIX_CONTRACT_ARTIFACT")
        provenance = read_json(directory / "PROVENANCE.json")
        if provenance["unit"] != unit or provenance["identity"] != private_lock["identity"]:
            raise InformationBlocked("PREFIX_PROVENANCE_CHANGED")
        expected = builder.public_receipt(done, directory)
        if read_json(prefix_public / "provided_capacity_prefix_units" / (unit["unit"] + ".json")) != expected:
            raise InformationBlocked("PREFIX_PUBLIC_RECEIPT_CHANGED")
        hashes[unit["unit"]] = dict(done_sha256=sha(directory / "DONE.json"), artifacts=done["artifacts"])
    completion = read_json(prefix_public / "PROVIDED_CAPACITY_PREFIX_COMPLETION.json")
    if completion["units_finished"] != 32 or not completion["support_gate_pass"]:
        raise InformationBlocked("PREFIX_STAGE_INCOMPLETE_OR_SUPPORT_FAILED")
    return units, dict(private_lock_sha256=sha(prefix_private / "LOCK.json"),
                       public_lock_sha256=sha(prefix_public / "PROVIDED_CAPACITY_PREFIX_LOCK.json"),
                       completion_sha256=sha(prefix_public / "PROVIDED_CAPACITY_PREFIX_COMPLETION.json"), units=hashes)


def prepare(*, private=PRIVATE, public=PUBLIC, prefix_private=builder.PRIVATE, prefix_public=builder.PUBLIC):
    private, public = Path(private), Path(public)
    with exclusive(private, "prepare"):
        original_guard = original_plan_guard()
        if (private / "LOCK.json").exists() or (public / "INFORMATION_LOCK.json").exists():
            raise InformationBlocked("INFORMATION_LOCK_ALREADY_EXISTS")
        units, prefix_binding = verify_prefix_stage(prefix_private, prefix_public)
        qualification = qualification_binding(prefix_public, prefix_binding)
        acceptance = acceptance_binding()
        store = PrefixStore(prefix_private, units)
        records, predictable, support, feature_names = {}, [], {}, {}
        for unit in units:
            key = unit["unit"]
            record = store.inputs(key)
            records[key] = record
            support[key] = store.support_certificate(key)
            if not record["constructible"]:
                continue
            try:
                history, _, _ = core.capacity_history(record)
            except ValueError as error:
                if str(error) == "NO_VALID_OBSERVED_CAPACITY":
                    continue
                raise
            if len(history) != support[key]["available_history_count"]:
                raise InformationBlocked("BOUND_HISTORY_SUPPORT_COUNTER_MISMATCH")
            raw = store.raw(key)
            for arm in core.ARMS:
                names, x = core.prefix_features(record, None if arm == "H" else raw, arm)
                if not np.isfinite(x).all():
                    raise InformationBlocked("NONFINITE_PREFIX_FEATURE")
                if arm in feature_names and list(names) != feature_names[arm]:
                    raise InformationBlocked("FEATURE_SCHEMA_CHANGED_WITHIN_COHORT")
                feature_names[arm] = list(names)
            predictable.append(key)
        metadata = {u["unit"]: dict(group=u["record"]["mapping"]["group"], fold=u["fold"],
                                   cell_type=u["record"]["mapping"]["cell_type"]) for u in units}
        eligible = [key for key in predictable if support[key]["distinct_future_times"] >= 2]
        counts = {str(f): sum(metadata[k]["fold"] == f for k in eligible) for f in range(4)}
        groups = {metadata[k]["group"] for k in eligible}
        gate = dict(fixed_source_cells=32, predictable_cells=len(predictable),
                    cells_with_two_distinct_future_times=len(eligible), eligible_groups=len(groups),
                    eligible_cells_by_fixed_fold=counts, required_cells=24, required_groups=12)
        if len(eligible) < 24 or len(groups) < 12 or not all(counts.values()):
            write_json(public / "SUPPORT_GATE.json", dict(**gate, passed=False, fits=0))
            raise InformationBlocked("INSUFFICIENT_LOCKED_INFORMATION_SUPPORT")
        tasks = []
        for fold in range(4):
            training = [k for k in predictable if metadata[k]["fold"] != fold]
            heldout = [k for k in predictable if metadata[k]["fold"] == fold]
            # Rank the full original fitting-side groups before considering
            # constructibility/target support. Missing groups never renumber peers.
            ordered = group_order(m["group"] for m in metadata.values() if m["fold"] != fold)
            inner = {group: rank % 3 for rank, group in enumerate(ordered)}
            for part in range(3):
                for is_validation in (False, True):
                    side = [k for k in training if (inner[metadata[k]["group"]] == part) == is_validation]
                    if not any(support[k]["valid_points"] for k in side):
                        raise InformationBlocked("EMPTY_INTERNAL_FITTING_OR_VALIDATION_SUPPORT")
            for arm in core.ARMS:
                tasks.append(dict(unit=f"{arm}_F{fold}", arm=arm, fold=fold, training=training,
                                  heldout=heldout, inner_group_folds=inner, expected_fits=UNIT_FITS))
        direct = {key: core.direct_grids(records[key]) for key in predictable}
        np.savez_compressed(private / "DIRECT_GRIDS.npz", units=np.array(predictable, dtype="U3"),
                            grid=core.GRID, HOLD=np.stack([direct[k]["HOLD"] for k in predictable]),
                            OLS=np.stack([direct[k]["OLS"] for k in predictable]))
        lock = dict(identity=identity(), prefix_binding=prefix_binding, metadata=metadata,
                    namespace=NAMESPACE, original_plan_guard=original_guard,
                    qualification_binding=qualification, acceptance_binding=acceptance,
                    predictable=predictable, support_certificates=support, support_gate=gate,
                    feature_names=feature_names, tasks=tasks, candidates=list(map(list, core.CANDIDATES)),
                    grid=core.GRID.tolist(), fit_budget=FIT_BUDGET, expected_fits_per_unit=UNIT_FITS,
                    direct_grids_sha256=sha(private / "DIRECT_GRIDS.npz"),
                    synthetic_sklearn_fits_used=acceptance["stage_total_synthetic_fit_attempts"],
                    prepare_fits=0, outer_cells=0, sealed_cells=0)
        write_json(private / "LOCK.json", lock)
        public_lock = dict(identity=lock["identity"], namespace=NAMESPACE,
            original_plan_guard=original_guard, private_lock_sha256=sha(private / "LOCK.json"),
            prefix_private_lock_sha256=prefix_binding["private_lock_sha256"],
            prefix_public_lock_sha256=prefix_binding["public_lock_sha256"], support_gate=gate,
            qualification_binding=qualification, acceptance_binding=acceptance,
            feature_names=feature_names, candidates=lock["candidates"], grid_days=lock["grid"],
            tasks=[{k: task[k] for k in ("unit", "arm", "fold", "expected_fits")} for task in tasks],
            units=12, fit_budget=FIT_BUDGET, direct_grids_sha256=lock["direct_grids_sha256"],
            prepare_fits=0, synthetic_sklearn_fits_used=acceptance["stage_total_synthetic_fit_attempts"],
            target_support_is_prepare_only_not_a_feature=True,
            heldout_targets_forbidden_during_unit=True, original_192_fit_plan="NEVER_START",
            successor_cumulative_actual_fit_attempt_cap=192, all_source_labels_may_train_other_folds=True,
            independent_outer=False, root_publication_required=True)
        write_json(public / "SUPPORT_GATE.json", dict(**gate, passed=True, fits=0))
        write_json(public / "INFORMATION_LOCK.json", public_lock)
        return public_lock


def load_locked(private, public, prefix_private, prefix_public):
    original_guard = original_plan_guard()
    lock = read_json(Path(private) / "LOCK.json")
    public_lock = read_json(Path(public) / "INFORMATION_LOCK.json")
    if lock["identity"] != identity() or public_lock["identity"] != lock["identity"]:
        raise InformationBlocked("RUNNER_CORE_PROTOCOL_OR_ENVIRONMENT_CHANGED")
    if sha(Path(private) / "LOCK.json") != public_lock["private_lock_sha256"]:
        raise InformationBlocked("INFORMATION_LOCK_CHANGED")
    if lock.get("namespace") != NAMESPACE or lock.get("original_plan_guard") != original_guard:
        raise InformationBlocked("ORIGINAL_PLAN_EXCLUSION_OR_NAMESPACE_CHANGED")
    units, binding = verify_prefix_stage(prefix_private, prefix_public)
    if binding != lock["prefix_binding"]:
        raise InformationBlocked("BOUND_PREFIX_STAGE_CHANGED")
    verify_frozen_qualification(lock["qualification_binding"], prefix_public)
    if acceptance_binding() != lock["acceptance_binding"]:
        raise InformationBlocked("BOUND_SYNTHETIC_ACCEPTANCE_CHANGED")
    if sha(Path(private) / "DIRECT_GRIDS.npz") != lock["direct_grids_sha256"]:
        raise InformationBlocked("DIRECT_GRID_ARTIFACT_CHANGED")
    if len(lock["tasks"]) != 12 or sum(t["expected_fits"] for t in lock["tasks"]) != FIT_BUDGET:
        raise InformationBlocked("FIT_BUDGET_CHANGED")
    return lock, PrefixStore(prefix_private, units)


def features_for(store, lock, arm, keys):
    out = {}
    for key in keys:
        record = store.inputs(key)
        names, x = core.prefix_features(record, None if arm == "H" else store.raw(key), arm)
        if list(names) != lock["feature_names"][arm]:
            raise InformationBlocked("FROZEN_FEATURE_SCHEMA_CHANGED")
        q, _, _ = core.capacity_history(record)
        # Metadata is kept outside x and is only for splitting and weights.
        out[key] = dict(unit=key, group=lock["metadata"][key]["group"], x=x, anchor=float(q[-1]))
    return out


def fitting_cells(store, features, keys, allowed):
    if not set(keys).issubset(set(allowed)):
        raise InformationBlocked("FITTING_SCOPE_INCLUDES_HELDOUT")
    out = []
    for key in keys:
        h, q = core.valid_targets(store.targets(key, allowed=allowed))
        out.append(dict(**features[key], h=h, q=q))
    return out


def save_and_replay(bundle, cells, directory, tag):
    import joblib
    directory = Path(directory)
    keys = [c["unit"] for c in cells]
    grids = np.stack([core.predict_grid(bundle, c["x"], c["anchor"]) for c in cells])
    if grids.shape != (len(keys), 366) or not np.isfinite(grids).all():
        raise InformationBlocked("NONFINITE_OR_WRONG_PREDICTION_GRID")
    joblib.dump(bundle, directory / (tag + ".joblib"))
    np.savez_compressed(directory / (tag + "_GRIDS.npz"), units=np.array(keys, dtype="U3"),
                        grid=core.GRID, predictions=grids)
    restored = joblib.load(directory / (tag + ".joblib"))
    replay = np.stack([core.predict_grid(restored, c["x"], c["anchor"]) for c in cells])
    if not np.array_equal(grids, replay):
        raise InformationBlocked("JOBLIB_RESTORED_GRID_REPLAY_MISMATCH")
    return grids, dict(tag=tag, cells=len(keys), exact_replay=True, maximum_absolute_difference=0.0)


def public_unit_receipt(done, directory):
    return {key: done[key] for key in ("unit", "arm", "fold", "selected_candidate", "completed_fits",
            "attempted_fits", "inner_fits", "final_refits", "heldout_cells", "inner_selection_mae",
            "joblib_models", "replay_models")} | dict(
            status="COMPLETE", private_done_sha256=sha(Path(directory) / "DONE.json"),
            artifact_sha256=done["artifacts"], heldout_targets_read=0, grid_days=366,
            neural_training=0, optimizer_updates=0, automatic_retries=0,
            all_source_labels_may_train_other_folds=True, root_publish_required_before_next_unit=True)


def verify_completed(task, private, public):
    directory = Path(private) / task["unit"]
    done_path = directory / "DONE.json"
    if not done_path.exists():
        return None
    done = read_json(done_path)
    if any(done[k] != task[k] for k in ("unit", "arm", "fold")):
        raise InformationBlocked("COMPLETE_UNIT_IDENTITY_MISMATCH")
    if done["private_lock_sha256"] != sha(Path(private) / "LOCK.json") or done["identity"] != identity():
        raise InformationBlocked("COMPLETE_UNIT_EXECUTION_BINDING_CHANGED")
    if any(done[k] != UNIT_FITS for k in ("completed_fits", "attempted_fits", "joblib_models", "replay_models")):
        raise InformationBlocked("COMPLETE_UNIT_FIT_COUNT_MISMATCH")
    if done["inner_fits"] != 15 or done["final_refits"] != 1 or done["heldout_cells"] != len(task["heldout"]):
        raise InformationBlocked("COMPLETE_UNIT_SUPPORT_OR_BUDGET_CHANGED")
    tags = [f"INNER_{candidate[0]}_S{part}" for candidate in core.CANDIDATES for part in range(3)] + ["FINAL"]
    required = {tag + suffix for tag in tags for suffix in (".joblib", "_GRIDS.npz")}
    required.update(("SCALERS.npz", "REPLAY.json", "TRAINING_LEDGER.json", "INTERNAL_SELECTION.json"))
    if set(done["artifacts"]) != required:
        raise InformationBlocked("COMPLETE_UNIT_MODEL_OR_LEDGER_MANIFEST_INCOMPLETE")
    verify_artifacts(directory, done["artifacts"])
    ledger = read_json(directory / "TRAINING_LEDGER.json")
    if (ledger["attempted_fits"] != UNIT_FITS or ledger["completed_fits"] != UNIT_FITS
        or [item["tag"] for item in ledger["records"]] != tags
        or any(item["status"] != "FITTED" for item in ledger["records"])):
        raise InformationBlocked("COMPLETE_UNIT_TRAINING_LEDGER_INVALID")
    replay = read_json(directory / "REPLAY.json")
    if (not replay["all_exact"] or replay["model_restorations"] != UNIT_FITS
        or [item["tag"] for item in replay["models"]] != tags
        or any(not item["exact_replay"] for item in replay["models"])):
        raise InformationBlocked("COMPLETE_UNIT_REPLAY_LEDGER_INVALID")
    with np.load(directory / "FINAL_GRIDS.npz", allow_pickle=False) as pack:
        if (pack["units"].tolist() != task["heldout"] or not np.array_equal(pack["grid"], core.GRID)
            or pack["predictions"].shape != (len(task["heldout"]), 366)
            or not np.isfinite(pack["predictions"]).all()):
            raise InformationBlocked("COMPLETE_UNIT_HELDOUT_GRID_INVALID")
    receipt = public_unit_receipt(done, directory)
    if read_json(Path(public) / "units" / (task["unit"] + ".json")) != receipt:
        raise InformationBlocked("COMPLETE_PUBLIC_RECEIPT_CHANGED_OR_MISSING")
    return receipt


def prediction_barrier(lock, private, public):
    receipts = {}
    for task in lock["tasks"]:
        receipt = verify_completed(task, private, public)
        if receipt is None:
            raise InformationBlocked("ALL_12_PREDICTION_UNITS_REQUIRED")
        receipts[task["unit"]] = sha(Path(public) / "units" / (task["unit"] + ".json"))
    value = dict(status="FROZEN_PREDICTIONS_AWAITING_ROOT_PUBLICATION", units=12,
        completed_fits=FIT_BUDGET, public_lock_sha256=sha(Path(public) / "INFORMATION_LOCK.json"),
        private_lock_sha256=sha(Path(private) / "LOCK.json"), public_receipt_sha256=receipts,
        direct_grids_sha256=sha(Path(private) / "DIRECT_GRIDS.npz"),
        all_grids_frozen_before_global_scoring=True, global_oof_score_calls=0,
        all_source_labels_may_train_other_folds=True, independent_outer=False)
    path = Path(public) / "PREDICTION_BARRIER.json"
    if path.exists():
        if read_json(path) != value:
            raise InformationBlocked("PREDICTION_BARRIER_CHANGED")
    else:
        write_json(path, value)
    return value


def run_next(*, private=PRIVATE, public=PUBLIC, prefix_private=builder.PRIVATE, prefix_public=builder.PUBLIC):
    private, public = Path(private), Path(public)
    with exclusive(private, "run-next"):
        lock, store = load_locked(private, public, prefix_private, prefix_public)
        skipped = []
        task = None
        # Every prior successful unit is hash-verified; no successful fit is rerun.
        for candidate in lock["tasks"]:
            if verify_completed(candidate, private, public) is not None:
                skipped.append(candidate["unit"])
            elif task is None:
                task = candidate
        if task is None:
            return prediction_barrier(lock, private, public)
        directory = private / task["unit"]
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "CLAIM.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(unit=task["unit"], identity=lock["identity"]), handle)
        allowed = frozenset(task["training"])
        if allowed.intersection(task["heldout"]):
            raise InformationBlocked("TRAIN_HELDOUT_UNIT_OVERLAP")
        features = features_for(store, lock, task["arm"], task["training"] + task["heldout"])
        cells = fitting_cells(store, features, task["training"], allowed)
        ledger = dict(unit=task["unit"], expected_fits=UNIT_FITS, attempted_fits=0,
                      completed_fits=0, records=[], heldout_targets_read=0,
                      synthetic=False, all_source_labels_may_train_other_folds=True)
        write_json(directory / "TRAINING_LEDGER.json", ledger)
        replay_records, scalers, selections = [], {}, []

        def do_fit(fitting, scoring, candidate, tag):
            ledger["attempted_fits"] += 1
            if ledger["attempted_fits"] > UNIT_FITS:
                raise InformationBlocked("UNIT_FIT_BUDGET_EXCEEDED")
            item = dict(tag=tag, candidate=candidate[0], fitting_cells=sum(bool(len(c["h"])) for c in fitting),
                        fitting_groups=len({c["group"] for c in fitting if len(c["h"])}), status="ATTEMPTED")
            ledger["records"].append(item)
            write_json(directory / "TRAINING_LEDGER.json", ledger)
            bundle = core.fit(fitting, candidate)
            ledger["completed_fits"] += 1
            item["status"] = "FITTED"
            write_json(directory / "TRAINING_LEDGER.json", ledger)
            grids, replay = save_and_replay(bundle, scoring, directory, tag)
            replay_records.append(replay)
            scalers[tag + "_mean"], scalers[tag + "_scale"] = bundle["mean"], bundle["scale"]
            return bundle, grids

        try:
            for candidate in core.CANDIDATES:
                rows = []
                for part in range(3):
                    fitting = [c for c in cells if task["inner_group_folds"][c["group"]] != part]
                    validation = [c for c in cells if task["inner_group_folds"][c["group"]] == part]
                    _, grids = do_fit(fitting, validation, candidate, f"INNER_{candidate[0]}_S{part}")
                    for cell, grid in zip(validation, grids):
                        target = store.targets(cell["unit"], allowed=allowed)
                        rows.append(core.score_grid(grid, target, cell["group"], cell["unit"]))
                mae = core.group_metric(rows, "mae")
                if mae is None or not np.isfinite(mae):
                    raise InformationBlocked("NONFINITE_INTERNAL_SELECTION_METRIC")
                selections.append(dict(candidate=candidate[0], mae=mae, per_cell_metrics=rows))
            # Python min returns the first candidate on exact ties: registered order.
            index = min(range(len(selections)), key=lambda i: selections[i]["mae"])
            selected = core.CANDIDATES[index]
            heldout = [features[k] for k in task["heldout"]]  # no h, q, future count or targets
            _, _ = do_fit(cells, heldout, selected, "FINAL")
            np.savez_compressed(directory / "SCALERS.npz", **scalers)
            write_json(directory / "INTERNAL_SELECTION.json", dict(candidate_order=[c[0] for c in core.CANDIDATES],
                selection_metric="original_group_equal_weight_MAE_after_cell_mean", selected=selected[0],
                inner_group_folds=task["inner_group_folds"], selections=selections,
                tie_rule="first_registered_candidate", heldout_targets_read=0))
            write_json(directory / "REPLAY.json", dict(models=replay_records, all_exact=True,
                       model_restorations=len(replay_records), forward_only_no_fits=True))
            if ledger["attempted_fits"] != UNIT_FITS or ledger["completed_fits"] != UNIT_FITS:
                raise InformationBlocked("UNIT_DID_NOT_COMPLETE_EXACTLY_16_FITS")
            artifacts = {p.name: sha(p) for p in directory.iterdir() if p.is_file() and p.name != "CLAIM.json"}
            done = dict(unit=task["unit"], arm=task["arm"], fold=task["fold"], selected_candidate=selected[0],
                identity=lock["identity"], private_lock_sha256=sha(private / "LOCK.json"),
                inner_selection_mae=[dict(candidate=s["candidate"], mae=s["mae"]) for s in selections],
                completed_fits=16, attempted_fits=16, inner_fits=15, final_refits=1,
                joblib_models=16, replay_models=16, heldout_cells=len(heldout), artifacts=artifacts)
            write_json(directory / "DONE.json", done)
            receipt = public_unit_receipt(done, directory)
            write_json(public / "units" / (task["unit"] + ".json"), receipt)
        except BaseException as error:
            write_json(directory / "FAILURE.json", dict(unit=task["unit"], error_class=type(error).__name__,
                error_message=str(error), attempted_fits=ledger["attempted_fits"],
                completed_fits=ledger["completed_fits"], automatic_retry=False))
            raise
        return dict(**receipt, completed_units_skipped_after_hash_verification=skipped)


def verify_publication(lock, private, public, publication_receipt):
    if not (Path(public) / "PREDICTION_BARRIER.json").is_file():
        raise InformationBlocked("PREDICTION_BARRIER_MUST_ALREADY_BE_FROZEN_AND_PUBLISHED")
    barrier = prediction_barrier(lock, private, public)
    receipt = read_json(publication_receipt)
    if receipt.get("status") != "PUBLISHED" or not re.fullmatch(r"[0-9a-f]{40}", receipt.get("published_commit", "")):
        raise InformationBlocked("EXPLICIT_ROOT_PUBLICATION_ATTESTATION_REQUIRED")
    if receipt.get("prediction_barrier_sha256") != sha(Path(public) / "PREDICTION_BARRIER.json"):
        raise InformationBlocked("PUBLISHED_BARRIER_HASH_MISMATCH")
    if receipt.get("public_lock_sha256") != barrier["public_lock_sha256"]:
        raise InformationBlocked("PUBLISHED_LOCK_HASH_MISMATCH")
    # Git/remote verification belongs to the root publisher, not this data runner.
    return {key: receipt[key] for key in ("status", "published_commit", "prediction_barrier_sha256", "public_lock_sha256")}


def score(*, publication_receipt, private=PRIVATE, public=PUBLIC,
          prefix_private=builder.PRIVATE, prefix_public=builder.PUBLIC):
    private, public = Path(private), Path(public)
    with exclusive(private, "score"):
        if (private / "SCORE_CLAIM.json").exists():
            raise InformationBlocked("SCORING_ALREADY_ATTEMPTED_NO_RETRY")
        lock, store = load_locked(private, public, prefix_private, prefix_public)
        publication = verify_publication(lock, private, public, publication_receipt)
        with (private / "SCORE_CLAIM.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(publication=publication, fits=0), handle)
        predictions = {name: {} for name in ("HOLD", "OLS", *core.ARMS)}
        with np.load(private / "DIRECT_GRIDS.npz", allow_pickle=False) as pack:
            if not np.array_equal(pack["grid"], core.GRID):
                raise InformationBlocked("DIRECT_QUERY_GRID_CHANGED")
            for i, key in enumerate(pack["units"].tolist()):
                for name in ("HOLD", "OLS"):
                    predictions[name][key] = pack[name][i].copy()
        for task in lock["tasks"]:
            with np.load(private / task["unit"] / "FINAL_GRIDS.npz", allow_pickle=False) as pack:
                if not np.array_equal(pack["grid"], core.GRID) or pack["units"].tolist() != task["heldout"]:
                    raise InformationBlocked("FROZEN_HELDOUT_GRID_COHORT_CHANGED")
                for key, grid in zip(pack["units"].tolist(), pack["predictions"]):
                    if key in predictions[task["arm"]]:
                        raise InformationBlocked("DUPLICATE_OOF_PREDICTION")
                    predictions[task["arm"]][key] = grid.copy()
        if any(set(values) != set(lock["predictable"]) for values in predictions.values()):
            raise InformationBlocked("OOF_MODEL_COHORTS_DIFFER")
        # First global scoring decode: each source label may already have legally
        # trained other folds. No scorer calls an estimator or changes predictions.
        allowed = frozenset(lock["predictable"])
        targets = {key: store.targets(key, allowed=allowed) for key in lock["predictable"]}
        windows = ("full", "near", "middle", "far")
        rows, summary = {}, {}
        group_alias = {g: f"GROUP_{i+1:02}" for i, g in enumerate(group_order(m["group"] for m in lock["metadata"].values()))}
        for name, values in predictions.items():
            rows[name], summary[name] = {}, {}
            for window in windows:
                scored = []
                for key in lock["predictable"]:
                    m = lock["metadata"][key]
                    row = core.score_grid(values[key], targets[key], m["group"], key, window)
                    row.update(fold=m["fold"], cell_type=m["cell_type"])
                    scored.append(row)
                rows[name][window] = scored
                shape_rows = [r for r in scored if r.get("shape_support")]
                shape_level = core.group_metric(shape_rows, "level_mse")
                shape_residual = core.group_metric(shape_rows, "residual_mse")
                identity_errors = [abs(r["mse"] - r["level_mse"] - r["residual_mse"]) for r in shape_rows]
                if any(error > 1e-12 * max(1, r["mse"]) for error, r in zip(identity_errors, shape_rows)):
                    raise InformationBlocked("LEVEL_RESIDUAL_MSE_IDENTITY_FAILED")
                summary[name][window] = dict(overall=core.aggregate(scored),
                    by_fold={str(f): core.aggregate([r for r in scored if r["fold"] == f]) for f in range(4)},
                    by_type={t: core.aggregate([r for r in scored if r["cell_type"] == t]) for t in sorted({r["cell_type"] for r in scored})},
                    by_group={group_alias[g]: core.aggregate([r for r in scored if r["group"] == g]) for g in group_alias},
                    shape_support_cells=len(shape_rows),
                    shape_decomposition=dict(cells=len(shape_rows), groups=len({r["group"] for r in shape_rows}),
                        level_mse=shape_level, residual_mse=shape_residual,
                        total_mse=shape_level + shape_residual if shape_rows else None,
                        maximum_identity_error=max(identity_errors) if identity_errors else None,
                        centering_scope="each_cell_within_this_window",
                        full_curve_bias_not_reused=True,
                        window_decompositions_are_not_additive=True,
                        restricted_to_two_distinct_future_measurement_times=True))
        comparisons = (("HOLD", "H"), ("OLS", "H"), ("H", "IT"), ("H", "ITV"), ("IT", "ITV"))
        paired = {f"{proposal}_VS_{control}": {w: core.paired_group_interval(rows[control][w], rows[proposal][w])
                  for w in windows} for control, proposal in comparisons}
        full = {name: summary[name]["full"]["overall"]["mae"] for name in predictions}
        strongest = min(full[name] for name in ("HOLD", "OLS", "H", "IT"))
        fold_mae = lambda name, f: summary[name]["full"]["by_fold"][str(f)]["mae"]
        fold_checks = {name: sum(fold_mae("ITV", f) < fold_mae(name, f) for f in range(4)) for name in ("H", "IT")}
        interval = paired["ITV_VS_IT"]["full"]
        near = summary["ITV"]["near"]["overall"]
        near_it = summary["IT"]["near"]["overall"]
        near_supported = near["cells"] >= 24 and near["groups"] >= 12
        gates = dict(relative_gain_vs_strongest_control=(strongest - full["ITV"]) / strongest if strongest > 0 else None,
            overall_gain_pass=full["ITV"] <= strongest * .98 and strongest > 0,
            favorable_folds=fold_checks, favorable_folds_pass=all(v >= 3 for v in fold_checks.values()),
            improved_fraction_vs_IT=interval.get("improved_fraction"),
            cell_improvement_pass=interval.get("improved_fraction", 0) >= .55,
            fold_risk_pass=all(fold_mae("ITV", f) <= fold_mae("IT", f) * 1.05 for f in range(4)),
            bootstrap_lower_positive=interval.get("ci95", [0])[0] > 0,
            near_support_pass=near_supported,
            near_nonworse_pass=near_supported and near["mae"] <= near_it["mae"])
        gates["qualifies_for_separately_registered_local_encoder_study"] = all(gates[k] for k in (
            "overall_gain_pass", "favorable_folds_pass", "cell_improvement_pass", "fold_risk_pass",
            "bootstrap_lower_positive", "near_support_pass", "near_nonworse_pass"))
        gates["decision"] = ("INCONCLUSIVE_ZERO_CONTROL_RISK" if strongest == 0 else
            "ELIGIBLE_FOR_SEPARATE_REGISTRATION_NOT_MECHANISM_PROOF" if gates[
                "qualifies_for_separately_registered_local_encoder_study"] else
            "INCONCLUSIVE_NEAR_SUPPORT_STOP_COMPLEXIFICATION" if not near_supported else
            "STOP_COMPLEXIFICATION_CLAIM")
        write_json(private / "OOF_CELL_METRICS.json", rows)
        result = dict(status="COMPLETE_SOURCE_OOF_NOT_INDEPENDENT_OUTER", namespace=NAMESPACE,
            original_192_fit_plan="NEVER_START", successor_cumulative_actual_fit_attempt_cap=192, primary="original_group_equal_weight_MAE",
            summary=summary, paired_comparisons=paired, qualification=gates,
            completed_units=12, completed_sklearn_fits=192, scoring_fits=0, scoring_model_forward_calls=0,
            source_labels_can_train_other_folds=True, sealed_or_outer_cells=0,
            publication_attestation=publication, prediction_barrier_sha256=sha(public / "PREDICTION_BARRIER.json"),
            private_cell_metrics_sha256=sha(private / "OOF_CELL_METRICS.json"),
            bootstrap_scope="original_groups_fixed_oof_predictions_no_refits_not_full_training_uncertainty")
        write_json(public / "INFORMATION_RESULTS.json", result)
        write_json(private / "SCORE_DONE.json", dict(result_sha256=sha(public / "INFORMATION_RESULTS.json"),
            cell_metrics_sha256=sha(private / "OOF_CELL_METRICS.json"), scoring_fits=0, model_forward_calls=0))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--run-next", action="store_true")
    actions.add_argument("--score", action="store_true")
    parser.add_argument("--publication-receipt", type=Path,
        help="Root attestation JSON: status=PUBLISHED, published_commit (40 hex), prediction_barrier_sha256, public_lock_sha256")
    args = parser.parse_args()
    if args.score and args.publication_receipt is None:
        parser.error("--score requires --publication-receipt after all 12 grids are frozen and published")
    try:
        result = prepare() if args.prepare else run_next() if args.run_next else score(publication_receipt=args.publication_receipt)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except BaseException as error:
        print(json.dumps(dict(status="CAPACITY_OBSERVATION_INFORMATION_V2_HALTED", error_class=type(error).__name__,
                              automatic_retry=False, inspect_private_ledger=True)))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
