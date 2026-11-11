"""Build a reviewable public payload and update only its own manifested files.

This module invokes no git, SSH, training or array loader. Private arrays,
checkpoints and individual-cell products are excluded by explicit allowlists.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
TASK = HERE.parent
PUBLIC_NAME = "dataset_metadata_baseline_closure_v1"
SOURCE_STAGE = "viq_only_10lodo_source_adaptation_v1"
TIME_STAGE = "viq_only_10lodo_time_batched_v2"
MERGED_STAGE = "viq_only_10lodo_merged_source_adaptation_v2"
SAMBA_STAGE = "dataset_metadata_baseline_closure_v1_samba_fp64"
STAGES = (SOURCE_STAGE, TIME_STAGE, MERGED_STAGE, SAMBA_STAGE)
FOLDS = ("CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL", "Stanford_2", "Tongji", "UL_PUR")
SEEDS = (31415, 2024, 1234)
SOURCE_ARMS = ("CPMLP-VIQ", "S-Mamba-VIQ", "TimeMixerPP-VIQ", "PatchTST-VIQ")
SOURCE_FILES = ("__init__.py", "common.py", "model.py", "prepare.py", "train.py", "run_unit.py", "acceptance.py", "evaluate.py")
TIME_FILES = ("__init__.py", "common.py", "model.py", "engine.py", "prepare.py", "probe.py", "run_unit.py", "evaluate.py")
MERGED_FILES = ("__init__.py", "common.py", "prepare.py", "evaluate.py")
EXECUTION_FILES = ("source_target_batch.py", "server_controller.py")
SAMBA_FILES = ("reference_fp64.py", "accept_reference_fp64.py", "runtime.py", "run_unit.py", "seal_source.py", "merged_target_launcher.py",
               "NUMERICAL_RULE_V1.json", "SYNTHETIC_OPERATOR_ACCEPTANCE.json", "SYNTHETIC_FULL_MODEL_ACCEPTANCE.json", "README_ZH.md")
METADATA_FILES = ("build_metadata_audit.py", "verify_metadata_audit.py", "COHORT_AUTHENTICATION.json",
                  "DOMAIN_METADATA_SUMMARY.json", "DOMAIN_METADATA_SUMMARY.csv", "FIELD_SOURCE_MISSINGNESS.csv",
                  "SOURCE_EVIDENCE.json", "AUDIT_QA.json", "METADATA_AUDIT_ZH.md")
AUDIT_FILES = ("SOURCE_ADAPTATION_AUDIT.md", "SOURCE_AGGREGATE.csv", "SOURCE_EPOCH_CURVES.csv",
               "SOURCE_QUERY_SUPPORT.json", "SOURCE_VALIDATION_SUPPORT.json", "BASELINE_ARTIFACT_INVENTORY.md",
               "head_range_source_only.py", "test_head_range_source_only.py", "build_head_range_report.py",
               "HEAD_RANGE_STATIC_AUDIT.md", "HEAD_RANGE_STATIC_EVIDENCE.json", "HEAD_RANGE_SYNTHETIC_ACCEPTANCE.json",
               "SOURCE_HEAD_RANGE_AUDIT.json", "SOURCE_HEAD_RANGE_REPORT_ZH.md", "SOURCE_HEAD_RANGE_REPORT_QA.json",
               "SOURCE_HEAD_RANGE_BY_CONTEXT.csv", "SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv", "SOURCE_HEAD_RANGE_CONTEXT_POOL.csv")
VISUAL_JSON = ("FIGURE_AND_SCORING_CONTRACT.json", "SYNTHETIC_ACCEPTANCE.json", "LIMITED_REAL_ARRAY_REPLAY.json")
FIGURES = ("all_valid_candidate_ranking", "domain_risk", "horizon_window_risk", "source_query_range_diagnostic",
           "anchor_and_change_components", "same_cell_near_far", "ten_domain_mean_trajectories") + tuple(
               "domain_mean_trajectory_" + fold for fold in FOLDS)
VISUAL_PUBLIC_FILES = ("PUBLIC_SUMMARY.json", "ARRAY_REPLAY_AUTHENTICATION.json", "VISUALIZATION_REPORT_ZH.md",
                       "ALL_VALID_CANDIDATE_RANKING.csv", "ALL_VALID_OVERALL_WINDOW_METRICS.csv",
                       "DOMAIN_WINDOW_METRICS.csv", "DOMAIN_SEED_WINDOW_METRICS.csv", "ANCHOR_CHANGE_COMPONENTS.csv",
                       "SAME_CELL_NEAR_FAR.csv", "DOMAIN_MEAN_TRAJECTORY_SOURCE_DATA.csv", "DOMAIN_MEAN_TRAJECTORY_DATA.json",
                       "DOMAIN_METADATA_RISK_OVERVIEW.csv", "DOMAIN_METADATA_RISK_OVERVIEW.json",
                       "EXISTING_VALIDATED_FINDINGS_ZH.md", "FINAL_VISUALIZATION_QA.json",
                       "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv", "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.json",
                       "DOMAIN_VS_BATTERY_EQUAL_COMPARISON.csv", "AGGREGATION_SENSITIVITY_ZH.md")
OPERATIONAL_FILES = ("SAMBA_LINUX_GPU_ACCEPTANCE.json", "OLD_SELECTED_RETIREMENT_RECEIPT.json", "LIVE.json",
                     "CONTROLLER_SCHEDULING_REVISION.json", "TIME_V1_INTERRUPTION_RECEIPT.json", "RESOURCE_REVISION.json",
                     "SOURCE_EVALUATION_PROGRESS.json", "TARGET_EVALUATION_PROGRESS.json")
SNAPSHOT_ROOT_FILES = frozenset(("SPEC.json", "EXPERIMENT_LOCK.json", "EXECUTION_LOCK.json", "LIVE_PROGRESS.json",
    "SOURCE_TRAINING_MATRIX_COMPLETE.json", "ALL_SOURCE_SELECTIONS_SEALED.json", "EVALUATION_MATRIX_COMPLETE.json",
    "FINALIZE_PROGRESS.json", "REPORT_BUILD_STATUS.json", "ENGINEERING_INCIDENT_SUMMARY.json",
    "MATRIX_METADATA.json", "FINAL_SUMMARY.json", "STATISTICAL_PROTOCOL.json", "RUNTIME_PROGRESS.json", "SOURCE_PROBE.json",
    "MERGED_TARGET_GATE_ADAPTER.json", "PROGRESS.json"))
SNAPSHOT_FOLDERS = frozenset(("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts",
                              "target_receipts", "acceptance", "failures", "arms"))

PRIVATE_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s`\"<>]*|(?<![A-Za-z0-9_.])/(?:home|root|data[0-9]*|Users|mnt|media|workspace|tmp|var|opt|srv|run|scratch)/[^\s`\"<>]*")
IP_ADDRESS = re.compile(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b")
CELL_FILE = re.compile(r"(?i)(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_+\-]{4,}\.pkl\b")
CREDENTIAL = re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")
HEX_KEY = re.compile(r"^[0-9a-fA-F]{32,128}$")
PRIVATE_KEYS = frozenset(("id", "ids", "battery_id", "battery_ids", "cell_id", "cell_ids", "cell_file", "cell_files",
    "sample_id", "sample_ids", "battery_identifier", "cell_identifier", "battery_names", "cell_names",
    "source_indices", "source_row_indices", "cell_indices", "battery_indices", "predictions", "prediction",
    "labels", "label", "raw", "point_mask", "score_mask", "loss_mask", "history_soh", "history_mask",
    "target_encoded", "target_native", "queries", "learned_anchor", "anchor_label_encoded",
    "hostname", "username", "host", "ssh", "command", "cmd", "stdout", "stderr", "traceback", "pid", "ppid"))
SECRET_KEY = re.compile(r"password|credential|secret|(?:^|_)access_token|private_key", re.I)
INDIVIDUAL_KEY = re.compile(r"per_cell|per_battery|individual_values|battery_hash|cell_hash", re.I)
NUMERIC_GRIDS = frozenset(("seeds", "betas", "optimizer_betas", "query_records", "query_grid", "shape",
                           "observed_shape", "normalized_shape", "evidence_lines", "windows", "cutoffs"))
SYNTHETIC_TEST_SOURCE_SHA256 = {
    "test_pipeline.py": (
        "2457612f8d9ada0c7b7fbdf616e3b302ba90aa5aa6f8efdbac528f3c39e0a7b8",
        "b581ad2d2dcd8e8b3dbd7e5273cf3d62c74f7c88a50147ca4b64700def08c9d2",
        "bc5f4e5938006194f8cc755569c8e492d23ab660d3b9a7b4cc6e6030318b93c0",
    )
}
SYNTHETIC_TEST_FILENAMES = frozenset(name + ".pkl" for name in ("fixture_A", "fixture_B", "other"))
GENERIC_PRIVACY_REGEX_SOURCE_SHA256 = {
    "qa_metadata_strata.py": "662547c52a3301d4489857e582f4bb289e1b1c263cfe359554eb067155916652"
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload_sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def safe_false_flag(key, value):
    """Preserve negative privacy assertions before matching sensitive keys."""
    return value is False and (str(key).lower().endswith("_published")
                              or str(key).lower().endswith("_read")
                              or str(key).lower().endswith("_opened"))


def source_scan_text(payload, name):
    """Accept only synthetic literals in an exact, authenticated test source."""
    text = payload.decode("utf-8-sig")
    if GENERIC_PRIVACY_REGEX_SOURCE_SHA256.get(name) == payload_sha(payload):
        generic_alternatives = "/" + "home/" + "|/" + "data1/"
        text = text.replace(generic_alternatives, "[DECLARED_GENERIC_PRIVACY_REGEX]")
    if payload_sha(payload) in SYNTHETIC_TEST_SOURCE_SHA256.get(name, ()):
        text = CELL_FILE.sub(lambda match: "[DECLARED_SYNTHETIC_FIXTURE]"
                            if match.group() in SYNTHETIC_TEST_FILENAMES else match.group(), text)
    return text


def sanitize_text(value, removed):
    for pattern, replacement, label in ((PRIVATE_PATH, "[PRIVATE_PATH_REDACTED]", "private_path"),
                                         (IP_ADDRESS, "[HOST_REDACTED]", "host_address"),
                                         (CELL_FILE, "[INDIVIDUAL_ID_REDACTED]", "individual_filename"),
                                         (CREDENTIAL, "[CREDENTIAL_REDACTED]", "protected_token")):
        value, count = pattern.subn(replacement, value)
        removed[label] += count
    return value


def clean_json(value, removed, key=""):
    if isinstance(value, dict):
        result = {}
        for child_key, child in value.items():
            lowered = str(child_key).lower()
            if safe_false_flag(child_key, child):
                result[child_key] = False
                continue
            if lowered == "per_cell_pickle_value_read" and isinstance(child, bool):
                result[child_key] = child
                continue
            if lowered == "per_cell_metrics" and isinstance(child, list) and all(
                    isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_%]+", item) for item in child):
                result[child_key] = child
                continue
            if (lowered in PRIVATE_KEYS or lowered.endswith("_pid") or SECRET_KEY.search(lowered) or INDIVIDUAL_KEY.search(lowered)
                    or HEX_KEY.fullmatch(str(child_key)) or PRIVATE_PATH.search(str(child_key))):
                removed["private_field"] += 1
                continue
            if lowered in ("cells", "batteries", "samples") and isinstance(child, (dict, list)):
                removed["individual_collection"] += 1
                continue
            if any(word in lowered for word in ("label", "mask", "prediction")) and isinstance(child, list):
                removed["observation_array"] += 1
                continue
            result[child_key] = clean_json(child, removed, lowered)
        return result
    if isinstance(value, list):
        if len(value) > 16 and value and all(isinstance(item, (int, float, bool)) for item in value) and key not in NUMERIC_GRIDS:
            removed["numeric_array"] += 1
            return {"withheld_numeric_array_length": len(value)}
        return [clean_json(item, removed, key) for item in value]
    if isinstance(value, str):
        return sanitize_text(value, removed)
    if isinstance(value, float) and not math.isfinite(value):
        removed["nonfinite_json_scalar"] += 1
        return None
    return value


def clean_public_json(value, removed, filename):
    """Retain explicitly supported domain means without exposing cell rows."""
    if filename != "DOMAIN_MEAN_TRAJECTORY_DATA.json":
        return clean_json(value, removed)
    require(value.get("status") == "EXISTING_VALIDATED_DOMAIN_TRAJECTORIES"
            and value.get("minimum_public_cells", 0) >= 2, "PUBLIC_DOMAIN_CURVE_SUPPORT_RULE_REQUIRED")
    minimum = value["minimum_public_cells"]
    domains, public_domains = set(), []
    models = value["models"]
    require(isinstance(models, list) and len(models) == len(set(models)) == 6 and "SR-111" in models
            and all(isinstance(name, str) for name in models) and value.get("seeds") == list(SEEDS),
            "PUBLIC_SIX_MODEL_THREE_SEED_DOMAIN_CURVES_REQUIRED")
    selected = value.get("selected_arrays", [])
    require(len(selected) == 180 and {(row["model"], row["fold"], row["seed"]) for row in selected}
            == {(model, domain, seed) for model in models for domain in FOLDS for seed in SEEDS}
            and all(re.fullmatch(r"[0-9a-f]{64}", row["archive_sha256"]) for row in selected),
            "PUBLIC_DOMAIN_CURVE180_SELECTED_ARRAY_IDENTITIES_REQUIRED")
    for row in value["domain_arrays"]:
        require(row["domain"] in FOLDS and row["domain"] not in domains, "PUBLIC_DOMAIN_CURVE_IDENTITY_CHANGED")
        domains.add(row["domain"])
        records, counts, observed = row["records"], row["n_cells"], row["observed_mean"]
        require(len(records) == len(counts) == len(observed) and bool(records)
                and records == list(range(101, records[-1] + 1))
                and all(isinstance(record, int) and 101 <= record <= 5000 for record in records)
                and all(isinstance(count, int) and 0 <= count <= 576 for count in counts)
                and set(row["models"]) == set(models), "PUBLIC_DOMAIN_CURVE_GRID_OR_SUPPORT_CHANGED")
        series = [observed]
        public_models = {}
        for model in models:
            source = row["models"][model]
            require(set(source) == {"mean", "seed_min", "seed_max"}, "PUBLIC_DOMAIN_CURVE_FIELDS_CHANGED")
            require(all(len(source[key]) == len(records) for key in source), "PUBLIC_DOMAIN_CURVE_LENGTH_CHANGED")
            series.extend(source[key] for key in ("mean", "seed_min", "seed_max"))
            public_models[model] = source
        for index, count in enumerate(counts):
            scalars = [values[index] for values in series]
            require(all(item is None or isinstance(item, (int, float)) and math.isfinite(item) for item in scalars),
                    "PUBLIC_DOMAIN_CURVE_NONFINITE_VALUE")
            require(count >= minimum or all(item is None for item in scalars), "SINGLE_CELL_DOMAIN_CURVE_VALUE_FORBIDDEN")
        public_domains.append(dict(domain=row["domain"], records=records, n_cells=counts,
                                   observed_mean=observed, models=public_models))
    require(domains == set(FOLDS), "PUBLIC_DOMAIN_CURVES_REQUIRE_TEN_DOMAINS")
    output = clean_json({key: item for key, item in value.items() if key != "domain_arrays"}, removed)
    output["domain_arrays"] = public_domains
    return output


def privacy_scan(path):
    """Check a public artifact without opening any private scientific input."""
    suffix = path.suffix.lower()
    require(suffix in (".py", ".json", ".csv", ".md", ".svg", ".png", ".pdf")
            or path.name == ".gitattributes", "UNREGISTERED_PUBLIC_FILE_TYPE")
    payload = path.read_bytes()
    if path.name == ".gitattributes":
        require(payload == b"* -text\n", "PUBLIC_TASK_BYTE_PRESERVATION_ATTRIBUTES_REQUIRED")
    if suffix == ".pdf":
        from pypdf import PdfReader
        document = PdfReader(io.BytesIO(payload))
        require(not document.attachments, "PUBLIC_PDF_EMBEDDED_ATTACHMENTS_FORBIDDEN")
        text = str(document.metadata) + "\n" + "\n".join(page.extract_text() or "" for page in document.pages)
    elif suffix == ".png":
        from PIL import Image
        with Image.open(io.BytesIO(payload)) as picture:
            text = "\n".join(str(value) for value in picture.info.values() if isinstance(value, (str, int, float)))
    elif suffix == ".py":
        text = source_scan_text(payload, path.name)
    else:
        text = payload.decode("utf-8", errors="ignore")
    for label, pattern in (("private_path", PRIVATE_PATH), ("host_address", IP_ADDRESS),
                           ("individual_filename", CELL_FILE), ("credential", CREDENTIAL)):
        require(not pattern.search(text), "PUBLIC_PRIVACY_" + label.upper() + "_" + path.name)
    if suffix == ".json":
        original = read(path)
        again = clean_public_json(original, Counter(), path.name)
        require(again == original, "PUBLIC_JSON_CONTAINS_PRIVATE_FIELDS_" + path.name)
    if suffix == ".csv":
        headers = next(csv.reader(io.StringIO(text.lstrip("\ufeff"))), [])
        require(not (set(name.lower() for name in headers) & PRIVATE_KEYS), "PUBLIC_CSV_INDIVIDUAL_COLUMNS")
    return dict(status="PASS", sha256=payload_sha(payload), bytes=len(payload))


class Delivery:
    def __init__(self, output):
        self.output = output.resolve()
        require(self.output.is_relative_to(HERE), "REVIEW_OUTPUT_MUST_STAY_IN_PUBLICATION_DIRECTORY")
        require(not self.output.exists(), "FRESH_REVIEW_DIRECTORY_REQUIRED")
        self.output.mkdir(parents=True)
        self.files, self.removed, self.issues = {}, Counter(), []

    def write(self, relative, payload, origin, original_sha=None, exact=False):
        path = (self.output / relative).resolve()
        require(path.is_relative_to(self.output), "PUBLIC_REVIEW_PATH_ESCAPE")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        self.files[relative] = dict(sha256=payload_sha(payload), bytes=len(payload), origin=origin,
                                    source_sha256=original_sha, exact_source_bytes=exact)

    def json(self, relative, value, origin, original_sha=None):
        cleaned = clean_public_json(value, self.removed, Path(relative).name)
        payload = (json.dumps(cleaned, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
        self.write(relative, payload, origin, original_sha)

    def copy(self, path, relative, origin):
        payload = path.read_bytes()
        if path.suffix == ".py":
            # Keep executed code identity exact. Withhold a source containing a
            # private literal and explain the omission instead of rewriting it.
            temporary = Counter()
            text = source_scan_text(payload, path.name)
            require(sanitize_text(text, temporary) == text,
                    "PUBLIC_SOURCE_CONTAINS_PRIVATE_LITERAL_" + path.name)
            self.write(relative, payload, origin, payload_sha(payload), exact=True)
        elif path.suffix == ".json":
            value = read(path)
            if path.name == "SOURCE_HISTORY_SUMMARY.json":
                value = dict(value, units=[{key: child for key, child in unit.items() if key != "curve"}
                                          for unit in value.get("units", [])])
            self.json(relative, value, origin, payload_sha(payload))
        elif path.suffix == ".csv":
            text = payload.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            require(not (set(name.lower() for name in (reader.fieldnames or [])) & PRIVATE_KEYS),
                    "PUBLIC_CSV_INDIVIDUAL_COLUMNS_" + path.name)
            self.write(relative, sanitize_text(text, self.removed).encode(), origin, payload_sha(payload))
        elif path.suffix == ".md":
            text = payload.decode("utf-8-sig")
            if path.name == "BASELINE_ARTIFACT_INVENTORY.md":
                text = ("当前文件记录初次工件定位时的状态。随后恢复的工件及数组复算以本目录的公开进度和visualization认证为准，原文中的待恢复状态保留其历史含义。\n\n" + text)
            self.write(relative, sanitize_text(text, self.removed).encode(), origin, payload_sha(payload))
        else:
            self.write(relative, payload, origin, payload_sha(payload), exact=True)


def add_if_present(delivery, path, relative, origin):
    if path.is_file():
        try:
            delivery.copy(path, relative, origin)
        except (ValueError, OSError) as error:
            delivery.issues.append({"file": relative, "issue": str(error)})


def public_unit(value, stage):
    unit = value.get("unit", {})
    arms = {SOURCE_STAGE: SOURCE_ARMS, TIME_STAGE: ("TimeMixerPP-VIQ",), MERGED_STAGE: SOURCE_ARMS,
            SAMBA_STAGE: ("SambaMixer-VIQ",)}[stage]
    return unit.get("arm") in arms and unit.get("fold") in FOLDS and unit.get("seed") in SEEDS


def snapshot_files(delivery, snapshot, index, observed):
    for filename in OPERATIONAL_FILES:
        add_if_present(delivery, snapshot / "operational" / filename, "results/operational/" + filename,
                       "snapshot_" + str(index) + "/operational/" + filename)
    for stage in STAGES:
        for section in ("configs", "report", "results"):
            root = snapshot / section / stage
            if not root.is_dir():
                continue
            for path in sorted(root.rglob("*.json")):
                relative = path.relative_to(root)
                accepted = (len(relative.parts) == 1 and path.name in SNAPSHOT_ROOT_FILES
                            or len(relative.parts) == 2 and relative.parts[0] in SNAPSHOT_FOLDERS)
                if not accepted:
                    continue
                try:
                    value = read(path)
                    folder = relative.parts[0] if len(relative.parts) > 1 else None
                    if folder in ("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts", "target_receipts"):
                        require(public_unit(value, stage) and value["unit"]["name"] == path.stem,
                                "UNREGISTERED_UNIT_RECEIPT")
                        observed[(stage, folder, path.stem)] = value
                    destination = (("report/" + stage + "/configs/") if section == "configs" else (section + "/" + stage + "/"))
                    delivery.json(destination + relative.as_posix(), value,
                                  "snapshot_" + str(index) + "/" + section + "/" + stage + "/" + relative.as_posix(), sha(path))
                except (ValueError, OSError) as error:
                    delivery.issues.append({"file": section + "/" + stage + "/" + relative.as_posix(), "issue": str(error)})
    for package, names in (("viq10lodo_source_adaptation", SOURCE_FILES), ("viq10lodo_time_batched_v2", TIME_FILES),
                           ("viq10lodo_merged_adaptation", MERGED_FILES)):
        for filename in names:
            relative = "scripts/" + package + "/" + filename
            add_if_present(delivery, snapshot / relative, "code/" + relative,
                           "snapshot_" + str(index) + "/" + relative)


def build(output, snapshots=(), visual_public=None):
    delivery = Delivery(output)
    delivery.write(".gitattributes", b"* -text\n", "publisher_generated_byte_preservation")
    field_rows = list(csv.DictReader(io.StringIO((TASK / "metadata/FIELD_SOURCE_MISSINGNESS.csv").read_text(encoding="utf-8-sig"))))
    require(len(field_rows) == 130, "REGISTERED_METADATA_FIELD_MATRIX_MUST_HAVE_130_ROWS")
    for filename in SOURCE_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_source_adaptation" / filename,
                       "code/scripts/viq10lodo_source_adaptation/" + filename, "local_source_adaptation/" + filename)
    for filename in TIME_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_time_batched_v2" / filename,
                       "code/scripts/viq10lodo_time_batched_v2/" + filename, "local_time_batched_v2/" + filename)
    for filename in MERGED_FILES:
        add_if_present(delivery, TASK / "scripts/viq10lodo_merged_adaptation" / filename,
                       "code/scripts/viq10lodo_merged_adaptation/" + filename, "local_merged_adaptation/" + filename)
    for filename in EXECUTION_FILES:
        add_if_present(delivery, TASK / "private/runtime" / filename,
                       "code/execution/" + filename, "local_execution/" + filename)
    for filename in SAMBA_FILES:
        add_if_present(delivery, TASK / "samba_numeric" / filename, "code/samba_numeric/" + filename, "local_samba_numeric/" + filename)
    for filename in METADATA_FILES:
        target = ("code/metadata/" if filename.endswith(".py") else "metadata/") + filename
        add_if_present(delivery, TASK / "metadata" / filename, target, "local_metadata/" + filename)
    for filename in AUDIT_FILES:
        target = ("code/source_adaptation_audit/" if filename.endswith(".py") else "report/source_adaptation_audit/") + filename
        add_if_present(delivery, TASK / "source_adaptation_audit" / filename,
                       target, "local_source_audit/" + filename)
    for filename in ("SOURCE_REPAIR_INDEPENDENT_REVIEW.json", "SOURCE_REPAIR_INDEPENDENT_REVIEW.md"):
        add_if_present(delivery, TASK / "reports" / filename, "report/" + filename, "local_independent_review/" + filename)
    for path in sorted((TASK / "visualization").glob("*.py")):
        add_if_present(delivery, path, "code/visualization/" + path.name, "local_visualization/" + path.name)
    for filename in VISUAL_JSON + ("README_ZH.md",):
        add_if_present(delivery, TASK / "visualization" / filename, "report/visualization/" + filename,
                       "local_visualization/" + filename)
    draft = TASK / "visualization/draft_existing_aggregates"
    for filename in ("DRAFT_PUBLIC_SUMMARY.json", "DRAFT_ALL_CANDIDATE_RANKING.csv"):
        add_if_present(delivery, draft / filename, "results/historical_draft/" + filename, "historical_draft/" + filename)
    for name in FIGURES:
        for suffix in ("png", "svg", "pdf"):
            add_if_present(delivery, draft / (name + "." + suffix), "figures/historical_draft/" + name + "." + suffix,
                           "historical_draft/" + name + "." + suffix)
    if visual_public is not None:
        for filename in VISUAL_PUBLIC_FILES:
            add_if_present(delivery, visual_public / filename, "results/visualization/" + filename,
                           "historical_validated_visualization/" + filename)
        for name in FIGURES:
            for suffix in ("png", "svg", "pdf"):
                add_if_present(delivery, visual_public / "figures" / (name + "." + suffix),
                               "figures/" + name + "." + suffix, "historical_validated_visualization/" + name + "." + suffix)
    observed = {}
    for index, snapshot in enumerate(snapshots, 1):
        snapshot_files(delivery, snapshot.resolve(), index, observed)
    counts = {}
    for stage in STAGES:
        counts[stage] = {folder: sum(value.get("status") in ("COMPLETE", "COMPLETE_SOURCE_ONLY", "SOURCE_COMPLETE", "TARGET_COMPLETE")
                                    for (s, f, _), value in observed.items() if s == stage and f == folder)
                        for folder in ("fits", "source_replay_receipts", "evaluation_receipts", "source_receipts", "target_receipts")}
    historical_validation = None
    if visual_public is not None and (visual_public / "ARRAY_REPLAY_AUTHENTICATION.json").is_file():
        authentication = read(visual_public / "ARRAY_REPLAY_AUTHENTICATION.json")
        summary = read(visual_public / "PUBLIC_SUMMARY.json")
        require(authentication["status"] == "PASS", "HISTORICAL_ARRAY_AUTHENTICATION_REQUIRED")
        historical_validation = dict(status=authentication["status"], units=authentication["units"],
            authentication_sha256=sha(visual_public / "ARRAY_REPLAY_AUTHENTICATION.json"),
            candidate_scope_status=summary["status"], candidates_finalized=summary["candidates_finalized"],
            new_source_adaptation_results_included=False)
    progress = dict(status="REVIEWABLE_STAGE_PUBLICATION", generated_utc=datetime.now(timezone.utc).isoformat(),
                    metadata_domains=10, metadata_field_rows=130, registered_source_adaptation_fits=120,
                    active_V1_registered_fits=90, active_Time_V2_registered_fits=30,
                    retired_Time_V1_attempts_are_main_evaluation_units=False,
                    registered_uniform_FP64_Samba_models=30, downloaded_receipt_counts=counts,
                    runtime_counts_scope="only the explicitly supplied metadata snapshots; absent snapshots are not live progress",
                    sourceper_battery_values_published=False, per_battery_values_published=False,
                    private_arrays_published=False, checkpoints_published=False,
                    private_absolute_paths_published=False, final_research_report_completed=False,
                    historical_draft_is_new_training_result=False, issues=delivery.issues)
    progress["historical_array_validation"] = historical_validation
    delivery.json("results/PUBLICATION_PROGRESS.json", progress, "publisher_generated")
    source_count = counts[SOURCE_STAGE]
    time_count = counts[TIME_STAGE]
    samba_count = counts[SAMBA_STAGE]
    text = ["# 数据来源与强基线接续研究阶段交付", "", "## 当前工件", "",
            "已完成冻结576块电池的十来源元数据重建及130行字段支持矩阵，保留各字段来源与缺失值。源训练审计覆盖210份真实历史及10,797条epoch记录。", "",
            "源域优化主矩阵为90个V1单元及30个TimeV2单元，共120次。TimeV2训练时按microbatch8共同计算官方FFT周期，评价按单电池执行，原参数与初始化不变。此前TimeV1的四次工程中止尝试单列成本。Samba采用独立登记的统一FP64推理规则复用30个原source-selected模型。", "",
            "| 接收的公开元数据 | 已完成回执数 |", "|---|---:|",
            "| V1 source训练快照 | " + str(source_count["fits"]) + " |",
            "| V1 source独立复算快照 | " + str(source_count["source_replay_receipts"]) + " |",
            "| V1 target评价快照 | " + str(source_count["evaluation_receipts"]) + " |",
            "| TimeV2 source训练 | " + str(time_count["fits"]) + " /30 |",
            "| TimeV2 source独立复算 | " + str(time_count["source_replay_receipts"]) + " /30 |",
            "| TimeV2 target评价 | " + str(time_count["evaluation_receipts"]) + " /30 |",
            "| Samba FP64 source | " + str(samba_count["source_receipts"]) + " /30 |",
            "| Samba FP64 target | " + str(samba_count["target_receipts"]) + " /30 |", "",
            "计数来自本次明确提供的metadata快照。V1快照保留当时登记的单元身份，最终合并门明确筛选90个非TimeV1单元与30个TimeV2单元。GPU实时进度由执行记录另行核实。历史聚合草图保留其原有draft状态，统一训练结果将在完整评分后接入。", "",
            "## 研究边界", "", "输入沿用前100条provided-record的VIQ与point mask。元数据用于解释队列，部署信息预算保持既有定义。", "",
            "已有来源和三种子存在历史研发曝光。Source监督覆盖与无支持query行的边界保留在源域审计。", "",
            "## 文件入口", "", "- 元数据矩阵与来源说明位于metadata。", "- 训练、数值规则和作图代码位于code。",
            "- 脱敏锁、fit及评分回执位于configs、report和results。", "- 公共聚合图位于figures。", "",
            "PUBLISH_MANIFEST记录原件SHA、公开文件SHA和脱敏来源。私有科学工件保存在授权存储。"]
    if historical_validation is not None:
        text += ["", "## 既有数组复算", "", "本次接入" + str(historical_validation["units"]) + "个既有评价单元的数组认证，状态为PASS。包括后续恢复的Vanilla-Mamba2-Flow工件。图表仍标注既有候选，120次新训练和Samba统一数值复算结果将在全部评分后更新。"]
    delivery.write("report/PROGRESS_REPORT_ZH.md", ("\n".join(text) + "\n").encode(), "publisher_generated")
    delivery.write("README.md", ("# 数据来源与强基线接续研究\n\n阶段状态见[进度报告](report/PROGRESS_REPORT_ZH.md)，科学范围见[源域适配审计](report/source_adaptation_audit/SOURCE_ADAPTATION_AUDIT.md)。\n").encode(), "publisher_generated")
    add_if_present(delivery, Path(__file__), "tools/publish.py", "publisher_source")
    for filename in ("test_publish.py", "README_ZH.md", "SYNTHETIC_PUBLICATION_ACCEPTANCE.json"):
        add_if_present(delivery, HERE / filename, "tools/" + filename, "publisher_acceptance/" + filename)
    checks = {relative: privacy_scan(delivery.output / relative) for relative in sorted(delivery.files)}
    delivery.json("PRIVACY_CHECK.json", dict(status="PASS", checked_files=len(checks),
                  sourceper_battery_values_published=False, per_battery_values_published=False,
                  protected_scientific_arrays_published=False, removal_counts=dict(delivery.removed),
                  authenticated_synthetic_test_sources=[dict(filename=name, source_sha256=digest,
                    scope="declared synthetic fixture filenames in exact source bytes")
                    for name, digests in SYNTHETIC_TEST_SOURCE_SHA256.items() for digest in digests
                    if any(Path(relative).name == name and item["sha256"] == digest
                           for relative, item in delivery.files.items())],
                  authenticated_generic_privacy_regex_sources=[dict(filename=name, source_sha256=digest,
                    scope="generic privacy-detection regex literal in exact authenticated source bytes")
                    for name, digest in GENERIC_PRIVACY_REGEX_SOURCE_SHA256.items()
                    if any(Path(relative).name == name and item["sha256"] == digest
                           for relative, item in delivery.files.items())], files=checks), "publisher_generated")
    manifest = dict(status="PRIVACY_CHECKED_STAGE_PAYLOAD", schema_version=1, public_task=PUBLIC_NAME,
                    files=delivery.files, sanitized_removal_counts=dict(delivery.removed), issues=delivery.issues,
                    target_mutations_during_build=0, git_commands_executed=0, ssh_commands_executed=0,
                    sourceper_battery_values_published=False)
    (delivery.output / "PUBLISH_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    privacy_scan(delivery.output / "PUBLISH_MANIFEST.json")
    return manifest


def verify_payload(payload):
    manifest = read(payload / "PUBLISH_MANIFEST.json")
    require(manifest["status"] == "PRIVACY_CHECKED_STAGE_PAYLOAD" and manifest["public_task"] == PUBLIC_NAME,
            "REGISTERED_PUBLICATION_MANIFEST_REQUIRED")
    for relative, item in manifest["files"].items():
        path = (payload / relative).resolve()
        require(path.is_relative_to(payload.resolve()) and sha(path) == item["sha256"], "REVIEW_PAYLOAD_CHANGED")
        privacy_scan(path)
    privacy_scan(payload / "PUBLISH_MANIFEST.json")
    return manifest


@contextmanager
def publication_lock(repo):
    directory = HERE / "transactions"
    directory.mkdir(parents=True, exist_ok=True)
    key = payload_sha(str(repo).encode())
    with (directory / (key + ".lock")).open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_public_write(path, payload, transaction_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".publisher_" + transaction_id[:12] + ".tmp")
    if temporary.exists():
        require(temporary.read_bytes() == payload, "UNOWNED_PUBLIC_TEMPORARY_FILE_CONFLICT")
    else:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    temporary.replace(path)


def _apply(payload, repo):
    payload, repo = payload.resolve(), repo.resolve()
    manifest = verify_payload(payload)
    target = (repo / "research" / PUBLIC_NAME).resolve()
    require(target.is_relative_to(repo), "PUBLIC_TASK_DESTINATION_ESCAPE")
    previous_path = target / "PUBLISH_MANIFEST.json"
    previous = read(previous_path) if previous_path.is_file() else {"files": {}}
    if previous_path.exists():
        require(previous.get("public_task") == PUBLIC_NAME, "FOREIGN_PUBLICATION_MANIFEST")
    transaction_id = sha(payload / "PUBLISH_MANIFEST.json")
    transaction_path = HERE / "transactions" / (payload_sha(str(target).encode()) + "_" + transaction_id + ".json")
    transaction = read(transaction_path) if transaction_path.is_file() else None
    if transaction is not None:
        require(transaction["target"] == str(target) and transaction["payload_manifest_sha256"] == transaction_id,
                "PUBLISH_RECOVERY_TRANSACTION_CHANGED")
    plan = []
    for relative, item in manifest["files"].items():
        destination = (target / relative).resolve()
        require(destination.is_relative_to(target), "PUBLIC_FILE_DESTINATION_ESCAPE")
        if destination.exists():
            recovered = (transaction is not None and relative in transaction["files"]
                         and sha(destination) == transaction["files"][relative])
            require(relative in previous["files"] or recovered, "UNOWNED_PUBLIC_FILE_CONFLICT_" + relative)
            require(recovered or sha(destination) == previous["files"][relative]["sha256"],
                    "OWNED_PUBLIC_FILE_CHANGED_OUTSIDE_PUBLISHER_" + relative)
        plan.append((relative, destination, item))
    for relative in set(previous["files"]) - set(manifest["files"]):
        destination = (target / relative).resolve()
        require(destination.is_relative_to(target) and destination.is_file()
                and sha(destination) == previous["files"][relative]["sha256"], "RETAINED_OWNED_PUBLIC_FILE_CHANGED")
    if transaction is None:
        transaction = dict(status="STARTED", target=str(target), payload_manifest_sha256=transaction_id,
                           files={relative: item["sha256"] for relative, item in manifest["files"].items()})
        transaction_path.write_text(json.dumps(transaction, indent=2) + "\n", encoding="utf-8")
    # Every collision is checked before the first write. Unrelated files and
    # earlier research directories are never enumerated, deleted or staged.
    for relative, destination, _ in plan:
        atomic_public_write(destination, (payload / relative).read_bytes(), transaction_id)
    final = dict(manifest, files={**previous["files"], **manifest["files"]},
                 source_payload_manifest_sha256=transaction_id,
                 retained_previously_owned_files=sorted(set(previous["files"]) - set(manifest["files"])))
    target.mkdir(parents=True, exist_ok=True)
    atomic_public_write(previous_path, (json.dumps(final, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(), transaction_id)
    transaction["status"] = "COMPLETE"
    transaction_path.write_text(json.dumps(transaction, indent=2) + "\n", encoding="utf-8")
    return dict(status="APPLIED_ONLY_MANIFEST_OWNED_FILES", public_task=PUBLIC_NAME,
                written_files=len(plan) + 1, deleted_files=0, git_commands_executed=0)


def apply(payload, repo):
    with publication_lock(repo.resolve()):
        return _apply(payload, repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", "--server-snapshot", type=Path, action="append", default=[])
    parser.add_argument("--visual-public", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", dest="apply_payload", type=Path)
    parser.add_argument("--repo", type=Path)
    args = parser.parse_args()
    if args.apply_payload:
        require(args.repo is not None and not args.dry_run, "APPLY_REQUIRES_EXPLICIT_REPOSITORY")
        result = apply(args.apply_payload, args.repo)
    else:
        output = args.output or HERE / "review" / ("review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        manifest = build(output, args.snapshot, args.visual_public)
        result = dict(status=manifest["status"], review_directory=str(output.resolve()),
                      public_files=len(manifest["files"]) + 1, issues=manifest["issues"],
                      target_mutations=0, git_commands_executed=0)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
