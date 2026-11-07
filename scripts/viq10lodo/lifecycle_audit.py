"""Read-only official scalar-life identity audit with three coordinate axes.

This module authenticates existing scalar labels without creating a new EOL
threshold, censoring target, or label from the future trajectory support length.
It does not expose these scalars through the deployment feature loader.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from . import common as c
from . import data

LABEL_FILES = dict(CALCE="CALCE", HUST="HUST", ISU_ILCC="ISU-ILCC", MATR="MATR",
    MICH="total_MICH", RWTH="RWTH", SNL="SNL", Stanford_2="Stanford_2",
    Tongji="Tongji", UL_PUR="UL-PUR")


def audit(label_directory, extraction_code, loader_code):
    manifest = data._manifest()
    label_directory = Path(label_directory)
    extraction_code, loader_code = Path(extraction_code), Path(loader_code)
    labels, provenance = {}, {}
    for domain, stem in LABEL_FILES.items():
        path = label_directory / (stem + "_labels.json")
        labels[domain] = c.read(path)
        provenance[domain] = dict(absolute_path=str(path), sha256=c.sha(path))
    source_manifest_path = Path(manifest["frozen_inputs"]["C_prefix_provenance"]["absolute_path"])
    data._require(c.sha(source_manifest_path) == manifest["frozen_inputs"]["C_prefix_provenance"]["sha256"],
        "C_PROVENANCE_CHANGED")
    original = c.read(source_manifest_path)
    entries = {row["battery_id"]: row for row in original["entries"]}
    original_root = source_manifest_path.parents[2]
    by_domain = defaultdict(Counter)
    rows = {}
    for name, record in manifest["cells"].items():
        domain = record["domain"]
        table = labels[domain]
        key = name if name in table else name.replace("--", "-#")
        supplied = table.get(key)
        scalar_valid = isinstance(supplied, (int, float)) and np.isfinite(supplied) and supplied > 100
        entry = entries[name]
        trace_path = original_root / entry["source_target_trace_path"]
        data._require(c.sha(trace_path) == entry["source_target_trace_sha256"], "ORIGINAL_SOURCE_TRACE_CHANGED")
        with np.load(trace_path, allow_pickle=False) as archive:
            raw_present = archive["supplied_record"].copy()
            native_numbers = archive["supplied_cycle_number"].copy()
            raw_positions = archive["retained_record_index"].copy()
        mapping_path = Path(record["support_mapping_absolute_path"])
        data._require(c.sha(mapping_path) == record["support_mapping_sha256"], "BRIDGE_MAPPING_CHANGED")
        with np.load(mapping_path, allow_pickle=False) as archive:
            ordinal_map = archive["processed_ordinal_index"].copy()
        canonical = np.flatnonzero(ordinal_map >= 0)
        ordinal = ordinal_map[canonical]
        inverse = dict(zip(ordinal.tolist(), (canonical + 1).tolist()))
        source_indices = np.flatnonzero(raw_present)
        retained_index_identity = bool(np.array_equal(raw_positions[source_indices], source_indices))
        comparisons = []
        for j in source_indices:
            if int(j) not in inverse:
                continue
            try:
                value = float(native_numbers[j])
            except (ValueError, TypeError):
                value = np.nan
            comparisons.append(bool(np.isfinite(value) and value == inverse[int(j)]))
        overlap = len(comparisons)
        complete_overlap_exact = overlap > 0 and all(comparisons) and retained_index_identity
        prefix_compare = []
        for j in range(100):
            try:
                value = float(native_numbers[j])
            except (ValueError, TypeError):
                value = np.nan
            prefix_compare.append(bool(raw_present[j] and j in inverse and value == inverse[j]))
        prefix_exact = all(prefix_compare) and retained_index_identity
        receipt_path = Path(record["receipt_absolute_path"])
        data._require(c.sha(receipt_path) == record["receipt_sha256"], "C_RECEIPT_CHANGED")
        receipt = c.read(receipt_path)
        total_raw_records = int(receipt["source_target_provenance"]["supplied_records"])
        scope = "INVALID_OR_MISSING_SCALAR"
        observed_at_scalar = None
        classification = "unknown"
        native_eol = None
        if scalar_valid:
            index = int(supplied) - 1
            if supplied == int(supplied) and index < len(raw_present) and raw_present[index]:
                try:
                    native_eol = int(float(native_numbers[index]))
                except (ValueError, TypeError, OverflowError):
                    native_eol = None
                scope = "WITHIN_RECORDED_RAW_ENUMERATION"
                if native_eol is not None and 1 <= native_eol <= 5000:
                    capacity_path = Path(record["capacity_support_absolute_path"])
                    data._require(c.sha(capacity_path) == record["capacity_support_sha256"], "CAPACITY_AUDIT_CHANGED")
                    with np.load(capacity_path, allow_pickle=False) as archive:
                        state = int(archive["capacity_state"][native_eol - 1])
                        ratio = float(archive["record_local_capacity_ratio"][native_eol - 1])
                    observed_at_scalar = dict(capacity_state=state,
                        native_record_local_capacity_ratio=ratio if np.isfinite(ratio) else None)
                    if state == 1 and np.isfinite(ratio) and ratio <= .8:
                        classification = "supported_capacity_at_official_scalar_at_or_below_0p8"
                    elif state == 1 and np.isfinite(ratio):
                        classification = "supported_capacity_at_official_scalar_above_0p8"
                    else:
                        classification = "capacity_observation_not_confirmed_at_official_scalar"
            elif supplied > total_raw_records:
                scope = "BEYOND_RECORDED_RAW_ENUMERATION"
                classification = "outside_available_record_list_extrapolation_compatible_not_independently_certified"
            else:
                scope = "OUTSIDE_SAVED_TRACE_OR_NONINTEGER"
        eligible = bool(scalar_valid and prefix_exact and complete_overlap_exact)
        row = dict(domain=domain, official_label_key=key, official_life_provided_record=supplied,
            source_remaining_life_from_K100=float(supplied - 100) if eligible else 0.,
            coordinate_certified_official_scalar_candidate=eligible,
            evidence_supported_auxiliary_mask=bool(eligible and classification == "supported_capacity_at_official_scalar_at_or_below_0p8"),
            scalar_valid=bool(scalar_valid),
            provided_record_enum_vs_old_label_overlap_exact=complete_overlap_exact,
            prefix_three_axis_join_exact=prefix_exact,
            compared_raw_and_old_label_rows=overlap,
            saved_raw_records=int(raw_present.sum()), total_raw_records=total_raw_records,
            official_scalar_observation_scope=scope, capacity_evidence_classification=classification,
            observed_capacity_at_official_scalar=observed_at_scalar,
            official_label_native_cycle_number_if_observed=native_eol,
            original_source_trace_sha256=c.sha(trace_path),
            scalar_is_derived_legacy_eol_index=False,
            exact_extraction_run_and_observed_vs_extrapolated_flag_available=False)
        rows[name] = row
        for flag, truth in (("cells", True), ("scalar_present_valid", scalar_valid),
            ("full_overlap_coordinate_join_exact", complete_overlap_exact),
            ("prefix_coordinate_join_exact", prefix_exact), ("coordinate_certified_original_scalar_candidate", eligible),
            ("evidence_supported_official_scalar_auxiliary", eligible and classification == "supported_capacity_at_official_scalar_at_or_below_0p8")):
            by_domain[domain][flag] += int(truth)
        by_domain[domain][classification] += 1
    private = dict(status="ORIGINAL_SCALAR_LIFE_IDENTITY_AUDIT_COMPLETE", cells=rows,
        official_label_files=provenance,
        extraction_code=dict(absolute_path=str(extraction_code), sha256=c.sha(extraction_code)),
        loader_code=dict(absolute_path=str(loader_code), sha256=c.sha(loader_code)),
        exact_original_extraction_run_certified=False,
        original_threshold_and_extrapolation_policy="non_CALB:first_record_ratio_le_0p8_or_last20_linear_extrapolation_when_terminal_ratio_in_0p8_0p825;terminal_ge_0p825_excluded",
        neural_training_updates=0, new_scalar_labels_created=0,
        feature_loader_exposes_official_scalar=False)
    c.write(c.PRIVATE / "data" / "OFFICIAL_LIFE_LABEL_AUDIT.json", private)
    public = dict(status=private["status"], domain_rows=[dict(domain=k, **dict(v)) for k,v in sorted(by_domain.items())],
        label_file_sha256={domain: entry["sha256"] for domain,entry in provenance.items()},
        extraction_code_sha256=private["extraction_code"]["sha256"],
        loader_code_sha256=private["loader_code"]["sha256"],
        coordinate_axes=["raw_cycle_data_list_one_based_record_enum", "provided_cycle_number_attribute", "old_label_processed_row_one_based"],
        certification="raw_enum_to_native_attribute_to_inverse_processed_ordinal_mapping_join;full_available_overlap_and_prefix",
        independent_physical_RUL_certified=False, exact_original_extraction_run_certified=False,
        observed_vs_extrapolated_per_label_flag_in_official_JSON=False,
        capacity_evidence_is_diagnostic_not_new_label=True,
        original_threshold_and_extrapolation_policy=private["original_threshold_and_extrapolation_policy"],
        labels_will_only_supervise_authenticated_source_roles=True,
        original_trajectory_support_length_not_used_as_scalar_life=True,
        main_forecast_V1_1_support_unchanged=True, new_scalar_labels_created=0,
        model_training_started=False)
    c.write(c.PUBLIC / "OFFICIAL_LIFE_LABEL_AUDIT.json", public)
    return public
