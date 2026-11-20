"""Audit source-prefix electrical support without opening any SOH label archives."""

import csv

import numpy as np

from scripts.shared_degradation_state_v1.data import ROOT, PRIVATE, load_physical, read, sha, write


TAG = "electrode_sensitive_update_v1"
RESEARCH, RESULTS = ROOT / "research" / TAG, ROOT / "results" / TAG
BINDING = PRIVATE / "BINDING_PRIVATE.json"
FOLDS = ("ISU_ILCC", "MATR")
ROLE_KEYS = dict(train="source_train_ids", val="source_validation_ids")
RECORDS = (1, 5, 10, 20, 40, 60, 80, 100)
PHASE_SIGNS = (1, -1)
ABSOLUTE_WINDOWS_AH = {"old_probe_window": (.0671, 1.0604), "extended_probe_window": (1.06, 2.)}
RESET_TOLERANCE_AH, DISTANCE_TOLERANCE_AH = 1e-7, 1e-8
MIN_POINTS, MIN_DISTINCT_Q = 16, 12
MAX_STEP_FRACTION = .15
CC_ABSOLUTE_FLOOR_A, CC_RELATIVE_TOLERANCE = .01, .05


def groups(first, last, cuts):
    endpoints = [first, *cuts, last]
    return zip(endpoints[:-1], endpoints[1:])


def support(record, mask, sign):
    voltage, current, charge = np.asarray(record, np.float64).T
    finite = np.isfinite(voltage) & np.isfinite(current) & np.isfinite(charge)
    visible = mask & finite
    directed = visible & (current * sign > 0.)
    edge = directed[:-1] & directed[1:]
    step = np.diff(charge)
    connected = edge & (step >= -RESET_TOLERANCE_AH)
    starts = np.flatnonzero(directed & ~np.r_[False, connected])
    ends = np.flatnonzero(directed & ~np.r_[connected, False]) + 1
    viable = []
    for first, last in zip(starts, ends):
        span = charge[last - 1] - charge[first]
        if last - first < MIN_POINTS or span < DISTANCE_TOLERANCE_AH:
            continue
        jumps = first + 1 + np.flatnonzero(step[first:last - 1] > MAX_STEP_FRACTION * span)
        for left, right in groups(first, last, jumps):
            if right - left < MIN_POINTS:
                continue
            q_run = charge[left:right]
            # Use a running maximum to ignore sub-tolerance jitter among duplicates.
            distinct_q = int(np.sum(np.diff(np.maximum.accumulate(q_run)) > DISTANCE_TOLERANCE_AH)) + 1
            width = float(q_run[-1] - q_run[0])
            if (distinct_q < MIN_DISTINCT_Q or width < DISTANCE_TOLERANCE_AH
                    or np.max(step[left:right - 1]) > MAX_STEP_FRACTION * width):
                continue
            i_run = current[left:right]
            median = np.median(i_run)
            cc = np.max(np.abs(i_run - median)) <= max(CC_ABSOLUTE_FLOOR_A, CC_RELATIVE_TOLERANCE * abs(median))
            viable.append(dict(start=float(q_run[0]), stop=float(q_run[-1]), width=width,
                               points=int(right-left), distinct_q=distinct_q, cc=bool(cc), left=int(left)))
    best = max(viable, key=lambda s: (s["width"], s["distinct_q"], -s["left"])) if viable else None
    return dict(run=best, qualified_runs=len(viable), raw_points=int(mask.sum()),
                finite_points=int(visible.sum()), same_sign_points=int(directed.sum()),
                other_sign_points=int((visible & (current * sign < 0.)).sum()),
                zero_current_points=int((visible & (current == 0.)).sum()),
                raw_adjacent_same_sign_edges=int(edge.sum()),
                decreasing_edges=int((edge & (step < -RESET_TOLERANCE_AH)).sum()))


def summarize_range(ranges, window):
    left, right = window
    return sum(a <= left and b >= right for a, b in ranges)


def intersection(ranges):
    if not ranges:
        return None, None, None
    lo, hi = max(r[0] for r in ranges), min(r[1] for r in ranges)
    return float(lo), float(hi), float(max(hi-lo, 0.))


def pct(values, quantile):
    return float(np.quantile(values, quantile)) if len(values) else None


def snapshot_rows(samples, fold, role, names):
    for phase in range(2):
        for record in RECORDS:
            entries = [samples[name][record, phase] for name in names]
            runs = [x["run"] for x in entries if x["run"] is not None]
            stored = [(x["start"], x["stop"]) for x in runs]
            local = [(0., x["width"]) for x in runs]
            lo, hi, width = intersection(stored)
            row = dict(fold=fold, role=role, phase=phase, record=record, total_source_cells=len(names),
                       cells_with_original_mask=sum(x["raw_points"] > 0 for x in entries),
                       cells_with_supported_run=len(runs), cells_with_constant_current_best_run=sum(x["cc"] for x in runs),
                       supported_runs=sum(x["qualified_runs"] for x in entries),
                       selected_run_median_points=pct([x["points"] for x in runs], .5),
                       stored_start_median_Ah=pct([x["start"] for x in runs], .5),
                       stored_stop_median_Ah=pct([x["stop"] for x in runs], .5),
                       run_span_p10_Ah=pct([x["width"] for x in runs], .1),
                       run_span_p50_Ah=pct([x["width"] for x in runs], .5),
                       run_span_p90_Ah=pct([x["width"] for x in runs], .9),
                       all_supported_stored_Q_lower_Ah=lo, all_supported_stored_Q_upper_Ah=hi,
                       all_supported_stored_Q_overlap_Ah=width,
                       all_supported_local_q_overlap_Ah=intersection(local)[2])
            for key in ("raw_points", "finite_points", "same_sign_points", "other_sign_points", "zero_current_points",
                        "raw_adjacent_same_sign_edges", "decreasing_edges"):
                row[key] = sum(x[key] for x in entries)
            for label, window in ABSOLUTE_WINDOWS_AH.items():
                row[f"{label}_stored_Q_cells"] = summarize_range(stored, window)
                row[f"{label}_local_q_cells"] = summarize_range(local, window)
            yield row


def common_rows(samples, fold, role, names):
    for phase in range(2):
        stored, local, full, only_some = [], [], 0, 0
        for name in names:
            runs = [samples[name][position, phase]["run"] for position in RECORDS]
            observed = [run for run in runs if run is not None]
            only_some += int(bool(observed))
            if len(observed) != len(RECORDS):
                continue
            full += 1
            lo, hi, _ = intersection([(run["start"], run["stop"]) for run in observed])
            stored.append((lo, hi))
            local.append((0., min(run["width"] for run in observed)))
        stored_widths = [max(0., hi-lo) for lo, hi in stored]
        row = dict(fold=fold, role=role, phase=phase, total_source_cells=len(names),
                   cells_with_some_selected_records=only_some, cells_with_all_selected_records=full,
                   cells_with_positive_stored_Q_overlap=sum(w > 0 for w in stored_widths),
                   stored_Q_overlap_median_Ah=pct(stored_widths, .5),
                   local_q_overlap_p10_Ah=pct([hi for _, hi in local], .1),
                   local_q_overlap_median_Ah=pct([hi for _, hi in local], .5),
                   local_q_overlap_p90_Ah=pct([hi for _, hi in local], .9))
        for label, window in ABSOLUTE_WINDOWS_AH.items():
            row[f"{label}_stored_Q_cells"] = summarize_range(stored, window)
            row[f"{label}_local_q_cells"] = summarize_range(local, window)
        yield row


def source_jobs(binding):
    if binding["physical_units"] != ["V", "A", "Ah"]:
        raise ValueError("Physical feature units changed")
    for fold in FOLDS:
        row = binding["folds"][fold]
        if sha(row["split_path"]) != row["split_sha256"]:
            raise ValueError("Frozen source split changed")
        split = read(row["split_path"])
        if split["outer_test_dataset"] != fold or set(split["train"]).intersection(split["val"]):
            raise ValueError("Frozen role separation changed")
        for role, key in ROLE_KEYS.items():
            if (split[role] != row[key] or len(set(row[key])) != len(row[key])
                    or any(binding["cells"][name]["domain"] == fold for name in row[key])):
                raise ValueError("Unexpected cell in a source role")
            yield fold, role, row[key], row["split_sha256"]


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def acceptance():
    q = np.linspace(0., 2., 150)
    trace = np.stack((3.5 + q*.03, -np.ones_like(q), q), axis=-1)
    keep = np.ones(len(q), dtype=bool)
    assert support(trace, keep, -1)["run"]["width"] == 2.
    assert support(trace, keep, 1)["run"] is None
    keep[50:70] = False
    assert 1. < support(trace, keep, -1)["run"]["width"] < 1.1
    changed = trace.copy()
    changed[~keep] = np.nan
    assert support(trace, keep, -1) == support(changed, keep, -1)
    reset = trace.copy()
    reset[75:, 2] -= 1.
    assert support(reset, np.ones(len(q), bool), -1)["decreasing_edges"] == 1


def run():
    acceptance()
    binding = read(BINDING)
    jobs = list(source_jobs(binding))
    lock_path = RESEARCH / "REAL_SUPPORT_LOCK.json"
    lock = dict(status="FROZEN_SOURCE_PHYSICAL_SUPPORT", binding_sha256=sha(BINDING), code_sha256=sha(__file__),
                split_sha256={fold: digest for fold, _, _, digest in jobs}, folds=list(FOLDS), roles=list(ROLE_KEYS),
                records_1based=list(RECORDS), phase_current_signs=list(PHASE_SIGNS), min_points=MIN_POINTS,
                min_distinct_Q_points=MIN_DISTINCT_Q, max_step_fraction=MAX_STEP_FRACTION,
                q_reset_tolerance_Ah=RESET_TOLERANCE_AH, min_Q_increment_Ah=DISTANCE_TOLERANCE_AH,
                constant_current_absolute_floor_A=CC_ABSOLUTE_FLOOR_A,
                constant_current_relative_tolerance=CC_RELATIVE_TOLERANCE, windows_Ah=ABSOLUTE_WINDOWS_AH,
                threshold_basis="16 points retains the previous visible reference floor. Twelve distinct points and the 15% max gap follow the prior strict load-support audit. The two Ah windows come from the fixed simulator coverage audit.",
                geometry="Same direction and finite V/I/Q inside original contiguous point masks. Reset or large Q step cuts a segment. Pick the widest supported run and break ties by distinct points and earliest position.",
                coordinate="Stored physical Q in Ah and Q minus first retained point within that phase segment. Neither coordinate supplies an absolute electrode state or a common SOC.")
    # JSON stores tuples as arrays. Match that encoding before checking an existing lock.
    lock["windows_Ah"] = {name: list(interval) for name, interval in ABSOLUTE_WINDOWS_AH.items()}
    if lock_path.exists() and read(lock_path) != lock:
        raise ValueError("The existing real support lock differs")
    if not lock_path.exists():
        write(lock_path, lock)
    specimens = {name for _, _, names, _ in jobs for name in names}
    data = {}
    for name in sorted(specimens):
        raw, mask = load_physical(name, binding["cells"][name])
        if raw.shape != (100, 2, 150, 3) or mask.shape != raw.shape[:-1] or mask.dtype != np.bool_:
            raise ValueError("Frozen physical cache geometry changed")
        data[name] = {(position, phase): support(raw[position - 1, phase], mask[position - 1, phase], sign)
                      for position in RECORDS for phase, sign in enumerate(PHASE_SIGNS)}
    snapshots, common = [], []
    for fold, role, names, _ in jobs:
        snapshots.extend(snapshot_rows(data, fold, role, names))
        common.extend(common_rows(data, fold, role, names))
    first, second = RESULTS / "REAL_SUPPORT_BY_RECORD.csv", RESULTS / "REAL_SUPPORT_COMMON_ACROSS_SNAPSHOTS.csv"
    table(first, snapshots)
    table(second, common)
    receipt = dict(status="COMPLETE", lock_sha256=sha(lock_path), source_cell_contexts=sum(len(x[2]) for x in jobs),
                   distinct_cells_seen_as_source_at_least_once=len(specimens), source_record_snapshots_per_phase=len(RECORDS),
                   files={p.name: sha(p) for p in (first, second)}, record_rows=len(snapshots), phase_intersection_rows=len(common),
                   overlapping_folds="Each fold and role is summarized separately. The same battery may be source in both folds.",
                   engineering_scope="Prefix and curve support audit only. Shared Ah is insufficient to establish an electrode OCP match, load separation, local rank after nuisance projection, or identifiable states.",
                   measured_labels_read=0, target_archives_opened=0, optimizer_updates=0)
    write(RESEARCH / "REAL_SUPPORT_RECEIPT.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    run()
