"""Audit whether the frozen VIQ prefix contains matched discharge load contrasts."""
import csv
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .data import FOLDS, PRIVATE, ROOT, load_physical, read, sha, write


TAG = "electrode_load_separation_v1"
PUBLIC = ROOT / "results" / TAG
RESEARCH = ROOT / "research" / TAG
BLOCKS = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100))


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    current: float
    record: int


def segments(raw, mask, relative_tolerance):
    """Only use a contiguous prefix of the observed discharge segment."""
    result = {}
    for k, (record, valid) in enumerate(zip(raw[:, 1], mask[:, 1])):
        keep = np.flatnonzero(valid)
        if keep.size < 12:
            continue
        v, i, q = record[keep].T.astype(np.float64)
        i = -i  # historical cache is charge-positive
        seed = np.median(i[:5])
        tolerance = max(.01, relative_tolerance*seed)
        invalid = (i <= .01) | (np.abs(i-seed) > tolerance)
        invalid[1:] |= (np.diff(keep) != 1) | (np.diff(q) < -1e-7)
        stop = int(np.flatnonzero(invalid)[0]) if invalid.any() else len(i)
        if stop < 12:
            continue
        unique_q = np.unique(q[:stop])
        if len(unique_q) < 12:
            continue
        span = unique_q[-1] - unique_q[0]
        if span <= 1e-5 or np.diff(unique_q).max() > .15*span:
            continue
        result[k] = Segment(float(unique_q[0]), float(unique_q[-1]), float(np.median(i[:stop])), k)
    return result


def overlap(*segs):
    return min(s.end for s in segs)-max(s.start for s in segs)


def aligned(*segs):
    smallest_span = min(s.end-s.start for s in segs)
    return (overlap(*segs) >= .5*smallest_span and
            np.ptp([s.start for s in segs]) <= .05*smallest_span)


def pairs(curves, start, stop, gap):
    local = [seg for k, seg in curves.items() if start <= k < stop]
    pairs_by_block, separated = [], 0
    for a, b in combinations(local, 2):
        if b.record-a.record > gap:
            continue
        low, high = sorted((a, b), key=lambda s: s.current)
        if high.current-low.current < max(.10, .20*high.current):
            continue
        separated += 1
        if aligned(low, high):
            pairs_by_block.append((low, high))
    return pairs_by_block, separated


def paired_support(curves, gap):
    windows = [pairs(curves, start, stop, gap) for start, stop in BLOCKS]
    reference, reference_pairs_separated = windows[0]
    rows = []
    for (start, stop), (legacy, separated_in_window) in zip(BLOCKS[1:], windows[1:]):
        best = 0.
        for a0, a1 in reference:
            for b0, b1 in legacy:
                if (abs(a0.current-b0.current) <= max(.03,.05*max(a0.current,b0.current))
                        and abs(a1.current-b1.current) <= max(.03,.05*max(a1.current,b1.current))
                        and aligned(a0,a1,b0,b1)):
                    best = max(best, overlap(a0,a1,b0,b1))
        rows.append(dict(cutoff=stop, reference_separated=bool(reference_pairs_separated),
                         query_separated=bool(separated_in_window), reference_aligned=bool(reference),
                         query_aligned=bool(legacy), both_current_levels_matched=best>0.,
                         matched_absolute_Ah=best, near_cc=sum(start <= k < stop for k in curves)))
    return rows


def synthetic_acceptance():
    raw = np.zeros((100,2,150,3), np.float64)
    mask = np.zeros(raw.shape[:-1], bool)
    q = np.linspace(0,2,150)
    for record, current in ((0, .5), (1, 1.), (20, .5), (21,1.)):
        raw[record,1] = np.stack((4.-q*.2, -np.full_like(q,current),q), -1)
        mask[record,1] = True
    before = paired_support(segments(raw,mask,.05), 5)
    assert before[0]["matched_absolute_Ah"] == 2 and not before[1]["both_current_levels_matched"]
    raw[40:] = np.nan
    mask[40:] = False
    after = paired_support(segments(raw,mask,.05), 5)
    assert before[0] == after[0]
    mask[21,1] = True
    raw[21,1,:,2] += .25
    assert not paired_support(segments(raw,mask,.05), 5)[0]["both_current_levels_matched"]


def run():
    synthetic_acceptance()
    binding = PRIVATE / "BINDING_PRIVATE.json"
    data = read(binding)
    if data["domain_counts"] != FOLDS or data["physical_units"] != ["V", "A", "Ah"]:
        raise ValueError("Incompatible physical input contract")
    modes = {"nearby_5pct": (.05, 5), "within_block_10pct": (.10, 19)}
    lock = RESEARCH/"REAL_SUPPORT_LOCK.json"
    spec = dict(source_sha256=sha(__file__), binding_sha256=sha(binding),
                input="record 1–100 physical VIQ and original point mask, discharge only",
                blocks_1based=[[a+1,b] for a,b in BLOCKS], modes={k:list(v) for k,v in modes.items()},
                cc_current_tolerance_floor_A=.01, min_distinct_Q_points=12, max_q_gap_fraction=.15,
                min_between_level_difference_A=.10, min_between_level_relative_difference=.20,
                within_level_cross_block_tolerance_A=.03, within_level_cross_block_relative_tolerance=.05,
                overlap_at_least_fraction_of_shortest=.5, starting_Q_spread_at_most_fraction=.05,
                role="Input-only rollout feasibility. Record proximity is a health-matching proxy.",
                target_labels_read=0, neural_updates=0)
    if lock.exists() and read(lock) != spec:
        raise ValueError("Real support lock differs")
    if not lock.exists():
        write(lock,spec)
    counts = {}
    totals = {}
    for name, identity in sorted(data["cells"].items()):
        raw, mask = load_physical(name, identity)
        domain = identity["domain"]
        for mode, (tolerance, gap) in modes.items():
            view = paired_support(segments(raw, mask, tolerance), gap)
            for item in view:
                group = mode, domain, item.pop("cutoff")
                stat = counts.setdefault(group, dict(cells=0, near_cc_records=0, with_near_cc=0,
                                         reference_separated=0, query_separated=0, reference_aligned=0,
                                         query_aligned=0, both_current_levels_matched=0))
                stat["cells"] += 1
                near = item.pop("near_cc")
                stat["near_cc_records"] += near
                stat["with_near_cc"] += near > 0
                item.pop("matched_absolute_Ah")
                for k, val in item.items():
                    stat[k] += int(val)
            key = mode, domain
            totals[key] = totals.get(key,0)+int(any(row["both_current_levels_matched"] for row in view))
    rows = [dict(mode=mode, domain=domain, cutoff=cutoff, **stat, cells_any_window_matched=totals[mode,domain])
            for (mode,domain,cutoff),stat in sorted(counts.items())]
    for mode in modes:
        for cutoff in (40,60,80,100):
            assert sum(z["cells"] for z in rows if z["mode"]==mode and z["cutoff"]==cutoff) == 576
    PUBLIC.mkdir(parents=True, exist_ok=True)
    result = PUBLIC/"REAL_PREFIX_LOAD_SUPPORT.csv"
    with result.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(status="COMPLETE", lock_sha256=sha(lock), result_sha256=sha(result), cells=576,
                   matched_cells_at_any_window={m:sum(totals[m,d] for d in FOLDS) for m in modes},
                   target_labels_read=0, neural_updates=0, cases_passing_synthetic_invariants=3)
    write(RESEARCH/"REAL_SUPPORT_RECEIPT.json", summary)
    print(summary,flush=True)


if __name__ == "__main__":
    run()
