"""Physical-unit preparation. Voltage masking precedes every voltage statistic."""
import numpy as np

RECORDS = 100
POINTS = 150
KNOTS = 12
DMAX = .45
OFFSET = .03
MIN_CURRENT = .01
MIN_DQ = 1e-7
MODES = ("full", "train_blocks", "evaluation_blocks")


def observation_segment(q, i, valid):
    """Find a contiguous same-sign, nonresetting Ah segment, by fixed span."""
    keep = np.flatnonzero(valid)
    if not len(keep):
        return keep
    breaks = (np.diff(keep) != 1) | (np.diff(q[keep]) < -MIN_DQ) | (i[keep[1:]] * i[keep[:-1]] <= 0)
    runs = np.split(keep, np.flatnonzero(breaks) + 1)
    return max(runs, key=lambda run: (len(run) >= 12, q[run[-1]] - q[run[0]], len(run)))


def geometry(raw, mask, already_discharge_positive=False):
    """Prepare V, A, Ah and conservative conditional timing support.

    The cache sign is charge-positive. Q increases in both retained phases.
    Time is a conditional local proxy, with an explicit unsupported flag.
    """
    raw, mask = np.asarray(raw)[:RECORDS], np.asarray(mask, dtype=bool)[:RECORDS]
    if raw.shape != (RECORDS, 2, POINTS, 3) or mask.shape != raw.shape[:-1]:
        raise ValueError("Expected the frozen 100 × 2 × 150 VIQ geometry")
    valid = mask & np.isfinite(raw[..., 1:]).all(-1)
    raw = np.where(valid[..., None], raw, 0).astype(np.float32)
    v, i, q = np.moveaxis(raw, -1, 0).copy()
    if not already_discharge_positive:
        i *= -1
    orientation = np.array([-1., 1.], dtype=np.float32)[None, :, None]
    valid &= (i * orientation) > 0
    masks = np.zeros_like(valid)
    for k, p in np.ndindex(RECORDS, 2):
        keep = observation_segment(q[k, p], i[k, p], valid[k, p])
        if len(keep) >= 12 and q[k, p, keep[-1]] - q[k, p, keep[0]] > 1e-5:
            masks[k, p, keep] = True
            q[k, p, keep] -= q[k, p, keep[0]]
    q = np.where(masks, q, 0)
    v, i = np.where(masks, v, 0), np.where(masks, i, 0)
    dq = np.diff(q, prepend=q[..., :1], axis=-1)
    prev_i = np.roll(i, 1, axis=-1)
    mean_i = (i + prev_i) * .5
    prev_valid = np.roll(masks, 1, axis=-1)
    prev_valid[..., 0] = False
    edge = masks & prev_valid
    timing = (edge & (dq > MIN_DQ) & (np.abs(mean_i) >= MIN_CURRENT)
              & (np.abs(i - prev_i) <= .25 * np.abs(mean_i)))
    dt = np.zeros_like(q)
    np.divide(3600 * dq, np.abs(mean_i), out=dt, where=timing)
    # Consecutive available points with too much inferred time are uncertain.
    timing &= (dt <= 300) & np.isfinite(dt)
    dt = np.where(timing, dt, 0)
    return dict(voltage=v, current=i, q=q, valid=masks, original_valid=valid, edge=edge,
                dt=dt, mean_i=np.where(timing, mean_i, 0), timing=timing)


def _blocks(valid, mode):
    held = np.zeros_like(valid)
    if mode == "full":
        return held
    if mode not in MODES:
        raise ValueError(mode)
    for k, p in np.ndindex(RECORDS, 2):
        indices = np.flatnonzero(valid[k, p])
        if len(indices) < 32:
            continue
        width = max(5, int(.14 * len(indices)))
        fraction = (.19 + .06 * ((k + p) % 3)) if mode == "train_blocks" else (.32 + .06 * ((k+p) % 3))
        first = int(len(indices) * fraction)
        held[k, p, indices[first:first + width]] = True
    return held


def _reference_indices(valid):
    coverage = valid[:20].sum(-1) >= 16
    common = np.flatnonzero(coverage.all(-1))
    available = np.flatnonzero(coverage.any(-1))
    return int(common[0] if len(common) else available[0] if len(available) else 0)


def make_view(geo, mode):
    """Produce model inputs and a target kept outside the forward interface."""
    q, valid = geo["q"], geo["valid"]
    held = _blocks(valid, mode)
    visible = valid & ~held & np.isfinite(geo["voltage"])
    voltage = np.where(visible, geo["voltage"], 0)
    idx = _reference_indices(visible)
    span = q.max(-1)
    ref_span = span[idx].copy()
    ref_q = np.zeros((2, KNOTS), dtype=np.float32)
    ref_v, ref_i = np.zeros_like(ref_q), np.zeros_like(ref_q)
    knot_index = np.zeros_like(ref_q, dtype=np.int16)
    knot_frac = np.zeros_like(ref_q)
    ref_valid = np.zeros((2, KNOTS - 1), dtype=bool)
    for p in range(2):
        j = np.flatnonzero(visible[idx, p])
        if len(j) < 16 or span[idx, p] <= 1e-5:
            ref_span[p] = 0
            continue
        x, first_index = np.unique(q[idx, p, j], return_index=True)
        j = j[first_index]
        if len(x) < 4:
            ref_span[p] = 0
            continue
        knots = np.linspace(x[0], x[-1], KNOTS)
        ref_q[p] = knots
        ref_v[p] = np.interp(knots, x, voltage[idx, p, j])
        ref_i[p] = np.interp(knots, x, geo["current"][idx, p, j])
        # Store indices in the local segment for the reference-polarization correction.
        full_idx = np.flatnonzero(valid[idx, p])
        full_x = np.maximum.accumulate(q[idx, p, full_idx])
        upper = np.clip(np.searchsorted(full_x, knots, side="right"), 1, len(full_idx) - 1)
        left, right = full_x[upper - 1], full_x[upper]
        knot_index[p] = full_idx[upper - 1]
        knot_frac[p] = np.divide(knots - left, right - left,
                                out=np.zeros_like(knots), where=(right > left)).clip(0, 1)
        gap = np.diff(x) > .20 * ref_span[p]
        for k, (l, r) in enumerate(zip(knots[:-1], knots[1:])):
            ref_valid[p, k] = not np.any(gap & (x[:-1] < r) & (x[1:] > l))
    start, stop = ref_q[:, :1], ref_q[:, -1:]
    step = (stop - start) / (KNOTS - 1)
    denom = np.where(step > 0, step, 1)
    # Geometry mask uses the entire admissible d/offset range, so the model
    # cannot reduce voltage loss by moving the evaluation coordinates outside.
    safe_low = q - OFFSET * ref_span[None, :, None]
    safe_high = q / (1 - DMAX) + OFFSET * ref_span[None, :, None]
    safe_low[idx] = safe_high[idx] = q[idx]
    low_bin = np.floor((safe_low - start) / denom).astype(int).clip(0, KNOTS - 2)
    high_bin = np.floor((safe_high - start) / denom).astype(int).clip(0, KNOTS - 2)
    cumulative = np.concatenate((np.zeros((2, 1), dtype=int), np.cumsum(~ref_valid, axis=-1)), axis=-1)
    invalid_path = cumulative[np.arange(2)[None, :, None], high_bin + 1] - cumulative[np.arange(2)[None, :, None], low_bin]
    support = (valid & (step > 0) & (invalid_path == 0)
               & (safe_low >= start) & (safe_high <= stop))

    def reduce_mean(values, mask):
        return (values * mask).sum(-1) / np.maximum(mask.sum(-1), 1)

    true_voltage = np.where(np.isfinite(geo["voltage"]), geo["voltage"], 0)
    i_scale = np.abs(geo["current"])
    sensitivity = (q / np.maximum(span[..., None], 1e-8)).clip(0, 1)
    quarters = [(sensitivity >= start) & (sensitivity < stop) & visible
                for start, stop in ((0,.25),(.25,.5),(.5,.75),(.75,1.00001))]
    values = [np.log1p(span), np.log1p(reduce_mean(i_scale, valid)),
              np.log1p(np.max(i_scale, axis=-1)), np.log1p(geo["dt"].sum(-1)),
              np.log1p((geo["current"]**2 * geo["dt"]).sum(-1)),
              valid.mean(-1), geo["timing"].mean(-1), visible.mean(-1)]
    values.extend(reduce_mean(voltage, m)/5 for m in quarters)
    values.extend(m.mean(-1) for m in quarters)
    features = np.stack(values, axis=-1).reshape(RECORDS, -1).astype(np.float32)
    return dict(features=features, gt_voltage=true_voltage,
                voltage_mask=held & support & np.isfinite(geo["voltage"]), covered_mask=support, held=held,
                q=q, current=geo["current"], dt=geo["dt"], mean_i=geo["mean_i"],
                valid=valid, timing=geo["timing"], ref_idx=np.asarray(idx, dtype=np.int16),
                ref_span=ref_span, ref_q=ref_q, ref_v=ref_v, ref_i=ref_i,
                knot_index=knot_index, knot_frac=knot_frac)
