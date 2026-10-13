"""Observable prefix features. No target, EOL or dataset identity arguments."""
import torch


def reference_change(curves, mask):
    x = curves[:, :100, :3].float()
    valid = mask[:, :100].bool()
    # Per-coordinate median-winsorized mean over the fixed first five slots.
    # A missing cycle is never treated as observed zero current.
    first = x[:, :5].masked_fill(~valid[:, :5, None, None], float('nan'))
    low = torch.nanquantile(first, .25, dim=1, keepdim=True)
    high = torch.nanquantile(first, .75, dim=1, keepdim=True)
    ref = torch.nanmean(torch.maximum(torch.minimum(first, high), low), dim=1, keepdim=True)
    if not torch.isfinite(ref).all():
        raise ValueError('BLOCKED_NO_VALID_EARLY_REFERENCE')
    delta = (x - ref) * valid[:, :, None, None].float()
    return ref, delta


def masked_mean(x, mask, start=0, stop=100):
    w = mask[:, start:stop].to(x.dtype)
    while w.ndim < x.ndim:
        w = w.unsqueeze(-1)
    return (x[:, start:stop] * w).sum(1) / w.sum(1).clamp_min(1)


def slope(x, mask):
    t = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[None, :].expand(x.shape[:2])
    w = mask.to(x.dtype)
    tc = t - (t * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1)
    wt = w * tc
    while wt.ndim < x.ndim:
        wt = wt.unsqueeze(-1)
    denominator = (w * tc.square()).sum(1).clamp_min(1)
    while denominator.ndim < x.ndim-1:
        denominator = denominator.unsqueeze(-1)
    return (x * wt).sum(1) / denominator


def public_soh(soh, mask):
    y = soh[:, :100].float()
    return torch.stack([y[:, 0], y[:, 99], masked_mean(y, mask),
                        masked_mean(y, mask, 0, 5), masked_mean(y, mask, 90, 100),
                        slope(y, mask), slope(y[:, 90:100], mask[:, 90:100]),
                        masked_mean((y-y[:, 99:100]).square(), mask)], -1)


def descriptors(curves, mask):
    ref, delta = reference_change(curves, mask)
    # Fifteen operational intervals, fixed length twenty. Not verified SOC.
    b = curves.shape[0]
    patches = delta.reshape(b, 100, 3, 15, 20)
    means = patches.mean(-1)
    amplitudes = patches.amax(-1) - patches.amin(-1)
    d = torch.cat([masked_mean(means, mask).flatten(1),
                   masked_mean(means, mask, 90, 100).flatten(1),
                   slope(means, mask).flatten(1),
                   masked_mean(amplitudes, mask).flatten(1),
                   masked_mean(means.square(), mask).sqrt().flatten(1)], -1)
    r = ref.reshape(b, 3, 15, 20)
    c = torch.cat([r.mean(-1).flatten(1), r.std(-1, unbiased=False).flatten(1),
                   r.amin(-1).flatten(1), r.amax(-1).flatten(1)], -1)
    raw = curves[:, :100, :3].reshape(b, 100, 3, 15, 20)
    a = torch.cat([masked_mean(raw.mean(-1), mask).flatten(1),
                   masked_mean(raw.std(-1, unbiased=False), mask).flatten(1),
                   masked_mean(raw.mean(-1), mask, 90, 100).flatten(1),
                   slope(raw.mean(-1), mask).flatten(1)], -1)
    return d, c, a


def derangement(ids, domains):
    """Stable one-to-one map, independent of row ordering/global RNG."""
    groups = {}
    if len(set(ids)) != len(ids):
        raise ValueError('DUPLICATE_BATTERY_ID')
    for i, d in enumerate(domains):
        groups.setdefault(str(d), []).append(i)
    donor = list(range(len(ids))); singleton = []
    for d, group in groups.items():
        group = sorted(group, key=lambda i: ids[i])
        if len(group) == 1:
            singleton.extend(group)
        else:
            for i, j in zip(group, group[1:]+group[:1]):
                donor[i] = j
    return donor, singleton
