"""Mask-safe dense/query loss and the specified local-change/detail losses."""
import torch


def clean_valid(prediction, target, mask):
    if mask.dtype != torch.bool or prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("Prediction/label/mask shape mismatch")
    valid = mask.bool()
    if not torch.isfinite(prediction[valid]).all() or not torch.isfinite(target[valid]).all():
        raise ValueError("Nonfinite value on a valid target")
    return torch.where(valid, prediction.float(), 0.), torch.where(valid, target.float(), 0.), valid


def safe_masked_mse(prediction, target, mask):
    p, y, valid = clean_valid(prediction, target, mask)
    return (p-y).square().sum()/valid.sum().clamp_min(1)


def local_delta_loss(prediction, target, mask):
    p, y, valid = clean_valid(prediction, target, mask)
    zero = p.sum()*0.
    losses = []
    diagnostics = {}
    for width in (16, 64, 256, 512):
        length = p.shape[1]//(2*width)*(2*width)
        pp = p[:, :length].reshape(p.shape[0], -1, 2, width)
        yy = y[:, :length].reshape(y.shape[0], -1, 2, width)
        vv = valid[:, :length].reshape(valid.shape[0], -1, 2*width).all(-1)
        delta_p = pp[:, :, 1].mean(-1)-pp[:, :, 0].mean(-1)
        delta_y = yy[:, :, 1].mean(-1)-yy[:, :, 0].mean(-1)
        count = int(vv.sum())
        item = safe_masked_mse(delta_p, delta_y, vv) if length else zero
        losses.append(item)
        diagnostics[str(width)] = {"valid_pairs": count, "mse": float(item.detach()) if count else None}
    return torch.stack(losses).mean(), diagnostics


def detail_penalty(coefficients, prior):
    return (coefficients[:, 8:].square()*prior["energy"].to(coefficients.device)*prior["weights"].to(coefficients.device)).sum(-1).mean()


def objective(output, target, mask, variant, prior):
    from .model import dense_future
    if not mask.bool().any():
        raise ValueError("NO_VALID_LABELS_SKIP_BATCH_WITHOUT_OPTIMIZER_STEP")
    if variant == "F_QUERY":
        import numpy as np
        query = torch.tensor(np.rint(np.linspace(100, 4999, 128)).astype(np.int64)-100, device=target.device)
        return safe_masked_mse(output.queries, target[:, query], mask[:, query]), {}
    dense = dense_future(output.queries)
    point = safe_masked_mse(dense, target, mask)
    if variant == "H_FULL":
        delta, diagnostic = local_delta_loss(dense, target, mask)
        support = detail_penalty(output.coefficients, prior)
        return point+.1*delta+.001*support, {"point": point, "delta": delta, "support": support, "delta_support": diagnostic}
    return point, {"point": point}
