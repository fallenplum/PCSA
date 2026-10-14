"""N39 reuses the exact N38 RAW+SOH data, initialization and metric path."""
from pathlib import Path
import sys, torch, json, gc, random, hashlib
import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n38_common as n38
from src.models.n39_joint_decoder import N39Model

prior = n38.prior
metrics_prior = n38.metrics_prior
sha, thash, jwrite, cwrite = n38.sha, n38.thash, n38.jwrite, n38.cwrite
taskname, TASKS, get_data, bdev = n38.taskname, n38.TASKS, n38.get_data, n38.bdev
OUT = ROOT / 'results/n39'
LOCK = ROOT / 'configs/N39_JOINT_DECODER_LOCK.json'
PARENT = ROOT.parent / '_n38_multiscale_encoder_worktree'


def build(cell, s, device):
    prior.seed(s)
    base = prior.n7.build_base(device)
    initial = thash(base.state_dict())
    common = thash({k: v for k, v in base.state_dict().items()
                   if k.startswith(('cycle_encoder', 'position', 'history_blocks', 'history_norm'))})
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    torch.manual_seed(s + 3900)
    model = N39Model(cell, base).to(device)
    torch.set_rng_state(rng)
    if crng is not None:
        torch.cuda.set_rng_state_all(crng)
    return model, initial, common


def evaluate(model, loader, device, include_horizons=False):
    model.eval()
    rows = []
    with torch.no_grad():
        for raw in loader:
            b = bdev(raw, device)
            q, _ = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
            if not torch.isfinite(q).all():
                raise RuntimeError('NONFINITE_INFERENCE')
            full = prior.n1a.interpolate_queries(q.float(), model.query_positions.float(), 5000)
            mask = b['target_mask'].clone()
            mask[:, :100] = False
            pred, target, valid = full.cpu().numpy(), b['target'].cpu().numpy(), mask.cpu().numpy()
            r, _ = metrics_prior.metrics(pred, target, valid, b['battery_id'], b['dataset'])
            if include_horizons:
                # Extra descriptive strata only; selection retains original MAPE.
                real_pred, real_target = .8 + .2 * pred, .8 + .2 * target
                for i, row in enumerate(r):
                    for label, start, end in [('h1_100', 100, 200), ('h101_500', 200, 600),
                                              ('h501_plus', 600, 5000), ('h1001_plus', 1100, 5000)]:
                        take = valid[i, start:end].astype(bool)
                        row[label + '_points'] = int(take.sum())
                        row[label + '_mape_percent'] = (float(100 * np.mean(
                            np.abs(real_pred[i, start:end][take] - real_target[i, start:end][take]) /
                            np.maximum(np.abs(real_target[i, start:end][take]), 1e-8))) if take.any() else None)
            rows.extend(r)
    return rows, prior.n32.metric_summary(rows)


def decoder_diagnostics(model, loader, device):
    model.eval()
    b = bdev(next(iter(loader)), device)
    with torch.no_grad():
        pred, reps = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
        out = {'scope': 'selected checkpoint; first source-validation batch only',
               'prediction_points': 128, 'future_labels_provided_to_decoder': False,
               'mean_adjacent_query_change_soh_pp': float(20 * pred.diff(dim=1).abs().mean()),
               'decoder_parameter_l2': float(torch.sqrt(sum(p.float().square().sum()
                    for p in model.base.direct_head.parameters())))}
        decoder = model.base.direct_head
        if hasattr(decoder, 'node_features'):
            nodes = decoder.node_features(reps['history_pooled'], model.query_positions)
            changed = nodes.clone()
            changed[:, 64, :] += torch.linspace(-.01, .01, nodes.shape[-1], device=device)
            a, c = decoder.decode_features(nodes), decoder.decode_features(changed)
            keep = torch.ones(128, dtype=torch.bool, device=device); keep[64] = False
            out.update(future_node_shape=list(nodes.shape),
                       other_query_response_to_single_node_perturbation_soh_pp=float(20 * (c[:, keep] - a[:, keep]).abs().mean()),
                       perturbation='add fixed [-.01,.01] feature vector at query64; other coordinates/history unchanged',
                       interpretation='architectural interaction check, not a physical or causal explanation')
    return out
