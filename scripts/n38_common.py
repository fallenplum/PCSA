"""Reuse N35/N36 data, initialization, metrics, and selection contracts."""
from pathlib import Path
import sys, json, hashlib, gc, random
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import _bootstrap
import n35_common as prior
import n36_common as metrics_prior
from src.models.n38_multiscale import N38Model

OUT = ROOT / 'results/n38'
LOCK = ROOT / 'configs/N38_MULTISCALE_ENCODER_LOCK.json'
PARENT = ROOT.parent / '_n36_change_context_worktree'
sha = prior.sha
thash = prior.thash
jwrite = metrics_prior.jwrite
cwrite = prior.cwrite
taskname = prior.taskname
TASKS = json.loads((ROOT / 'configs/N36_LOCK.json').read_text())['tasks']
DATA = {}


class Dataset(prior.CachedDataset):
    def __getitem__(self, i):
        row = dict(self.rows[i])
        row.pop('eol_index', None)
        row.pop('cycle_permutation', None)
        row.pop('patch_permutation', None)
        return row


def get_data(task):
    key = taskname(task)
    if key not in DATA:
        DATA.clear()
        prior.n14.DATA_CACHE.clear()
        gc.collect()
        data, tr, va, inner, path, audit = prior.load_task(task)
        stats = prior.n1.fit_stats(data, tr)
        sets = {k: Dataset(data, ix, stats) for k, ix in [('train', tr), ('val', va), ('inner', inner)]}
        DATA[key] = sets, audit, sha(path), stats
    return DATA[key]


def build(cell, s, device):
    prior.seed(s)
    base = prior.n7.build_base(device)
    basehash = thash(base.state_dict())
    common = thash({k: v for k, v in base.state_dict().items()
                   if k.startswith(('position', 'history_blocks', 'history_norm', 'direct_head'))})
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    torch.manual_seed(s + 3800)
    model = N38Model(cell, base).to(device)
    torch.set_rng_state(rng)
    if crng is not None:
        torch.cuda.set_rng_state_all(crng)
    return model, basehash, common


def bdev(b, device):
    return prior.bdev(b, device)


def evaluate(model, loader, device):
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
            r, _ = metrics_prior.metrics(full.cpu().numpy(), b['target'].cpu().numpy(),
                                         mask.cpu().numpy(), b['battery_id'], b['dataset'])
            rows.extend(r)
    return rows, prior.n32.metric_summary(rows)
