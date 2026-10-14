"""Use frozen N40 inputs, metric, initialization and training machinery."""
from n40_common import *
import n40_common as old
from src.models.n41_mechanism import (
    PointwiseQKV, NoPreviewDecoder, HomogeneousDecoder, FixedHalfDecoder)
from src.models.n39_joint_decoder.revision import trajectory_preview
from src.models.n39_joint_decoder.model import coordinate_features

OUT = ROOT / 'results/n41'
LOCK = ROOT / 'configs/N41_MECHANISM_LOCK.json'
LABELS = {
    'A0': 'SADT', 'A1': 'E3 Full', 'A2': 'No Joint / N39 D3R',
    'A3': 'No MLP / N39 D1R', 'A4': 'No future attention (matched pointwise QKV)',
    'A5': 'No joint coarse preview (matched coordinate projection)',
    'A6': 'Dual Joint', 'A7': 'Dual MLP', 'A8': 'N40 E5 matched single MLP',
    'A9': 'E3 fixed half fusion',
}


def build(cell, seed, device):
    if cell in ('A0', 'A1', 'A2', 'A3', 'A8'):
        return old.build({'A0':'E0','A1':'E3','A2':'E2','A3':'E1','A8':'E5'}[cell], seed, device)
    model, initial, shared = old.build('E3', seed, device)
    d = model.base.direct_head
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    if cell == 'A4':
        for block in d.joint_blocks:
            block.attention = PointwiseQKV(block.attention)
    elif cell == 'A5':
        model.base.direct_head = NoPreviewDecoder(d)
    elif cell == 'A9':
        model.base.direct_head = FixedHalfDecoder(d)
    elif cell in ('A6','A7'):
        kind = 'joint' if cell == 'A6' else 'mlp'
        ctor = CoarseJointImplicitDecoder if kind == 'joint' else CoarseMatchedMLPDecoder
        branches = []
        for branch_seed in (seed + 3939, seed + 3940):
            torch.manual_seed(branch_seed)
            branch = ctor(d.coarse)
            # Register the original coarse head exactly once.
            del branch.coarse
            branches.append(branch)
        torch.manual_seed(seed + 4040)
        model.base.direct_head = HomogeneousDecoder(d.coarse, branches, kind)
    else:
        raise ValueError(cell)
    model.to(device)
    torch.set_rng_state(rng)
    if crng is not None:
        torch.cuda.set_rng_state_all(crng)
    return model, initial, shared


def joint_nodes(decoder, pooled, positions):
    """One joint branch for a descriptive selected-checkpoint intervention."""
    d = decoder.full if isinstance(decoder, NoPreviewDecoder) else decoder
    if isinstance(d, HomogeneousDecoder):
        if d.kind != 'joint':
            return None
        branch = d.branches[0]
        x = branch.implicit.node_features(pooled, positions)
        x = x + branch.preview_embedding(trajectory_preview(d.coarse(pooled)))
        signed = 2 * d.static_logits.softmax(-1)[0] - 1
        x = x * (1 + .1 * signed * d.scales[0].tanh()) + .1 * signed * d.shifts[0].tanh()
        return x, branch.joint_blocks, branch.implicit.readout
    if not hasattr(d, 'implicit'):
        return None
    x = d.implicit.node_features(pooled, positions)
    preview = (coordinate_features(positions)[None].expand(pooled.shape[0], -1, -1)
               if isinstance(decoder, NoPreviewDecoder) else trajectory_preview(d.coarse(pooled)))
    x = x + d.preview_embedding(preview)
    if isinstance(d, DualRefinementDecoder):
        signed = 2 * d.gates(pooled, positions)[..., :1] - 1
        x = x * (1 + .1 * signed * d.joint_scale.tanh()) + .1 * signed * d.joint_shift.tanh()
    return x, d.joint_blocks, d.implicit.readout


def diagnostics(model, loader, device):
    model.eval()
    out = {'scope': 'first source-validation batch of selected checkpoint',
           'used_for_selection': False, 'future_truth_in_forward': False,
           'interpretation': 'computational dependency, not physics or causal identification'}
    b = bdev(next(iter(loader)), device)
    with torch.no_grad():
        _, reps = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
        pooled = reps['history_pooled']
        parts = joint_nodes(model.base.direct_head, pooled, model.query_positions)
        if parts is not None:
            x, blocks, readout = parts
            changed = x.clone()
            changed[:, 64] += torch.linspace(-.01, .01, x.shape[-1], device=device)
            def decode(x):
                for block in blocks:
                    x = block(x)
                return readout(x).squeeze(-1)
            a, c = decode(x), decode(changed)
            keep = torch.arange(128, device=device) != 64
            out.update(other_nodes_response_soh_pp=float(20 * (c[:, keep] - a[:, keep]).abs().mean()),
                       perturbed_node_response_soh_pp=float(20 * (c[:, 64] - a[:, 64]).abs().mean()),
                       intervention='query64 feature vector + linspace(-.01,.01); all other nodes unchanged')
        d = model.base.direct_head
        if isinstance(d, NoPreviewDecoder):
            d = d.full
        if hasattr(d, 'static_logits'):
            out['static_weights'] = d.static_logits.softmax(-1).cpu().tolist()
        elif isinstance(d, FixedHalfDecoder):
            out['static_weights'] = [.5,.5]
    return out
