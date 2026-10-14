"""N40 uses the N39 source-only inputs and the original primary metric."""
from n39_common import *
import run_n39_revision as inherited_revision
from n39_corrected_metrics import evaluate_corrected as evaluate
from src.models.n40_adaptive_refinement import (
    AdaptiveRefinementModel, DualRefinementDecoder, matched_correction)
from src.models.n39_joint_decoder.revision import CoarseJointImplicitDecoder, CoarseMatchedMLPDecoder
import n39_common as n39

OUT = ROOT / 'results/n40'
LOCK = ROOT / 'configs/N40_ADAPTIVE_REFINEMENT_LOCK.json'
PARENT = ROOT.parent / '_n39_joint_trajectory_decoder_worktree'


def build(cell, s, device):
    if cell == 'E0':
        return n39.build('D0', s, device)
    if cell in ('E1', 'E2'):
        return inherited_revision.build({'E1': 'D1R', 'E2': 'D3R'}[cell], s, device)
    baseline, initial, shared = n39.build('D0', s, device)
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    coarse = baseline.base.direct_head
    torch.manual_seed(s + 3939)
    joint = CoarseJointImplicitDecoder(coarse)
    torch.manual_seed(s + 3939)
    mlp = CoarseMatchedMLPDecoder(coarse)
    torch.manual_seed(s + 4040)
    if cell in ('E3', 'E4'):
        decoder = DualRefinementDecoder(coarse, joint, mlp, dynamic=cell == 'E4')
    elif cell == 'E5':
        decoder = matched_correction(coarse, target_decoder_params=386804)
    else:
        raise ValueError(cell)
    model = AdaptiveRefinementModel(baseline.base, decoder).to(device)
    torch.set_rng_state(rng)
    if crng is not None:
        torch.cuda.set_rng_state_all(crng)
    return model, initial, shared


def decoder_diagnostics(model, loader, device):
    """Entire selected source-validation split; never used for model selection."""
    model.eval()
    decoder = model.base.direct_head
    out = {'scope': 'all source-validation batteries at selected checkpoint',
           'future_labels_or_dataset_ids_given_to_router': False,
           'diagnostics_used_for_selection': False}
    if not isinstance(decoder, DualRefinementDecoder):
        out['route_present'] = False
        return out
    positions = model.query_positions.float()
    horizons = positions - 99.
    gate_arrays, joint_arrays, mlp_arrays = [], [], []
    battery_rows = []
    with torch.no_grad():
        for raw in loader:
            b = bdev(raw, device)
            _, rep = model(b['curves'], b['physical'], b['cycle_mask'], b['anchor_soh'])
            coarse, joint, mlp, gates = decoder.components(rep['history_pooled'], positions)
            g, j, m = gates.cpu().numpy(), joint.cpu().numpy(), mlp.cpu().numpy()
            gate_arrays.append(g); joint_arrays.append(j); mlp_arrays.append(m)
            for i, identifier in enumerate(raw['battery_id']):
                row = {'battery_id': identifier, 'domain_for_reporting_only': raw['dataset'][i],
                       'joint_gate_mean': float(g[i, :, 0].mean()),
                       'joint_gate_std_across_horizon': float(g[i, :, 0].std()),
                       'joint_correction_abs_mean_soh_pp': float(20 * np.abs(g[i, :, 0]*j[i]).mean()),
                       'mlp_correction_abs_mean_soh_pp': float(20 * np.abs(g[i, :, 1]*m[i]).mean())}
                for horizon in (50, 100, 200, 500, 1000):
                    row[f'joint_gate_h{horizon}'] = float(np.interp(horizon, horizons.cpu().numpy(), g[i, :, 0]))
                std = g[i, :, 0].std()
                row['gate_horizon_correlation'] = (float(np.corrcoef(horizons.cpu().numpy(), g[i, :, 0])[0, 1])
                                                   if std > 1e-8 else None)
                battery_rows.append(row)
    g = np.concatenate(gate_arrays)
    j, m = np.concatenate(joint_arrays), np.concatenate(mlp_arrays)
    out.update(route_present=True, dynamic=decoder.dynamic, source_validation_battery_count=len(g),
               gate_shape=list(g.shape), gate_mean=g.mean((0,1)).tolist(),
               gate_std=g.std((0,1)).tolist(), mean_horizon_std=float(g[:,:,0].std(1).mean()),
               mean_between_battery_std=float(g[:,:,0].std(0).mean()),
               mean_entropy=float((-g*np.log(np.clip(g,1e-8,1))).sum(-1).mean()),
               joint_contribution_abs_soh_pp=float(20*np.abs(g[:,:,0]*j).mean()),
               mlp_contribution_abs_soh_pp=float(20*np.abs(g[:,:,1]*m).mean()),
               mean_gate_by_query=g.mean(0).tolist(),
               horizon_coordinates=horizons.cpu().tolist(), batteries=battery_rows)
    return out
