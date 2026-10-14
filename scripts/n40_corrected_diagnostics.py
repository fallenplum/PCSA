"""Report selected routing in float64, including the exactly constant control.

Original fit artifacts remain unchanged. A constant gate has undefined horizon
correlation, represented by null instead of a NaN. No metric or selection changes.
"""
from n40_common import *


def corrected_diagnostics(model, loader, device):
    model.eval()
    decoder=model.base.direct_head
    out={'scope':'all source-validation batteries at selected checkpoint',
         'future_labels_or_dataset_ids_given_to_router':False,
         'diagnostics_used_for_selection':False,'aggregation_precision':'float64',
         'constant_gate_correlation':'undefined; represented as null'}
    if not isinstance(decoder,DualRefinementDecoder):
        out['route_present']=False
        return out
    positions=model.query_positions.float(); horizons=(positions-99.).cpu().numpy().astype(np.float64)
    ga,ja,ma,batteryrows=[],[],[],[]
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device)
            _,rep=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            coarse,joint,mlp,gates=decoder.components(rep['history_pooled'],positions)
            g=gates.cpu().numpy().astype(np.float64)
            j=joint.cpu().numpy().astype(np.float64);m=mlp.cpu().numpy().astype(np.float64)
            ga.append(g);ja.append(j);ma.append(m)
            for i,identifier in enumerate(raw['battery_id']):
                row={'battery_id':identifier,'domain_for_reporting_only':raw['dataset'][i],
                    'joint_gate_mean':float(g[i,:,0].mean()),
                    'joint_gate_std_across_horizon':float(g[i,:,0].std()),
                    'joint_correction_abs_mean_soh_pp':float(20*np.abs(g[i,:,0]*j[i]).mean()),
                    'mlp_correction_abs_mean_soh_pp':float(20*np.abs(g[i,:,1]*m[i]).mean())}
                for h in (50,100,200,500,1000):
                    row[f'joint_gate_h{h}']=float(np.interp(h,horizons,g[i,:,0]))
                row['gate_horizon_correlation']=(float(np.corrcoef(horizons,g[i,:,0])[0,1])
                    if np.ptp(g[i,:,0])>1e-8 else None)
                batteryrows.append(row)
    g,j,m=np.concatenate(ga),np.concatenate(ja),np.concatenate(ma)
    out.update(route_present=True,dynamic=decoder.dynamic,source_validation_battery_count=len(g),
        gate_shape=list(g.shape),gate_mean=g.mean((0,1)).tolist(),gate_std=g.std((0,1)).tolist(),
        mean_horizon_std=float(g[:,:,0].std(1).mean()),
        mean_between_battery_std=float(g[:,:,0].std(0).mean()),
        mean_entropy=float((-g*np.log(np.clip(g,1e-8,1))).sum(-1).mean()),
        joint_contribution_abs_soh_pp=float(20*np.abs(g[:,:,0]*j).mean()),
        mlp_contribution_abs_soh_pp=float(20*np.abs(g[:,:,1]*m).mean()),
        mean_gate_by_query=g.mean(0).tolist(),horizon_coordinates=horizons.tolist(),batteries=batteryrows)
    return out
