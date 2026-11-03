"""Authenticate legacy weights and retain failed cross-environment identity.

No tolerance is raised after the full-source replay failed. All eight legacy
strong weights are instead explicitly classified as re-evaluated weights in
the current environment; none of their historical scores enter the new table.
The saved selection is unchanged. Same-environment replay must be exact.
"""
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.state_dynamics_shared_flow import common as c
from scripts.state_dynamics_shared_flow.model import build
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.signal_only_4lodo_epo import metrics


def main():
    assert not (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    failed=c.read(c.PUBLIC/'FP16_SOURCE_REPLAY_COMPATIBILITY.json')
    assert failed['status']=='FAIL'
    c.write(c.PUBLIC/'LEGACY_REEVALUATION_REGISTRATION.json',dict(status='REGISTERED_BEFORE_NEW_TARGET_READS',
        scope='all_eight_SHA_authenticated_selected_CP_BMF_seed42_weights',
        cross_environment_numerical_equivalence='NOT_ESTABLISHED;original_failure_retained',
        previous_tolerance_raised=False,old_scores_or_arrays_overwritten=False,
        source_checkpoint_reselection=False,new_optimizer_updates=0,
        current_environment_repeat_tolerance_encoded=1e-10,
        new_target_arrays_read=0,script_sha256=c.sha(Path(__file__))))
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    auth=c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json');rows=[]
    for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
        for fold in c.FOLDS:
            name=fold+'_'+arm+'_seed42';root=c.PRIVATE/'reused_baselines'/name
            digest=c.sha(root/'selected.pt');assert digest==auth[name]['selected_checkpoint_sha256']
            net,_=build(arm,42);ck=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
            net.load_state_dict(ck['model']);net.cuda().eval();del ck
            pack=c.load_data(fold,'val');first=fair.predict(net,pack,'cuda');second=fair.predict(net,pack,'cuda')
            repeat=float(np.abs(first['queries']-second['queries']).max());assert repeat<=1e-10
            with np.load(root/'source_validation.npz',allow_pickle=False) as z:old={k:z[k] for k in z.files}
            oldscore,_=metrics.score(old['prediction'],pack['target_encoded'],pack['score_mask'],pack['domains'],pack['ids'])
            newscore,_=metrics.score(first['prediction'],pack['target_encoded'],pack['score_mask'],pack['domains'],pack['ids'])
            reference=root/'source_validation_current_environment.npz';c.save_npz(reference,**first)
            row=dict(arm=arm,fold=fold,selected_checkpoint_sha256=digest,source_samples=len(pack['raw']),
                historical_source_prediction_SHA_unchanged=True,
                current_reference_sha256=c.sha(reference),same_environment_repeat_max_encoded=repeat,
                cross_environment_max_native=float(.2*np.abs(first['queries']-old['queries']).max()),
                source_historical_full=oldscore['full'],source_current_environment_full=newscore['full'],
                reuse_kind='SAME_SELECTED_WEIGHTS;CURRENT_ENVIRONMENT_REEVALUATION;NOT_IDENTICAL_HISTORICAL_OUTPUT')
            rows.append(row);print('WEIGHT_REEVALUATION_SOURCE_PASS',arm,fold,repeat,flush=True)
            del net,pack,first,second;torch.cuda.empty_cache()
    c.write(c.PUBLIC/'LEGACY_WEIGHT_REEVALUATION.json',dict(status='PASS_CURRENT_ENVIRONMENT_ONLY',rows=rows,
        historical_cross_environment_identity='FAILURE_RETAINED',new_optimizer_updates=0,
        new_checkpoint_selections=0,new_target_arrays_read=0,script_sha256=c.sha(Path(__file__))))


if __name__=='__main__':main()
