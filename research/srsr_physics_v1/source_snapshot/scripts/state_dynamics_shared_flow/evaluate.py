"""After the full source seal: independent replay and fixed target scoring."""
import json
import sys
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .preflight import verify_lock
from .train import archive_prediction
from . import diagnostics
from scripts.mamba_flow_fair_confirmation import train as fair
from scripts.mamba_flow_fair_confirmation.replay import Checks, independent_scores, interpolate
from scripts.signal_only_4lodo_epo import metrics


def selected_paths(unit):
    if unit['seed']==42 and unit['arm']=='C0':
        root=c.PRIVATE/'reused'/unit['fold'];receipt=c.read(root/'receipt.json')
        return root,receipt,True
    if unit['seed']==42 and unit['arm'].endswith('-FAIR'):
        root=c.PRIVATE/'reused_baselines'/(unit['fold']+'_'+unit['arm']+'_seed42')
        expected=c.read(c.PUBLIC/'BASELINE_REUSE_AUTHENTICATION.json')[root.name]
        assert c.sha(root/'receipt.json')==expected['receipt_sha256']
        return root,c.read(root/'receipt.json'),True
    root=c.PRIVATE/'fits'/unit['name']
    return root,c.read(c.PUBLIC/'fits'/(unit['name']+'.json')),False


def eval_one(unit):
    assert (c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists()
    verify_lock();torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    name=unit['name'];root,receipt,reused=selected_paths(unit)
    assert c.sha(root/'selected.pt')==receipt['selected_checkpoint_sha256']
    net,meta=build(unit['arm'],unit['seed'],unit.get('backbone'))
    ck=torch.load(root/'selected.pt',map_location='cpu',weights_only=False)
    net.load_state_dict(ck['model'],strict=True);net.cuda().eval()
    checks=Checks();history=c.read(root/'history.json')
    best=float('inf');best_update=None;stale=0;replay_frames=0
    if not reused:
        for row in history:
            path=root/row['validation_archive_path'];assert c.sha(path)==row['validation_archive_sha256']
            with np.load(path,allow_pickle=False) as z:archive={k:z[k] for k in z.files}
            scores,cells=independent_scores(archive,return_cells=True)
            checks.compare(scores,row['source_validation'],name+'/source_validation')
            checks.compare(cells,c.read(root/row['cell_archive_path']),name+'/source_cells')
            np.testing.assert_array_equal(archive['prediction'],interpolate(archive['queries']))
            value=scores['full']['point_MAPE'];improve=value<best-1e-12
            if improve:best=value;best_update=row['update']
            stale=0 if row['update']<=1500 or improve else stale+1
            assert row['selected']==improve and row['stale']==stale
            replay_frames+=1
        assert best_update==receipt['selected_update']
        assert len(list((root/'steps').glob('*.json')))==receipt['attempts']
        assert history[-1]['update']==receipt['successful_updates']
        assert receipt['successful_updates']==4000 or stale>=10
    outputs={};all_cells={};diag=[];started=time.perf_counter();max_restore_difference=0.
    for role,label in [('val','source'),('test','target')]:
        pack=c.load_data(unit['fold'],role)
        predicted=fair.predict(net,pack,'cuda')
        path=c.PRIVATE/'evaluations'/name/(label+'.npz')
        archive_prediction(path,predicted,pack)
        scores,cells=metrics.score(predicted['prediction'],pack['target_encoded'],pack['score_mask'],pack['domains'],pack['ids'])
        with np.load(path,allow_pickle=False) as z:archive={k:z[k] for k in z.files}
        reference,reference_cells=independent_scores(archive,return_cells=True)
        checks.compare(reference,scores,name+'/'+label)
        checks.compare(reference_cells,cells,name+'/'+label+'/cells')
        np.testing.assert_array_equal(predicted['prediction'],interpolate(predicted['queries']))
        if role=='val':
            with np.load(root/'source_validation.npz',allow_pickle=False) as z:
                diff=float(np.max(np.abs(z['queries']-predicted['queries'])))
            max_restore_difference=max(max_restore_difference,diff)
            assert diff <= (2e-5 if reused else 1e-10), 'CHECKPOINT_RESTORATION_DIFFERENCE'
        all_cells[label]=cells;c.write(c.PRIVATE/'evaluations'/name/(label+'_cells.json'),cells)
        outputs[label]=dict(scoring=scores,archive_sha256=c.sha(path),cells=len(pack['raw']))
        diag.append(diagnostics.run(net,pack,unit,label))
        support=[]
        for domain in sorted(set(pack['domains'].astype(str))):
            subset=pack['domains'].astype(str)==domain
            for q,count in zip(c.QUERY,pack['loss_mask'][subset][:,c.QUERY-1].sum(0)):
                support.append(dict(role=label,fold=unit['fold'],domain=domain,query=int(q),cells=int(count)))
        if unit['arm']=='C0':c.write(c.PUBLIC/'query_support'/(unit['fold']+'_'+label+'.json'),support)
        del pack,archive
    c.write(c.PUBLIC/'diagnostics'/(name+'.json'),diag)
    c.write(c.PUBLIC/'evaluation_receipts'/(name+'.json'),dict(status='COMPLETE',unit=unit,
        source_selection_seal_sha256=c.sha(c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),
        selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],reused_weights=reused,
        target_used_for_selection=False,outputs=outputs,independent_checks=checks.count,
        maximum_scoring_difference=checks.maximum_absolute_difference,
        maximum_restored_query_encoded_difference=max_restore_difference,
        validation_snapshots_replayed=replay_frames,new_optimizer_updates=0,
        diagnostic_forward_calls=sum(r['forward_calls'] for r in diag),
        diagnostic_backward_calls=sum(r['backward_calls'] for r in diag),seconds=time.perf_counter()-started))
    print('EVALUATION_COMPLETE',name,flush=True)


def run(units,selected):
    from .stage_driver import run_stage
    if selected:
        for arm in ['CPTransformer-VIQ-FAIR','BatteryMFormer-VIQ-FAIR']:
            for fold in c.FOLDS:
                units.append(dict(stage='P3',arm=arm,fold=fold,seed=42,name=f'P3_{fold}_{arm}_seed42',
                    action='EXACT_FAIR_SELECTED_WEIGHT_REUSE'))
    run_stage(units,mode='evaluate')
    from .report import generate
    generate(units,selected)


if __name__=='__main__':eval_one(json.loads(sys.argv[1]))
