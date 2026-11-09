from pathlib import Path
import shutil
import time
import numpy as np
import torch
from . import common as c
from .model import build
from .train import configuration
from .io import inputs
from scripts.viq10lodo import common as base
from scripts.viq10lodo_seed_extension import common as extension
from scripts.pm16_flow_vs_query.model import common_state_hash

ANNOTATIONS = ('loss_arm','initialization','all_original_parameters_trainable',
               'effective_batch','stopping_budget_unit','main_cutoff','native_auxiliary_objectives','train_epochs')


def flow_bindings():
    private,public=[],[]
    source_packs={}
    expected=configuration('SR111-QUERY')
    for context,seeds in ((base,(2024,)),(extension,(31415,1234))):
        for unit in context.units():
            if unit['arm']!='SR-111' or unit['seed'] not in seeds:
                continue
            if unit['action']=='reuse':
                from scripts.viq10lodo.evaluate import _reuse_binding
                binding=_reuse_binding(unit)
                selected,source,fit_path=(binding[key] for key in ('selected_path','source_archive','fit_receipt_path'))
            else:
                root=context.PRIVATE/'fits'/unit['name']
                selected,source,fit_path=root/'selected.pt',root/'source_validation.npz',context.PUBLIC/'fits'/(unit['name']+'.json')
            fit=context.read(fit_path)
            assert fit['status']=='COMPLETE' and context.sha(selected)==fit['selected_checkpoint_sha256']
            assert context.sha(source)==fit['validation_archive_sha256']
            actual=fit['configuration']
            assert actual.get('train_epochs') is None
            left={key:value for key,value in actual.items() if key not in ANNOTATIONS}
            right={key:value for key,value in expected.items() if key not in ANNOTATIONS}
            assert left==right, (unit['name'],'TRAINING_SEMANTICS_DIFFER')
            for key,value in dict(effective_batch=32,main_cutoff=100,all_original_parameters_trainable=True,
                                  native_auxiliary_objectives=[],stopping_budget_unit='successful_optimizer_updates').items():
                assert key not in actual or actual[key]==value
            checkpoint=torch.load(selected,map_location='cpu',weights_only=False)
            network,metadata=build('SR111-FLOW',unit['seed'])
            assert checkpoint['initial_state_sha256']==metadata['initial_state_sha256']
            assert checkpoint['state']['update']==fit['selected_update']
            if unit['fold'] not in source_packs:
                source_packs[unit['fold']]=c.load_data(unit['fold'],'val')
            source_pack=source_packs[unit['fold']]
            with np.load(source) as archive:
                for field in ('ids','domains','query_records','target_encoded','score_mask','loss_mask',
                              'anchor_label_encoded','anchor_capacity_state','scaler_sha256'):
                    np.testing.assert_array_equal(archive[field],source_pack[field])
            target=context.PRIVATE/'evaluations'/unit['name']/'target.npz'
            evaluation=context.PUBLIC/'evaluation_receipts'/(unit['name']+'.json')
            receipt=context.read(evaluation)
            assert receipt['status']=='COMPLETE' and receipt['selected_checkpoint_sha256']==fit['selected_checkpoint_sha256']
            row=dict(unit=unit,selected_checkpoint_sha256=fit['selected_checkpoint_sha256'],
                selected_update=fit['selected_update'],fit_receipt_sha256=context.sha(fit_path),
                source_archive_sha256=context.sha(source),evaluation_receipt_sha256=context.sha(evaluation),
                target_archive_sha256=receipt['outputs']['target']['archive_sha256'],
                original_initial_state_sha256=metadata['initial_state_sha256'],
                common_initial_state_sha256=common_state_hash(network),training_semantics_match=True,
                descriptive_configuration_fields_excluded=list(ANNOTATIONS))
            public.append(row)
            reused=c.PRIVATE/'reused'/unit['name'];reused.mkdir(parents=True,exist_ok=True)
            for origin,name,digest in ((selected,'selected.pt',row['selected_checkpoint_sha256']),
                                       (source,'source.npz',row['source_archive_sha256']),
                                       (fit_path,'fit_receipt.json',row['fit_receipt_sha256'])):
                destination=reused/name
                if not destination.exists():shutil.copyfile(origin,destination)
                assert c.sha(destination)==digest
            private.append(dict(row,selected_path=(reused/'selected.pt').relative_to(c.ROOT).as_posix(),
                source_archive=(reused/'source.npz').relative_to(c.ROOT).as_posix(),
                fit_receipt=(reused/'fit_receipt.json').relative_to(c.ROOT).as_posix(),
                target_archive=(reused/'target.npz').relative_to(c.ROOT).as_posix(),target_origin=str(target)))
    assert len(public)==30
    c.write(c.PRIVATE/'FLOW_BINDINGS.json',private)
    c.write(c.PUBLIC/'FLOW_REUSE_AUTHENTICATION.json',dict(status='PASS',units=public,reused_units=30,
        source_arrays_and_initializers_matched=True,new_target_labels_read=False))


def main():
    flow_bindings()
    initializations={}
    for seed in c.SEEDS:
        network,metadata=build('SR111-QUERY',seed)
        initializations['SR111-QUERY/'+str(seed)]=metadata
    pack=c.load_data('CALCE','train')
    arguments=inputs(pack,slice(0,2),'cuda')
    query,meta=build('SR111-QUERY',31415);query=query.cuda().eval()
    flow,_=build('SR111-FLOW',31415);flow=flow.cuda().eval()
    checks=[]
    for cutoff in (40,60,80,100):
        a=query.infer(**arguments,cutoff=cutoff)
        b=flow.infer(**arguments,cutoff=cutoff)
        for left,right in ((a[0],b[0]),(a[1],b[1]),(a[2][0],b[2][0]),(a[2][1],b[2][1])):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        q=query(**arguments,cutoff=cutoff,query_records=torch.tensor([cutoff,cutoff+1,5000],device='cuda'))
        torch.testing.assert_close(q['queries'][:,0],q['anchor'],rtol=0,atol=0)
        changed={key:value.clone() for key,value in arguments.items()}
        if cutoff<100:
            changed['raw'][:,cutoff:]=torch.nan;changed['reference'][:,cutoff:]=torch.nan
            torch.testing.assert_close(query(**arguments,cutoff=cutoff)['queries'],
                                       query(**changed,cutoff=cutoff)['queries'],rtol=0,atol=0)
        checks.append(dict(cutoff=cutoff,shared_initial_state_anchor_and_parameters_exact=True,
                           zero_offset_anchor_exact=True,prefix_isolation=True))
    result=query(**arguments)
    result['queries'].square().sum().backward()
    for name,module in (('frontend',query.frontend),('local',query.local),('history',query.condition_blocks),
                        ('state',query.state_projection),('generator',query.generator_f),('anchor',query.anchor_head),('decoder',query.decoder)):
        gradients=[p.grad for p in module.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(value).all() for value in gradients)
        assert any(torch.count_nonzero(value)>0 for value in gradients),name
    with torch.no_grad():
        grid=torch.tensor([100,101,400,5000],device='cuda');permutation=torch.tensor([2,0,3,1],device='cuda')
        a=query(**arguments,query_records=grid)['queries']
        b=query(**arguments,query_records=grid[permutation])['queries']
        torch.testing.assert_close(a[:,permutation],b,rtol=1e-6,atol=1e-6)
    c.write(c.PUBLIC/'ENGINEERING_ACCEPTANCE.json',dict(status='PASS',checks=checks,
        parameters=dict(Flow=100525,Query=100517),all_declared_modules_have_gradient=True,
        query_permutation_invariant=True,optimizer_updates=0,target_labels_read=False))
    code={path.relative_to(c.ROOT).as_posix():c.sha(path)
          for path in (c.ROOT/'scripts/viq10lodo_sr_flow_query').glob('*.py')}
    for relative in ('scripts/viq10lodo_factorial_extension/model.py','scripts/pm16_flow_vs_query/model.py',
                     'scripts/common_flow_state_encoder_factorial/model.py','scripts/mamba_flow_fair_confirmation/train.py',
                     'scripts/viq10lodo/common.py','scripts/viq10lodo/data.py','scripts/signal_only_4lodo_epo/metrics.py'):
        code[relative]=c.sha(c.ROOT/relative)
    artifacts={path.relative_to(c.ROOT).as_posix():c.sha(path) for path in
               (c.SPEC,c.PUBLIC/'ENGINEERING_ACCEPTANCE.json',c.PUBLIC/'FLOW_REUSE_AUTHENTICATION.json',c.PRIVATE/'FLOW_BINDINGS.json')}
    for seed in c.SEEDS:
        path,_=base.initializer(seed) if seed==2024 else extension.initializer(seed)
        artifacts[path.relative_to(c.ROOT).as_posix()]=c.sha(path)
    c.write(c.REPORT/'EXPERIMENT_LOCK.json',dict(status='FROZEN_BEFORE_NEW_QUERY_TRAINING',units=c.units(),
        initializations=initializations,code_sha256=code,artifact_sha256=artifacts,new_fits=30,
        reused_flow_controls=30,main_units=60,debug_optimizer_updates=0,unix=time.time()))
    print('QUERY_GPU_ACCEPTANCE_AND_FLOW_REUSE_PASS',c.sha(c.REPORT/'EXPERIMENT_LOCK.json'),flush=True)


if __name__=='__main__':main()
