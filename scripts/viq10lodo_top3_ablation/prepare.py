from pathlib import Path
import json,time,torch,numpy as np
from . import common as c
from .model import build
def certify_reuse():
    old=c.ROOT.parent/'pcsa_sr_module_ablation_record100_20261108'
    op=old/'.cache/sr_module_ablation_record100_v1'
    bindings=c.read(op/'INPUT_BINDINGS.json');results=[]
    from .views import prepare_role,fit_global_scale
    for fold in ('HUST','RWTH','ISU_ILCC','MATR'):
        for role in ('train','val'):
            binding=bindings['roles'][fold+'/'+role]
            p=Path(binding['archive_path']);assert c.sha(p)==binding['archive_sha256']
            current=c.load_data(fold,role,arm='SR-NoCross')
            with np.load(p,allow_pickle=False) as a:
                keys=('raw','point_mask','ids','domains','query_records','target_encoded','loss_mask','score_mask','legacy_score_mask','anchor_label_encoded','anchor_capacity_state','original_target_mask')
                for key in keys:np.testing.assert_array_equal(current[key],a[key],err_msg=fold+'/'+role+'/'+key)
            with np.load(binding['reference_path'],allow_pickle=False) as a:np.testing.assert_array_equal(current['reference'],a['reference'])
            if role=='train':
                with np.load(bindings['auxiliary'][fold]['path'],allow_pickle=False) as a:np.testing.assert_array_equal(current['capacity_state'],a['capacity_state'])
            prepare_role(fold,role)
            with np.load(op/'views'/fold/(role+'.npz'),allow_pickle=False) as a,np.load(c.PRIVATE/'views'/fold/(role+'.npz'),allow_pickle=False) as b:
                np.testing.assert_array_equal(a['reference'],b['reference'])
        assert fit_global_scale(fold)['global_scale']==c.read(op/'global_scales'/(fold+'.json'))['global_scale']
        for arm in c.NEW_ARMS:
            name=fold+'_'+arm.replace('-','_')+'_seed2024'
            receipt=old/'results/sr_module_ablation_record100_v1/fits'/(name+'.json');r=c.read(receipt)
            selected=op/'fits'/name/'selected.pt';assert c.sha(selected)==r['selected_checkpoint_sha256']
            checkpoint=torch.load(selected,map_location='cpu',weights_only=False)
            m,meta=build(arm,2024);assert checkpoint['initial_state_sha256']==meta['initial_state_sha256']
            results.append(dict(arm=arm,fold=fold,seed=2024,old_name=name,receipt_sha256=c.sha(receipt),selected_checkpoint_sha256=c.sha(selected),source_arrays_exact=True,initial_state_sha256=meta['initial_state_sha256']))
    assert len(results)==8
    c.write(c.PUBLIC/'REUSE_AUTHENTICATION.json',dict(status='EIGHT_OLD_2024_MODULE_UNITS_CERTIFIED',units=results,source_inputs_labels_masks_reference_and_auxiliary_exact=True,target_labels_read=False))
def main():
    certify_reuse()
    from .views import prepare_role,fit_global_scale
    audit=[]
    for fold in c.FOLDS:
        scale=fit_global_scale(fold)
        for role in ('train','val'):
            r=prepare_role(fold,role);audit.append(r)
        print('SOURCE_VIEWS_READY',fold,scale['global_scale'],flush=True)
    c.write(c.PUBLIC/'SOURCE_VIEW_AUDIT.json',dict(rows=audit,reference_scaler_refitted=False,target_role_prepared=False))
    initializations={}
    for arm in c.NEW_ARMS:
        for seed in c.SEEDS:
            m,meta=build(arm,seed);initializations[arm+'/'+str(seed)]=meta
    tests=[]
    for arm in c.NEW_ARMS:
        p=c.load_data('CALCE','train',arm=arm);m,meta=build(arm,31415);m=m.cuda();m.train()
        from .io import inputs
        out=m(**inputs(p,slice(0,2),'cuda'));assert torch.isfinite(out['queries']).all()
        out['queries'].square().sum().backward()
        grads=[v.grad for v in m.parameters() if v.requires_grad]
        assert any(g is not None and torch.isfinite(g).all() and torch.count_nonzero(g)>0 for g in grads)
        tests.append(dict(arm=arm,parameters=meta['parameters'],finite_forward=True,nonzero_gradient=True,optimizer_updates=0))
        del m,p,out;torch.cuda.empty_cache()
    c.write(c.PUBLIC/'ENGINEERING_ACCEPTANCE.json',dict(status='PASS',checks=tests,optimizer_updates=0,target_labels_read=False))
    code={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in (c.ROOT/'scripts/viq10lodo_top3_ablation').glob('*.py')}
    for rel in ('scripts/self_reference_selection/model.py','scripts/self_reference_selection/views.py','scripts/common_flow_state_encoder_factorial/model.py','scripts/mamba_flow_fair_confirmation/train.py','scripts/signal_only_4lodo_epo/metrics.py'):
        code[rel]=c.sha(c.ROOT/rel)
    artifacts={c.SPEC.relative_to(c.ROOT).as_posix():c.sha(c.SPEC)}
    for seed in c.SEEDS:
        p,_=c.initializer(seed);artifacts[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
    for p in list((c.PUBLIC).glob('*.json'))+list((c.PRIVATE/'global_scales').glob('*.json'))+list((c.PRIVATE/'views').glob('*/*.json')):
        artifacts[p.relative_to(c.ROOT).as_posix()]=c.sha(p)
    artifacts['.cache/viq_only_10lodo_v1/data/DATA_MANIFEST.json']=c.sha(c.ROOT/'.cache/viq_only_10lodo_v1/data/DATA_MANIFEST.json')
    lock=dict(status='IMMUTABLE_SOURCE_TRAIN_LOCK',new_fits=52,reuse_units=8,max_new_successful_updates=208000,units=c.units(),initializations=initializations,code_sha256=code,artifact_sha256=artifacts,posthoc_target_selected_seeds=True,unix=time.time())
    path=c.REPORT/'EXPERIMENT_LOCK.json';assert not path.exists(),'LOCK_ALREADY_EXISTS_DO_NOT_OVERWRITE'
    c.write(path,lock);c.verify_lock();print('ACCEPTANCE_PASS_AND_FROZEN',c.sha(path),flush=True)
if __name__=='__main__':main()
