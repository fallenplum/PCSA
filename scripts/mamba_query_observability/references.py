"""Authenticated selected references only: no fits, re-selection or fake cells."""
from pathlib import Path
from . import common as c


def inventory():
    path=c.PRIVATE/'OLD_BASELINE_REFERENCE_INVENTORY.json'
    if c.LOCK.exists():
        c.require(c.sha(path)==c.read(c.LOCK)['reference_inventory_sha256'],'REFERENCE_INVENTORY_CHANGED')
    return c.read(path)


def resolve(item):
    c.require(item['root'] in ('V1_PRIVATE','V2_PRIVATE','COND_PRIVATE','KERNEL_PRIVATE'),'READ_ONLY_REFERENCE_ROOT')
    return c.authenticated(getattr(c,item['root']),item)


def neural_models(source,budget):
    if source=='ISU_ILCC':
        return ('HierMamba_Flow_A','HierGRU_Flow_A','Mamba_SSMCarry_A') if budget=='A' else ('HierMamba_Flow_B','HierGRU_Flow_B')
    c.require(source=='MATR','REGISTERED_REFERENCE_SOURCE')
    return ('HierMamba_Flow_A',)  # budget B: clearly labeled lower-information context


def test_specs(source,budget):
    wanted=set(neural_models(source,budget))|{'Ridge_RAW_'+budget,'Ridge_S_'+budget}
    found={}
    for root,phases in ((c.V1_PRIVATE,('ISU','MATR')),(c.V2_PRIVATE,('P1','P2'))):
        for phase in phases:
            for spec in c.read(root/(phase+'_TEST_ARCHIVE_MANIFEST.json')):
                if spec['source']!=source or spec['model'] not in wanted:continue
                key=spec['split'],spec['model'],spec.get('seed')
                c.require(spec.get('status')!='READOUT_FAILED' and c.sha(spec['path'])==spec['sha256'],'OLD_REFERENCE_CHANGED')
                if key in found:
                    c.require(found[key]['sha256']==spec['sha256'],'DUPLICATE_REFERENCE_DIFFERS');continue
                found[key]=dict(spec,status='REUSED',reference_kind='frozen_reference',
                    context_only=spec['model'].rsplit('_',1)[-1]!=budget)
    if source=='MATR' and budget=='B':
        for item in inventory()['MATR_B']:
            path=resolve(item['selected_test'])
            spec={'source':source,'split':item['split'],'model':item['model_alias'],'seed':None,'budget':'B',
                  'path':str(path),'sha256':c.sha(path),'target_support':'V1.1','status':'REUSED',
                  'reference_kind':'frozen_Ridge_eta0_alias','context_only':False}
            found[(spec['split'],spec['model'],None)]=spec
    splits=('G1','G2') if source=='ISU_ILCC' else ('MG1','MG2')
    expected={(s,a,k) for s in splits for a in neural_models(source,budget) for k in c.SEEDS}
    expected|={(s,a,None) for s in splits for a in ('Ridge_RAW_'+budget,'Ridge_S_'+budget)}
    c.require(set(found)==expected,'EXACT_FROZEN_REFERENCE_ROSTER_REQUIRED')
    return list(found.values())


def source_validation_neural_specs(budget):
    result=[]
    for split in c.SPLITS:
        for model in neural_models('ISU_ILCC',budget):
            root=c.V2_PRIVATE if model in ('Mamba_SSMCarry_A','HierGRU_Flow_B') else c.V1_PRIVATE
            for seed in c.SEEDS:
                folder=root/'runs'/f'{split}__{model}__seed{seed}'
                receipt=c.read(folder/'receipt.json');path=folder/'source_val.npz'
                c.require(c.sha(path)==receipt['private_artifact_sha256']['source_val.npz'],'OLD_VAL_REFERENCE_CHANGED')
                result.append({'source':'ISU_ILCC','split':split,'model':model,'seed':seed,'budget':budget,
                    'path':str(path),'sha256':c.sha(path),'status':'REUSED','target_support':'V1.1'})
    return result


def source_validation_ridge_groups(budget):
    """Real selected group risks, not invented per-battery predictions."""
    rows=[]
    for item in inventory()['ISU']:
        if item['budget']!=budget:continue
        for name in ('condition_receipt','coefficient_grid','V1_replay_receipt'):resolve(item[name])
        for window,summary in item['validation_by_window'].items():
            groups=summary['by_group']
            for values in groups.values():
                rows.append(dict(values,split=item['split'],model=item['model_alias'],seed=None,
                    window=window,population='all',subset='all',
                    reference_kind='authenticated_selected_Ridge_group_summary',
                    per_battery_errors_available=False))
    c.require({(r['split'],r['model']) for r in rows}=={(s,a) for s in c.SPLITS for a in ('Ridge_RAW_'+budget,'Ridge_S_'+budget)},'RIDGE_SOURCE_GROUP_ROSTER')
    return rows
