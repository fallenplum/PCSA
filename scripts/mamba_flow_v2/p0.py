"""Frozen V1 evidence only: support, readout interventions, no optimization."""
from __future__ import annotations
import csv,math,time
from pathlib import Path
import numpy as np
from . import common as c,data
from scripts.condition_generalization import metrics

QUANTILES=(0.,.05,.25,.5,.75,.95,1.)
PROBE_DESIGN={
    'models':['HierMamba_Flow_A','HierMamba_Flow_B'],'splits':['G1','G2'],'seeds':[42,3407],
    'roles':['train','val'],'batch_size':8,'CPU_threads':2,'device':'cpu','precision':'FP32_eval',
    'query_grid':'canonical128_rint_linspace101_5000','time_scale':1000.,'quantiles':list(QUANTILES),
    'F11':'original_propagated_state_and_explicit_time',
    'F01':'state_fixed_z0_explicit_time_retained','F10':'propagated_state_explicit_time_zero',
    'F00':'state_fixed_z0_and_time_zero_exact_anchor',
    'state_symmetric_effect':'.5*((F10-F00)+(F11-F01))',
    'time_symmetric_effect':'.5*((F01-F00)+(F11-F10))',
    'interaction':'F11-F10-F01+F00','fraction':'mean_abs_symmetric_state/(mean_abs_state+mean_abs_time)',
    'zero_denominator_fraction':None,'no_new_optimization':True,'no_new_model_test_for_design':True,
    'four_interventions_only':True,'not_causal_or_biological_contribution':True,
    'source_label_errors_not_used_to_choose_probes':True}

def csv_write(path,rows):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def nearest_query_indices(query_cycles=None):
    """Known-coordinate mapping only; midpoint ties select the earlier query."""
    q=c.query_cycles() if query_cycles is None else np.asarray(query_cycles)
    x=np.arange(1,5001);return np.abs(x[:,None]-q[None,:]).argmin(1)

def support_masks(train_mask,query_cycles=None):
    q=c.query_cycles() if query_cycles is None else np.asarray(query_cycles)
    counts=np.asarray(train_mask,bool)[:,q-1].sum(0);nearest=nearest_query_indices(q)
    positive=counts>0;maximum=int(q[positive].max()) if positive.any() else None
    coordinates=np.arange(1,5001)
    inside=coordinates<=maximum if maximum is not None else np.zeros(5000,bool)
    return counts,{'original':np.ones(5000,bool),'nearest_query_n_train_zero':~positive[nearest],
        'nearest_query_n_train_positive':positive[nearest],
        'outside_max_train_supported_query':~inside,'within_max_train_supported_query':inside},maximum

def symmetric_effects(F11,F01,F10,F00):
    a,b,d,e=(np.asarray(x,np.float64) for x in (F11,F01,F10,F00))
    state=.5*((d-e)+(a-b));time_effect=.5*((b-e)+(a-d))
    return {'state':state,'time':time_effect,'interaction':a-d-b+e,
        'state_drop':a-b,'time_drop':a-d,'closure_error':float(np.max(np.abs(state+time_effect-(a-e)),initial=0.))}

def sensitivity_share(state,time_effect):
    a=float(np.mean(np.abs(state)));b=float(np.mean(np.abs(time_effect)))
    return {'state_mean_abs':a,'time_mean_abs':b,'state_fraction':a/(a+b) if a+b else None,
        'time_fraction':b/(a+b) if a+b else None}

def _flat(summary):return {k:v for k,v in summary.items() if not isinstance(v,(dict,list,tuple))}

def score_strata(archive,train_mask):
    counts,masks,_=support_masks(train_mask);original=np.asarray(archive['target_mask'],bool)
    population={'all':np.ones(len(original),bool),'B_joint':metrics.joint_population(original)}
    grids={'dense':np.ones(5000,bool),'canonical_query':np.zeros(5000,bool)}
    grids['canonical_query'][c.query_indices()]=True
    rows=[]
    for pop,selected in population.items():
        for grid,gmask in grids.items():
            for name,smask in masks.items():
                mask=original[selected]&gmask[None,:]&smask[None,:]
                summary,_=metrics.score(archive['prediction'][selected],archive['target_encoded'][selected],mask,
                    archive['ids'][selected],archive['sources'][selected],archive['split_groups'][selected])
                for window,risk in summary.items():
                    rows.append(dict(population=pop,grid=grid,stratum=name,window=window,
                        status='COMPLETE' if risk['points'] else 'NO_OBSERVED_SUPPORT',**_flat(risk)))
    return rows

def _observed_range(mask):
    ix=np.flatnonzero(np.asarray(mask,bool).any(0))
    return (int(ix.min()+1),int(ix.max()+1)) if len(ix) else (None,None)

def aggregate_risk_rows(rows):
    """Mean paired seeds within split, then equal splits; never pool points."""
    from collections import defaultdict
    grouped=defaultdict(list);keys=('source','model','budget','population','grid','stratum','window')
    for row in rows:grouped[tuple(row[k] for k in keys)].append(row)
    out=[]
    count_keys=('registered_batteries','population_batteries','batteries','unsupported_batteries','points','groups','registered_groups')
    for key,values in grouped.items():
        splits=sorted({v['split'] for v in values});per_split=[]
        for split in splits:
            selected=[v for v in values if v['split']==split]
            c.require(all(len({v[k] for v in selected})==1 for k in count_keys),'SAME_SPLIT_SEED_SUPPORT_CHANGED')
            per_split.append(selected)
        row=dict(zip(keys,key));row.update(split='mean',seed='mean',aggregation='cells_then_protocol_groups_then_equal_G_and_seed_risks')
        for k in ('mae','rmse','bias','mse'):
            row[k]=float(np.mean([np.mean([v[k] for v in group]) for group in per_split])) if all(v[k] is not None for v in values) else None
        for k in count_keys:row[k]=sum(g[0][k] for g in per_split)
        row['status']='COMPLETE' if row['mae'] is not None else 'INCOMPLETE_SPLIT_STRATUM_SUPPORT'
        row['registered_splits']=len(splits);out.append(row)
    return out

def describe_support(split,packs):
    train=packs['train']['target_mask'];q=c.query_cycles();counts,masks,maximum=support_masks(train)
    qrows=[];role_rows=[];train_dense=train.sum(0)
    for j,cycle in enumerate(q):
        qrows.append({'split':split,'query_index':j,'query_cycle':int(cycle),
            **{'n_'+role if role!='test' else 'n_test_observed':int(packs[role]['target_mask'][:,cycle-1].sum()) for role in ('train','val','test')},
            'source_train_query_supported':bool(counts[j])})
    for role,pack in packs.items():
        mask=pack['target_mask'];minimum,high=_observed_range(mask);future=mask[:,100:]
        denom=int(future.sum())
        fields={'split':split,'role':role,'registered_batteries':len(mask),'original_dense_mask_min':minimum,
            'original_dense_mask_max':high,'future_observed_points':denom,'source_train_zero_query_nodes':int((counts==0).sum()),
            'maximum_source_train_supported_query':maximum,
            'source_train_dense_observed_coordinates':int((train_dense[100:]>0).sum()),
            'points_without_source_train_dense_observed_target':int((mask&(~(train_dense>0))[None,:]).sum()),
            'points_nearest_to_source_train_zero_query':int((mask&masks['nearest_query_n_train_zero'][None,:]).sum()),
            'points_beyond_maximum_source_train_supported_query':int((mask&masks['outside_max_train_supported_query'][None,:]).sum())}
        for name in ('points_without_source_train_dense_observed_target','points_nearest_to_source_train_zero_query','points_beyond_maximum_source_train_supported_query'):
            fields[name+'_fraction_of_original_all_future_points']=fields[name]/denom if denom else None
        for window,(lo,hi) in metrics.WINDOWS.items():fields[window+'_observed_points']=int(mask[:,lo:hi].sum())
        role_rows.append(fields)
    return qrows,role_rows

def freeze_probe():
    """Must precede the first selected-model diagnostic forward."""
    manifest=data.prepare();oldlock=c.read(c.V1_LOCK)
    c.require(c.sha(c.ROOT/'src/models/battery_mamba_prefix_future/model.py')==oldlock['code_sha256']['src/models/battery_mamba_prefix_future/model.py'],
        'FROZEN_OLD_MODEL_FORWARD_CODE_CHANGED')
    units=[u for u in oldlock['units'] if u['arm'] in PROBE_DESIGN['models']]
    c.require(len(units)==8,'EXACT_EIGHT_FROZEN_FLOW_MODELS')
    selected=[]
    for unit in units:
        directory=c.V1_PRIVATE/'runs'/unit['unit_id'];r=c.read(directory/'receipt.json');done=c.read(directory/'DONE.json')
        p=directory/'selected.pt'
        c.require(r['status']==done['status']=='COMPLETE' and r['lock_sha256']==c.sha(c.V1_LOCK)
            and c.sha(p)==r['selected_checkpoint_sha256']==done['selected_checkpoint_sha256']
            and c.sha(directory/'receipt.json')==done['receipt_sha256'],'FROZEN_SELECTED_IDENTITY')
        selected.append({'unit':unit,'selected_checkpoint_sha256':c.sha(p),'receipt_sha256':c.sha(directory/'receipt.json')})
    lock={'status':'FROZEN_BEFORE_SELECTED_MODEL_PROBES','design':PROBE_DESIGN,
        'v1_lock_sha256':c.sha(c.V1_LOCK),'new_data_reference_sha256':c.sha(c.PRIVATE/data.MANIFEST),
        'p0_code_sha256':c.sha(Path(__file__)),'old_model_code_sha256':c.sha(c.ROOT/'src/models/battery_mamba_prefix_future/model.py'),
        'selected_models':selected,'source_role_references':{g:{k:v for k,v in manifest['splits'][g]['roles'].items() if k in ('train','val')} for g in ('G1','G2')},
        'scalers':{g:manifest['splits'][g]['scalers'] for g in ('G1','G2')},
        'new_test_results_used':False,'optimization_updates':0}
    path=c.REPORT/'P0_PROBE_LOCK.json'
    if path.exists():
        prior=c.read(path);c.require({k:v for k,v in prior.items() if k!='freeze_time_unix'}==lock,'P0_PROBE_CONTRACT_CHANGED');return prior
    c.write(path,dict(lock,freeze_time_unix=time.time()),exclusive=True);return c.read(path)

def frozen_readout_interventions(head,context,anchor,query_cycles):
    """Four fixed routes; context and the same single anchor remain unchanged."""
    import torch
    z0=context['z0'];M=context['metadata'];q=torch.as_tensor(query_cycles,device=z0.device,dtype=torch.float32)
    tau=(q-100.)/1000.;state=head.evolve(z0,context,tau).to(z0.dtype)
    common=torch.cat((context['rate'],context['drift'],M),-1)
    time_features=torch.stack((tau,torch.log1p(tau)),-1).to(z0.dtype)
    zero=head.readout(torch.cat((z0,common,z0.new_zeros(len(z0),2)),-1)).squeeze(-1).float()
    def read(s,t):
        x=torch.cat((s,common[:,None,:].expand(-1,len(q),-1),t[None].expand(len(z0),-1,-1)),-1)
        return anchor.float()[:,None]+(head.readout(x).squeeze(-1).float()-zero[:,None])
    return {'F11':head.from_context(context,anchor,q),'F01':read(z0[:,None,:].expand_as(state),time_features),
        'F10':read(state,torch.zeros_like(time_features)),'F00':anchor.float()[:,None].expand(-1,len(q)),
        'state':state}

def _group_macro(values,groups):
    groups=np.asarray(groups);return np.mean([np.asarray(values)[groups==g].mean(0) for g in np.unique(groups)],axis=0)

def _distribution_rows(values,meta,name):
    out=[]
    for j in range(values.shape[1]):
        x=values[:,j];out.append(dict(meta,variable=name,latent_coordinate=j,batteries=len(x),mean=float(x.mean()),std=float(x.std()),
            **{'q'+str(int(p*100)).zfill(2):float(v) for p,v in zip(QUANTILES,np.quantile(x,QUANTILES))}))
    return out

def probe_frozen_flows(lock):
    import torch
    from src.models.battery_mamba_prefix_future.model import build
    torch.set_num_threads(2);distribution=[];sensitivity=[];receipts=[]
    for entry in lock['selected_models']:
        unit=entry['unit'];directory=c.V1_PRIVATE/'runs'/unit['unit_id']
        c.require(c.sha(directory/'selected.pt')==entry['selected_checkpoint_sha256'],'SELECTED_MODEL_CHANGED_AFTER_PROBE_LOCK')
        state=torch.load(directory/'selected.pt',map_location='cpu',weights_only=False)
        architecture,head_name,budget=unit['arm'].split('_')
        model,init=build(architecture,head_name,unit['seed'],'cpu',metadata_enabled=budget=='B',metadata_dim=2)
        c.require(init['initial_state_sha256']==unit['initial_state_sha256'],'OLD_MODEL_BUILD_CHANGED')
        model.load_state_dict(state['model'],strict=True);model.eval()
        for role in ('train','val'):
            pack=data.load_frozen_v1_pack(unit['split'],role);collected={k:[] for k in ('z0','rate','drift','state','F11','F01','F10','F00')}
            with torch.inference_mode():
                for start in range(0,len(pack['ids']),8):
                    sl=slice(start,start+8);M=torch.from_numpy(pack['metadata'][sl].copy())
                    if budget=='A':M.zero_()
                    args=[torch.from_numpy(np.ascontiguousarray(pack[k][sl])) for k in ('RAW','S','soh_mask','point_mask')]
                    anchor=torch.from_numpy(np.ascontiguousarray(pack['anchor'][sl]));_,context=model(*args,M,anchor,return_context=True)
                    probe=frozen_readout_interventions(model.query_head,context,anchor,c.query_cycles())
                    for k in ('z0','rate','drift'):collected[k].append(context[k].cpu().numpy())
                    for k in ('state','F11','F01','F10','F00'):collected[k].append(probe[k].cpu().numpy())
            a={k:np.concatenate(v) for k,v in collected.items()};c.require(all(np.isfinite(v).all() for v in a.values()),'NONFINITE_FROZEN_PROBE')
            effects=symmetric_effects(*(a[k] for k in ('F11','F01','F10','F00')))
            c.require(effects['closure_error']<=1e-12,'SYMMETRIC_DECOMPOSITION_ALGEBRA')
            meta={'split':unit['split'],'model':unit['arm'],'seed':unit['seed'],'budget':budget,'role':role}
            for name,value in {'z100_pooled':a['z0'],'rate':a['rate'],'drift':a['drift'],
                'time_scale_provided_records':1000./(-a['rate']),'latent_equilibrium':-a['drift']/a['rate']}.items():
                distribution.extend(_distribution_rows(value,meta,name))
            delta=a['state'].astype(np.float64)-a['z0'][:,None,:]
            for j,cycle in enumerate(c.query_cycles()):
                abs_s=.2*np.abs(effects['state'][:,j]);abs_t=.2*np.abs(effects['time'][:,j])
                ms=float(_group_macro(abs_s,pack['split_groups']));mt=float(_group_macro(abs_t,pack['split_groups']))
                share=sensitivity_share(effects['state'][:,j],effects['time'][:,j])
                sensitivity.append(dict(meta,query_cycle=int(cycle),batteries=len(pack['ids']),groups=len(np.unique(pack['split_groups'])),
                    group_macro_state_symmetric_abs_native=ms,group_macro_time_symmetric_abs_native=mt,
                    group_macro_state_fraction=ms/(ms+mt) if ms+mt else None,
                    cell_macro_state_fraction=share['state_fraction'],
                    group_macro_interaction_abs_native=float(_group_macro(.2*np.abs(effects['interaction'][:,j]),pack['split_groups'])),
                    group_macro_state_drop_abs_native=float(_group_macro(.2*np.abs(effects['state_drop'][:,j]),pack['split_groups'])),
                    group_macro_time_drop_abs_native=float(_group_macro(.2*np.abs(effects['time_drop'][:,j]),pack['split_groups'])),
                    latent_delta_rms=float(np.sqrt(np.mean(delta[:,j]**2))),latent_delta_mean_abs=float(np.mean(np.abs(delta[:,j])))))
            path=c.PRIVATE/'p0_probes'/(unit['unit_id']+'__'+role+'.npz')
            c.save_npz(path,**a,**{'symmetric_'+k:effects[k] for k in ('state','time','interaction','state_drop','time_drop')},
                ids=pack['ids'],sources=pack['sources'],split_groups=pack['split_groups'],query_cycles=c.query_cycles())
            replay=None
            if role=='val':
                saved=c.load_npz(directory/'source_val.npz',('queries','ids'))
                c.require(np.array_equal(saved['ids'],pack['ids']),'PROBE_SOURCE_VAL_IDENTITY')
                replay=float(np.max(np.abs(saved['queries']-a['F11'])))
            receipts.append(dict(meta,probe_archive_sha256=c.sha(path),batteries=len(pack['ids']),
                algebraic_closure_error=effects['closure_error'],CPU_vs_original_saved_val_max_encoded_difference=replay,
                optimization_updates=0,new_test_results_used=False))
            print('P0_FROZEN_PROBE',unit['unit_id'],role,len(pack['ids']),flush=True)
    csv_write(c.PUBLIC/'P0_FLOW_CONTEXT_DISTRIBUTIONS.csv',distribution);csv_write(c.PUBLIC/'P0_FLOW_QUERY_SENSITIVITY.csv',sensitivity)
    c.write(c.PRIVATE/'P0_PROBE_RECEIPTS.json',receipts)
    return {'status':'COMPLETE','models':8,'source_role_probes':16,'optimizer_updates':0,
        'source_battery_appearances':sum(r['batteries'] for r in receipts),'receipts':receipts,
        'sensitivity_is_intervention_dependent_not_causal':True}

def run_support_audit():
    query_rows=[];role_rows=[];risks=[];packs_by_split={};max_primary_diff=0.
    for split in ('G1','G2','MG1','MG2'):
        packs={role:data.load_frozen_v1_pack(split,role) for role in ('train','val','test')}
        q,r=describe_support(split,packs);query_rows.extend(q);role_rows.extend(r);packs_by_split[split]=packs
    for source,folder in (('ISU',c.V1_PUBLIC),('MATR',c.V1_PUBLIC/'MATR_P3')):
        specs=c.read(c.V1_PRIVATE/(source+'_TEST_ARCHIVE_MANIFEST.json'))
        with (folder/'TEST_BY_SPLIT_SEED.csv').open(encoding='utf8') as f:old=list(csv.DictReader(f))
        for spec in specs:
            c.require(spec['status']=='COMPLETE' and c.sha(spec['path'])==spec['sha256'],'FROZEN_ORIGINAL_PREDICTION_CHANGED')
            a=c.load_npz(spec['path'],('prediction','target_encoded','target_mask','ids','sources','split_groups'))
            original=packs_by_split[spec['split']]['test']
            for k in ('target_encoded','target_mask','ids','sources','split_groups'):
                c.require(np.array_equal(a[k],original[k],equal_nan=True) if np.issubdtype(a[k].dtype,np.number) else np.array_equal(a[k],original[k]),'ORIGINAL_TEST_SUPPORT_CHANGED_'+k)
            meta={k:spec.get(k) for k in ('source','split','model','seed','budget')}
            for row in score_strata(a,packs_by_split[spec['split']]['train']['target_mask']):
                if row['grid']=='dense' and row['stratum']=='original':
                    candidates=[r for r in old if r['split']==spec['split'] and r['model']==spec['model'] and r['population']==row['population']
                        and r['window']==row['window'] and (r['seed']==str(spec['seed']) if spec['seed'] is not None else r['seed'] in ('','None','null'))]
                    c.require(len(candidates)==1,'ORIGINAL_PRIMARY_SCORE_IDENTITY')
                    for k in ('mae','rmse','bias'):
                        if row[k] is not None:
                            difference=abs(row[k]-float(candidates[0][k]));max_primary_diff=max(max_primary_diff,difference)
                            c.require(difference<=1e-12,'ORIGINAL_PRIMARY_SCORE_CHANGED')
                risks.append(dict(meta,**row))
    risks.extend(aggregate_risk_rows(risks))
    csv_write(c.PUBLIC/'P0_QUERY_SUPPORT.csv',query_rows);csv_write(c.PUBLIC/'P0_ROLE_DENSE_SUPPORT.csv',role_rows)
    csv_write(c.PUBLIC/'P0_SUPPORT_STRATA_RISKS.csv',risks)
    return {'status':'COMPLETE','query_rows':len(query_rows),'role_rows':role_rows,'risk_rows':len(risks),
        'original_primary_max_abs_replay_difference':max_primary_diff,'all_original_batteries_retained':True,
        'dense_support_label':'nearest canonical query supervision support, not direct dense-coordinate supervision',
        'new_model_test_results_read':False,'old_exposed_test_used_descriptively_only':True}

def run():
    lock=freeze_probe();support=run_support_audit();probe=probe_frozen_flows(lock)
    result={'status':'COMPLETE','P0_probe_lock_sha256':c.sha(c.REPORT/'P0_PROBE_LOCK.json'),
        'support_audit':support,'flow_probes':probe,'new_optimizer_updates':0,
        'P1_continues_regardless_of_P0_results':True,'P0_not_causal_or_novelty_proof':True,
        'historical_development_exposure_retained':True}
    c.public_guard(result);c.write(c.PUBLIC/'P0_EVIDENCE.json',result);return result
