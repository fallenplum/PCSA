"""Preregistered whole-group n≈39 Ridge controls, with both scalers refitted.

Subset choice reads identities/groups only. Each G×subset seed shares one new
native-prefix scaler, feature-column scaler and strict train-zero guard between
S520 and absolute-RAW880. No metadata enters either learning matrix. Only the
unchanged original source-validation role chooses among the old nine alphas.
"""
from __future__ import annotations
from collections import defaultdict
import csv,hashlib,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from . import common as c
from scripts.causal_delta_bridge import prefix, ridge as original
from scripts.condition_generalization import ridge as solver, metrics

SEEDS=(19,41,73,103)
FAMILIES=('S','RAW')
ALPHAS=tuple(original.ALPHA_GRID)
CANDIDATE_LIMIT=2048
TARGET_CELLS=39
PREFERRED_RANGE=(37,41)
WINDOWS={'full':(100,5000),'101_200':(100,200),'201_500':(200,500),
    '501_800':(500,800),'801_1000':(800,1000),'1001_1500':(1000,1500),'gt1500':(1500,5000)}

def _hash_ids(values):
    return hashlib.sha256('\n'.join(map(str,values)).encode()).hexdigest()

def _anon(value):return hashlib.sha256(str(value).encode()).hexdigest()[:16]

def _arrays_sha(**values):return c.array_sha(values)

def _plan_path():return c.PRIVATE/'P1_SUBSET_PLAN.json'

def rules():
    return {'subset_seeds':list(SEEDS),'target_cells':TARGET_CELLS,'preferred_cells':list(PREFERRED_RANGE),
        'candidates_per_G_seed':CANDIDATE_LIMIT,
        'candidate_generator':'sorted original train groups; each candidate uniform group count 1..G, then RNG permutation prefix',
        'candidate_rank':'preferred_37_to_41_first; then abs(cells-39); then earliest generated candidate index',
        'sampling_unit':'complete original source-train protocol group; preserve original row order within selected groups',
        'selection_inputs':['train ids','train split_groups'],'labels_RAW_val_or_test_used_for_subset_selection':False,
        'feature_dimensions':{'S_feature_dimension':520,'RAW_feature_dimension':880},'information_budget':'A; no planned metadata columns',
        'refit_per_subset':['native prefix pooled phase-channel/SOH scaler','shared feature-column scaler','FULL880 train-zero guard'],
        'S_and_RAW_share_same_subset_and_preprocessing':True,'alpha_grid':list(ALPHAS),
        'alpha_selection':'original source-val full native group-macro MAE; tie1e-12 larger alpha',
        'existing_selected_validation_replay':{'query_and_dense_max_abs_difference':1e-10,
            'full_native_MAE_max_abs_difference':1e-12,'non_prediction_fields':'exact',
            'archive_bytes':'preserve; score stored canonical selected queries'},
        'new_Ridge_grid_maximum':16,'new_neural_training':0,'optimizer_updates':0}

def choose_subset(train_pack,split,seed):
    """Generate all 2048 candidates without touching values or label fields."""
    c.require(split in ('G1','G2') and seed in SEEDS,'REGISTERED_G_AND_SUBSET_SEED_REQUIRED')
    ids=np.asarray(train_pack['ids']).astype(str);groups=np.asarray(train_pack['split_groups']).astype(str)
    c.require(ids.ndim==groups.ndim==1 and len(ids)==len(groups)>0 and len(set(ids))==len(ids),'UNIQUE_ORIGINAL_TRAIN_IDENTITIES_REQUIRED')
    keys=sorted(set(groups));counts={g:int(np.count_nonzero(groups==g)) for g in keys}
    rng=np.random.default_rng(seed);candidates=[]
    for index in range(CANDIDATE_LIMIT):
        ng=int(rng.integers(1,len(keys)+1));selected=sorted(rng.permutation(keys)[:ng].tolist())
        n=sum(counts[g] for g in selected)
        candidates.append({'candidate_index':index,'groups':selected,'cells':n,'group_count':ng,
            'preferred_range':PREFERRED_RANGE[0]<=n<=PREFERRED_RANGE[1],'absolute_distance_to_39':abs(n-TARGET_CELLS)})
    best=min(candidates,key=lambda r:(not r['preferred_range'],r['absolute_distance_to_39'],r['candidate_index']))
    selected=np.isin(groups,best['groups']);indices=np.flatnonzero(selected)
    plan={'split':split,'subset_seed':seed,'selected_candidate_index':best['candidate_index'],
        'selected_groups':best['groups'],'selected_ids':ids[selected].tolist(),'selected_indices':indices.tolist(),
        'train_cells':int(selected.sum()),'train_groups':len(best['groups']),
        'full_train_cells':len(ids),'full_train_groups':len(keys),'preferred_range_reached':best['preferred_range'],
        'distance_to_39':best['absolute_distance_to_39'],'selection_reason':'fixed_metadata_only_candidate_rank',
        'full_train_ids_sha256':_hash_ids(ids),'full_train_groups_sha256':_hash_ids(groups),
        'selected_ids_sha256':_hash_ids(ids[selected]),'selected_group_keys_sha256':_hash_ids(best['groups']),
        'future_labels_or_validation_or_test_used':False,'candidate_count':CANDIDATE_LIMIT,
        'same_subset_is_not_independent_repeat':True}
    return plan,candidates

def prepare_subsets(train_packs):
    c.require(not c.LOCK.exists(),'NEW_SUBSET_PLAN_AFTER_EXPERIMENT_LOCK_FORBIDDEN')
    c.require(set(train_packs)=={'G1','G2'},'BOTH_FROZEN_ISU_TRAIN_ROLES_REQUIRED')
    plans=[];units=[];public=[]
    for split in ('G1','G2'):
        for seed in SEEDS:
            plan,candidates=choose_subset(train_packs[split],split,seed)
            path=c.PRIVATE/'P1_subsets'/(split+'__seed'+str(seed)+'.json')
            candidate_path=path.with_name(path.stem+'_candidates.json')
            c.write(candidate_path,{'rules':rules(),'split':split,'subset_seed':seed,'candidates':candidates})
            plan['candidate_pool_sha256']=c.sha(candidate_path);c.write(path,plan)
            plans.append({**plan,'plan_artifact':c.item(path,c.PRIVATE),'candidate_pool_artifact':c.item(candidate_path,c.PRIVATE)})
            for family in FAMILIES:
                units.append({'unit_id':split+'__seed'+str(seed)+'__Ridge_'+family+'_A',
                    'split':split,'subset_seed':seed,'family':family,'model':'Ridge_'+family+'_A',
                    'budget':'A','train_cells':plan['train_cells'],'train_groups':plan['train_groups'],
                    'subset_plan_sha256':c.sha(path)})
            public.append({k:v for k,v in plan.items() if k not in ('selected_groups','selected_ids','selected_indices')}
                |{'anonymous_selected_groups':[_anon(g) for g in plan['selected_groups']]})
    result={'status':'FROZEN_METADATA_ONLY_SUBSETS','rules':rules(),'subsets':plans,'units':units,
        'new_Ridge_grid_count':len(units),'new_neural_training':0,'optimizer_updates':0}
    c.write(_plan_path(),result)
    c.write(c.PUBLIC/'P1_SUBSET_PLAN.json',{'status':result['status'],'rules':rules(),'subsets':public,'units':units,
        'private_plan_sha256':c.sha(_plan_path()),'duplicate_subset_pairs':[
            {'split':split,'seed_a':a['subset_seed'],'seed_b':b['subset_seed']}
            for split in ('G1','G2') for ai,a in enumerate(plans) for b in plans[ai+1:]
            if a['split']==b['split']==split and a['selected_ids_sha256']==b['selected_ids_sha256']]})
    return result

def _take(pack,indices):
    n=len(pack['ids'])
    return {k:(np.asarray(v)[indices] if isinstance(v,np.ndarray) and v.ndim and len(v)==n else v)
        for k,v in pack.items()}

def _validate_targets(pack):
    n=len(pack['ids']);target=np.asarray(pack['target_encoded']);mask=np.asarray(pack['target_mask']);anchor=np.asarray(pack['anchor'])
    c.require(target.shape==mask.shape==(n,5000) and mask.dtype==np.bool_ and not mask[:,:100].any(),'FROZEN_V1_1_TARGET_AND_MASK_REQUIRED')
    c.require(anchor.shape==(n,) and bool(np.isfinite(anchor).all()) and bool(np.isfinite(target[mask]).all()),'FINITE_OBSERVED_ANCHOR_AND_SUPPORTED_TARGETS_REQUIRED')

def _prefix_pack(rows,identity_pack,scaler):
    c.require(len(rows)==len(identity_pack['ids']),'AUTHENTICATED_NATIVE_ROWS_MUST_RETAIN_ROLE_ORDER')
    converted=[prefix.apply_source_scaler(row,scaler) for row in rows]
    output={key:np.stack([p[key] for p in converted]) for key in ('RAW','S','soh_mask','point_mask')}
    output['anchor']=np.asarray([p['anchor_encoded'] for p in converted],np.float32)
    c.require(np.array_equal(output['anchor'],identity_pack['anchor']),'NATIVE_OWN_SOH100_ANCHOR_CHANGED')
    for key in ('soh_mask','point_mask'):
        if key in identity_pack:c.require(np.array_equal(output[key],identity_pack[key]),'ORIGINAL_OBSERVATION_MASK_CHANGED_'+key)
    return output

def _guard(X):
    c.require(X.dtype==np.float64 and X.ndim==2 and X.shape[1]==880 and len(X)>0 and bool(np.isfinite(X).all()),'FINITE_FULL880_SUBTRAIN_FEATURES_REQUIRED')
    ix=np.flatnonzero(np.all(X==0,axis=0)).astype(np.int64)
    return {'schema':'P1_SUBTRAIN_FULL880_STRICT_ZERO_GUARD_V1','dimension':880,'j0_indices':ix.tolist(),
        'j0_count':len(ix),'j0_S_columns':int((ix<520).sum()),'j0_RAW_columns':int((ix>=520).sum()),
        'j0_sha256':_arrays_sha(indices=ix),'train_full_sha256':_arrays_sha(X=X),
        'fit_role':'current_selected_subtrain_FULL_only','val_or_future_used':False}

def apply_guard(X,artifact):
    c.require(X.dtype==np.float64 and X.ndim==2 and X.shape[1]==artifact['dimension'] and bool(np.isfinite(X).all()),'FINITE_UNCHANGED_FULL_INPUT_REQUIRED')
    ix=np.asarray(artifact['j0_indices'],np.int64)
    c.require(np.array_equal(ix,np.unique(ix)) and bool(((ix>=0)&(ix<880)).all()) and _arrays_sha(indices=ix)==artifact['j0_sha256'],'GUARD_COLUMN_IDENTITY_CHANGED')
    result=X.copy();result[:,ix]=0.
    return result

def prepare_context(split,seed,lock,train_pack,val_pack,native_train_rows,native_val_rows):
    """Fit preprocessing once for the paired S/RAW context, after the lock."""
    c.require(c.LOCK.exists() and c.read(c.LOCK)==lock,'FROZEN_P1_LOCK_REQUIRED')
    plans=c.read(_plan_path());plan=next(p for p in plans['subsets'] if p['split']==split and p['subset_seed']==seed)
    c.authenticated(c.PRIVATE,plan['plan_artifact']);c.authenticated(c.PRIVATE,plan['candidate_pool_artifact'])
    c.require(_hash_ids(train_pack['ids'])==plan['full_train_ids_sha256'] and _hash_ids(train_pack['split_groups'])==plan['full_train_groups_sha256'],'ORIGINAL_TRAIN_IDENTITY_CHANGED')
    chosen=np.asarray(plan['selected_indices'],np.int64);sub=_take(train_pack,chosen)
    c.require(_hash_ids(sub['ids'])==plan['selected_ids_sha256'],'SELECTED_SUBTRAIN_ORDER_CHANGED')
    _validate_targets(sub);_validate_targets(val_pack)
    identity={'split':split,'subset_seed':seed,'lock_sha256':c.sha(c.LOCK),
        'subset_plan_sha256':plan['plan_artifact']['sha256'],'selected_ids_sha256':plan['selected_ids_sha256'],
        'validation_ids_sha256':_hash_ids(val_pack['ids'])}
    directory=c.PRIVATE/'P1_contexts'/(split+'__seed'+str(seed));rp=directory/'receipt.json'
    if rp.exists():
        old=c.read(rp);c.require(old['identity']==identity,'P1_PREPROCESSING_IDENTITY_CHANGED')
        for item in old['artifacts']:c.authenticated(c.PRIVATE,item)
        return old,c.load_npz(directory/'features.npz'),sub
    native_sub=[native_train_rows[i] for i in chosen]
    prefix_scaler=prefix.fit_source_scaler(native_sub)
    ta=_prefix_pack(native_sub,sub,prefix_scaler);vb=_prefix_pack(native_val_rows,val_pack,prefix_scaler)
    tf=original.extract_features(ta);vf=original.extract_features(vb)
    feature_scaler=original.fit_shared_scaler(tf)
    X=original.transform_features(tf,feature_scaler,'A');V=original.transform_features(vf,feature_scaler,'A')
    c.require(np.array_equal(X[:,:520],original.transform_features(tf,feature_scaler,'S')),'PAIRED_COMMON_FEATURES_DIFFER')
    artifact=_guard(X);XT=apply_guard(X,artifact);VT=apply_guard(V,artifact)
    c.require(np.array_equal(X,XT),'STRICT_SUBTRAIN_ZERO_GUARD_CHANGED_TRAIN')
    c.write(directory/'prefix_scaler.json',prefix_scaler)
    c.write(directory/'feature_scaler.json',original.serialize_scaler(feature_scaler));c.write(directory/'guard.json',artifact)
    c.save_npz(directory/'features.npz',X_train=XT,X_val=VT,train_ids=sub['ids'],val_ids=val_pack['ids'])
    receipt={'status':'COMPLETE','identity':identity,'train_cells':len(sub['ids']),
        'train_groups':len(set(map(str,sub['split_groups']))),'val_cells':len(val_pack['ids']),
        'feature_dimension_full':880,'metadata_columns':0,'prefix_scaler_refitted_on_selected_train':True,
        'feature_scaler_refitted_on_selected_train':True,'prefix_scaler_fit_cell_count':len(native_sub),
        'feature_scaler_fit_cell_count':feature_scaler['train_batteries'],'guard':artifact,
        'source_query_support':sub['target_mask'][:,c.query_indices()].sum(0,dtype=np.int64).tolist(),
        'S_and_RAW_shared_context':True,'new_optimizer_updates':0,
        'artifacts':[c.item(directory/name,c.PRIVATE) for name in ('prefix_scaler.json','feature_scaler.json','guard.json','features.npz')]}
    c.write(rp,receipt);return receipt,c.load_npz(directory/'features.npz'),sub

def score_windows(q,pack):
    """Original native/group scorer with fixed descriptive coordinate masks."""
    dense=metrics.dense_from_queries(q);out={}
    for window,(start,stop) in WINDOWS.items():
        mask=np.zeros_like(pack['target_mask']);mask[:,start:stop]=pack['target_mask'][:,start:stop]
        summary,_=metrics.score(dense,pack['target_encoded'],mask,pack['ids'],pack['sources'],pack['split_groups'])
        row={k:v for k,v in summary['full'].items() if not isinstance(v,(dict,list,tuple))}
        group_risks=[]
        for group in summary['full']['by_group'].values():
            group_risks.append({'anonymous_protocol_group':_anon(group['split_group_id']),
                'source_dataset':group['source_dataset'],
                **{k:group[k] for k in ('registered_batteries','population_batteries','batteries','unsupported_batteries','points','mae','rmse','bias','mse')}})
        out[window]={'status':'COMPLETE' if row['mae'] is not None else 'NOT_ESTIMABLE',**row,'group_risks':group_risks}
    return out

def choose_alpha(rows):
    c.require(len(rows)==9,'EXACT_ORIGINAL_NINE_ALPHA_CANDIDATES_REQUIRED')
    supported=[i for i,r in enumerate(rows) if r['validation']['full']['mae'] is not None]
    c.require(len(supported)==9,'SOURCE_VALIDATION_FULL_NOT_ESTIMABLE')
    best=0
    for i in range(1,9):
        risk=rows[i]['validation']['full']['mae'];prior=rows[best]['validation']['full']['mae']
        if risk<prior-1e-12 or abs(risk-prior)<=1e-12 and rows[i]['alpha']>rows[best]['alpha']:best=i
    return best

def _selected_archive(path,q,pack):
    arrays={'queries':q,'prediction':metrics.dense_from_queries(q),
        **{k:pack[k] for k in ('target_encoded','target_mask','ids','sources','split_groups','anchor')},
        'query_cycles':c.query_cycles(),'query_indices':c.query_indices(),'target_support':np.asarray('V1.1')}
    if path.exists():
        old=c.load_npz(path)
        c.require(set(old)==set(arrays),'EXISTING_SELECTED_ARCHIVE_SCHEMA_CHANGED')
        for key,value in arrays.items():
            if key in ('queries','prediction'):
                c.require(old[key].shape==value.shape and np.isfinite(old[key]).all()
                    and float(np.max(np.abs(old[key]-value),initial=0.))<=1e-10,'EXISTING_SELECTED_ARCHIVE_REPLAY_TOLERANCE_EXCEEDED_'+key)
            else:c.require(np.array_equal(old[key],value),'EXISTING_SELECTED_ARCHIVE_VALUES_CHANGED_'+key)
        oldrisk=metrics.score(old['prediction'],pack['target_encoded'],pack['target_mask'],pack['ids'],pack['sources'],pack['split_groups'])[0]['full']['mae']
        newrisk=metrics.score(arrays['prediction'],pack['target_encoded'],pack['target_mask'],pack['ids'],pack['sources'],pack['split_groups'])[0]['full']['mae']
        c.require(oldrisk is None and newrisk is None or oldrisk is not None and newrisk is not None and abs(oldrisk-newrisk)<=1e-12,
            'EXISTING_SELECTED_ARCHIVE_NATIVE_RISK_REPLAY_CHANGED')
        return old['queries'].copy()
    c.save_npz(path,**arrays)
    return np.asarray(q).copy()

def fit_unit(unit,lock,train_pack=None,val_pack=None,native_train_rows=None,native_val_rows=None):
    """One registered nine-alpha grid; call only after the root experiment lock."""
    c.require(c.LOCK.exists() and c.read(c.LOCK)==lock,'FROZEN_P1_LOCK_REQUIRED')
    if 'p1_plan_sha256' in lock:c.require(c.sha(_plan_path())==lock['p1_plan_sha256'],'FROZEN_P1_SUBSET_PLAN_CHANGED')
    c.require(unit['split'] in ('G1','G2') and unit['subset_seed'] in SEEDS and unit['family'] in FAMILIES and unit['budget']=='A','REGISTERED_P1_UNIT_REQUIRED')
    registered=c.read(_plan_path())['units']
    c.require(unit in registered and len(registered)==16,'UNIT_NOT_IN_FROZEN_16_GRID_PLAN')
    directory=c.PRIVATE/'P1_ridge'/unit['unit_id'];rp=directory/'receipt.json'
    if rp.exists():
        old=c.read(rp);c.require(old['lock_sha256']==c.sha(c.LOCK),'P1_FIT_LOCK_CHANGED')
        for item in old.get('artifacts',[]):c.authenticated(c.PRIVATE,item)
        return old
    if train_pack is None:train_pack=c.load_role(unit['split'],'train')
    if val_pack is None:val_pack=c.load_role(unit['split'],'val')
    if native_train_rows is None:native_train_rows=[c.load_native(b) for b in train_pack['ids']]
    if native_val_rows is None:native_val_rows=[c.load_native(b) for b in val_pack['ids']]
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        context,features,sub=prepare_context(unit['split'],unit['subset_seed'],lock,train_pack,val_pack,native_train_rows,native_val_rows)
        dim=520 if unit['family']=='S' else 880;X=features['X_train'][:,:dim];V=features['X_val'][:,:dim]
        grid_identity={'unit':unit,'lock_sha256':c.sha(c.LOCK),
            'context_sha256':c.sha(c.PRIVATE/'P1_contexts'/(unit['split']+'__seed'+str(unit['subset_seed']))/'receipt.json')}
        cachepath=directory/'fit_cache.npz';cache_receipt=directory/'fit_cache.json'
        if cache_receipt.exists():
            cached=c.read(cache_receipt);c.require(cached['identity']==grid_identity and cached['sha256']==c.sha(cachepath),'P1_FIT_CACHE_IDENTITY_CHANGED')
            grid=c.load_npz(cachepath);co,inter,support=(grid[k] for k in ('coefficients','intercepts','source_support'))
            diagnostics=cached['solver_support_groups']
        else:
            c.require(not cachepath.exists(),'ORPHAN_P1_COEFFICIENT_CACHE_REQUIRES_IDENTITY_REPAIR')
            marker=directory/'fit_started.json'
            c.require(not marker.exists(),'UNCERTAIN_PRIOR_P1_FIT_CANNOT_BE_REPEATED_WITHOUT_COMPLETE_COEFFICIENT_CACHE')
            # A durable marker precedes any eigendecomposition. A crashed solve
            # without a complete coefficient cache is terminal, never retried.
            c.write(marker,{'identity':grid_identity,'status':'STARTED','automatic_refit_permitted':False},exclusive=True)
            eventpath=c.PRIVATE/'P1_fit_costs.jsonl';eventpath.parent.mkdir(parents=True,exist_ok=True)
            with eventpath.open('a',encoding='utf8',newline='\n') as f:
                f.write(json.dumps({'event':'BEGIN_FIT','unit_id':unit['unit_id'],'lock_sha256':c.sha(c.LOCK)},sort_keys=True)+'\n');f.flush()
            co,inter,support,diagnostics=solver.fit_grid(X,sub['target_encoded'],sub['target_mask'],sub['anchor'].astype(np.float64))
            c.save_npz(cachepath,coefficients=co,intercepts=inter,source_support=support,
                alpha_grid=np.asarray(ALPHAS),query_cycles=c.query_cycles())
            cache={'identity':grid_identity,'sha256':c.sha(cachepath),'solver_support_groups':diagnostics,
                'actual_eigh_factorizations':sum(int(r.get('factorizations',0)) for r in diagnostics),
                'query_rhs_solves':9*sum(len(r['query_indices']) for r in diagnostics if r['cells']>=2)}
            c.write(cache_receipt,cache)
            with eventpath.open('a',encoding='utf8',newline='\n') as f:
                f.write(json.dumps({'event':'FIT_RETURN','unit_id':unit['unit_id'],
                    'actual_eigh_factorizations':cache['actual_eigh_factorizations'],
                    'query_rhs_solves':cache['query_rhs_solves']},sort_keys=True)+'\n');f.flush()
        queries=[];risks=[]
        for ai,alpha in enumerate(ALPHAS):
            q=solver.queries(V,val_pack['anchor'].astype(np.float64),co[ai],inter[ai]);queries.append(q)
            risks.append({'alpha':alpha,'validation':score_windows(q,val_pack)})
    selected=choose_alpha(risks)
    c.save_npz(directory/'coefficients.npz',coefficients=co,intercepts=inter,source_support=support,
        selected_index=np.asarray(selected),alpha_grid=np.asarray(ALPHAS),query_cycles=c.query_cycles())
    c.save_npz(directory/'validation_grid.npz',queries=np.stack(queries),alpha_grid=np.asarray(ALPHAS),ids=val_pack['ids'],
        selected_index=np.asarray(selected),query_cycles=c.query_cycles())
    _selected_archive(directory/'selected_validation.npz',queries[selected],val_pack)
    factorizations=sum(int(r.get('factorizations',0)) for r in diagnostics)
    solved_queries=sum(len(r['query_indices']) for r in diagnostics if r['cells']>=2)
    receipt={**unit,'status':'COMPLETE','lock_sha256':c.sha(c.LOCK),'selected_index':selected,'selected_alpha':ALPHAS[selected],
        'validation':risks[selected]['validation'],'alpha_grid':risks,
        'selected_validation_sha256':c.sha(directory/'selected_validation.npz'),
        'coefficient_sha256':c.sha(directory/'coefficients.npz'),'feature_dimension':dim,
        'source_query_support':support.astype(int).tolist(),'source_zero_queries':int((support==0).sum()),
        'source_singleton_queries':int((support==1).sum()),'solver_support_groups':diagnostics,
        'actual_eigh_factorizations':factorizations,'query_rhs_solves':9*solved_queries,
        'alpha_factorization_reuses':8*sum(r['cells']>=2 for r in diagnostics),
        'new_Ridge_grids':1,'alpha_candidates':9,'new_neural_training':0,'physical_optimizer_updates':0,
        'scaler_context_sha256':c.sha(c.PRIVATE/'P1_contexts'/(unit['split']+'__seed'+str(unit['subset_seed']))/'receipt.json'),
        'prefix_scaler_sha256':c.sha(c.PRIVATE/'P1_contexts'/(unit['split']+'__seed'+str(unit['subset_seed']))/'prefix_scaler.json'),
        'feature_scaler_sha256':c.sha(c.PRIVATE/'P1_contexts'/(unit['split']+'__seed'+str(unit['subset_seed']))/'feature_scaler.json'),
        'guard_sha256':c.sha(c.PRIVATE/'P1_contexts'/(unit['split']+'__seed'+str(unit['subset_seed']))/'guard.json'),
        'paired_preprocessing_refit_on_subset':True,'future_or_test_used_for_selection':False,
        'elapsed_seconds':time.perf_counter()-start,
        'artifacts':[c.item(directory/name,c.PRIVATE) for name in ('coefficients.npz','validation_grid.npz','selected_validation.npz','fit_cache.npz','fit_cache.json')]}
    c.public_guard(receipt);c.write(rp,receipt);return receipt

def replay_full_baselines(split,train_pack=None,val_pack=None):
    """Authenticate original no-M Ridge grids and replay validation; zero fits."""
    c.require(split in ('G1','G2'),'ORIGINAL_ISU_G_REQUIRED')
    if train_pack is None:train_pack=c.load_role(split,'train')
    if val_pack is None:val_pack=c.load_role(split,'val')
    index=c.read(c.OLD_PRIVATE/'DATA_MANIFEST.json');manifest=c.read(c.authenticated(c.OLD_PRIVATE,index['splits'][split]))
    packs={role:c.load_npz(c.authenticated(c.OLD_PRIVATE,manifest['roles'][role])) for role in ('train','val')}
    for role,p in (('train',train_pack),('val',val_pack)):
        for key in ('ids','sources','split_groups','anchor','target_encoded','target_mask'):
            c.require(np.array_equal(p[key],packs[role][key]),'ORIGINAL_BASELINE_ROLE_IDENTITY_CHANGED_'+key)
    artifact=c.read(c.REPAIR_PRIVATE/'guards'/(split+'.json'));j0=np.asarray(artifact['j0_indices'],np.int64)
    c.require(np.array_equal(j0,np.flatnonzero(np.all(packs['train']['features']==0,axis=0))),'ORIGINAL_FULL_TRAIN_GUARD_CHANGED')
    receipt=c.read(c.COND_PRIVATE/'ridge'/split/'receipt.json')
    for item in receipt['files']:c.authenticated(c.COND_PRIVATE,item)
    condition_index=c.read(c.COND_PRIVATE/'DATA_MANIFEST.json')
    condition_manifest=c.read(c.authenticated(c.COND_PRIVATE,condition_index['splits'][split]))
    old_prefix_path=c.authenticated(c.COND_PRIVATE,condition_manifest['prefix_scaler'])
    old_feature_scaler_path=c.COND_PRIVATE/'ridge'/split/'feature_scaler.json'
    c.require(c.sha(old_feature_scaler_path)==manifest['old_ridge_scaler_sha256'],'ORIGINAL_FEATURE_SCALER_IDENTITY_CHANGED')
    rows=[]
    for family,name,dim in (('S','S',520),('RAW','A',880)):
        old=next(x for x in receipt['grids'] if x['variant']==name)
        cp=c.COND_PRIVATE/'ridge'/split/(name+'.npz');c.require(c.sha(cp)==old['coefficient_sha256'],'ORIGINAL_BUDGET_A_COEFFICIENT_CHANGED')
        z=c.load_npz(cp);c.require(z['coefficients'].shape==(9,128,dim) and z['intercepts'].shape==(9,128),'ORIGINAL_NO_METADATA_COEFFICIENT_SCHEMA_CHANGED')
        c.require(np.array_equal(z['alpha_grid'],np.asarray(ALPHAS)) and np.array_equal(z['query_cycles'],c.query_cycles()),'ORIGINAL_ALPHA_OR_QUERY_GRID_CHANGED')
        X=packs['val']['features'][:,:dim].copy();mapped=j0[j0<dim];X[:,mapped]=0.
        c.require(not np.any(z['coefficients'][:,:,mapped]),'NONZERO_ORIGINAL_COEFFICIENT_ON_GUARDED_COLUMN')
        directory=c.PRIVATE/'full_baseline_replay'/split/family
        risks=[];queries=[]
        for ai,alpha in enumerate(ALPHAS):
            q=solver.queries(X,val_pack['anchor'].astype(np.float64),z['coefficients'][ai],z['intercepts'][ai]);queries.append(q)
            if ai==int(z['selected_index']):
                q=_selected_archive(directory/'selected_validation.npz',q,val_pack)
                queries[-1]=q
            risks.append({'alpha':alpha,'validation':score_windows(q,val_pack)})
        selected=choose_alpha(risks)
        c.require(selected==int(z['selected_index'])==old['selected_index'],'ORIGINAL_SOURCE_VALIDATION_ALPHA_SELECTION_CHANGED')
        c.require(abs(risks[selected]['validation']['full']['mae']-old['validation']['full']['mae'])<=1e-12,'ORIGINAL_SOURCE_VALIDATION_RISK_CHANGED')
        c.save_npz(directory/'validation_grid.npz',queries=np.stack(queries),alpha_grid=np.asarray(ALPHAS),ids=val_pack['ids'])
        _selected_archive(directory/'selected_validation.npz',queries[selected],val_pack)
        out={'status':'COMPLETE','split':split,'family':family,'model':'Ridge_'+family+'_A','train_cells':len(train_pack['ids']),
            'train_groups':len(set(map(str,train_pack['split_groups']))),'selected_index':selected,'selected_alpha':ALPHAS[selected],
            'validation':risks[selected]['validation'],'alpha_grid':risks,'new_Ridge_grids':0,'new_neural_training':0,
            'physical_optimizer_updates':0,'coefficient_sha256':c.sha(cp),'guard_sha256':c.sha(c.REPAIR_PRIVATE/'guards'/(split+'.json')),
            'prefix_scaler_sha256':c.sha(old_prefix_path),'feature_scaler_sha256':c.sha(old_feature_scaler_path),
            'selected_validation_sha256':c.sha(directory/'selected_validation.npz'),
            'artifacts':[c.item(directory/name,c.PRIVATE) for name in ('validation_grid.npz','selected_validation.npz')]}
        c.public_guard(out);c.write(directory/'receipt.json',out);rows.append(out)
    return rows

def paired_validation_groups(receipts,baselines):
    """Preserve same-support group contrasts; never substitute cell means."""
    lookup={(r['split'],r['subset_seed'],r['family']):r for r in receipts}
    full={(r['split'],r['family']):r for r in baselines}
    rows=[];summaries=[]
    comparisons=(('RAW_minus_S','RAW','S',False),
        ('subset_RAW_minus_full_RAW','RAW','RAW',True),('subset_S_minus_full_S','S','S',True))
    for split in ('G1','G2'):
        for seed in SEEDS:
            for name,cf,bf,isfull in comparisons:
                candidate=lookup.get((split,seed,cf));baseline=full.get((split,bf)) if isfull else lookup.get((split,seed,bf))
                for window in WINDOWS:
                    meta={'source':'ISU_ILCC','split':split,'subset_seed':seed,'window':window,'comparison':name,
                        'candidate_family':cf,'baseline_family':bf,'baseline_training_population':'full_train' if isfull else 'same_subset',
                        'budget':'A','population':'original_source_validation_same_support',
                        'gain_direction':'baseline_minus_candidate; positive means candidate improvement'}
                    if not candidate or not baseline or candidate.get('status')!='COMPLETE' or baseline.get('status')!='COMPLETE':
                        summaries.append({**meta,'status':'EXECUTION_LIMITED','paired_groups':0,'supported_groups':0,
                            'reason':'prespecified_candidate_or_baseline_unavailable'})
                        continue
                    cr=candidate['validation'][window];br=baseline['validation'][window]
                    cc={(g['source_dataset'],g['anonymous_protocol_group']):g for g in cr['group_risks']}
                    bb={(g['source_dataset'],g['anonymous_protocol_group']):g for g in br['group_risks']}
                    c.require(set(cc)==set(bb),'PAIRED_VALIDATION_PROTOCOL_GROUP_IDENTITIES_DIFFER')
                    supported=[]
                    for key in sorted(cc):
                        a,b=cc[key],bb[key]
                        for field in ('registered_batteries','population_batteries','batteries','unsupported_batteries','points'):
                            c.require(a[field]==b[field],'PAIRED_VALIDATION_SUPPORT_CHANGED_'+field)
                        valid=bool(a['batteries'] and a['points'])
                        item={**meta,'source_dataset':key[0],'anonymous_protocol_group':key[1],
                            **{k:a[k] for k in ('registered_batteries','population_batteries','batteries','unsupported_batteries','points')},
                            'status':'COMPLETE' if valid else 'NOT_ESTIMABLE'}
                        for metric in metrics.METRICS:
                            av,bv=a[metric],b[metric]
                            c.require((av is None)==(bv is None),'PAIRED_METRIC_SUPPORT_CHANGED')
                            item.update({'candidate_'+metric:av,'baseline_'+metric:bv,
                                'candidate_minus_baseline_'+metric:av-bv if av is not None else None,
                                'gain_'+metric:bv-av if av is not None else None})
                        rows.append(item)
                        if valid:supported.append(item)
                    def group_risk(which,metric):
                        sources=defaultdict(list)
                        for g in supported:sources[g['source_dataset']].append(g[which+'_'+metric])
                        return metrics.mean(metrics.mean(v) for v in sources.values()) if supported else None
                    summary={**meta,'status':'COMPLETE' if supported else 'NOT_ESTIMABLE','paired_groups':len(cc),
                        'supported_groups':len(supported),'improved_groups':sum(g['gain_mae']>0 for g in supported),
                        'tied_groups':sum(g['gain_mae']==0 for g in supported),
                        'worsened_groups':sum(g['gain_mae']<0 for g in supported),
                        'improved_group_fraction':sum(g['gain_mae']>0 for g in supported)/len(supported) if supported else None,
                        'batteries':sum(g['batteries'] for g in supported),'points':sum(g['points'] for g in supported)}
                    for metric in metrics.METRICS:
                        av,bv=group_risk('candidate',metric),group_risk('baseline',metric)
                        if av is not None:
                            c.require(abs(av-cr[metric])<=1e-12 and abs(bv-br[metric])<=1e-12,'GROUP_AGGREGATE_DOES_NOT_MATCH_CANONICAL_RISK')
                        summary.update({'candidate_'+metric:av,'baseline_'+metric:bv,
                            'candidate_minus_baseline_'+metric:av-bv if av is not None else None,
                            'gain_'+metric:bv-av if av is not None else None})
                    summaries.append(summary)
    return rows,summaries

def _csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)

def _terminal_failure(unit,error):
    directory=c.PRIVATE/'P1_ridge'/unit['unit_id'];cache=directory/'fit_cache.json';marker=directory/'fit_started.json'
    costs=c.read(cache) if cache.exists() else {}
    r={**unit,'status':'EXECUTION_LIMITED','error_type':type(error).__name__,
        'new_Ridge_grids':int(bool(costs)),'Ridge_grid_fit_attempts':int(marker.exists()),
        'actual_eigh_factorizations':costs.get('actual_eigh_factorizations',0),
        'query_rhs_solves':costs.get('query_rhs_solves',0),'fit_cost_known':bool(costs) or not marker.exists(),
        'uncertain_fit_without_complete_cache':marker.exists() and not bool(costs),
        'failure_is_terminal':True,'automatic_refit_permitted':False,
        'new_neural_training':0,'physical_optimizer_updates':0,'lock_sha256':c.sha(c.LOCK)}
    if costs:r['artifacts']=[c.item(directory/name,c.PRIVATE) for name in ('fit_cache.npz','fit_cache.json')]
    c.write(directory/'receipt.json',r);return r

def run_all(lock,on_unit=None):
    """Run exactly the frozen sixteen units, preserving failed-grid identities."""
    c.require(c.read(c.LOCK)==lock,'P1_EXECUTION_LOCK_CHANGED')
    plan=c.read(_plan_path());receipts=[];baselines=[]
    public_receipts=c.PUBLIC/'P1_FIT_RECEIPTS.json'
    known={r['unit_id']:r for r in c.read(public_receipts)} if public_receipts.exists() else {}
    for split in ('G1','G2'):
        train,val=c.load_role(split,'train'),c.load_role(split,'val')
        baselines.extend(replay_full_baselines(split,train,val))
        native_train=[c.load_native(b) for b in train['ids']];native_val=[c.load_native(b) for b in val['ids']]
        for unit in [u for u in plan['units'] if u['split']==split]:
            try:r=fit_unit(unit,lock,train,val,native_train,native_val)
            except Exception as error:
                c.write(c.PRIVATE/'P1_failures'/(unit['unit_id']+'.json'),{'error_type':type(error).__name__,'error':str(error)})
                r=_terminal_failure(unit,error)
            receipts.append(r);known[r['unit_id']]=r
            c.write(public_receipts,[known[u['unit_id']] for u in plan['units'] if u['unit_id'] in known])
            if on_unit:on_unit(r)
            print('P1_RIDGE',len(receipts),'/16',unit['unit_id'],r['status'],r.get('selected_alpha'),flush=True)
    c.write(c.PUBLIC/'FULL_BASELINE_VALIDATION_REPLAY.json',baselines)
    groups,paired=paired_validation_groups(receipts,baselines)
    c.public_guard(groups);c.public_guard(paired)
    c.write(c.PUBLIC/'P1_PAIRED_VALIDATION_GROUPS.json',groups);_csv(c.PUBLIC/'P1_PAIRED_VALIDATION_GROUPS.csv',groups)
    c.write(c.PUBLIC/'P1_PAIRED_VALIDATION_SUMMARY.json',paired);_csv(c.PUBLIC/'P1_PAIRED_VALIDATION_SUMMARY.csv',paired)
    ledger={'status':'COMPLETE' if all(r['status']=='COMPLETE' for r in receipts) else 'EXECUTION_LIMITED',
        'expected_new_grids':16,'new_Ridge_grids':sum(r.get('new_Ridge_grids',0) for r in receipts),
        'complete':sum(r['status']=='COMPLETE' for r in receipts),'failed_or_limited':sum(r['status']!='COMPLETE' for r in receipts),
        'actual_eigh_factorizations':sum(r.get('actual_eigh_factorizations',0) for r in receipts),
        'query_rhs_solves':sum(r.get('query_rhs_solves',0) for r in receipts),
        'preprocessor_contexts':len(list((c.PRIVATE/'P1_contexts').glob('*/receipt.json'))),
        'fit_attempts':sum((c.PRIVATE/'P1_ridge'/u['unit_id']/'fit_started.json').exists() for u in plan['units']),
        'uncertain_terminal_fit_units':[r['unit_id'] for r in receipts if r.get('uncertain_fit_without_complete_cache')],
        'new_neural_training':0,'physical_optimizer_updates':0,'test_fitting_or_scoring':False}
    c.write(c.PUBLIC/'P1_FIT_LEDGER.json',ledger)
    return {'ledger':ledger,'units':receipts,'full_baselines':baselines,'paired_groups':groups,'paired_summary':paired}
