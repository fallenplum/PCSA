"""Build private C-v1 source caches; inner future stays behind a 56-cell seal."""
from __future__ import annotations
import argparse
import collections
import copy
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
from hcld_common import ROOT, PACKAGE, REPORT, write_json as atomic_json, sha, read_json
from hcld_data import (C_RULES, DataContractBlocked, EXPECTED_TASKS, RoleRegistry,
    apply_source_scaler, domain_from_id, extract_prefix_records, file_sha256,
    fit_source_scaler, ids_sha256, index_supplied_pkls, nominal_capacity_and_dod,
    prefix_digest, prefix_features, record_coordinates, record_soh,
    require_c_contract, resolve_registered_path, source_targets, verify_inner_barrier)

DATA=ROOT/'dataset/hcld_causal_v1'
RAW_ROOT=Path('D:/develop/patchtst/BatteryLife/dataset')
ROLE_LOCK=ROOT/'configs/N46_E02_EXECUTION_LOCK.json'


def save_npz(path, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)
    temporary.replace(path)


def load_npz(path,names=None):
    with np.load(path,allow_pickle=False) as source:return {k:source[k] for k in (names or source.files)}


def rules_digest():return hashlib.sha256(json.dumps(C_RULES,sort_keys=True).encode()).hexdigest()


def private_key(bid):return hashlib.sha256(bid.encode()).hexdigest()


def make_rules():
    text='''# HCLD C-v1 实际数据规则

规则在训练与inner评分前固定，遵循01_STUDY_AND_DATA.md。
BatteryLife PKL是提供的数据产品，不声称仪器级原始实测。whole pickle反序列化读取未来字节；
计算依赖由先切前100记录的独立函数、逐点来源trace与固定真实干预检查限定。
不认证未知上游仪器处理，不将有限检查解释为全部第三方流程安全。

SOH=max(该记录所有有限、非负Qd)/(静态额定Ah容量*静态DoD)。
Qd含非有限/负值、max<=0、SOH<=0.01均使该记录不合法；前100任一不合法则排除，
不插补、不换锚、不按SOH上限/末端SOH/EOL/误差删电池。
RWTH所查metadata=1.85Ah，与现有BatteryLife data_loader.py显式1.85一致，不额外覆盖。
预测坐标为保留记录序号；分别保存原cycle_number和记录起始time，不冒充等效全循环。

RAW以nominal_Ah*0.01A（0.01C）为符号阈值分charge/discharge，保留V/A/Ah幅值。
每记录每phase沿时间等距150点；只在原索引相邻、同phase、共同VIQ有限、V>0、Q>=0、
时间严格递增段内线性插值。rest、缺值、重复/倒序时间均断段；dt大于该phase相邻合法
正dt中位数10倍亦断段。不得跨段/跨phase补值。phase网格端点为第一/最后合法点；
全局端点逆序令该phase缺失。单点只支持精确同时间网格。保存left/right源索引、weight、time。
VIQ共用point_valid；observed沿channel广播，coverage为每10点patch有效比例。
无效值算术前清零；不从零值推断mask，不为quality变化伪造缺失。

每task仅source-train拟合SOH实值全部100点的单一mean/std，和RAW每phase/channel在
全部合法前缀点的mean/std（总体std，floor=1e-6）。所有模型同cohort/scaler。
z=(SOH-0.8)/0.2用于target/anchor；anchor不做source zscore。
target只取逐记录实际合法SOH>0.01，不平滑/插补/外推；最后支持点不是认证EOL，
未知终止原因不标右删失。cohort仅prefix合法性；即便未来无支持也保留ID并明确报告。

train/val可以构建实际监督；inner_prefix绝不含target/mask/长度/EOL。
56个source selected及其hash全部封存后，独立函数才构建本task inner future。
同电池在不同历史task可能有不同角色；逐task/role记录合法source曝光，不声称新盲测。
本轮仅重建旧登记ID，不自动补入登记外电池；旧ID形成中的历史筛选/开发暴露不会被C版本抹去。
原始PKL、ID表、逐点trace、派生数组均只保留私密忽略目录，Git仅匿名计数与哈希。
'''
    (REPORT/'C_DATA_RULES.md').write_text(text+'\n```json\n'+json.dumps(C_RULES,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')


def fixed_debug_ids(registry):
    grouped=collections.defaultdict(list)
    for bid in sorted({bid for roles in registry.roles.values() for bid in roles['train']}):grouped[domain_from_id(bid)].append(bid)
    return {bid for group in grouped.values() for bid in group[:2]}


def process_cell(bid,task,role,registry,index,fixed):
    registry.assert_access(task,role,bid,purpose='prefix')
    directory=DATA/'private_cells'/private_key(bid)
    receipt_path=directory/'receipt.json';prefix_path=directory/'prefix.npz';target_path=directory/'source_target.npz'
    receipt=read_json(receipt_path) if receipt_path.is_file() else {}
    reuse=receipt.get('rules_sha256')==rules_digest() and prefix_path.is_file()
    if reuse and (role=='inner' or target_path.is_file()):
        if role!='inner':
            access={'task':task,'role':role}
            if access not in receipt['source_target_roles']:receipt['source_target_roles'].append(access);atomic_json(receipt_path,receipt)
        return load_npz(prefix_path),None if role=='inner' else load_npz(target_path,('target','mask')),receipt
    path=resolve_registered_path(index,bid)
    with path.open('rb') as stream:raw=pickle.load(stream)
    if not reuse:
        features=prefix_features(raw)
        truncated={key:raw[key] for key in ('nominal_capacity_in_Ah','SOC_interval') if key in raw}
        truncated['cycle_data']=raw['cycle_data'][:100]
        digest=prefix_digest(features)
        if prefix_digest(prefix_features(truncated))!=digest:raise ValueError('Suffix deletion changed C prefix')
        checks=dict(full_vs_deleted_suffix_exact=True,prefix_trace_digest=digest)
        if bid in fixed:
            changed_future=dict(truncated);changed_future['cycle_data']=truncated['cycle_data']+[{'discharge_capacity_in_Ah':[1e30],'poison':object()}]
            checks['future_perturbation_exact']=prefix_digest(prefix_features(changed_future))==digest
            changed=copy.deepcopy(truncated)
            changed['cycle_data'][0]['discharge_capacity_in_Ah']=np.asarray(changed['cycle_data'][0]['discharge_capacity_in_Ah'],dtype=np.float64)*1.01
            checks['prefix_capacity_sensitive']=prefix_digest(prefix_features(changed))!=digest
            changed=copy.deepcopy(truncated)
            changed['cycle_data'][0]['voltage_in_V']=np.asarray(changed['cycle_data'][0]['voltage_in_V'],dtype=np.float64)+.01
            checks['prefix_raw_sensitive']=not np.array_equal(prefix_features(changed)['RAW'],features['RAW'])
            if not all(checks[k] for k in ('future_perturbation_exact','prefix_capacity_sensitive','prefix_raw_sensitive')):raise ValueError('Fixed source intervention failed')
        prefix=extract_prefix_records(raw);nominal,dod=nominal_capacity_and_dod(prefix)
        receipt=dict(battery_id=bid,domain=domain_from_id(bid),raw_path=str(path),raw_sha256=file_sha256(path),rules_sha256=rules_digest(),
            prefix_sha256=digest,nominal_capacity_Ah=nominal,DoD=dod,whole_pickle_future_bytes_deserialised=True,
            downstream_prefix_only=True,supplied_record_coordinates=record_coordinates(prefix),checks=checks,
            nominal_override_applied=False,units={'V':'V','I':'A','Q':'Ah','time':'s'},source_target_roles=[])
        save_npz(prefix_path,**features)
    else:features=load_npz(prefix_path)
    target=None
    if role in ('train','val'):
        target=source_targets(raw,task=task,role=role,battery_id=bid,registry=registry);save_npz(target_path,**target)
        accepted=np.flatnonzero(target['mask'])
        receipt['source_target_roles'].append({'task':task,'role':role})
        receipt['source_target_provenance']=dict(source='per-record discharge_capacity max',supplied_records=len(raw['cycle_data']),
            supported_records=len(accepted),future_supported_records=int(target['mask'][100:].sum()),
            actual_support_endpoint_zero_based=int(accepted[-1]) if len(accepted) else None,
            endpoint_semantics='last accepted supplied record within index0..4999; not full-trace endpoint or EOL',termination_reason='UNKNOWN',
            interpolation=False,extrapolation=False,target_capacity_index_saved=True)
    atomic_json(receipt_path,receipt)
    return features,None if target is None else {key:target[key] for key in ('target','mask')},receipt


def stack_role(rows,ids,scaler,targets=None):
    rows=[apply_source_scaler(row,scaler) for row in rows]
    data={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    data['ids']=np.asarray(ids,dtype=str);data['domains']=np.asarray([domain_from_id(bid) for bid in ids],dtype=str)
    if targets is not None:data.update(target=np.stack([t['target'] for t in targets]),mask=np.stack([t['mask'] for t in targets]))
    for key in ('S','z100','RAW','soh_encoded','coverage'):
        if not np.isfinite(data[key]).all():raise ValueError('C cache has nonfinite '+key)
    if targets is not None and not np.isfinite(data['target'][data['mask']]).all():raise ValueError('C cache valid target is not finite')
    return data


def quality_summary(rows):
    q=np.stack([row['coverage'] for row in rows]);positive=q>0
    lo=np.where(positive,q,np.inf).min(-1);hi=np.where(positive,q,-np.inf).max(-1)
    identifiable=(positive.sum(-1)>=2)&(hi>lo+1e-7)
    return dict(point_coverage_mean=float(q.mean()),all_one_patch_fraction=float((q==1).mean()),
        positive_patch_fraction=float(positive.mean()),patch_coverage_std=float(q.std()),
        within_record_phase_effective_key_quality_varies_fraction=float(identifiable.mean()),
        records_phases_with_at_least_two_keys=int((positive.sum(-1)>=2).sum()),identifiable_record_phases=int(identifiable.sum()),
        phase_pooled_coverage_varies_across_batteries=bool(np.ptp(q.mean((1,3)),axis=0).max()>1e-7),
        actual_fusion_region_pooled_quality='MODEL_DIAGNOSTIC_REQUIRED_NOT_IDENTIFIABLE_FROM_DATA_ALONE')


def source_support_summary(data):
    """Count support without dropping any prefix-eligible battery."""
    query=np.rint(np.linspace(100,4999,128,dtype=np.float64)).astype(np.int64)
    valid=data['mask'] & ((data['target']*.2+.8)>.01)
    per_battery=valid[:,100:].sum(-1);per_query=valid[:,query].sum(-1)
    result={}
    for domain in sorted(set(data['domains'].tolist())):
        take=data['domains']==domain
        result[domain]=dict(batteries=int(take.sum()),future_supported_batteries=int((per_battery[take]>0).sum()),
            future_support_points=int(per_battery[take].sum()),zero_future_support_batteries=int((per_battery[take]==0).sum()),
            sparse_query_supported_batteries=int((per_query[take]>0).sum()),sparse_query_labels=int(per_query[take].sum()))
    return result


def complete_source_coordinate_traces():
    """Backfill coordinate metadata only, asserting all earlier label values equal.

    This supports the initial incremental build while trace schema was extended;
    it never repairs labels or opens a battery without an existing source role.
    """
    registry=RoleRegistry.from_file(ROLE_LOCK);index=index_supplied_pkls(RAW_ROOT);count=0
    for receipt_path in sorted((DATA/'private_cells').glob('*/receipt.json')):
        target_path=receipt_path.parent/'source_target.npz'
        if not target_path.is_file():continue
        before=load_npz(target_path);receipt=read_json(receipt_path)
        receipt['source_target_provenance']['coordinate_trace_stored']=True
        receipt['source_target_provenance']['endpoint_semantics']='last accepted supplied record within index0..4999; not full-trace endpoint or EOL'
        if 'supplied_cycle_number' in before:
            atomic_json(receipt_path,receipt);continue
        access=receipt['source_target_roles'][0];bid=receipt['battery_id']
        path=resolve_registered_path(index,bid)
        if sha(path)!=receipt['raw_sha256']:raise PermissionError('Raw drift while completing coordinate trace')
        with path.open('rb') as stream:raw=pickle.load(stream)
        after=source_targets(raw,task=access['task'],role=access['role'],battery_id=bid,registry=registry)
        if any(not np.array_equal(before[key],after[key]) for key in ('target','mask','target_capacity_index')):
            raise ValueError('Coordinate trace completion would change existing labels')
        save_npz(target_path,**after);atomic_json(receipt_path,receipt);count+=1
        if count%25==0:print('SOURCE_COORDINATE_TRACE_COMPLETED '+str(count),flush=True)
    return count


def seal_private_provenance():
    """Bind anonymous public identity to private per-point and raw-file traces."""
    entries=[]
    for receipt_path in sorted((DATA/'private_cells').glob('*/receipt.json')):
        receipt=read_json(receipt_path);directory=receipt_path.parent
        target=directory/'source_target.npz'
        if target.is_file():
            with np.load(target,allow_pickle=False) as arrays:
                if 'supplied_cycle_number' not in arrays.files:
                    raise DataContractBlocked('SOURCE_COORDINATE_TRACE_NOT_COMPLETE')
        entries.append(dict(battery_id=receipt['battery_id'],raw_path=receipt['raw_path'],raw_sha256=receipt['raw_sha256'],
            prefix_digest=receipt['prefix_sha256'],receipt_path=str(receipt_path.relative_to(ROOT)),receipt_sha256=sha(receipt_path),
            prefix_trace_path=str((directory/'prefix.npz').relative_to(ROOT)),prefix_trace_sha256=sha(directory/'prefix.npz'),
            source_target_trace_path=str(target.relative_to(ROOT)) if target.is_file() else None,
            source_target_trace_sha256=sha(target) if target.is_file() else None,
            source_target_roles=receipt['source_target_roles']))
    path=DATA/'PROVENANCE_MANIFEST.json'
    atomic_json(path,dict(status='PASS',rules_sha256=rules_digest(),private_battery_count=len(entries),entries=entries,
        whole_pickle_future_bytes_deserialised=True,source_future_access_role_scoped_by_task=True))
    return path


def build_task(task,registry,index,fixed):
    started=time.perf_counter();directory=DATA/task;directory.mkdir(parents=True,exist_ok=True)
    rows={};targets={};included={};excluded={};receipts=[]
    for role in ('train','val','inner'):
        rows[role]=[];targets[role]=[];included[role]=[];excluded[role]=[]
        for n,bid in enumerate(registry.roles[task][role]):
            try:
                features,target,receipt=process_cell(bid,task,role,registry,index,fixed)
                rows[role].append(features);included[role].append(bid);receipts.append(receipt)
                if target is not None:targets[role].append(target)
            except (DataContractBlocked,FileNotFoundError) as error:excluded[role].append({'battery_id':bid,'reason':str(error)})
            if n%25==0:print(json.dumps(dict(task=task,role=role,processed=n+1,retained=len(included[role]),excluded=len(excluded[role]))),flush=True)
        if not included[role]:raise DataContractBlocked(f'Empty C cohort {task}/{role}')
    scaler=fit_source_scaler(rows['train'],included['train']);atomic_json(directory/'scaler.json',scaler)
    cohort_sha=hashlib.sha256(json.dumps({r:ids_sha256(ids) for r,ids in included.items()},sort_keys=True).encode()).hexdigest()
    manifest=dict(status='PASS',task=task,outer_fold=task.split('__inner_')[0].removeprefix('outer_'),inner_holdout=task.split('__inner_')[1],
        source_train_domains=sorted({domain_from_id(bid) for bid in included['train']}),source_validation_domains=sorted({domain_from_id(bid) for bid in included['val']}),
        files={},scaler={'path':str((directory/'scaler.json').relative_to(ROOT)),'sha256':sha(directory/'scaler.json')},
        cohort_identity_sha256=cohort_sha,rules_sha256=rules_digest(),inner_future_opened=False,
        all_models_same_cohort=True,legacy_scores_reused=False,source_only_scaler=True,
        historical_id_selection_exposure_retained=True,
        read_boundaries={'source_train_future_labels_materialized':len(included['train']),
            'source_validation_future_labels_materialized':len(included['val']),
            'this_task_inner_future_labels_materialized':0,'this_task_inner_future_scores_computed':0,
            'outer_test_labels_materialized':0,'whole_pickle_future_bytes_deserialised':True})
    summary=dict(task=task,roles={},quality={})
    for role in ('train','val','inner'):
        name='inner_prefix' if role=='inner' else role
        data=stack_role(rows[role],included[role],scaler,targets[role] if role!='inner' else None)
        if role=='inner' and any(k in data for k in ('target','mask')):raise AssertionError('Inner future entered prefix cache')
        path=directory/(name+'.npz');save_npz(path,**data)
        manifest['files'][name]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),count=len(included[role]),
            ids_sha256=ids_sha256(included[role]),domains=dict(collections.Counter(data['domains'].tolist())))
        summary['roles'][role]=dict(legacy_count=len(registry.roles[task][role]),retained=len(included[role]),excluded=len(excluded[role]),
            ids_sha256=ids_sha256(included[role]),exclusion_reasons=dict(collections.Counter(e['reason'].split('_AT_')[0] for e in excluded[role])),
            domain_counts=dict(collections.Counter(data['domains'].tolist())),
            source_future_unsupported_count=int((~data['mask'][:,100:].any(-1)).sum()) if role!='inner' else 'NOT_OPENED')
        if role!='inner':
            summary['roles'][role]['support_by_domain']=source_support_summary(data)
            if role=='val' and any(x['future_supported_batteries']==0 for x in summary['roles'][role]['support_by_domain'].values()):
                raise DataContractBlocked(f'SOURCE_VALIDATION_DOMAIN_HAS_NO_FUTURE_SUPPORT:{task}')
            if role=='train' and sum(x['sparse_query_labels'] for x in summary['roles'][role]['support_by_domain'].values())==0:
                raise DataContractBlocked(f'SOURCE_TRAIN_HAS_NO_QUERY_SUPERVISION:{task}')
        summary['quality'][role]=quality_summary(rows[role]);del data
    atomic_json(directory/'cohort_private.json',dict(included=included,excluded=excluded))
    atomic_json(directory/'manifest.json',manifest)
    summary.update(manifest_sha256=sha(directory/'manifest.json'),scaler_sha256=manifest['scaler']['sha256'],
        seconds=time.perf_counter()-started,cohort_identity_sha256=cohort_sha)
    return summary,receipts


def prepare_c(tasks=None):
    require_c_contract(PACKAGE);REPORT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True);make_rules()
    registry=RoleRegistry.from_file(ROLE_LOCK);index=index_supplied_pkls(RAW_ROOT);fixed=fixed_debug_ids(registry)
    summaries=[];receipts=[]
    for task in tasks or EXPECTED_TASKS:
        try:summary,collected=build_task(task,registry,index,fixed)
        except DataContractBlocked as error:
            atomic_json(REPORT/'DATA_CONTRACT.json',dict(status='BLOCKED',task=task,reason=str(error),
                prefix_causality_verified=False,inner_future_opened=False,excluded_for_target_error=False))
            raise
        summaries.append(summary);receipts.extend(collected)
        atomic_json(REPORT/'COHORT_SUMMARY.json',dict(status='BUILDING',tasks=summaries,full_matrix_task_count=4,inner_future_opened=False,private_ids_committed=False))
        print('TASK_CACHE_READY '+task,flush=True)
    complete=len(summaries)==4;unique={r['battery_id']:r for r in receipts};checks=[r['checks'] for r in unique.values()]
    if complete:
        complete_source_coordinate_traces()
        provenance=seal_private_provenance()
    else:provenance=None
    fixed_checks=[c for c in checks if 'future_perturbation_exact' in c]
    p0=dict(status='PASS' if complete else 'PARTIAL',real_unique_prefixes=len(unique),fixed_real_source_prefix_interventions=len(fixed_checks),
        fixed_policy='at most2 lexicographic source-train batteries per available domain',
        full_vs_suffix_deleted_exact=sum(c['full_vs_deleted_suffix_exact'] for c in checks),
        future_perturbation_exact=sum(c.get('future_perturbation_exact',False) for c in fixed_checks),
        prefix_capacity_sensitive=sum(c.get('prefix_capacity_sensitive',False) for c in fixed_checks),prefix_raw_sensitive=sum(c.get('prefix_raw_sensitive',False) for c in fixed_checks),
        whole_pickle_future_bytes_deserialised=True,upstream_instrument_lineage_certified=False,inner_future_scoring_accessed=False,outer_test_accessed=False,
        labels_are_supplied_record_capacity_product=True)
    atomic_json(REPORT/'P0_PREFIX_CHECKS.json',p0)
    atomic_json(REPORT/'COHORT_SUMMARY.json',dict(status='PASS' if complete else 'PARTIAL',tasks=summaries,full_matrix_task_count=4,inner_future_opened=False,private_ids_committed=False))
    contract=dict(status='PASS' if complete else 'PARTIAL',version=C_RULES['version'],
        prefix_causality_verified=complete and all(c['full_vs_deleted_suffix_exact'] for c in checks),
        verification_scope='supplied-product C transform only; fixed-source interventions plus all-prefix deletion checks',
        source_data_root=str(RAW_ROOT),private_cache_root=str(DATA.relative_to(ROOT)),role_lock_sha256=sha(ROLE_LOCK),
        package_01_sha256=sha(PACKAGE/'01_STUDY_AND_DATA.md'),rules_sha256=rules_digest(),rules_document_sha256=sha(REPORT/'C_DATA_RULES.md'),
        private_point_provenance_manifest_path=str(provenance.relative_to(ROOT)) if provenance else None,
        private_point_provenance_manifest_sha256=sha(provenance) if provenance else None,
        prefix_checks_sha256=sha(REPORT/'P0_PREFIX_CHECKS.json'),cohort_summary_sha256=sha(REPORT/'COHORT_SUMMARY.json'),
        tasks=[dict(task=t['task'],manifest_path=str((DATA/t['task']/'manifest.json').relative_to(ROOT)),manifest_sha256=t['manifest_sha256'],scaler_sha256=t['scaler_sha256'],cohort_identity_sha256=t['cohort_identity_sha256']) for t in summaries],
        source_only_scalers=True,future_input_forbidden=True,inner_future_opened=False,whole_pickle_future_bytes_deserialised=True,
        outer_test_accessed=False,upstream_instrument_lineage_certified=False,legacy_labels_used=False,
        read_boundaries={'inner_future_labels_materialized':0,'inner_future_scores_computed':0,
            'outer_test_labels_materialized':0,'whole_pickle_future_bytes_deserialised':True,
            'source_supervision_role_scoped_by_task':True,'cross_task_role_overlap_retained':True,
            'tasks':[{ 'task':t['task'],'train_future_labels_materialized':t['roles']['train']['retained'],
                'val_future_labels_materialized':t['roles']['val']['retained'],
                'inner_future_labels_materialized':0,'inner_future_scores_computed':0} for t in summaries]})
    atomic_json(REPORT/'DATA_CONTRACT.json',contract);return contract


def materialize_inner_future(task,barrier_path):
    """Only after require_execution_ready + complete barrier, load inner labels."""
    from hcld_common import require_execution_ready
    require_execution_ready()
    expected=REPORT/'ALL_SOURCE_SELECTIONS_COMPLETE.json'
    if Path(barrier_path).resolve()!=expected.resolve():raise PermissionError('Noncanonical inner barrier path')
    # A direct call has the same immutable source-history/replay/ensemble guard
    # as the finalizer entrypoint. Lazy import avoids a module import cycle.
    from finalize_hcld import verify_barrier
    verify_barrier(ROOT)
    lock_sha=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json');verify_inner_barrier(ROOT,lock_sha)
    registry=RoleRegistry.from_file(ROLE_LOCK);directory=DATA/task;manifest=read_json(directory/'manifest.json')
    contract=read_json(REPORT/'DATA_CONTRACT.json')
    bound=[entry for entry in contract['tasks'] if entry['task']==task]
    if len(bound)!=1 or sha(directory/'manifest.json')!=bound[0]['manifest_sha256']:
        raise PermissionError('Task manifest changed after C data contract')
    provenance_path=(ROOT/contract['private_point_provenance_manifest_path']).resolve()
    if not provenance_path.is_relative_to(ROOT.resolve()) or sha(provenance_path)!=contract['private_point_provenance_manifest_sha256']:
        raise PermissionError('Original point provenance manifest changed')
    original={entry['battery_id']:entry for entry in read_json(provenance_path)['entries']}
    if sha(directory/'inner_prefix.npz')!=manifest['files']['inner_prefix']['sha256']:raise PermissionError('Inner prefix identity changed')
    prefixes=load_npz(directory/'inner_prefix.npz');index=index_supplied_pkls(RAW_ROOT);targets=[]
    future_path=directory/'inner_future_after_barrier.npz';future_receipt=directory/'INNER_FUTURE_RECEIPT.json'
    if future_path.is_file() and future_receipt.is_file():
        previous=read_json(future_receipt)
        if (previous.get('execution_lock_sha256')!=lock_sha or previous.get('barrier_sha256')!=sha(expected)
                or previous.get('sha256')!=sha(future_path)
                or previous.get('inner_prefix_sha256')!=manifest['files']['inner_prefix']['sha256']):
            raise PermissionError('Previously materialised inner labels or selection identity changed')
        return future_path
    for bid in prefixes['ids'].tolist():
        registry.assert_access(task,'inner',bid,purpose='prefix')
        source=resolve_registered_path(index,bid)
        provenance=original[bid];receipt_path=ROOT/provenance['receipt_path']
        if sha(receipt_path)!=provenance['receipt_sha256']:
            raise PermissionError('Original private point receipt changed')
        if file_sha256(source)!=provenance['raw_sha256']:
            raise PermissionError('Original supplied PKL changed since prefix construction')
        with source.open('rb') as stream:raw=pickle.load(stream)
        nominal,dod=nominal_capacity_and_dod(extract_prefix_records(raw));y=np.zeros(5000,dtype=np.float32);m=np.zeros(5000,dtype=bool)
        for i,record in enumerate(raw['cycle_data'][:5000]):
            value,good,_=record_soh(record,nominal*dod)
            if good:y[i],m[i]=np.float32((value-.8)/.2),True
        targets.append((y,m))
    path=future_path;save_npz(path,ids=prefixes['ids'],domains=prefixes['domains'],target=np.stack([v[0] for v in targets]),mask=np.stack([v[1] for v in targets]))
    atomic_json(directory/'INNER_FUTURE_RECEIPT.json',dict(status='PASS',task=task,execution_lock_sha256=lock_sha,
        barrier_sha256=sha(expected),path=str(path.relative_to(ROOT)),sha256=sha(path),labels_built_after_barrier=True,
        inner_prefix_sha256=manifest['files']['inner_prefix']['sha256'],all_original_raw_sha256_verified=True))
    return path


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('status','prepare-c'));parser.add_argument('--task',choices=EXPECTED_TASKS);args=parser.parse_args()
    if args.action=='status':print(json.dumps(read_json(REPORT/'DATA_CONTRACT.json') if (REPORT/'DATA_CONTRACT.json').is_file() else {'status':'NOT_BUILT'},ensure_ascii=False,indent=2))
    else:print(json.dumps(prepare_c([args.task] if args.task else None),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
