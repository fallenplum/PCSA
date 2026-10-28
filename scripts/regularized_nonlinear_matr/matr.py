"""Second-source, metadata-only protocol holdouts and split-local prefix features.

Only the 55 previously restored, strict-parser-compatible cells are candidates.
Splits use static metadata and boolean legacy eligibility, never target values.
The test cache contains no numerical future targets before the global seal.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from decimal import Decimal
import hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from . import common as c
from scripts.condition_generalization.data import certified_index
from scripts.condition_generalization.metadata import normalize_matr_policy,MATR_CONTINUATIONS
from scripts.causal_delta_bridge.prefix import fit_source_scaler,apply_source_scaler
from scripts.causal_delta_bridge import ridge as legacy
from src.models.causal_delta_bridge import prepare_raw_slots

PRIVATE=c.PRIVATE/'matr'
INDEX=PRIVATE/'DATA_MANIFEST.json'
SCOPE=PRIVATE/'SCOPE.json'
METADATA_DIRECTORY=c.ROOT.parent.parent/'BatteryLife/dataset/MATR_policy_metadata_20261029'
SEED=20261029
MAX_CANDIDATES=4096
ROLES=('train','val','test')
MIN_CELLS=(20,6,8)
MIN_GROUPS=(8,3,4)
RATIOS=(.7,.1,.2)
FIELDS=('planned_charge_rate_1_C','planned_charge_rate_2_C','planned_switch_soc_fraction')
SCHEMA='MATR_S520_F360_PLANNED_M3_V1'
POLICY_SOURCE='https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf'
ACCESSIBLE_AUTHOR_SOURCE='https://www.energy.gov/eere/vehicles/downloads/data-driven-prediction-battery-cycle-life-any-capacity-degradation'

def _planned(policy):
    # Calling the unchanged parser first rejects all unknown suffixes/families.
    parsed=normalize_matr_policy(policy)
    m=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*C\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)\s*-\s*(\d+(?:\.\d+)?)\s*C?\s*',policy)
    c.require(m is not None,'STRICT_PARSER_AND_RAW_PLAN_MISMATCH')
    first,q,second=map(Decimal,m.groups())
    return parsed,[float(first),float(second),float(q/Decimal(100))]

def schema():
    return {'schema':SCHEMA,'dimension':883,'shared_dimension':520,'raw_dimension':360,
        'metadata_dimension':3,'feature_order':['S[0:520]','F[520:880]','M[880:883]'],
        'metadata_fields':list(FIELDS),'metadata_units':['C_rate','C_rate','SOC_fraction'],
        'metadata_source':'restored original static policy_readable, strict full match; no curve inference',
        'single_stage_plan':'retain original first/second declared rates and switch fraction (normally same rates, 0.8)',
        'grouping':'unchanged strict parser normalized effective fast-charge stages; same policy across batches bound',
        'source_url':POLICY_SOURCE,'author_2019_protocol_slide_source':ACCESSIBLE_AUTHOR_SOURCE,
        'author_protocol_slide_page_one_based':4,'raw_cycle_blocks':[[1,25],[26,50],[51,75],[76,100]],
        'raw_bins':'fixed stored coordinates, not verified SOC alignment','batch_is_input':False,
        'temperature_or_future_Ah_or_life_is_input':False}

def _cohort():
    old,census,lineage=certified_index()
    recovery=c.read(c.OLD_PUBLIC/'METADATA_RECOVERY_STATUS.json')
    c.require(c.sha(METADATA_DIRECTORY/'RECOVERY_INDEX.json')==recovery['local_dataset_recovery_index_sha256'],'RESTORED_POLICY_INDEX_CHANGED')
    recovered=c.read(METADATA_DIRECTORY/'RECOVERY_INDEX.json')
    candidates=[];rejected=[];nonb4=0
    audit_private=c.ROOT.parent/'_target_validity_worktree/.cache/target_observation_validity_20261028'
    for entry in recovered['batches']:
        path=METADATA_DIRECTORY/entry['file']
        c.require(c.sha(path)==entry['sha256'],'RESTORED_ORIGINAL_POLICY_CHANGED')
        content=c.read(path)
        for p in content['policies']:
            bid=p['processed_cell_id']
            if bid not in old['cells'] or old['cells'][bid]['domain']!='MATR':continue
            nonb4+=1
            try:parsed,m=_planned(p['policy_original'])
            except ValueError as exc:
                rejected.append({'battery_id':bid,'reason':str(exc),'original_policy':p['policy_original']});continue
            cell=old['cells'][bid]
            eligible=bool(cell['eligible']);reason='' if eligible else 'original_prefix_ineligible'
            if eligible:
                for name in ('prefix','receipt'):c.authenticated(c.BRIDGE_PRIVATE,cell[name])
                prefix=c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,cell['prefix']),('soh_mask','anchor_encoded'))
                c.require(bool(prefix['soh_mask'][99]) and bool(np.isfinite(prefix['anchor_encoded'])),'LEGACY_PREFIX_ELIGIBILITY_INCONSISTENT')
                mask=c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,cell['target']),('target_mask',))['target_mask']
                state=c.load_npz(c.authenticated(audit_private,census['cells'][bid]['capacity_npz']),('capacity_state',))['capacity_state']
                eligible=bool((mask & (state==1))[100:].any())
                if not eligible:reason='no_scored_future_V1_1_support'
            raw_id=p['original_batch_cell_id'];physical='MATR/'+MATR_CONTINUATIONS.get(raw_id,raw_id)
            c.require(p['physical_cell_id']==physical.split('/')[1],'ORIGINAL_PHYSICAL_ALIAS_CHANGED')
            candidates.append({'battery_id':bid,'source_dataset':'MATR','physical_cell_id':physical,
                'split_group_id':'MATR/'+parsed['fast_charge_policy_key'],'protocol_family':parsed['protocol_family'],
                'original_batch':p['original_batch'],'original_policy':p['policy_original'],
                'metadata':m,'eligible':eligible,'eligibility_reason':reason,
                'policy_file_sha256':entry['sha256'],'prefix_sha256':cell['prefix']['sha256'],
                'target_sha256':cell['target']['sha256'],'V1_1_capacity_sha256':census['cells'][bid]['capacity_npz']['sha256']})
    c.require(nonb4==72 and len(candidates)==55 and len(rejected)==17,'EXACT_RESTORED_55_CANDIDATE_SCOPE_REQUIRED')
    # Stable physical de-duplication never consults curve values or lifetime.
    byphysical=defaultdict(list)
    for row in candidates:
        if row['eligible']:byphysical[row['physical_cell_id']].append(row)
    rows=[];duplicates=[]
    for physical,items in sorted(byphysical.items()):
        c.require(len({r['split_group_id'] for r in items})==1,'ALIASED_PHYSICAL_POLICY_CONFLICT')
        items=sorted(items,key=lambda r:r['battery_id'])
        rows.append(items[0]);duplicates.extend(r['battery_id'] for r in items[1:])
    return sorted(rows,key=lambda r:r['battery_id']),{'candidates':candidates,'rejected_original_family':rejected,
        'deduplicated_alias_records':duplicates,'lineage':lineage,'recovery_index_sha256':c.sha(METADATA_DIRECTORY/'RECOVERY_INDEX.json')},old,census

def _split_summary(assign,groups):
    return {role:{'cells':sum(len(groups[g]) for g in assign[role]),'groups':len(assign[role])} for role in ROLES}

def _range_check(assign,groups):
    training=[r for g in assign['train'] for r in groups[g]]
    ranges={};failures=[]
    for family in sorted({r['protocol_family'] for values in groups.values() for r in values}):
        train=np.asarray([r['metadata'] for r in training if r['protocol_family']==family],np.float64)
        held=[r for role in ('val','test') for g in assign[role] for r in groups[g] if r['protocol_family']==family]
        if not held:continue
        if not len(train):failures.append(family+'/no_training_family');continue
        lo,hi=train.min(0),train.max(0)
        ranges[family]={'train_min':lo.tolist(),'train_max':hi.tolist()}
        for role in ('val','test'):
            values=np.asarray([r['metadata'] for g in assign[role] for r in groups[g] if r['protocol_family']==family],np.float64)
            if len(values) and not bool(((values>=lo)&(values<=hi)).all()):failures.append(family+'/'+role+'/outside_train_coordinate_range')
    return not failures,ranges,failures

def generate_splits(rows,*,seed=SEED,maximum=MAX_CANDIDATES):
    """4096 metadata-only multinomial group assignments; select best feasible pair."""
    c.require(seed==SEED and maximum==MAX_CANDIDATES,'FROZEN_MATR_CANDIDATE_GENERATOR_REQUIRED')
    groups=defaultdict(list)
    for r in rows:groups[r['split_group_id']].append(r)
    keys=sorted(groups);n=len(rows);g=len(keys);rng=np.random.default_rng(seed)
    pool=[];feasible=[]
    for i in range(maximum):
        sizes=rng.multinomial(g,RATIOS);perm=rng.permutation(g);a,b=int(sizes[0]),int(sizes[0]+sizes[1])
        assign={role:sorted(keys[int(j)] for j in selected) for role,selected in zip(ROLES,(perm[:a],perm[a:b],perm[b:]))}
        summary=_split_summary(assign,groups)
        count_ok=all(summary[role]['cells']>=MIN_CELLS[k] and summary[role]['groups']>=MIN_GROUPS[k] for k,role in enumerate(ROLES))
        range_ok,ranges,failures=_range_check(assign,groups) if count_ok else (False,{},['minimum_cell_or_group_counts'])
        score=sum(abs(summary[role]['cells']/max(n,1)-RATIOS[k])+abs(summary[role]['groups']/max(g,1)-RATIOS[k]) for k,role in enumerate(ROLES))
        lex=tuple(tuple(assign[r]) for r in ROLES)
        item={'candidate_id':i,'group_assignment':assign,'summary':summary,'objective_L1_cell_plus_group_ratio':score,
            'feasible':bool(count_ok and range_ok),'ranges_by_family':ranges,'reasons':failures}
        pool.append(item)
        if item['feasible']:feasible.append((score,lex,item))
    feasible.sort(key=lambda x:(x[0],x[1]));selected=[];best=None
    for i,(score,lex,item) in enumerate(feasible):
        if best is not None and score+feasible[0][0]>best[0]+1e-15:break
        tests=set(item['group_assignment']['test'])
        for score2,lex2,other in feasible[i+1:]:
            if best is not None and score+score2>best[0]+1e-15:break
            if tests.isdisjoint(other['group_assignment']['test']):
                pair=sorted(((lex,item),(lex2,other)),key=lambda z:z[0])
                key=(score+score2,tuple(x[0] for x in pair))
                if best is None or key<(best[0],best[1]):best=(key[0],key[1],[x[1] for x in pair])
    if best is not None:selected=best[2]
    elif feasible:selected=[feasible[0][2]]
    splits={}
    for k,item in enumerate(selected,1):
        splits['MG'+str(k)]={role:sorted(r['battery_id'] for group in item['group_assignment'][role] for r in groups[group]) for role in ROLES}
    return splits,pool,{'feasible_candidates':len(feasible),'selected_candidate_ids':[r['candidate_id'] for r in selected],
        'selected_summaries':{name:item['summary'] for name,item in zip(splits,selected)},
        'selected_ranges':{name:item['ranges_by_family'] for name,item in zip(splits,selected)},
        'selected_objective_sum':sum(r['objective_L1_cell_plus_group_ratio'] for r in selected),
        'two_split_test_strategies_disjoint':len(selected)==2,
        'scope_status':'TWO_SPLIT_INTERNAL_PROTOCOL_HOLDOUT' if len(selected)==2 else 'SINGLE_SPLIT_EXTERNAL_SCOPE' if selected else 'MATR_SCOPE_INFEASIBLE'}

def _extract(pack):
    """Exact original ABS four-block summaries without any DELTA branch."""
    raw=pack['RAW'];point=pack['point_mask'];n=len(raw)
    absolute=np.empty((n,360),np.float64);support=np.empty((n,360),bool)
    ratios=np.empty((n,120),np.float64);coverage=np.empty((n,200),np.float64)
    for start in range(0,n,32):
        stop=min(start+32,n)
        with torch.no_grad():slots=prepare_raw_slots(torch.from_numpy(np.ascontiguousarray(raw[start:stop])),torch.from_numpy(np.ascontiguousarray(point[start:stop])),'A')
        common=slots['Mstar'].numpy()
        absolute[start:stop],support[start:stop],ratios[start:stop]=legacy._masked_summary(slots['content'].numpy(),common)
        coverage[start:stop]=common.reshape(stop-start,100,2,150).mean(-1,dtype=np.float64).reshape(stop-start,200)
    common=np.concatenate((np.where(pack['soh_mask'],pack['S'].astype(np.float64),0.),pack['soh_mask'].astype(np.float64),coverage,ratios),1)
    return {'common':common,'absolute':absolute,'summary_supported':support,'soh_mask':pack['soh_mask']}

def _fit_features(features):
    common=features['common'];raw=features['absolute'];support=features['summary_supported'];count=support.sum(0)
    mean=np.where(support,raw,0.).sum(0,dtype=np.float64)/np.maximum(count,1)
    deviation=np.sqrt(np.square(np.where(support,raw-mean,0.)).sum(0,dtype=np.float64)/np.maximum(count,1))
    return {'fit_role':'current_MG_train_only','common_mean':common.mean(0).tolist(),
        'common_scale':np.maximum(common.std(0),1e-6).tolist(),'raw_mean':mean.tolist(),
        'raw_scale':np.maximum(deviation,1e-6).tolist(),'raw_observed_count':count.tolist(),'scale_floor':1e-6}

def _transform(features,scaler):
    S=(features['common']-np.asarray(scaler['common_mean']))/np.asarray(scaler['common_scale'])
    S[:,:100]=np.where(features['soh_mask'],S[:,:100],0.)
    F=np.where(features['summary_supported'],(features['absolute']-np.asarray(scaler['raw_mean']))/np.asarray(scaler['raw_scale']),0.)
    return np.concatenate((S,F),1)

def _prepare_packs(splits,rows,old,census):
    byid={r['battery_id']:r for r in rows};index={'splits':{},'schema':schema()}
    audit_private=c.ROOT.parent/'_target_validity_worktree/.cache/target_observation_validity_20261028'
    for name,roles in splits.items():
        directory=PRIVATE/'features'/name
        prefixes={bid:c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,old['cells'][bid]['prefix'])) for ids in roles.values() for bid in ids}
        pscaler=fit_source_scaler([prefixes[b] for b in roles['train']])
        c.write(directory/'prefix_scaler.json',pscaler)
        M=np.asarray([byid[b]['metadata'] for b in roles['train']],np.float64)
        mscaler={'fit_role':'current_MG_train_only','fields':list(FIELDS),'mean':M.mean(0).tolist(),
            'scale':np.where(M.std(0)>0,M.std(0),1.).tolist(),'dimension':3}
        c.write(directory/'metadata_scaler.json',mscaler)
        packs={};features={}
        for role,ids in roles.items():
            pp=[apply_source_scaler(prefixes[b],pscaler) for b in ids]
            pack={key:np.stack([p[key] for p in pp]) for key in ('RAW','S','soh_mask','point_mask')}
            features[role]=_extract(pack)
            packs[role]={'anchor':np.asarray([p['anchor_encoded'] for p in pp],np.float32),
                'ids':np.asarray(ids),'sources':np.asarray(['MATR']*len(ids)),
                'split_groups':np.asarray([byid[b]['split_group_id'] for b in ids]),
                'physical_cell_ids':np.asarray([byid[b]['physical_cell_id'] for b in ids]),
                'query_cycles':c.query_cycles(),'query_indices':c.query_indices()}
        fscaler=_fit_features(features['train']);c.write(directory/'feature_scaler.json',fscaler)
        manifest={'roles':{},'feature_dimension':883,'scaler_fit_ids':roles['train'],
            'prefix_scaler':c.item(directory/'prefix_scaler.json'),'feature_scaler':c.item(directory/'feature_scaler.json'),
            'metadata_scaler':c.item(directory/'metadata_scaler.json'),'schema':schema()}
        for role,ids in roles.items():
            pack=packs[role];m=(np.asarray([byid[b]['metadata'] for b in ids],np.float64)-np.asarray(mscaler['mean']))/np.asarray(mscaler['scale'])
            pack['features']=np.concatenate((_transform(features[role],fscaler),m),1)
            states=[];masks=[]
            for b in ids:
                state=c.load_npz(c.authenticated(audit_private,census['cells'][b]['capacity_npz']),('capacity_state',))['capacity_state']
                mask=c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,old['cells'][b]['target']),('target_mask',))['target_mask']
                states.append(state);masks.append(mask & (state==1))
            pack['target_mask']=np.stack(masks);pack['capacity_state']=np.stack(states)
            if role!='test':
                tt=[c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,old['cells'][b]['target']),('target_encoded','provenance')) for b in ids]
                pack['target_encoded']=np.stack([t['target_encoded'] for t in tt]);pack['provenance']=np.stack([t['provenance'] for t in tt])
            c.require(pack['features'].shape==(len(ids),883) and pack['features'].dtype==np.float64 and np.isfinite(pack['features']).all(),'FINITE_MATR_883_FEATURES_REQUIRED')
            path=directory/('test_prefix.npz' if role=='test' else role+'.npz')
            c.save_npz(path,**pack);manifest['roles'][role]=c.item(path)
        c.write(directory/'manifest.json',manifest);index['splits'][name]=c.item(directory/'manifest.json')
    return index

def prepare():
    if INDEX.exists():
        index=c.read(INDEX)
        for item in index['splits'].values():
            manifest=c.read(c.authenticated(c.PRIVATE,item))
            for role in manifest['roles'].values():c.authenticated(c.PRIVATE,role)
            for key in ('prefix_scaler','feature_scaler','metadata_scaler'):c.authenticated(c.PRIVATE,manifest[key])
        return c.read(SCOPE)
    c.require(not c.LOCK.exists(),'MATR_PREPARATION_AFTER_RESEARCH_LOCK_FORBIDDEN')
    rows,receipt,old,census=_cohort();splits,pool,selection=generate_splits(rows)
    c.write(PRIVATE/'COHORT.json',{'rows':rows,**receipt,'numeric_future_targets_read':False})
    c.write(PRIVATE/'CANDIDATES.json',{'seed':SEED,'maximum_candidates':MAX_CANDIDATES,
        'generator':'each candidate multinomial(n_groups,[.7,.1,.2]) then random group permutation',
        'objective':'sum absolute cell-ratio and group-ratio deviations from .7/.1/.2; pair sum; sorted assignment lex tie',
        'candidate_count':len(pool),'candidates':pool,'selection':selection,'uses_future_values_or_lifetime_or_errors':False})
    c.write(PRIVATE/'SPLITS.json',splits)
    index=_prepare_packs(splits,rows,old,census)
    index['cohort_sha256']=c.sha(PRIVATE/'COHORT.json');index['candidate_pool_sha256']=c.sha(PRIVATE/'CANDIDATES.json');index['splits_sha256']=c.sha(PRIVATE/'SPLITS.json')
    c.write(INDEX,index)
    scope={'status':selection['scope_status'],'feasible_splits':list(splits),
        'candidate_cells_strict_parser':55,'eligible_physical_cells':len(rows),
        'effective_strategy_groups':len({r['split_group_id'] for r in rows}),
        'strict_rejections_unknown_suffix':17,'b4_excluded':31,'physical_aliases_removed':len(receipt['deduplicated_alias_records']),
        'prefix_ineligible':sum(not r['eligible'] for r in receipt['candidates']),
        'families':dict(Counter(r['protocol_family'] for r in rows)),
        'metadata_schema':schema(),'selection':selection,'splits_summary':selection['selected_summaries'],
        'candidate_pool_sha256':index['candidate_pool_sha256'],'split_identity_sha256':index['splits_sha256'],
        'data_manifest_sha256':c.sha(INDEX),'source_lineage':receipt['lineage'],
        'metadata_only_splitting':True,'future_values_used_for_splitting':False,
        'new_downloads':0,'ISU_weights_or_scalers_transferred':False,'historically_exposed_source':True}
    c.write(SCOPE,scope);c.public_guard(scope);c.write(c.PUBLIC/'MATR_SCOPE.json',scope)
    _report(scope)
    return scope

def _report(scope):
    lines=['# MATR 范围与固定协议留出\n',
        '**状态：'+scope['status']+'。** 这是第二来源内部协议留出，不是 ISU→MATR 零样本迁移。',
        '既有 72 个非 b4 原串候选中，55 个通过未修改的严格 parser；另 17 个未知后缀原样保留并不入组，31 个 b4 不属本轮范围。55 个候选经既有前缀与 V1.1 资格后，保留 '+str(scope['eligible_physical_cells'])+' 个物理电池、'+str(scope['effective_strategy_groups'])+' 个规范化有效策略组。',
        '物理续测 alias 按既有官方五项映射绑定；本次重复记录去重数='+str(scope['physical_aliases_removed'])+'。同策略跨 batch 整组绑定，未将 batch 输入模型。',
        'M 固定为原计划第一倍率 C1、第二倍率 C2（单位 C-rate）与原计划 SOC 切换分数 Q1/100。严格原串定义 C1(Q1%)-C2；9 条单段原串本身均完整保留相同两倍率和 80% 切换，没有从简化有效策略反推。有效策略键删除零长度与冗余切换，分组不依赖全寿命实测曲线。[原作者2019 DOE报告第4页](https://www.energy.gov/eere/vehicles/downloads/data-driven-prediction-battery-cycle-life-any-capacity-degradation) 明确 C1/C2 为前两段电流、Q1 为切换 SOC；80%后使用公共1C充电至3.6V再恒压。原串绑定和哈希复用上一轮已恢复工件。',
        '## 候选生成与选择\n',
        'seed=20261029；固定生成 4096 个候选。每候选先对策略组数量做 multinomial(组数,[.7,.1,.2])，再随机排列全部组整体分配 train/val/test。最低 cell 数为20/6/8，组数为8/3/4。验证、测试在可比 single/two-stage 家族内，每项 M 均落入该家族 train 的逐维范围；这不表示位于联合凸包内。',
        '目标为 cell 比例及 group 比例相对7:1:2的绝对偏差和；先选两份 test 策略互斥的可行划分，再按两份目标和最小、sorted 组键字典序打破平局；若联合不可行才选同池最优单份。全部候选、目标和选择身份在本地冻结，没有根据寿命、曲线形状或预测结果选择。',
        '候选可行数='+str(scope['selection']['feasible_candidates'])+'，选中候选编号='+str(scope['selection']['selected_candidate_ids'])+'。',
        '| 划分 | train cell / group | val cell / group | test cell / group |','| --- | --- | --- | --- |']
    for name,roles in scope['splits_summary'].items():lines.append('| '+name+' | '+' | '.join(str(roles[r]['cells'])+' / '+str(roles[r]['groups']) for r in ROLES)+' |')
    if not scope['feasible_splits']:lines.append('无候选同时满足已冻结的数量和逐维范围条件；不放宽约束，不训练 MATR。')
    lines+=['## 数据与评估边界\n',
        '每份 MG 独立拟合前缀 RAW/SOH scaler、S/F 特征 scaler 和 M3 scaler，均仅来自其 train。特征为 S520+四段绝对 VIQ 摘要 F360+M3=883；使用新适配器，旧 ISU 的 882 维实现不改。后续 guard 从当前 FULL FP64 train 严格恒零列拟合。没有差分、输出 clipping、平滑或新模态。',
        '复用既有 canonical supplied-cycle 前100输入、SOH100锚定、V1.1标签支持和128 query。test 特征工件不含未来 target_encoded，全部来源选模封存后才通过受控入口解码既有目标；资格只检查既有标签可用性。',
        '优势：来源独立、按完整策略留出、物理 alias 与跨 batch 策略绑定、输入与监督规则相同。局限：55候选不是原论文全队列；单来源内部留出仍不证明跨来源迁移；batch 与未输入温度等条件可能混杂；逐维范围内不等于纯组合泛化，历史开发暴露仍保留。']
    # Keep the Markdown table contiguous inside the paragraph-separated report.
    first=next(i for i,line in enumerate(lines) if line.startswith('| 划分'))
    stop=first
    while stop<len(lines) and lines[stop].startswith('|'):stop+=1
    lines[first:stop]=['\n'.join(lines[first:stop])]
    p=c.REPORT/'MATR_SCOPE_AND_SPLITS.md';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('\n\n'.join(lines)+'\n',encoding='utf8',newline='\n')

def load_manifest(split):
    c.require(split in c.read(SCOPE)['feasible_splits'],'UNKNOWN_OR_INFEASIBLE_MATR_SPLIT')
    return c.read(c.authenticated(c.PRIVATE,c.read(INDEX)['splits'][split]))

def load_pack(split,role):
    c.require(role in ROLES,'UNKNOWN_MATR_ROLE')
    if role=='test':
        seal=c.read(c.PUBLIC/'SELECTION_COMPLETE.json')
        c.require(seal['status']=='COMPLETE' and seal['lock_sha256']==c.sha(c.LOCK),'ALL_SOURCE_SELECTION_SEAL_REQUIRED_BEFORE_MATR_TEST_TARGETS')
    manifest=load_manifest(split);pack=c.load_npz(c.authenticated(c.PRIVATE,manifest['roles'][role]))
    if role=='test':
        old,_,_=certified_index()
        tt=[c.load_npz(c.authenticated(c.BRIDGE_PRIVATE,old['cells'][str(b)]['target']),('target_encoded','provenance')) for b in pack['ids']]
        pack.update(target_encoded=np.stack([t['target_encoded'] for t in tt]),provenance=np.stack([t['provenance'] for t in tt]))
    c.require(pack['features'].shape==(len(pack['ids']),883) and np.isfinite(pack['features']).all(),'FINITE_UNCHANGED_MATR_FEATURES_REQUIRED')
    return pack
