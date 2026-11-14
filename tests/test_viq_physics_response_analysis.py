"""Synthetic schema regression. No real model, label or target artifact is read."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.srsr_physics_v1 import analysis as legacy
from scripts.srsr_physics_v1.independent_replay import QUERY_RECORDS, array_metrics
from scripts.viq_physics_response import analysis, protocol


def digest(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def archive(path, domain, bias, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    count=2
    target=np.tile(.85-.00004*np.arange(5000,dtype=np.float32),(count,1))
    signed={31415:1.,2024:-1.,1234:.5}[seed]
    prediction=target[:,QUERY_RECORDS-1].copy()
    prediction+=(signed*bias*np.asarray([1.,1.4],np.float32))[:,None]
    score=np.zeros((count,5000),bool)
    score[0,100:2000]=True
    score[1,100:700]=True
    names=np.asarray(['synthetic_'+domain+'_0','synthetic_'+domain+'_1'])
    domains=np.asarray([domain]*count)
    values=dict(queries=prediction.astype(np.float64),target_encoded=target,
                score_mask=score,ids=names,domains=domains)
    np.savez_compressed(path,**values)
    aggregates,cells,_=array_metrics(**values)
    return aggregates,cells


def config_bias(config):
    feature={'F1':.05,'F2':.01,'F3':.06,'F4':.07}[config['feature_set']]
    view={'LEGACY_FUSION':.08,'R_ONLY':.12,'N_ONLY':.13,'FUSION':.07,'ROUTE':.06}[config['view']]
    route=-.005*sum(map(int,config['route_bits']))
    local={'MAMBA':0.,'TCN':.02,'TCN_MAMBA':.01}[config['local']]
    cross={'MAMBA':0.,'GRU':.01,'TRANSFORMER':.02,'MLP':.03}[config['cross']]
    decoder={'FLOW':0.,'QUERY_MLP':.01,'ODE':.02}[config['decoder']]
    return feature+view+route+local+cross+decoder


def stage_environment(root, name, spec, units, parent_binding):
    stage=root/name
    private,public=stage/'private',stage/'public'
    spec=deepcopy(spec)
    spec['development_units']=[unit for unit in units if unit['phase']=='development']
    spec['fixed_confirmation_units']=[unit for unit in units if unit['phase']=='confirmation']
    spec_path=stage/'SPEC.json'
    write(spec_path,spec)
    lock=stage/'LOCK.json'
    write(lock,dict(status='SYNTHETIC_NOT_RESEARCH',spec_sha256=protocol.file_sha256(spec_path)))
    binding=dict(private_root=str(private),public_root=str(public),execution_lock=str(lock),parent_binding=str(parent_binding))
    binding_path=stage/'BINDING.json'
    write(binding_path,binding)
    return binding,spec_path,binding_path


def actual_entry(unit,binding,spec_path,binding_path,inner_domain=None):
    name=unit['name']
    private,public=Path(binding['private_root']),Path(binding['public_root'])
    source=private/'fits'/name/'source_validation.npz'
    aggregate,_=archive(source,'CALCE' if unit['fold']!='CALCE' else 'HUST',config_bias(unit['config']),unit['seed'])
    receipt_path=public/'fits'/(name+'.json')
    receipt=dict(status='DONE_WITH_EVIDENCE',unit=unit,lock_sha256=protocol.file_sha256(binding['execution_lock']),
        selected_checkpoint_sha256=digest(name+'/selected'),validation_archive_sha256=protocol.file_sha256(source),
        selected_source_validation=aggregate,target_used_for_selection=False,successful_updates=2500,
        selected_update=2000,sample_presentations=80000,auxiliary_input_presentations=80000,
        wall_seconds_this_invocation=11.,training_seconds=8.,validation_seconds=1.,
        build=dict(parameters=110000+(20000 if unit['config']['decoder']=='QUERY_MLP' else 0)),
        peak_gpu_allocated_bytes=123456)
    write(receipt_path,receipt)
    public.mkdir(parents=True,exist_ok=True)
    with (public/'PROCESS_ATTEMPTS.jsonl').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(mode='fit',unit=unit,returncode=0,wall_seconds=11.))+'\n')
    entry=dict(unit=unit,binding_path=str(binding_path),spec_path=str(spec_path),
               fit_receipt_path=str(receipt_path),source_archive_path=str(source))
    if inner_domain is not None:
        evaluate(entry,binding,'inner',inner_domain)
    return entry,receipt


def evaluate(entry,binding,role,domain):
    unit=entry['unit'];name=unit['name']
    path=Path(binding['private_root'])/'evaluations'/name/(role+'.npz')
    aggregate,_=archive(path,domain,config_bias(unit['config']),unit['seed'])
    receipt_path=Path(binding['public_root'])/'evaluations'/(name+'__'+role+'.json')
    receipt=json.loads(Path(entry['fit_receipt_path']).read_text(encoding='utf-8'))
    write(receipt_path,dict(unit=unit,role=role,aggregate=aggregate,
        selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
        prediction_archive_sha256=protocol.file_sha256(path),target_used_for_selection=False))
    prefix='inner' if role=='inner' else 'target'
    entry[prefix+'_archive_path']=str(path)
    entry[prefix+'_receipt_path']=str(receipt_path)


def synthetic_f0_history(root, binding, spec, parent_path):
    """Create metadata-only historical stubs, never a real reuse certificate."""
    previous_root=root/'HISTORICAL_F0_SYNTHETIC_NOT_RESEARCH'
    old_private,old_public,old_runtime=(previous_root/name for name in ('private','public','runtime'))
    parent=json.loads(Path(parent_path).read_text(encoding='utf-8'))
    old_manifests,new_manifests={},{}
    old_units=[]
    for context in spec['source_inner_contexts']:
        parent_manifest=Path(parent['private_root'])/'data'/context['name']/'MANIFEST.json'
        write(parent_manifest,dict(artifact_type='SYNTHETIC_NOT_RESEARCH',context=context['name'],
            legal_support_hash=digest('synthetic_support/'+context['name'])))
        manifest=dict(context=context['name'],source_train_cells=8,source_validation_cells=2,
            source_train_ID_order_sha256=digest('synthetic_train_order/'+context['name']),
            parent_data_manifest_sha256=protocol.file_sha256(parent_manifest))
        old_manifest=old_private/'data'/context['name']/'MANIFEST.json'
        new_manifest=Path(binding['private_root'])/'data'/context['name']/'MANIFEST.json'
        write(old_manifest,dict(manifest,feature_dimensions=48))
        write(new_manifest,dict(manifest,feature_dimensions=26))
        old_manifests[context['name']]=protocol.file_sha256(old_manifest)
        new_manifests[context['name']]=protocol.file_sha256(new_manifest)
        old_units.append(dict(name=f"DEV__{context['outer']}__V1__2024",phase='development',
            context=context['name'],fold=context['outer'],arm='V1',seed=2024))
    old_scoring=deepcopy(spec['scoring'])
    old_scoring.update(bootstrap_seed=20200101,final_target_access='SYNTHETIC_PREVIOUS_DESCRIPTION')
    old_spec=old_runtime/'SPEC.json'
    write(old_spec,dict(source_inner_contexts=spec['source_inner_contexts'],
                        scoring=old_scoring,development_units=old_units))
    repository=Path(analysis.__file__).resolve().parents[2]
    relative_files=('scripts/srsr_physics_v1/independent_replay.py',
                    'scripts/srsr_physics_v1/data.py')
    old_lock=old_runtime/'EXECUTION_LOCK.json'
    write(old_lock,dict(status='SYNTHETIC_NOT_RESEARCH',spec_sha256=protocol.file_sha256(old_spec),
        data_manifest_sha256=old_manifests,
        code_sha256={relative:protocol.file_sha256(repository/relative) for relative in relative_files}))
    new_lock=json.loads(Path(binding['execution_lock']).read_text(encoding='utf-8'))
    new_lock['data_manifest_sha256']=new_manifests
    write(Path(binding['execution_lock']),new_lock)
    old_binding_path=old_runtime/'BINDING_PRIVATE.json'
    write(old_binding_path,dict(private_root=str(old_private),public_root=str(old_public),
        runtime_root=str(old_runtime),execution_lock=str(old_lock),parent_binding=str(parent_path)))
    binding['previous_v2_binding']=str(old_binding_path)
    forwards,replays=[],[]
    for index,unit in enumerate(old_units):
        aggregates={}
        for role,domain in [('val','CALCE'),('inner',spec['source_inner_contexts'][index]['inner'])]:
            aggregates[role]={}
            for window in spec['scoring']['windows']:
                supported=window!='tail'
                value=.02+.01*index
                native=dict(cells=2,points=20,MAE=value,RMSE=value+.01,MAPE=100*value) if supported else {}
                aggregates[role][window]=dict(cells=2 if supported else 0,points=20 if supported else 0,
                    sources={domain:native} if supported else {},source_count=int(supported),
                    point_MAPE=100*value+1 if supported else None,
                    MAE=value if supported else None,RMSE=value+.01 if supported else None,
                    MAPE=100*value if supported else None)
        selected=digest('synthetic_F0_selected/'+unit['name'])
        source_sha=digest('synthetic_F0_source_archive/'+unit['name'])
        inner_sha=digest('synthetic_F0_inner_archive/'+unit['name'])
        fit=old_public/'fits'/(unit['name']+'.json')
        write(fit,dict(status='DONE_WITH_EVIDENCE',unit=unit,target_used_for_selection=False,
            lock_sha256=protocol.file_sha256(old_lock),selected_checkpoint_sha256=selected,
            validation_archive_sha256=source_sha,selected_source_validation=aggregates['val'],
            selected_update=2000,successful_updates=2500,
            build=dict(parameters=127089,feature_mode='PHYSICS_V2_FUSED',
                       feature_version='SYNTHETIC_48D_NOT_RESEARCH')))
        write(old_public/'evaluations'/(unit['name']+'__inner.json'),
            dict(status='DONE_WITH_EVIDENCE',unit=unit,role='inner',target_used_for_selection=False,
                lock_sha256=protocol.file_sha256(old_lock),selected_checkpoint_sha256=selected,
                prediction_archive_sha256=inner_sha,aggregate=aggregates['inner']))
        forwards.append(dict(status='DONE_WITH_EVIDENCE',unit=unit,bitwise_array_equal=True,
            registered_tolerance_passed=True,source_fit_receipt_sha256=protocol.file_sha256(fit),
            selected_checkpoint_sha256=selected,selected_source_archive_sha256=source_sha,
            source_manifest_sha256=old_manifests[unit['context']]))
        for split,archive_sha in [('val',source_sha),('inner',inner_sha)]:
            replays.append(dict(archive_sha256=archive_sha,split=split,arm='V1',seed=2024,
                                cells=2,status='PASS',mismatch_count=0))
    forwards.extend(dict(unit=dict(name='SYNTHETIC_UNREFERENCED_'+str(i))) for i in range(80))
    replays.extend(dict(archive_sha256=digest('SYNTHETIC_UNREFERENCED_'+str(i)),
                        status='PASS',mismatch_count=0) for i in range(194))
    write(old_public/'SELECTED_FORWARD_REPLAY.json',dict(artifact_type='SYNTHETIC_STUB_NOT_RESEARCH',
        status='DONE_WITH_EVIDENCE',accepted_units=84,bitwise_array_equal_units=84,failed_units=0,
        source_only=True,before_target_evaluation=True,target_array_reads=0,
        lock_sha256=protocol.file_sha256(old_lock),records=forwards))
    write(old_public/'INDEPENDENT_ARRAY_REPLAY.json',dict(artifact_type='SYNTHETIC_STUB_NOT_RESEARCH',
        status='PASS',arrays=202,rows=replays))
    payload=[]
    for path in sorted(previous_root.rglob('*')):
        if path.is_file():
            payload.append(dict(relative_path=path.relative_to(previous_root).as_posix(),
                bytes=path.stat().st_size,sha256=protocol.file_sha256(path),mtime_ns=path.stat().st_mtime_ns))
    artifact_manifest=old_private/'COMPLETED_ARTIFACT_MANIFEST.json'
    write(artifact_manifest,dict(status='FROZEN_COMPLETED_ARTIFACT_MANIFEST',
        artifact_type='SYNTHETIC_STUB_NOT_RESEARCH',files=payload,payload_files=len(payload),
        execution_lock_sha256=protocol.file_sha256(old_lock)))
    synthetic_archive_sha=digest('SYNTHETIC_ARCHIVE_NO_REAL_PAYLOAD')
    write(old_private/'COMPLETED_ARCHIVE_RECEIPT.json',dict(status='COMPLETE_VERIFIED_PRIVATE_ARCHIVE',
        artifact_type='SYNTHETIC_STUB_NOT_RESEARCH',payload_files=len(payload),
        manifest_sha256=protocol.file_sha256(artifact_manifest),archive_sha256=synthetic_archive_sha))
    return dict(public_root=old_public,manifest_sha256=protocol.file_sha256(artifact_manifest),
                archive_sha256=synthetic_archive_sha)


def test_complete_dynamic_schema_aliases_and_source_context_isolation(monkeypatch):
    task=Path(__file__).resolve().parents[2]
    fixture=task/'private/SYNTHETIC_ANALYSIS_TEST'/('RUN_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f'))
    fixture.mkdir(parents=True)
    write(fixture/'SYNTHETIC_NOT_RESEARCH.json',dict(real_labels_read=0,neural_forwards=0,optimizer_updates=0))
    spec=json.loads((task/'repository/configs/viq_physics_response/SPEC.json').read_text(encoding='utf-8'))
    parent=dict(private_root=str(fixture/'HISTORICAL_PRIVATE_SYNTHETIC_NOT_RESEARCH'),
                public_root=str(fixture/'HISTORICAL_PUBLIC_SYNTHETIC_NOT_RESEARCH'))
    parent_path=fixture/'PARENT_BINDING_SYNTHETIC_NOT_RESEARCH.json'
    write(parent_path,parent)
    choices,registry,entries,reuses={},{},[],[]
    for stage in protocol.STAGE_ORDER:
        candidates=protocol.stage_candidates(stage,choices)
        identities={}
        for candidate in candidates:
            for context in spec['source_inner_contexts']:
                key=candidate['config_sha256']+'/'+context['name']+'/2024'
                identities[key]={name:digest(name+'/'+key) for name in protocol.IDENTITY_KEYS}
        manifest=protocol.make_stage_manifest(stage,choices,spec['source_inner_contexts'],
            training_identities=identities,completed_registry=registry)
        binding,stage_spec,binding_path=stage_environment(fixture,stage,spec,manifest['development_units'],parent_path)
        for unit in manifest['development_units']:
            context=next(row for row in spec['source_inner_contexts'] if row['name']==unit['context'])
            entry,receipt=actual_entry(unit,binding,stage_spec,binding_path,context['inner'])
            entries.append(entry)
            identity=protocol.unit_identity(unit['config'],unit['context'],unit['seed'],
                identities[unit['config_sha256']+'/'+unit['context']+'/2024'])
            registry[identity]=dict(status='DONE_WITH_EVIDENCE',unit=unit,
                selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
                source_fit_receipt_sha256=protocol.file_sha256(entry['fit_receipt_path']))
        reuses.extend(manifest['reused_units'])
        source_records=[]
        for item in manifest['logical_units']:
            unit=item['unit']
            reuse=next((row for row in manifest['reused_units'] if row['logical_unit']['name']==unit['name']),None)
            origin=reuse['source_unit']['name'] if reuse else unit['name']
            entry=next(row for row in entries if row['unit']['name']==origin)
            receipt=json.loads(Path(entry['fit_receipt_path']).read_text(encoding='utf-8'))
            full=receipt['selected_source_validation']['full']
            source_records.append(dict(candidate_id=unit['candidate_id'],context=unit['context'],
                source_role='source_validation',seed=2024,metric='native_point_weighted_MAPE',
                value=full['point_MAPE'],scored_points=full['points'],inner_labels_used=False,target_labels_used=False,
                config_sha256=unit['config_sha256'],source_fit_receipt_sha256=protocol.file_sha256(entry['fit_receipt_path']),
                selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
                source_support_sha256=digest('same_source_support/'+unit['context'])))
        choices[stage]=protocol.select_source_only(manifest,source_records,spec['source_inner_contexts'])
    assert len(entries)==88 and len(reuses)==16
    assert choices['FEATURES']['winner']['id']=='F2'
    assert choices['ROUTING']['winner']['id']=='DBC_111'
    confirmation=protocol.make_confirmation_manifest(choices,spec['folds'])
    assert len(confirmation['candidates'])==2 and len(confirmation['aliases'])==1
    conf_spec=deepcopy(spec);conf_spec['confirmation_manifest']=confirmation
    binding,spec_path,binding_path=stage_environment(fixture,'CONFIRMATION',conf_spec,confirmation['fixed_confirmation_units'],parent_path)
    synthetic_history=synthetic_f0_history(fixture,binding,conf_spec,parent_path)
    monkeypatch.setattr(analysis,'F0_HISTORY_MANIFEST_SHA',synthetic_history['manifest_sha256'])
    monkeypatch.setattr(analysis,'F0_HISTORY_ARCHIVE_SHA',synthetic_history['archive_sha256'])
    write(binding_path,binding)
    for unit in confirmation['fixed_confirmation_units']:
        entry,_=actual_entry(unit,binding,spec_path,binding_path)
        entries.append(entry)
    # Generate synthetic target artifacts only after the synthetic source seal.
    source_seal=Path(binding['public_root'])/'ALL_SOURCE_SELECTIONS_SEALED.json'
    supplemental=Path(binding['public_root'])/'DIAGNOSTICS_PROTOCOL_SUPPLEMENT.json'
    write(supplemental,dict(status='SYNTHETIC_STUB_NOT_TRAINING_CERTIFICATION',
        implementation_sha256={'analysis.py':protocol.file_sha256(Path(analysis.__file__))}))
    p2=Path(binding['public_root'])/'P2_SOURCE_SEALED.json'
    write(p2,dict(status='DONE_WITH_EVIDENCE',source_only=True,target_array_reads=0,optimizer_updates=0,
                  artifact_type='SYNTHETIC_STUB_NOT_TRAINING_CERTIFICATION'))
    sealed=[]
    for entry in entries:
        receipt=json.loads(Path(entry['fit_receipt_path']).read_text(encoding='utf-8'))
        sealed.append(dict(name=entry['unit']['name'],unit=entry['unit'],
            fit_receipt_sha256=protocol.file_sha256(entry['fit_receipt_path']),
            selected_checkpoint_sha256=receipt['selected_checkpoint_sha256'],
            original_stage_lock_sha256=receipt['lock_sha256']))
    write(source_seal,dict(status='DONE_WITH_EVIDENCE',artifact_type='SYNTHETIC_STUB_NOT_TRAINING_CERTIFICATION',
        lock_sha256=protocol.file_sha256(binding['execution_lock']),
        expected_completed_fits=len(entries),new_source_selections=sealed,
        choices_sha256=protocol.object_sha256(choices),confirmation_manifest_sha256=protocol.object_sha256(confirmation),
        diagnostic_protocol_supplement_sha256=protocol.file_sha256(supplemental),
        P2_source_seal_sha256=protocol.file_sha256(p2)))
    for entry in entries:
        if entry['unit']['phase']=='confirmation':
            evaluate(entry,binding,'test',entry['unit']['fold'])
    baseline_cells=[]
    for fold in spec['folds']:
        for seed in spec['seeds']:
            path=Path(parent['private_root'])/'reused_R0'/f'FLOW__{fold}__seed{seed}'/'test.npz'
            aggregate,cells=archive(path,fold,.035,seed)
            receipt=Path(parent['public_root'])/'evaluations'/f'REUSE__{fold}__R0__{seed}__test.json'
            write(receipt,dict(aggregate=aggregate,prediction_archive_sha256=protocol.file_sha256(path)))
            baseline_cells.extend(dict(row,seed=str(seed)) for row in cells)
    risks,_=legacy.summarize(baseline_cells,'confirmation','test','R0',spec['seeds'])
    write(Path(parent['public_root'])/'FINAL_SUMMARY.json',dict(risks=risks))
    first=entries[0]
    log=Path(json.loads(Path(first['binding_path']).read_text())['public_root'])/'PROCESS_ATTEMPTS.jsonl'
    attempts=[json.loads(line) for line in log.read_text().splitlines()]
    attempts.extend([dict(mode='fit',unit=first['unit'],returncode=1,wall_seconds=5.),
                     dict(mode='fit',unit=first['unit'],returncode=1,wall_seconds=7.),
                     dict(mode='evaluate',unit=first['unit'],returncode=0,wall_seconds=999.)])
    log.write_text(''.join(json.dumps(row)+'\n' for row in attempts),encoding='utf-8')
    final_spec=json.loads(spec_path.read_text(encoding='utf-8'))
    summary=analysis.run(binding,final_spec,entries,source_seal,choices,reuses)
    counts=summary['counts']
    assert counts['unique_new_fits']==148 and counts['unique_development_fits']==88
    assert counts['unique_confirmation_fits']==60 and counts['development_logical_units']==104
    assert counts['independent_unique_array_replays']==326 and counts['logical_confirmation_role_units']==90
    assert counts['logical_confirmation_alias_units']==30 and counts['unique_main_target_evaluation_units']==90
    assert counts['logical_main_role_evaluation_units']==120 and counts['distinct_confirmation_configurations']==2
    assert counts['failed_fit_process_attempts']==2
    assert summary['primary_signed_result']['risk_difference']<0
    practical=[row for row in summary['comparisons'] if row['control']=='R0' and row['candidate']=='RESPONSIBILITY_ROUTE'
               and row['domain']=='DOMAIN_MACRO' and row['window']=='full' and row['metric']=='MAPE']
    assert len(practical)==1 and practical[0]['risk_difference']>0
    aliases=[row for row in summary['comparisons'] if row['control']=='RESPONSIBILITY_ROUTE'
             and row['candidate']=='ENCODER_DECODER_PIPELINE' and row['window']=='full' and row['metric']=='MAPE']
    assert all(row['identical_predictor_alias'] and row['gain']==0 and row['risk_difference']==0 for row in aliases)
    public=Path(binding['public_root'])
    import csv
    with (public/'COMPUTE_COST.csv').open(encoding='utf-8-sig') as stream:
        cost=next(row for row in csv.DictReader(stream) if row['unit']==first['unit']['name'])
    assert float(cost['cumulative_fit_process_wall_seconds'])==23. and int(cost['failed_fit_process_attempts'])==2
    assert summary['historical_R0_recovery']['status']=='EXACT_MACRO_MAE_RMSE_MAPE_RECOVERED'
    assert summary['historical_F0_reference']['source_reference_units']==4
    assert counts['historical_F0_new_array_replays']==0
    assert all(row['candidate_id']!='F0' for row in choices['FEATURES']['authenticated_source_records'])
    assert summary['historical_F0_reference_certificate_sha256']==protocol.file_sha256(public/'HISTORICAL_F0_REUSE_CERTIFICATE.json')
    f0_rows=[row for row in summary['risks'] if row['arm']=='F0']
    assert f0_rows and all(row['eligible_for_stage_selection'] is False for row in f0_rows)
    assert not any(row['split']=='test' for row in f0_rows)
    assert len({row['effect'] for row in summary['factorial_effects']})==7
    audit=json.loads((public/'FINAL_AUDIT.json').read_text(encoding='utf-8'))
    assert audit['source_context_groups']==134
    assert audit['unique_primary_rows']==1
    assert all(row['source_context'] for row in summary['risks'] if row['split']=='val')
    assert all(row['n_pairs']==1 for row in summary['factorial_effects'] if row['domain']!='DOMAIN_MACRO' and row['window']=='tail')
    # Fitted-seed risk averaging must differ from prediction ensembling.
    maeresult=next(row for row in summary['risks'] if row['split']=='test' and row['arm']=='RESPONSIBILITY_ROUTE'
                   and row['domain']=='CALCE' and row['seed']=='seed_mean' and row['window']=='full' and row['metric']=='MAE')
    conf=[entry for entry in entries if entry['unit']['phase']=='confirmation' and entry['unit']['fold']=='CALCE'
          and entry['unit']['candidate_id']=='RESPONSIBILITY_ROUTE']
    arrays=[]
    for entry in conf:
        with np.load(entry['target_archive_path']) as saved:
            arrays.append({key:saved[key] for key in ('queries','target_encoded','score_mask','ids','domains')})
    combined=dict(arrays[0],queries=np.mean([row['queries'] for row in arrays],axis=0))
    _,ensemble,_=array_metrics(**combined)
    ensemble_mae=np.mean([row['MAE'] for row in ensemble if row['window']=='full'])
    assert abs(maeresult['value']-ensemble_mae)>1e-4
    report=dict(status='PASS_SYNTHETIC_DYNAMIC_ANALYSIS',real_target_labels_read=0,neural_forwards=0,optimizer_updates=0,
        unique_fake_fits=148,logical_development_units=104,logical_reuses=16,independent_toy_array_replays=326,
        confirmation_canonical_roles=2,confirmation_reported_roles=3,historical_R0_arrays=30,
        source_context_groups=134,unique_primary_rows=1,all_seven_factorial_effects=True,
        source_rows_replay_actual_stage_choices=True,modeled_cost_retry_count=2,model_cost_excludes_evaluation=True,
        historical_private_layout='reused_R0/FLOW__fold__seed/test.npz',
        historical_F0_source_inner_units=8,historical_F0_new_array_reads=0,
        historical_F0_excluded_from_stage_selection=True,
        source_context_shared_cell_ID_collision_test_passed=True,within_battery_seed_risk_mean_differs_from_ensemble=True,
        root_relative_to_test=str(fixture.relative_to(task/'private/SYNTHETIC_ANALYSIS_TEST')),
        analysis_code_sha256=protocol.file_sha256(Path(analysis.__file__)),
        scientific_scope='Synthetic stubs exercise schema and counters; they certify no real training or predictive result.')
    write(fixture/'TEST_REPORT_SYNTHETIC_NOT_RESEARCH.json',report)
    write(task/'private/SYNTHETIC_ANALYSIS_TEST/LATEST_TEST_REPORT.json',report)


def test_historical_f0_reads_only_aggregate_metadata_and_retains_missing_support(tmp_path,monkeypatch):
    spec=dict(source_inner_contexts=[dict(name='outer_'+outer+'__inner_'+inner,outer=outer,inner=inner)
        for outer,inner in [('HUST','ISU_ILCC'),('ISU_ILCC','MATR'),('RWTH','Stanford_2'),('MATR','Tongji')]],
        folds=['CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford_2','Tongji','UL_PUR'],
        scoring=dict(query_count=128,dense_size=5000,windows=dict(full=[101,5000],near=[101,200],tail=[1001,5000]),
                     bootstrap_seed=20261114,final_target_access='CURRENT_SYNTHETIC_DESCRIPTION'))
    parent_path=tmp_path/'parent.json'
    write(parent_path,dict(private_root=str(tmp_path/'parent_private')))
    lock=tmp_path/'current_LOCK.json'
    write(lock,dict(status='SYNTHETIC_NOT_RESEARCH'))
    binding=dict(private_root=str(tmp_path/'current_private'),execution_lock=str(lock),parent_binding=str(parent_path))
    synthetic_history=synthetic_f0_history(tmp_path,binding,spec,parent_path)
    monkeypatch.setattr(analysis,'F0_HISTORY_MANIFEST_SHA',synthetic_history['manifest_sha256'])
    monkeypatch.setattr(analysis,'F0_HISTORY_ARCHIVE_SHA',synthetic_history['archive_sha256'])
    def forbidden(*args,**kwargs):
        raise AssertionError('F0_MUST_NOT_OPEN_PREDICTION_ARRAYS_OR_REPLAY_THEM')
    monkeypatch.setattr(analysis,'replay_archive',forbidden)
    monkeypatch.setattr(analysis.np,'load',forbidden)
    rows,certificate=analysis.historical_f0_reference(binding,spec,[dict(candidate_id='F1',parameters=106105)])
    assert certificate['status']=='PASS_CERTIFIED_HISTORICAL_F0_AGGREGATE_REUSE'
    assert certificate['newly_replayed_prediction_archives']==certificate['target_prediction_archives_opened']==0
    assert certificate['new_feature_family_builds'][0]['parameters']==106105
    assert certificate['historical_parameters']==127089 and certificate['exact_effective_capacity_match'] is False
    assert 'bootstrap_seed' in certificate['scoring_metadata_differences']
    missing=[row for row in rows if row['window']=='tail']
    assert missing and all(row['value'] is None and row['n_cells']==row['n_points']==0 for row in missing)
    macro=next(row for row in rows if row['split']=='inner' and row['domain']=='DOMAIN_MACRO'
               and row['window']=='full' and row['metric']=='MAPE')
    assert macro['value']==pytest.approx(3.5) and macro['n_cells']==8
    assert all(row['arm']=='F0' and row['eligible_for_stage_selection'] is False for row in rows)
    # Matching the current lock alone cannot substitute for parent-label support.
    manifest=Path(binding['private_root'])/'data'/spec['source_inner_contexts'][0]['name']/'MANIFEST.json'
    changed=json.loads(manifest.read_text())
    changed['parent_data_manifest_sha256']=digest('DIFFERENT_SYNTHETIC_LABEL_SUPPORT')
    write(manifest,changed)
    current_lock=json.loads(lock.read_text())
    current_lock['data_manifest_sha256'][spec['source_inner_contexts'][0]['name']]=protocol.file_sha256(manifest)
    write(lock,current_lock)
    with pytest.raises(ValueError,match='PARENT_INPUT_LABEL_SCALER_SPLIT_SUPPORT_DIFFERS'):
        analysis.historical_f0_reference(binding,spec,[])


def test_historical_f0_rejects_inner_aggregate_change_with_unchanged_archive_headers(tmp_path,monkeypatch):
    spec=dict(source_inner_contexts=[dict(name='outer_'+outer+'__inner_'+inner,outer=outer,inner=inner)
        for outer,inner in [('HUST','ISU_ILCC'),('ISU_ILCC','MATR'),('RWTH','Stanford_2'),('MATR','Tongji')]],
        folds=['CALCE','HUST','ISU_ILCC','MATR','MICH','RWTH','SNL','Stanford_2','Tongji','UL_PUR'],
        scoring=dict(query_count=128,dense_size=5000,windows=dict(full=[101,5000],near=[101,200],tail=[1001,5000])))
    parent_path=tmp_path/'parent.json'
    write(parent_path,dict(private_root=str(tmp_path/'parent_private')))
    lock=tmp_path/'current_LOCK.json'
    write(lock,dict(status='SYNTHETIC_NOT_RESEARCH'))
    binding=dict(private_root=str(tmp_path/'current_private'),execution_lock=str(lock),parent_binding=str(parent_path))
    synthetic_history=synthetic_f0_history(tmp_path,binding,spec,parent_path)
    monkeypatch.setattr(analysis,'F0_HISTORY_MANIFEST_SHA',synthetic_history['manifest_sha256'])
    monkeypatch.setattr(analysis,'F0_HISTORY_ARCHIVE_SHA',synthetic_history['archive_sha256'])
    def forbidden(*args,**kwargs):
        raise AssertionError('F0_MUST_NOT_READ_PREDICTION_ARRAYS')
    monkeypatch.setattr(analysis,'replay_archive',forbidden)
    monkeypatch.setattr(analysis.np,'load',forbidden)
    _,certificate=analysis.historical_f0_reference(binding,spec,[])
    assert certificate['reused_inner_aggregate_bytes_authenticated_by_frozen_manifest'] is True
    inner=synthetic_history['public_root']/'evaluations/DEV__HUST__V1__2024__inner.json'
    original=json.loads(inner.read_text(encoding='utf-8'))
    altered=deepcopy(original)
    altered['aggregate']['full']['sources']['ISU_ILCC']['MAPE']=999.
    assert all(original[key]==altered[key] for key in
        ('unit','role','target_used_for_selection','lock_sha256','selected_checkpoint_sha256','prediction_archive_sha256'))
    write(inner,altered)
    with pytest.raises(ValueError,match='HISTORICAL_F0_ARCHIVED_METADATA_BYTES_DIFFER_.*inner.json'):
        analysis.historical_f0_reference(binding,spec,[])


def test_unsealed_run_fails_before_prediction_archive_access(monkeypatch):
    task=Path(__file__).resolve().parents[2]
    root=task/'private/SYNTHETIC_ANALYSIS_TEST'/('UNSEALED_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f'))
    seal=root/'SOURCE_SEAL_SYNTHETIC_NOT_RESEARCH.json'
    write(seal,dict(status='SOURCE_TRAINING_INCOMPLETE'))
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(1)
        raise AssertionError('PREDICTION_ARCHIVE_MUST_NOT_BE_OPENED')
    monkeypatch.setattr(analysis,'replay_archive',forbidden)
    with pytest.raises(ValueError,match='COMMON_ALL_SOURCE_SELECTION_SEAL_REQUIRED'):
        analysis.run({}, {}, [{'unread_path':'SYNTHETIC_MUST_NOT_BE_OPENED'}],seal)
    assert calls==[]


def test_factorial_coefficients_additive_and_three_way_gain():
    risks={bits:10.-int(bits[0])-2*int(bits[1])-3*int(bits[2]) for bits in protocol.ROUTE_ORDER}
    effects={name:sum(weights[bits]*risks[bits] for bits in risks) for name,weights in analysis.EFFECTS.items()}
    assert effects==dict(DELTA=1.,B=2.,C=3.,DELTA_B=0.,DELTA_C=0.,B_C=0.,DELTA_B_C=0.)
    risks['111']-=.8
    changed={name:sum(weights[bits]*risks[bits] for bits in risks) for name,weights in analysis.EFFECTS.items()}
    np.testing.assert_allclose([changed[name] for name in ('DELTA_B','DELTA_C','B_C','DELTA_B_C')],[.4,.4,.4,.8],atol=1e-14)


def test_zero_window_support_remains_missing_in_risks_and_comparisons():
    target=np.ones((2,5000),np.float32)
    mask=np.zeros((2,5000),bool);mask[:,100:200]=True
    labels=[]
    for arm,bias in [('A',.05),('B',.02)]:
        _,rows,_=array_metrics(np.ones((2,128)) + bias,target,mask,
                              np.asarray(['SYNTHETIC_DOMAIN']*2),np.asarray(['synthetic0','synthetic1']))
        labels.extend(dict(row,phase='development',stage='ROUTING',split='inner',source_context='',
                           origin_context='SYNTHETIC_CONTEXT',arm=arm,seed='2024') for row in rows)
    spec=dict(seeds=[31415,2024,1234],development_seed=2024,
              scoring=dict(windows=dict(full=[101,5000],near=[101,200],tail=[1001,5000])))
    risks,means,raw=analysis._summaries(labels,spec)
    missing=[row for row in risks if row['window']=='tail']
    assert missing and all(row['n_cells']==0 and row['n_points']==0 and row['value'] is None for row in missing)
    rows,_,_=analysis._comparison(means,raw,('development','ROUTING','inner','','A'),
        ('development','ROUTING','inner','','B'),'DESCRIPTIVE',spec['scoring']['windows'])
    tail=[row for row in rows if row['window']=='tail']
    assert tail and all(row['n_pairs']==0 and row['risk_difference'] is None and row['gain'] is None for row in tail)
