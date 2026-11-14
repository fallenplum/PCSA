"""Fake-byte study orchestration test. No model or private data is loaded."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[2]
PACKAGE = REPOSITORY/'scripts/viq_physics_response'
namespace = types.ModuleType('toy_response')
namespace.__path__ = [str(PACKAGE)]
sys.modules['toy_response'] = namespace
study = importlib.import_module('toy_response.study')
protocol = importlib.import_module('toy_response.protocol')
H = lambda value: hashlib.sha256(value.encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True)+'\n', encoding='utf-8')


def bytes_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)
    return protocol.file_sha256(path)


def score(config):
    value = dict(F1=4., F2=3., F3=2., F4=2.5)[config['feature_set']]
    value += dict(LEGACY_FUSION=0.,R_ONLY=1.,N_ONLY=-.2,FUSION=.2,ROUTE=0.)[config['view']]
    if config['view']=='ROUTE':
        value += -.4 if config['route_bits']=='110' else 0. if config['route_bits']=='111' else .5
    value += dict(MAMBA=0.,TCN=.1,TCN_MAMBA=-.2)[config['local']]
    value += dict(MAMBA=0.,GRU=-.2,TRANSFORMER=.2,MLP=.3)[config['cross']]
    return value + dict(FLOW=0.,QUERY_MLP=.1,ODE=-.2)[config['decoder']]


with tempfile.TemporaryDirectory(prefix='study_orchestration_', dir=Path(__file__).parent) as temporary:
    root=Path(temporary)
    runtime, private, public = root/'runtime',root/'private',root/'results'
    for name in ('study.py','protocol.py'):
        target=runtime/'scripts/viq_physics_response'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PACKAGE/name,target)
    model_sha=bytes_file(runtime/'scripts/viq_physics_response/model.py',b'# fake model bytes\n')
    feature_sha=bytes_file(runtime/'scripts/viq_physics_response/features.py',b'# fake feature bytes\n')
    for name in ('analysis.py','mechanism.py'):
        bytes_file(runtime/'scripts/viq_physics_response'/name,b'# fake postprocessor\n')
    bank_sha=bytes_file(private/'BANK.npz',b'SYNTHETIC_BANK_NOT_AN_ARRAY')
    binding=dict(runtime_root=str(runtime),private_root=str(private),public_root=str(public),
                 execution_lock=str(runtime/'BOOTSTRAP_EXECUTION_LOCK.json'),
                 response_bank=str(private/'BANK.npz'),response_bank_sha256=bank_sha)
    binding_path=root/'BASE_BINDING.json';write(binding_path,binding)
    spec=study.read(REPOSITORY/'configs/viq_physics_response/SPEC.json')
    spec_path=root/'GLOBAL_SPEC.json';write(spec_path,spec)
    write(public/'INCREMENTAL_P0_ACCEPTANCE.json',dict(status='PASS',cells=576,model_bank_columns=26,
        response_bank_sha256=bank_sha,explicit_label_reads=0,optimizer_updates=0,raw_PKLs_reopened=0,
        feature_implementation_sha256=feature_sha))
    write(public/'ENGINEERING_ACCEPTANCE.json',dict(status='PASS',stage_training_updates=0,
        debug_optimizer_updates=0,target_label_decodes=0,source_legal_supervision_only=True,
        all_parameters_and_buffers_unchanged=True,device='SYNTHETIC_GPU',response_bank_sha256=bank_sha,
        model_code_sha256=model_sha,feature_code_sha256=feature_sha))

    def prepare(binding_path,spec_path):
        for context in [row['name']for row in spec['source_inner_contexts']]+spec['folds']:
            write(private/'data'/context/'MANIFEST.json',dict(parent_data_manifest_sha256=H(context),
                response_bank_sha256=bank_sha,feature_scaler=dict(version='SYNTHETIC',median=[0.]*26)))
    data=types.SimpleNamespace(write=write,read=study.read,sha=protocol.file_sha256,prepare=prepare)
    def authenticate(bound,spec_path):
        lock=study.read(bound['execution_lock'])
        assert protocol.file_sha256(spec_path)==lock['spec_sha256']
        for name,digest in lock['code_sha256'].items():
            assert protocol.file_sha256(runtime/name)==digest
        return protocol.file_sha256(bound['execution_lock'])
    engine=types.SimpleNamespace(authenticate=authenticate)

    def fake_initializations(bound,candidates,seeds):
        entries,metadata={},[]
        for candidate in candidates:
            for seed in seeds:
                arm=candidate['arm']
                relative='registered_initializations/'+arm+'__'+str(seed)+'.pt'
                state=H(str(seed)+json.dumps({key:candidate['config'][key]for key in ('feature_set','local','cross','decoder')},sort_keys=True))
                path=runtime/relative
                payload=json.dumps(dict(arm=arm,seed=seed,state=state)).encode()
                if path.exists():assert path.read_bytes()==payload
                else:bytes_file(path,payload)
                entries[arm+'/'+str(seed)]=dict(relative_path=relative,archive_sha256=protocol.file_sha256(path),initial_state_sha256=state)
                metadata.append(dict(arm=arm,seed=seed,initial_state_sha256=state))
        return entries,metadata
    study._registered_initializations=fake_initializations
    events=[]
    interrupted=[False]
    def queue(binding_path,spec_path,units,*,mode='fit',role='inner',maximum_workers=8):
        bound=study.read(binding_path);lock_sha=authenticate(bound,spec_path)
        for index,unit in enumerate(units):
            name=unit['name']
            if mode=='fit':
                receipt=dict(status='DONE_WITH_EVIDENCE',unit=unit,lock_sha256=lock_sha,
                    target_used_for_selection=False,successful_updates=1,
                    selected_source_validation=dict(full=dict(point_MAPE=score(unit['config']),points=10)))
                for filename,key in (('selected.pt','selected_checkpoint_sha256'),('last.pt','resume_checkpoint_sha256'),
                    ('history.json','history_sha256'),('updates.jsonl','updates_sha256')):
                    receipt[key]=bytes_file(private/'fits'/name/filename,(name+filename).encode())
                archive=private/'fits'/name/'source_validation.npz'
                archive.parent.mkdir(parents=True,exist_ok=True)
                mask=np.zeros((2,5000),bool);mask[:,100:105]=True
                np.savez_compressed(archive,ids=np.asarray(['fake_A','fake_B']),score_mask=mask)
                receipt['validation_archive_sha256']=protocol.file_sha256(archive)
                write(public/'fits'/(name+'.json'),receipt)
                if unit['stage']=='FEATURES' and index==2 and not interrupted[0]:
                    interrupted[0]=True
                    raise RuntimeError('SYNTHETIC_COORDINATOR_INTERRUPTION_AFTER_THREE_COMPLETED_FITS')
            else:
                assert (public/'ALL_SOURCE_SELECTIONS_SEALED.json').exists()
                assert len(list((public/'fits').glob('*.json')))==178
                events.append((name,role))
                archive=private/'evaluations'/name/(role+'.npz')
                digest=bytes_file(archive,b'SYNTHETIC_EVALUATION_NOT_AN_ARRAY')
                write(public/'evaluations'/(name+'__'+role+'.json'),dict(status='DONE_WITH_EVIDENCE',unit=unit,
                    role=role,lock_sha256=lock_sha,prediction_archive_sha256=digest))
        return dict(status='DONE_WITH_EVIDENCE',completed_units=units,mode=mode,role=role)
    scheduler=types.SimpleNamespace(queue=queue)
    study.modules=lambda:(data,engine,scheduler)
    mechanism=types.ModuleType('toy_response.mechanism')
    def diagnose(bound,local_spec,entries,device='cuda'):
        assert len(entries)==178 and not events
        identities=[]
        for entry in entries:
            proof=study._certify_fit(entry)
            identities.append(dict(unit=entry['unit'],original_stage_lock_sha256=proof['execution_lock_sha256'],
                selected_checkpoint_sha256=proof['selected_checkpoint_sha256'],fit_receipt_sha256=proof['source_fit_receipt_sha256']))
        write(public/'P2_SOURCE_SEALED.json',dict(status='DONE_WITH_EVIDENCE',source_only=True,
            lock_sha256=protocol.file_sha256(bound['execution_lock']),target_array_reads=0,optimizer_updates=0,
            completed_models=len(entries),failed_models=0,frozenunitidentities=identities))
    mechanism.run=diagnose;sys.modules[mechanism.__name__]=mechanism
    analysis=types.ModuleType('toy_response.analysis')
    def finish(bound,local_spec,entries,source_seal_path,choices=None,logical_reuses=None):
        assert len(entries)==178 and len(logical_reuses)==16
        assert sum(role=='inner'for _,role in events)==88
        assert sum(role=='test'for _,role in events)==90
        assert all(row['source_unit']['name']in {entry['unit']['name']for entry in entries}for row in logical_reuses)
        write(public/'FINAL_SUMMARY.json',dict(status='DONE',synthetic=True))
        return dict(status='DONE',synthetic=True)
    analysis.run=finish;sys.modules[analysis.__name__]=analysis
    try:study.run(binding_path,spec_path,device='cpu')
    except RuntimeError as error:assert str(error).startswith('SYNTHETIC_COORDINATOR_INTERRUPTION')
    else:raise AssertionError('EXPECTED_INTERRUPTION')
    result=study.run(binding_path,spec_path,device='cpu')
    assert result['status']=='DONE'
    ledger=study.read(private/'STUDY_LEDGER.json')
    assert [row['actual_new_fits']for row in ledger['stage_manifests']]==[16,16,28,8,12,8]
    assert ledger['budget']['total_new_fits']==178
    first_target=next(index for index,event in enumerate(events)if event[1]=='test')
    assert first_target==88
    assert study.run(binding_path,spec_path,device='cpu')['status']=='DONE'
    assert len(list((public/'fits').glob('*.json')))==178 and len(events)==178
    report=dict(status='PASS',scope='mocked optimizer/data/model backends and fake bytes only',
        study_sha256=protocol.file_sha256(PACKAGE/'study.py'),
        tests=dict(full178_unique_source_units=True,registered88_development90_confirmation=True,
            interrupted_after_three_source_units_then_exact_resume=True,logical_reuse_points_to_original_units=True,
            source_selection_uses_only_source_archives=True,all_source_completed_before_first_inner=True,
            all88_inner_evaluations_precede90_target=True,original_stage_lock_retained_per_fit_and_evaluation=True,
            real_fit_receipt_hash_checks_exercised_on_fake_bytes=True,restart_after_completion_is_noop=True),
        simulated_fit_units=178,simulated_inner_units=88,simulated_target_units=90,
        real_model_constructions=0,real_optimizer_updates=0,real_target_labels_read=0)
    write(Path(__file__).with_name('STUDY_ORCHESTRATION_SYNTHETIC_ACCEPTANCE.json'),report)
    print(json.dumps(report))
