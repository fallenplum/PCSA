"""Post-registration output helper; not a training/selection implementation.

Created after P1 registration. Its own SHA is recorded in each output manifest.
It never changes SOURCE_DONE, selected weights, execution locks or final summary,
never loads inner labels, and never chooses a model, battery or seed by error.

Production commands require completed P1. ``self-test`` uses only CPU toy arrays.
Fixed defaults: first preregistered task, seed2024; source-val lexicographic first
battery per domain for curves, globally lexicographic first32 unique source-val
batteries for latency (batch1 is their first member). B_ENS executes BOTH models.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT)]
from hcld_common import ROOT as CODE_ROOT, TASKS, VARIANTS, SEEDS, read_json, sha, write_json, require_execution_ready
from hcld_scoring import dense_prediction
from run_hcld import task_key,build_model,load_selected
from finalize_hcld import verify_barrier,pseudonym,in_order

TOOL_PATH=Path(__file__).resolve()
REPORT=ROOT/'report/hcld_v1'
OUTPUT=REPORT/'post_registration_delivery'
PRIVATE=ROOT/'.cache/hcld_v1/post_registration_delivery'
FIXED_TASK=task_key(TASKS[0])
FIXED_SEED=2024
FORMAL_LOG_NAMES=('source','barrier','inner','summary','verify')
METRIC_NAMES=('mape','mae','bias','rmse')
COLORS={'B_S':'#0072B2','B_R':'#D55E00','B_CAT':'#009E73','H_FIXED':'#CC79A7',
        'H_ALIGN':'#E69F00','H_FULL':'#56B4E9','B_BMF':'#806522'}

def identity():
    return dict(tool='HCLD_POST_REGISTRATION_OUTPUT_HELPER_V1',tool_sha256=sha(TOOL_PATH),
        tool_path=TOOL_PATH.relative_to(ROOT).as_posix(),training_or_selection_source=False,
        scientific_revision=False,fixed_task=FIXED_TASK,fixed_seed=FIXED_SEED,
        no_inner_loader=True,no_parameter_updates=True,
        selection_rule='source-val: lex first ID per domain for curves; global lex first32 unique IDs for latency; batch1=first member',
        execution_lock_sha256=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json') if (ROOT/'configs/HCLD_EXECUTION_LOCK.json').exists() else None,
        P1_delivery_verification_sha256=sha(REPORT/'P1_DELIVERY_VERIFICATION.json') if (REPORT/'P1_DELIVERY_VERIFICATION.json').exists() else None)

def completed_guard():
    require_execution_ready();seal=verify_barrier(ROOT)
    status=read_json(REPORT/'FINALIZE_STATUS.json')
    if (status.get('status')!='REPORT_READY_NEEDS_INTERPRETATION'
            or status.get('verified_inner_neural_completions')!=56
            or status.get('verified_inner_ensemble_completions')!=8):
        raise RuntimeError('OUTPUT_HELPER_WAITING_FOR_COMPLETE_P1')
    if status.get('source_barrier_sha256')!=sha(REPORT/'ALL_SOURCE_SELECTIONS_COMPLETE.json'):
        raise RuntimeError('Final status/source seal identity mismatch')
    for name,digest in status.get('public_artifacts',{}).items():
        if sha(ROOT/'results/hcld_v1'/name)!=digest:raise RuntimeError('Finalized public output changed')
    verified=read_json(REPORT/'P1_DELIVERY_VERIFICATION.json')
    if (verified.get('status')!='PASS_COMPLETE_P1_IDENTITIES' or verified.get('formal_fits')!=56
            or verified.get('execution_lock_sha256')!=sha(ROOT/'configs/HCLD_EXECUTION_LOCK.json')):
        raise RuntimeError('Output helper requires completed final P1 identity verification')
    if len(verified.get('cells',[]))!=56:raise RuntimeError('Final verification cell receipt incomplete')
    for cell in verified['cells']:
        public=ROOT/'results/hcld_v1/P1'/cell['task']/cell['variant']/f"seed_{cell['seed']}"
        for name,key in (('SELECTED.json','selected_sha256'),('SOURCE_DONE.json','source_done_sha256'),('DONE.json','done_sha256')):
            if sha(public/name)!=cell[key]:raise RuntimeError('Verified completion receipt changed before output-only work')
    return seal

def source_metadata():
    path=ROOT/'dataset/hcld_causal_v1'/FIXED_TASK/'val.npz'
    with np.load(path,allow_pickle=False) as archive:
        ids=archive['ids'].astype(str);domains=archive['domains'].astype(str)
    if ids.ndim!=1 or domains.shape!=ids.shape or len(set(ids.tolist()))!=len(ids):
        raise ValueError('Invalid fixed source-validation identity list')
    return path,ids,domains

def representative_indices(ids,domains):
    """Only names/domains are accepted, so errors cannot enter this choice."""
    ids=np.asarray(ids).astype(str);domains=np.asarray(domains).astype(str)
    return [min(np.flatnonzero(domains==domain),key=lambda i:ids[i]) for domain in sorted(set(domains.tolist()))]

def latency_indices(ids):
    ids=np.asarray(ids).astype(str)
    if len(ids)<32 or len(set(ids.tolist()))!=len(ids):
        raise ValueError('True batch32 requires at least32 distinct registered source-val batteries')
    return np.asarray(sorted(range(len(ids)),key=lambda i:ids[i])[:32],dtype=np.int64)

def save_private_selection(path,ids,domains,curve_indices,profile_indices):
    receipt=dict(**identity(),source_val_cache_sha256=sha(path),
        curves=[dict(battery_id=ids[i],domain=domains[i],pseudonym=pseudonym(ids[i]),index=int(i)) for i in curve_indices],
        latency_batch32=[dict(battery_id=ids[i],domain=domains[i],pseudonym=pseudonym(ids[i]),index=int(i)) for i in profile_indices])
    target=PRIVATE/'FIXED_SOURCE_SELECTION.json'
    if target.exists():
        old=read_json(target)
        for key in ('source_val_cache_sha256','curves','latency_batch32'):
            if old[key]!=receipt[key]:raise RuntimeError('Fixed output-only source selection changed')
    else:write_json(target,receipt)
    return receipt

def selected_entries(seal):
    return {e['variant']:e for e in seal['cells'] if e['task']==FIXED_TASK and e['seed']==FIXED_SEED}

def cached_source_queries(entry,ids,domains):
    location=entry['artifacts']['source_predictions'];path=ROOT/location['path']
    if sha(path)!=location['sha256']:raise RuntimeError('Selected source predictions changed')
    with np.load(path,allow_pickle=False) as archive:
        saved={name:archive[name] for name in ('ids','domains','joint_queries_encoded')}
    return saved['joint_queries_encoded'][in_order(saved,ids,domains)]

def render_source_curve(target_encoded,target_mask,queries,domain,anonymous,out_prefix):
    """Render anonymous diagnostic source curves; input labels are source only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['svg.hashsalt']='PCSA_HCLD_SOURCE_DIAGNOSTICS_V1'
    target=np.asarray(target_encoded,dtype=np.float64)/5.+.8;mask=np.asarray(target_mask,dtype=bool)
    valid=mask&np.isfinite(target)&(target>.01)
    if target.shape!=(5000,) or mask.shape!=target.shape:raise ValueError('Source plot requires explicit full5000 label coordinates')
    end=int(np.flatnonzero(valid)[-1])+1 if valid.any() else 100
    end=max(100,end);future_support=int(valid[100:].sum())
    shown=np.where(valid[:end],target[:end],np.nan)
    fig,axis=plt.subplots(figsize=(10,5))
    axis.axvspan(1,100,color='#dddddd',alpha=.6,label='Observed prefix')
    axis.plot(np.arange(1,end+1),shown,color='#222222',lw=1.5,label='Capacity target')
    for variant in VARIANTS:
        predicted=dense_prediction(np.asarray(queries[variant])[None])[0]
        # No fabricated future tail or conversion of the last point into EOL.
        axis.plot(np.arange(101,end+1),predicted[:max(0,end-100)],label=variant,color=COLORS[variant],lw=1.2)
    axis.axvline(100,color='#555555',lw=.8,ls=':')
    axis.set(xlabel='Retained record index',ylabel='Capacity / (nominal capacity × DoD)',
        title=f'{domain} | battery {anonymous} | seed {FIXED_SEED} | supported future points {future_support}')
    axis.grid(alpha=.18);axis.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.08,1,1));out_prefix=Path(out_prefix);out_prefix.parent.mkdir(parents=True,exist_ok=True)
    png=out_prefix.with_suffix('.png');svg=out_prefix.with_suffix('.svg')
    fig.savefig(png,dpi=200,metadata={'Software':'PCSA HCLD anonymous source-only diagnostic'})
    fig.savefig(svg,metadata={'Date':None,'Creator':'PCSA HCLD anonymous source-only diagnostic'})
    plt.close(fig)
    return dict(supported_future_points=future_support,last_supported_retained_record=end,
                png_sha256=sha(png),svg_sha256=sha(svg))

def plots():
    seal=completed_guard();path,ids,domains=source_metadata();curves=representative_indices(ids,domains);profile=latency_indices(ids)
    save_private_selection(path,ids,domains,curves,profile);entries=selected_entries(seal)
    predictions={v:cached_source_queries(entries[v],ids,domains) for v in VARIANTS}
    # Targets are read only after the name/domain-only representative selection.
    with np.load(path,allow_pickle=False) as archive:
        target=archive['target'];mask=archive['mask']
    rows=[]
    for index in curves:
        anonymous=pseudonym(ids[index]);prefix=OUTPUT/'source_curves'/f'{domains[index]}_{anonymous}_seed_{FIXED_SEED}'
        row=render_source_curve(target[index],mask[index],{v:q[index] for v,q in predictions.items()},domains[index],anonymous,prefix)
        row.update(domain=domains[index],battery=anonymous,seed=FIXED_SEED,
                   png=prefix.with_suffix('.png').relative_to(ROOT).as_posix(),svg=prefix.with_suffix('.svg').relative_to(ROOT).as_posix())
        rows.append(row)
    receipt=dict(**identity(),status='COMPLETE_SOURCE_ONLY_FIXED_RULE_CURVES',source_val_cache_sha256=sha(path),
        source_barrier_sha256=sha(REPORT/'ALL_SOURCE_SELECTIONS_COMPLETE.json'),curves=rows,
        selected_weight_sha256={v:entries[v]['selected_sha256'] for v in VARIANTS},
        interpretation='Diagnostic curves; not physical RPT certification, knee annotation or a model-selection criterion')
    write_json(OUTPUT/'SOURCE_CURVES.json',receipt);return receipt

def normalize_device(device='cuda:0'):
    """Pin an omitted CUDA index for APIs that reject torch.device('cuda')."""
    device=torch.device(device)
    return torch.device('cuda:0') if device.type=='cuda' and device.index is None else device

def synchronize(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize(device)

def benchmark_callable(function,device,warmups=5,repeats=20):
    """Only a prepared deployment callable is timed; no data loading or scoring."""
    device=torch.device(device)
    with torch.inference_mode():
        for _ in range(warmups):
            result=function()
            if result.ndim!=2 or result.shape[1]!=128:raise ValueError('Deployment output shape mismatch')
            if not torch.isfinite(result).all():raise ValueError('Nonfinite deployment output')
        result=None;synchronize(device)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device);baseline=int(torch.cuda.memory_allocated(device))
        else:baseline=None
        durations=[]
        for _ in range(repeats):
            synchronize(device);started=time.perf_counter();result=function();synchronize(device)
            durations.append(time.perf_counter()-started)
            if result.ndim!=2 or result.shape[1]!=128:raise ValueError('Deployment output shape mismatch')
            if not torch.isfinite(result).all():raise ValueError('Nonfinite deployment output')
    return dict(status='PASS',warmups=warmups,repeats=repeats,median_seconds=statistics.median(durations),
        p05_seconds=float(np.quantile(durations,.05)),p95_seconds=float(np.quantile(durations,.95)),
        minimum_seconds=min(durations),maximum_seconds=max(durations),
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if device.type=='cuda' else None,
        baseline_allocated_bytes=baseline,
        incremental_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device))-baseline if device.type=='cuda' else None)

def source_batch(path,indices,device):
    with np.load(path,allow_pickle=False) as archive:
        # No target, future mask, total length or condition metadata is read.
        data={key:archive[key][indices].copy() for key in ('S','z100','RAW','observed')}
    if data['observed'].dtype!=bool or any(data[k].dtype!=np.float32 for k in ('S','z100','RAW')):raise ValueError('Profile requires FP32 C source prefix')
    data['RAW']=np.where(data['observed'],data['RAW'],0.).astype(np.float32)
    return tuple(torch.as_tensor(data[key],device=device) for key in ('S','z100','RAW','observed'))

def selected_model(entry,device):
    model=build_model(entry['variant'],sd=FIXED_SEED).to(device)
    load_selected(ROOT/entry['selected_path'],model,entry['execution_identity']);return model.eval()

def deployment_profile(device='cuda:0'):
    seal=completed_guard();device=normalize_device(device)
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no environment changes are attempted')
        free,total=torch.cuda.mem_get_info(device)
        if free<2*1024**3:raise RuntimeError('Less than2GiB free; no other process will be stopped')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    path,ids,domains=source_metadata();curves=representative_indices(ids,domains);indices=latency_indices(ids)
    save_private_selection(path,ids,domains,curves,indices);entries=selected_entries(seal)
    ensemble=read_json(REPORT/'ENSEMBLE_SELECTION.json');a=next(row['selected_a'] for row in ensemble['tasks'] if row['task']==FIXED_TASK)
    reference=read_json(REPORT/'MATRIX_CONV_MAC_COUNTS.json');mac={(row['variant'],row['batch']):row['MACs'] for row in reference['models']}
    parameter_reference={row['variant']:row for row in read_json(REPORT/'BATCH32_PROFILE.json')['models']}
    receipt=dict(**identity(),status='RUNNING',device=str(device),torch=torch.__version__,precision='FP32_TF32_OFF',
        hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',source_val_cache_sha256=sha(path),
        source_barrier_sha256=sha(REPORT/'ALL_SOURCE_SELECTIONS_COMPLETE.json'),
        batch1_battery=pseudonym(ids[indices[0]]),batch32_batteries=[pseudonym(ids[i]) for i in indices],unique_batch32_batteries=32,
        matrix_MAC_reference_sha256=sha(REPORT/'MATRIX_CONV_MAC_COUNTS.json'),
        P0_parameter_reference_sha256=sha(REPORT/'BATCH32_PROFILE.json'),
        MAC_scope='P0 synthetic-shape FP32 CPU full-observation dense matrix/conv/attention MAC reference; excludes elementwise operations, not selected-weight real-C mask-specific MAC measurement',
        timed_scope='Resident selected weights and real source prefix; pure deployment forward only, no auxiliary heads or labels, no transfer/scoring/plotting',
        resource_limits=dict(shared_GPU_other_processes_uncontrolled=True,GPU_clock_and_contention_controlled=False,
            other_processes_stopped=False,global_environment_or_driver_modified=False,torch_flags_are_process_local=True,
            limitation='Latency/peak memory describe this measured shared-device session; not an isolated hardware speed guarantee'),models=[],exception_events=[])
    if device.type=='cuda':receipt.update(free_device_bytes_before=int(free),total_device_bytes=int(total))
    write_json(OUTPUT/'DEPLOYMENT_PROFILE.json',receipt)
    for variant in tuple(VARIANTS)+('B_ENS',):
        models=[];batches=None;components=('B_S','B_R') if variant=='B_ENS' else (variant,)
        row=dict(variant=variant,inference_models=len(components),selected_weight_sha256=[entries[v]['selected_sha256'] for v in components],inference={})
        try:
            models=[selected_model(entries[v],device) for v in components]
            row.update(
                total_parameters=sum(sum(p.numel() for p in model.parameters()) for model in models),
                trainable_parameters=sum(sum(p.numel() for p in model.parameters() if p.requires_grad) for model in models),
                parameter_scope='Full trained module count; auxiliary-only and frozen parameters are not claimed as active deployment weights')
            row['P0_total_parameter_reference']=sum(parameter_reference[v]['total_parameters'] for v in components)
            row['P0_trainable_parameter_reference']=sum(parameter_reference[v]['trainable_parameters'] for v in components)
            if row['total_parameters']!=row['P0_total_parameter_reference'] or row['trainable_parameters']!=row['P0_trainable_parameter_reference']:
                raise RuntimeError('Selected deployment parameter counts differ from frozen P0 graph')
            if variant=='B_ENS':row.update(ensemble_a=a,both_models_executed_even_at_endpoint_weight=True)
            for n in (1,32):
                try:
                    batches=source_batch(path,indices[:n],device)
                    if variant=='B_ENS':function=lambda:a*models[0](*batches)+(1-a)*models[1](*batches)
                    else:function=lambda:models[0](*batches)
                    measurement=benchmark_callable(function,device,5,20)
                    measurement.update(real_batch=n,batteries_per_second=n/measurement['median_seconds'],
                        reference_matrix_conv_MACs_full_observations=sum(mac[v,n] for v in components))
                    row['inference'][str(n)]=measurement
                except torch.cuda.OutOfMemoryError as error:
                    row['inference'][str(n)]=dict(status='OOM',real_batch=n,exception_type=type(error).__name__)
                    receipt['exception_events'].append(dict(variant=variant,batch=n,phase='DEPLOYMENT_FORWARD',category='OOM',exception_type=type(error).__name__))
                except (ValueError,RuntimeError) as error:
                    row['inference'][str(n)]=dict(status='FAILED',real_batch=n,exception_type=type(error).__name__,
                        message_sha256=hashlib.sha256(str(error).encode()).hexdigest())
                    receipt['exception_events'].append(dict(variant=variant,batch=n,phase='DEPLOYMENT_FORWARD',
                        category='NONFINITE' if classify_failure(str(error))['nonfinite'] else 'OTHER_FAILURE',exception_type=type(error).__name__))
                finally:
                    batches=None;gc.collect()
                    if device.type=='cuda':torch.cuda.empty_cache()
        except Exception as error:
            receipt['exception_events'].append(dict(variant=variant,batch=None,phase='SELECTED_MODEL_LOADING',
                category='OOM' if isinstance(error,torch.cuda.OutOfMemoryError) else 'OTHER_FAILURE',exception_type=type(error).__name__))
            for n in (1,32):
                row['inference'].setdefault(str(n),dict(status='OOM' if isinstance(error,torch.cuda.OutOfMemoryError) else 'FAILED',
                    real_batch=n,phase='SELECTED_MODEL_LOADING',exception_type=type(error).__name__,
                    message_sha256=hashlib.sha256(str(error).encode()).hexdigest()))
        finally:
            models=None;batches=None;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
            receipt['models'].append(row);write_json(OUTPUT/'DEPLOYMENT_PROFILE.json',receipt)
    cases=[case for row in receipt['models'] for case in row['inference'].values()]
    receipt.update(status='PASS_REAL_SOURCE_SELECTED_DEPLOYMENT' if len(cases)==16 and all(case['status']=='PASS' for case in cases) else 'COMPLETE_WITH_PROFILE_FAILURES',
        profiled_cases=len(cases),oom_cases=sum(case['status']=='OOM' for case in cases),failed_cases=sum(case['status']=='FAILED' for case in cases),
        observed_oom_exception_events=sum(event['category']=='OOM' for event in receipt['exception_events']),
        observed_nonfinite_exception_events=sum(event['category']=='NONFINITE' for event in receipt['exception_events']),
        profile_failure_count_scope='Case status and exception-event counts differ when one model-loading failure prevents both batch cases',
        historical_training_failures_not_inferred_from_profile=True)
    write_json(OUTPUT/'DEPLOYMENT_PROFILE.json',receipt);return receipt

def classify_failure(text):
    return dict(oom=bool(re.search(r'OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED',text,re.I)),
                nonfinite=bool(re.search(r'nonfinite|non-finite|\bnan\b|\binfinity\b',text,re.I)))

def scan_log_text(text):
    mentions=Counter();epochs=Counter()
    for line in text.splitlines():
        for key,hit in classify_failure(line).items():mentions[key]+=int(hit)
        try:item=json.loads(line)
        except (ValueError,TypeError):continue
        if isinstance(item,dict) and item.get('event')=='HCLD_SOURCE_EPOCH':
            epochs[(item.get('task'),item.get('variant'),item.get('seed'),item.get('epoch'))]+=1
    return dict(oom_matching_lines=mentions['oom'],nonfinite_matching_lines=mentions['nonfinite'],
                structured_source_epoch_lines=sum(epochs.values()),unique_source_epoch_keys=len(epochs),
                duplicate_source_epoch_keys=sum(count-1 for count in epochs.values()))

def attempts():
    completed_guard();rows=[];marker_oom=marker_nonfinite=0;missing_histories=[]
    for task,variant,sd in [(task_key(t),v,int(s)) for t,v,s in __import__('itertools').product(TASKS,VARIANTS,SEEDS)]:
        public=ROOT/'results/hcld_v1/P1'/task/variant/f'seed_{sd}';private=ROOT/'.cache/hcld_v1/P1'/task/variant/f'seed_{sd}'
        fit=read_json(public/'FIT_REGISTRATION.json');done=read_json(public/'SOURCE_DONE.json');history=read_json(public/'HISTORY.json')
        interruptions=[]
        for name in ('INTERRUPTION.json','INNER_FAILURE.json'):
            path=public/name
            if path.exists():
                value=read_json(path);flags=classify_failure(str(value.get('exception_type',''))+' '+str(value.get('message','')))
                marker_oom+=int(flags['oom']);marker_nonfinite+=int(flags['nonfinite'])
                interruptions.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(path),exception_type=value.get('exception_type'),classification=flags))
        if len(history)!=done['epochs_completed']:missing_histories.append(dict(task=task,variant=variant,seed=sd))
        rows.append(dict(task=task,variant=variant,seed=sd,fit_registration_sha256=sha(public/'FIT_REGISTRATION.json'),
            source_done_sha256=sha(public/'SOURCE_DONE.json'),registered_configurations=1,epochs_completed=done['epochs_completed'],
            optimizer_updates_in_final_saved_state=done['optimizer_updates'],optimizer_updates_in_completed_histories=sum(h['training']['optimizer_steps'] for h in history),
            completed_epoch_seconds_sum=sum(h['seconds'] for h in history),last_invocation_seconds=done.get('elapsed_seconds_this_invocation'),
            resume_checkpoint_present=(private/'resume.pt').exists(),resume_invocations_exact=None,
            interruptions_retained=interruptions,minimum_epochs_registered=fit['training']['minimum_epochs']))
    logs=[]
    for name in FORMAL_LOG_NAMES:
        path=ROOT/'.cache/hcld_v1/logs'/(name+'.log')
        if not path.is_file():logs.append(dict(path=path.relative_to(ROOT).as_posix(),status='ABSENT'));continue
        raw=path.read_bytes();counts=scan_log_text(raw.decode('utf-8',errors='replace'))
        logs.append(dict(path=path.relative_to(ROOT).as_posix(),status='READ',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),**counts))
    debug=read_json(REPORT/'P0_SOURCE_LEARNING.json')
    profiles=[read_json(REPORT/name) for name in ('SYNTHETIC_PROFILE.json','BATCH32_PROFILE.json')]
    receipt=dict(**identity(),status='COMPLETE_OBSERVABLE_ATTEMPT_ACCOUNTING',formal_source_fit_registrations=len(rows),
        completed_formal_source_fits=len(rows),rows=rows,logs=logs,debug_fits=debug['debug_fits'],
        debug_optimizer_updates=debug.get('optimizer_updates'),debug_states_discarded=debug.get('all_states_discarded'),
        synthetic_profile_optimizer_updates_in_two_retained_receipts=sum(p.get('synthetic_optimizer_updates',0) for p in profiles),
        retained_failure_marker_count=sum(len(row['interruptions_retained']) for row in rows),
        retained_oom_failure_marker_count=marker_oom,retained_nonfinite_failure_marker_count=marker_nonfinite,
        historical_training_attempts_exact=None,historical_resume_invocations_exact=None,attempts_lower_bound=len(rows),
        complete_append_only_attempt_ledger_available=False,missing_or_incomplete_histories=missing_histories,
        solver_attempts=0,solver_failure_rate=None,solver_status='NOT_APPLICABLE_NO_SOLVER_IN_P1',
        limitations=['One interruption marker per cell may overwrite older events; marker/log mentions are not summed as unique events',
            'Logs are limited to the five declared formal pipeline streams; temporary/debug/toy logs are excluded',
            'A saved resume checkpoint does not prove a resumed invocation occurred',
            'Completed-history seconds exclude some checkpoint/output overhead; last-invocation seconds omit previous resumed invocations',
            'No all-history failure rate is reported without an exact attempt denominator; zero observed markers is not proof of zero historical failures'])
    write_json(OUTPUT/'ATTEMPT_AUDIT.json',receipt);return receipt

def output_manifest():
    files=[path for path in OUTPUT.rglob('*') if path.is_file() and path.name!='OUTPUT_MANIFEST.json'] if OUTPUT.exists() else []
    receipt=dict(**identity(),status='POST_REGISTRATION_OUTPUT_MANIFEST',files={path.relative_to(ROOT).as_posix():dict(sha256=sha(path),bytes=path.stat().st_size) for path in sorted(files)},
        SOURCE_DONE_modified=False,final_summary_modified=False,inner_labels_loaded=False,training_updates=0)
    write_json(OUTPUT/'OUTPUT_MANIFEST.json',receipt);return receipt

def self_test():
    """CPU toy checks only; no completed_guard/source metadata/model is called."""
    torch.set_num_threads(2)
    assert normalize_device('cuda')==normalize_device(torch.device('cuda'))==torch.device('cuda:0')
    assert normalize_device('cpu')==torch.device('cpu')
    ids=np.array(['z','b','a','y']);domains=np.array(['D1','D0','D0','D1'])
    assert representative_indices(ids,domains)==[2,3]
    shuffled=np.array([3,2,0,1]);chosen=representative_indices(ids[shuffled],domains[shuffled])
    assert ids[shuffled][chosen].tolist()==['a','y']
    assert latency_indices(np.array([f'toy_{i:02}' for i in range(35)]))[0]==0
    try:latency_indices(ids)
    except ValueError:pass
    else:raise AssertionError('Repeated/nonexistent batteries must not be used to fake batch32')
    calls=[0,0]
    def first():calls[0]+=1;return torch.ones(1,128)
    def second():calls[1]+=1;return torch.zeros(1,128)
    measured=benchmark_callable(lambda:0.*first()+1.*second(),'cpu',5,20)
    assert measured['status']=='PASS' and calls==[25,25]
    counts=scan_log_text('\n'.join([json.dumps(dict(event='HCLD_SOURCE_EPOCH',task='toy',variant='B_S',seed=2024,epoch=1))]*2+
        ['torch.cuda.OutOfMemoryError: CUDA out of memory','ValueError: Nonfinite gradient']))
    assert counts['oom_matching_lines']==1 and counts['nonfinite_matching_lines']==1 and counts['duplicate_source_epoch_keys']==1
    out=PRIVATE/'cpu_self_test';out.mkdir(parents=True,exist_ok=True)
    target=np.zeros(5000,dtype=np.float32);valid=np.zeros(5000,dtype=bool);valid[:750]=True
    anonymous=pseudonym('SYNTHETIC_ONLY_NOT_A_REAL_BATTERY')
    render=render_source_curve(target,valid,{v:np.linspace(0,-1,128,dtype=np.float32) for v in VARIANTS},'TOY_SOURCE',anonymous,out/'toy_curve')
    assert render['supported_future_points']==650
    assert 'SYNTHETIC_ONLY_NOT_A_REAL_BATTERY' not in (out/'toy_curve.svg').read_text()
    receipt=dict(**identity(),status='PASS_CPU_SYNTHETIC_SELF_TEST_ONLY',tests=8,synthetic_forward_calls=sum(calls),
        unindexed_CUDA_normalized_without_GPU_call=True,
        real_source_arrays_read=0,real_inner_arrays_read=0,real_weights_loaded=0,GPU_calls=0,training_updates=0,
        figure=render,production_actions_executed=False)
    write_json(out/'SELF_TEST.json',receipt);return receipt

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('plots','profile','attempts','all','self-test'))
    parser.add_argument('--device',choices=('cuda','cuda:0','cpu'),default='cuda:0');args=parser.parse_args()
    if args.action=='self-test':value=self_test()
    else:
        if args.action in ('plots','all'):plots()
        if args.action in ('profile','all'):deployment_profile(args.device)
        if args.action in ('attempts','all'):attempts()
        value=output_manifest()
    print(json.dumps(dict(status=value['status'],tool_sha256=value['tool_sha256']),ensure_ascii=False))

if __name__=='__main__':main()
