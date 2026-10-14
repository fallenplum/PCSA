"""Finalize one completed fit whose selected-checkpoint diagnostic had an import error.

No training, new checkpoint selection, or weight mutation. Preserve the old lock
and failure manifest, and record repeated deterministic metric computation.
"""
import time
import shutil
from n41_common import *


def main():
    task_id = 'outer_HUST__inner_ISU_ILCC'
    run = OUT/'mechanism/A4'/task_id/'seed42'
    mp = run/'manifest.json'
    failed = json.loads(mp.read_text())
    assert failed['status']=='FAILED' and failed['inner_assessment_count']==1
    assert 'trajectory_preview' in failed['error']
    shutil.copyfile(LOCK,ROOT/'configs/N41_MECHANISM_LOCK_INITIAL.json')
    old_hash = sha(LOCK)
    lock = json.loads(LOCK.read_text())
    lock['source_code_sha256']['scripts/n41_common.py'] = sha(ROOT/'scripts/n41_common.py')
    lock['source_code_sha256']['scripts/repair_n41_diagnostics_failure.py'] = sha(Path(__file__))
    lock['diagnostics_only_amendment'] = {
        'previous_lock_sha256':old_hash,'previous_lock_path':'configs/N41_MECHANISM_LOCK_INITIAL.json',
        'reason':'import trajectory_preview and coordinate_features for descriptive selected-checkpoint diagnostic',
        'model_optimizer_metric_data_gate_changes':False,'affected_fit':f'A4/{task_id}/seed42',
        'training_or_model_selection_repeated':False}
    jwrite(LOCK,lock)
    new_hash = sha(LOCK)
    jwrite(run/'DIAGNOSTIC_FAILURE_RECORD.json',failed)
    checkpoint = ROOT/failed['checkpoint_path']
    assert sha(checkpoint)==failed['checkpoint_sha256']
    ck = torch.load(checkpoint,map_location='cpu',weights_only=False)
    resume = ROOT/'.cache/n40_resume/mechanism/A4'/task_id/'seed42.pt'
    train_state = torch.load(resume,map_location='cpu',weights_only=False)
    assert train_state['lock_sha256']==old_hash
    model,initial,shared = build('A4',42,torch.device('cuda'))
    assert initial==failed['base_initial_hash'] and shared==failed['shared_encoder_history_hash']
    model.load_state_dict(ck['state_dict'])
    assert thash(model.state_dict())==ck['selected_state_hash']
    sets,audit,corpus_sha,stats = get_data(failed['task'])
    assert audit==failed['split_audit'] and corpus_sha==failed['corpus_sha256']
    loaders = {k:DataLoader(v,batch_size=32,shuffle=False,num_workers=0,pin_memory=True) for k,v in sets.items() if k!='train'}
    vr,vm = evaluate(model,loaders['val'],torch.device('cuda'),include_horizons=True)
    ir,im = evaluate(model,loaders['inner'],torch.device('cuda'),include_horizons=True)
    jwrite(run/'selected_decoder_diagnostics.json',diagnostics(model,loaders['val'],torch.device('cuda')))
    active,nonzero = set(train_state['active']),set(train_state['nonzero'])
    row = {'cell':'A4','task':task_id,'inner_domain':failed['task']['inner_holdout'],'seed':42,'status':'COMPLETE',
        'inner_holdout_mape_percent':im['dataset_macro_mape_percent'],'source_val_mape_percent':vm['dataset_macro_mape_percent'],
        'best_epoch':train_state['bestep'],'epochs_ran':len(train_state['history']),
        'total_params':sum(p.numel() for p in model.parameters()),
        'active_params':sum(p.numel() for k,p in model.named_parameters() if k in active),
        'nonzero_gradient_params':sum(p.numel() for k,p in model.named_parameters() if k in nonzero),
        'encoder_params':sum(p.numel() for p in model.base.cycle_encoder.parameters()),
        'decoder_params':sum(p.numel() for p in model.base.direct_head.parameters()),
        'wall_time_seconds':train_state['wall_seconds'],
        'peak_vram_bytes':None,'peak_vram_missing_reason':'diagnostic failure before summary; not recovered from a new fit',
        'inner_battery_count':im['battery_count'],'selected_state_hash':ck['selected_state_hash']}
    cwrite(run/'metrics_by_battery.csv',ir);cwrite(run/'source_validation_metrics_by_battery.csv',vr)
    cwrite(run/'module_gradient_norms.csv',train_state['gradrows'])
    jwrite(run/'inner_metrics.json',im);jwrite(run/'source_validation_metrics.json',vm)
    failed.update(status='COMPLETE',summary_row=row,lock_sha256=new_hash,
                  original_training_lock_sha256=old_hash,source_code_sha256=lock['source_code_sha256'],
                  selected_state_hash=ck['selected_state_hash'],finished_at=time.time(),
                  diagnostic_recovery={'training_repeated':False,'selection_repeated':False,
                      'inner_metric_computation_repeated':True,'unique_assessed_checkpoint_count':1,
                      'checkpoint_bytes_unchanged':sha(checkpoint)==failed['checkpoint_sha256']},
                  artifact_sha256={p.name:sha(p) for p in run.iterdir() if p.is_file() and p!=mp})
    jwrite(mp,failed)
    resume.unlink()
    print(json.dumps({'status':'RECOVERED_WITHOUT_RETRAINING','row':row,'new_lock':new_hash}))


if __name__=='__main__':
    torch.set_num_threads(4)
    main()
