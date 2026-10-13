"""Fail-closed N36 artifact/metric/provenance audit, without new model fitting."""
from n36_common import *
from run_n36_mechanism_audit import read_csv
from run_n36_batch import collect,compare,gates,verify_lock
import subprocess,time

def run():
    started=time.time();lock=json.loads(LOCKPATH.read_text(encoding='utf-8-sig'));evidence=verify_lock(lock)
    checks=[]
    def check(name,condition,details=None):
        checks.append({'name':name,'passed':bool(condition),'details':details})
        if not condition:raise RuntimeError('AUDIT_FAIL: '+name+' '+str(details))
    before={str(p.relative_to(ROOT)):sha(p) for stage in ['P2','P3','P3b'] for p in (OUT/stage).glob('*/*/seed*/manifest.json')}
    blob=subprocess.check_output(['git','show',evidence['commit']+':configs/N36_LOCK.json'],cwd=ROOT)
    check('lock_committed_before_fit',hashlib.sha256(blob).hexdigest()==sha(LOCKPATH))
    check('parent_commit_exact',lock['parent_actual_remote_head']==PARENT)
    check('unchanged_N35_source_results_and_reports',not subprocess.check_output(['git','diff',PARENT,'--','configs/N35_DUAL_AXIS_LOCK.json','results/n35','src/models/n35_dual_axis','scripts/n35_common.py','scripts/run_n35_batch.py','report/N35_MAIN_REPORT.md','report/N35_DECISION.md'],cwd=ROOT))
    p1=json.loads((OUT/'P1/COMPLETE.json').read_text(encoding='utf-8-sig'));check('p1_lock_binding',p1['lock_sha256']==sha(LOCKPATH))
    for p,h in p1['artifacts'].items():check('p1_artifact_'+p,sha(OUT/'P1'/p)==h)
    p1status=json.loads((OUT/'P1/P1_PROBE_STATUS.json').read_text(encoding='utf-8-sig'));full=p1status['status']=='SUPPORTED_PROBE_SIGNAL'
    cells=lock['p1_positive_cells'] if full else lock['p1_negative_minimum_cells']
    rows=collect('P2');check('registered_P2_slots',len(rows)==4*len(cells),len(rows))
    check('no_failed_forecast_fit',not any(r['status']=='FAILED' for r in rows))
    taskgroups={};checkpoint_count=0;checkpoint_bytes=0;nonzero=[]
    for stage in ['P2','P3','P3b']:
        for path in sorted((OUT/stage).glob('*/*/seed*/manifest.json')):
            manifest=json.loads(path.read_text(encoding='utf-8-sig'));check('manifest_lock_'+str(path.relative_to(OUT)),manifest['lock_sha256']==sha(LOCKPATH))
            if manifest['status']=='REUSED':
                check('reused_source_manifest',sha(ROOT/manifest['reused_from'])==manifest['reused_source_manifest_sha256']);continue
            if manifest['status'].startswith('BLOCKED'):continue
            check('forecast_completed',manifest['status']=='COMPLETE')
            check('single_inner_selection_free_assessment',manifest['inner_assessment_count']==1)
            for p,h in manifest['artifact_sha256'].items():check('run_artifact_'+str((path.parent/p).relative_to(OUT)),sha(path.parent/p)==h)
            statepath=ROOT/manifest['checkpoint_path'];check('real_selected_file',statepath.exists() and sha(statepath)==manifest['checkpoint_sha256'])
            state=torch.load(statepath,map_location='cpu',weights_only=False)
            check('selected_model_tensor_hash',thash(state['state_dict'])==manifest['selected_state_hash'])
            check('saved_source_stats_match',shash(state['stats'])==manifest['stats_sha256'])
            check('selected_model_lock',state['lock_sha256']==sha(LOCKPATH))
            checkpoint_count+=1;checkpoint_bytes+=statepath.stat().st_size
            task=taskname(manifest['task']);contract=lock['source_contracts'][task]
            check('source_split_matches_N35',manifest['split_audit']==contract['split_audit'])
            check('source_stats_frozen',manifest['stats_sha256']==contract['stats_sha256'])
            check('corpus_frozen',manifest['corpus_sha256']==contract['corpus_sha256'])
            ids=contract['ids']
            check('split_ID_disjoint',not(set(ids['train'])&set(ids['val']) or set(ids['inner'])&set(ids['train']+ids['val'])))
            orders=read_csv(path.parent/'training_order_hashes.csv');hist=read_csv(path.parent/'training_history.csv')
            selected=int(manifest['summary_row']['best_epoch']);selectedrow=next(r for r in hist if int(r['epoch'])==selected)
            check('source_val_best_checkpoint_selected',abs(float(selectedrow['source_val_mape_percent'])-min(float(r['source_val_mape_percent']) for r in hist))<1e-10)
            check('registered_epoch_budget',len(hist)<=40 and len(hist)==manifest['summary_row']['epochs_ran'])
            taskgroups.setdefault((stage,task,manifest['seed']),[]).append((manifest,orders))
            nonzero.append({'cell':manifest['cell'],'task':task,'seed':manifest['seed'],'active_params':manifest['summary_row']['active_params'],
                            'nonzero_gradient_params':manifest['summary_row']['nonzero_gradient_params'],
                            'support_note':'touched/nonzero-gradient tensor numel, not effective dimension'})
            bybattery=read_csv(path.parent/'metrics_by_battery.csv');domain={}
            for r in bybattery:domain.setdefault(r['dataset'],[]).append(float(r['mape_percent']))
            actual=np.mean([np.mean(v) for v in domain.values()])
            check('domain_macro_independently_aggregated',abs(actual-manifest['summary_row']['inner_holdout_mape_percent'])<1e-10)
            check('inner_target_only',set(domain)=={manifest['task']['inner_holdout']})
            horizons=read_csv(path.parent/'metric_by_horizon.csv')
            check('horizon_indices_true_tau',all(int(r['target_index'])==99+int(r['tau']) for r in horizons))
            check('horizon_support_recomputed',all(int(r['valid_batteries'])==sum(int(float(b[f"tau{r['tau']}_valid"])) for b in bybattery) for r in horizons))
    for key,entries in taskgroups.items():
        first=entries[0][0]
        check('shared_history_head_init_'+str(key),len({m['shared_history_head_hash'] for m,_ in entries})==1)
        check('optimizer_contract_'+str(key),len({m['optimizer_contract_sha256'] for m,_ in entries})==1)
        check('source_scaler_pairing_'+str(key),len({m['stats_sha256'] for m,_ in entries})==1)
        longest=max(len(order) for _,order in entries)
        check('common_epoch_source_order_'+str(key),all(len({o[epoch]['source_order_sha256'] for _,o in entries if len(o)>epoch})==1 for epoch in range(longest)))
        same=[m for m,_ in entries if m['cell'] in {'A2','A3','A4','A5','A6','A7','A8','A9','A10','A13','A14','A15'}]
        check('same_structure_full_init_'+str(key),len({m['full_initial_hash'] for m in same})<=1)
    cwrite(OUT/'P4/GRADIENT_PARAMETER_SUPPORT_AUDIT.csv',nonzero)
    repro=read_csv(OUT/'P2/BASELINE_REPRODUCTION.csv')
    check('four_baselines_exact_reproduce',len(repro)==4 and all(float(r['absolute_difference_pp'])==0 for r in repro))
    p4=json.loads((OUT/'P4/COMPLETE.json').read_text(encoding='utf-8-sig'))
    for p,h in p4['artifacts'].items():check('P4_original_artifact_'+p,sha(OUT/'P4'/p)==h)
    entries=read_csv(OUT/'P4/SELECTED_STATE_AND_EMBEDDING_INDEX.csv')
    for e in entries:
        check('embedding_checkpoint_file_'+e['cell']+e['task'],sha(ROOT/e['checkpoint_path'])==e['checkpoint_sha256'])
        check('embedding_actual_byte_hash_'+e['cell']+e['task'],sha(ROOT/e['embedding_path'])==e['embedding_sha256'])
    recomputed=read_csv(OUT/'P4/INDEPENDENT_METRIC_RECOMPUTATION.csv')
    maxdiff=max(float(r['absolute_difference_pp']) for r in recomputed)
    check('independent_numpy_interpolation_and_real_SOH_MAPE',all(r['pass']=='True' for r in recomputed) and maxdiff<3e-5,{'batteries_across_runs':len(recomputed),'max_difference_pp':maxdiff})
    computed,_=gates(rows,'P2',lock,full)
    original=json.loads((OUT/'P2/P2_GATE_STATUS.json').read_text(encoding='utf-8-sig'));check('gates_recomputed_from_paired_scores',computed==original)
    expected=set(cells)
    check('P2_cell_set',set(r['cell'] for r in rows)==expected)
    capacities=[r['active_params'] for r in rows if r['status']=='COMPLETE']
    baseline=next(r['active_params'] for r in rows if r['cell']=='A0')
    check('active_capacity_within_5_percent',all(abs(n-baseline)/baseline<=.05 for n in capacities))
    status=json.loads((OUT/'STATUS.json').read_text(encoding='utf-8-sig'));check('actual_fit_count_matches_completed_files',status['actual_forecast_fits']==checkpoint_count)
    check('within_48_gpu_run_wallhours',status['gpu_run_wall_hours']<=48)
    check('outer_test_not_evaluated',status['outer_test_evaluated'] is False)
    check('P3_not_forced',bool(original['selected']) or not collect('P3'))
    check('P3b_not_forced',bool(collect('P3')) or not collect('P3b'))
    if not full:check('minimum_family_not_claimed_confirmed',status['main_decision'] not in {'DELTA_SIGNAL_ONLY','CONTEXT_SIGNAL_ONLY','COMPLEMENTARY_INFORMATION_CONFIRMED_IN_DEVELOPMENT','DISENTANGLING_REGULARIZER_NECESSARY_IN_DEVELOPMENT'})
    # UTF-8 text/schema checks on actual local bytes, not Git plugin payloads.
    textfiles=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in {'.json','.csv','.txt'}]+list((ROOT/'report').glob('N36*.md'))+list((ROOT/'audit').glob('N36*.md'))
    for p in textfiles:
        text=p.read_text(encoding='utf-8-sig')
        check('UTF8_roundtrip_'+str(p.relative_to(ROOT)),text.encode('utf-8').decode('utf-8')==text and '\ufffd' not in text)
        if p.suffix=='.json':json.loads(text)
        if p.suffix=='.csv':
            data=read_csv(p);check('CSV_schema_'+str(p.relative_to(ROOT)),all(None not in r for r in data))
        if p.suffix=='.md':check('markdown_not_base64_'+p.name,text.startswith('#'))
    figs=json.loads((ROOT/'report/figures/n36/FIGURE_MANIFEST.json').read_text(encoding='utf-8-sig'))
    check('at_least_seven_actual_figures',len(figs['figures'])>=7)
    for r in figs['figures']:
        for extension in ['png','svg']:check('figure_byte_'+r['figure']+extension,sha(ROOT/'report/figures/n36'/(r['figure']+'.'+extension))==r[extension+'_sha256'])
    qa=OUT/'FIGURE_VISUAL_QA.json'
    qa_ready=qa.exists() and json.loads(qa.read_text(encoding='utf-8-sig')).get('status')=='PASS'
    if qa_ready:
        reviewed=json.loads(qa.read_text(encoding='utf-8-sig'))
        reviewed_by_name={r['figure']:r for r in reviewed['figures']}
        check('visual_QA_covers_all_current_exports',set(reviewed_by_name)=={r['figure'] for r in figs['figures']})
        import xml.etree.ElementTree as ET
        for r in figs['figures']:
            for ext in ['png','svg']:
                check('visual_QA_current_hash_'+r['figure']+ext,reviewed_by_name[r['figure']][ext+'_sha256']==r[ext+'_sha256'])
            tree=ET.parse(ROOT/'report/figures/n36'/(r['figure']+'.svg'))
            check('editable_SVG_text_'+r['figure'],len(tree.findall('.//{http://www.w3.org/2000/svg}text'))>0)
    check('recorded_final_tests_passed','14 passed' in (OUT/'FINAL_PYTEST.txt').read_text(encoding='utf-8-sig'))
    recovery=json.loads((OUT/'REPORTING_RECOVERY.json').read_text(encoding='utf-8-sig'))
    if 'after_resume_forecast_manifest_sha256' in recovery:
        check('reporting_recovery_preserved_all_forecasts',recovery['before_resume_forecast_manifest_sha256']==recovery['after_resume_forecast_manifest_sha256'])
        check('complete_resume_exit_success',recovery['verified_complete_resume_exit_code']==0)
    check('figure_back_end_python',figs['backend']=='Python')
    # The automatic audit can run before human/model visual inspection; a final
    # delivery is only COMPLETE when that distinct QA gate has actually passed.
    after={str(p.relative_to(ROOT)):sha(p) for stage in ['P2','P3','P3b'] for p in (OUT/stage).glob('*/*/seed*/manifest.json')}
    check('no_forecast_state_or_manifest_mutation_during_audit',before==after)
    audit={'status':'PASS' if qa_ready else 'PASS_PENDING_VISUAL_QA','lock_sha256':sha(LOCKPATH),'pre_fit_commit':evidence['commit'],
           'checks_passed':len(checks),'checks':checks,'actual_forecaster_fits':checkpoint_count,'retained_selected_weight_bytes':checkpoint_bytes,
           'independent_battery_metric_rows':len(recomputed),'max_independent_MAPE_difference_pp':maxdiff,'figure_visual_QA_passed':qa_ready,
           'audit_wall_seconds':time.time()-started,'outer_test_evaluated':False,'source_data_modified':False,
           'prior_physical_identity':'IDENTITY_NOT_VERIFIED','selected_weights_are_required_local_dependencies':True}
    jwrite(OUT/'DELIVERY_AUDIT.json',audit)
    status.update(status='COMPLETE' if qa_ready else 'COMPLETE_PENDING_VISUAL_QA',delivery_audit_status=audit['status']);jwrite(OUT/'STATUS.json',status)
    print(json.dumps({k:v for k,v in audit.items() if k!='checks'}),flush=True)
    return audit
if __name__=='__main__':run()
