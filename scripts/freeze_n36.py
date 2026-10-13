"""Finalize the not-yet-fitted lock after code/test preparation, once only."""
from n36_common import *
import subprocess

if __name__=='__main__':
    assert not list((OUT/'P1').glob('*')) and not list((OUT/'P2').glob('*')),'FITTING_ALREADY_STARTED'
    old=json.loads(LOCKPATH.read_text());oldsha=sha(LOCKPATH)
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_n36_contract.py','tests/test_n36_pairing_and_leakage.py'],cwd=ROOT,capture_output=True,text=True)
    (OUT/'P0/pytest.txt').write_text(result.stdout+result.stderr,encoding='utf-8');assert result.returncode==0,result.stdout+result.stderr
    old['probe_gate']['all_task_settings_must_pass']=4
    old['probe_gate']['true_vs_wrong_control_relative_mae_gain_fraction']=.02
    old['source_code_sha256'].update({str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'scripts/run_n36_probes.py',ROOT/'scripts/run_n36_batch.py',ROOT/'scripts/run_n36_p0.py',*sorted((ROOT/'tests').glob('test_n36*.py'))]})
    for p,h in old['source_code_sha256'].items():assert sha(ROOT/p)==h
    old['p0_sha256'].update({str(p.relative_to(ROOT)):sha(p) for p in (OUT/'P0').iterdir() if p.is_file() and p.name not in {'LOCK_HASH.json','LOCK_COMMIT.json'}})
    old['freeze_preparation_note']='First lock draft created after initial14collected tests (8unique). Removed duplicate test imports, repaired missing imported helper, added actual archive outer-label and decoded true-tau checks; final code/threshold preparation before ANY model/probe fit or lock commit.'
    jwrite(OUT/'P0/PRE_FIT_REPAIRS.json',{'initial_draft_sha256':oldsha,'forecast_fit_count':0,'probe_fit_count':0,
                                         'test_import_repair':'Missing reference_change after removing duplicated wildcard test collection; fixed before all fits.',
                                         'metric_test_added':'99+tau, real .8+.2encoded, no-valid-horizon support'})
    jwrite(LOCKPATH,old);jwrite(OUT/'P0/LOCK_HASH.json',{'lock_sha256':sha(LOCKPATH),'tests_passed':True,'fit_count':0})
    print(json.dumps({'locked_sha256':sha(LOCKPATH),'pytest':result.stdout,'fitted_models':0}),flush=True)
