"""Finish registered stages automatically; logical futility never changes acceptance gates."""
import csv,subprocess,sys,time
import n44b_common as c
from run_n44b import fit

def main():
    c.torch.set_num_threads(4);lock=c.json.loads(c.LOCK.read_text())
    register={'created_unix':time.time(),'fit_code_sha256':c.sha(c.ROOT/'scripts/run_n44b.py'),
        'executor_sha256':c.sha(c.ROOT/'scripts/continue_n44b.py'),
        'execution_protocol_sha256':c.sha(c.ROOT/'report/n44_bmf_core/PHASE_B_EXECUTION.md'),
        'gate_unchanged':True,'candidate_fits_before_registration':0}
    path=c.OUT/'PHASE_B_REGISTRATION.json'
    if not path.exists():c.jwrite(path,register)
    while True:
        p=c.OUT/'DIAGNOSTIC_MATRIX.csv'
        if p.exists():
            with p.open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
            if len(rr)==40 and all(c.json.loads((c.ROOT/r['manifest']).read_text())['status']=='COMPLETE' for r in rr):break
        time.sleep(10)
    subprocess.run([sys.executable,str(c.ROOT/'scripts/finalize_n44b.py'),'--stage','diagnostic'],check=True)
    rows=[]
    for i,t in enumerate(lock['tasks'][:4]):
        r=fit(t,'C0',2024,'innovation',lock);r.update(task_index=i,manifest=(c.OUT/'innovation/C0'/c.taskname(t)/'seed2024/manifest.json').relative_to(c.ROOT).as_posix())
        rows.append(r);c.cwrite(c.OUT/'CANDIDATE_MATRIX.csv',rows)
        c.jwrite(c.OUT/'STATUS.json',{'status':'RUNNING','stage':'candidate','entries':len(rows),'planned':4,'latest':c.taskname(t)})
    subprocess.run([sys.executable,str(c.ROOT/'scripts/finalize_n44b.py'),'--stage','candidate'],check=True)
    if not c.json.loads((c.OUT/'CANDIDATE_DECISION.json').read_text())['necessary_conditions_passed']:
        print('STOP: candidate failed pre-existing necessary parent/strong-baseline conditions; C1/C2 not trained.',flush=True);return
    subprocess.run([sys.executable,str(c.ROOT/'scripts/run_n44b.py'),'--stage','innovation'],check=True)
    subprocess.run([sys.executable,str(c.ROOT/'scripts/finalize_n44b.py'),'--stage','innovation'],check=True)
    if c.json.loads((c.OUT/'INNOVATION_DECISION.json').read_text())['promote']:
        subprocess.run([sys.executable,str(c.ROOT/'scripts/run_n44b.py'),'--stage','confirmation'],check=True)
        subprocess.run([sys.executable,str(c.ROOT/'scripts/finalize_n44b.py'),'--stage','confirmation'],check=True)

if __name__=='__main__':main()
