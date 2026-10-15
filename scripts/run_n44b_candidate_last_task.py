"""Run the already registered last candidate task after all diagnostic gates."""
import time
import n44b_common as c
from run_n44b import fit

def main():
    c.torch.set_num_threads(4)
    while not (c.OUT/'DIAGNOSTIC_DONE.json').exists():time.sleep(10)
    assert c.json.loads((c.OUT/'DIAGNOSTIC_DONE.json').read_text())['status']=='COMPLETE'
    assert c.json.loads((c.OUT/'DIAGNOSTIC_DECISION.json').read_text())['innovation_authorized']
    lock=c.json.loads(c.LOCK.read_text())
    for path,digest in lock['source_code_sha256'].items():assert c.sha(c.ROOT/path)==digest
    task=lock['tasks'][3]
    manifest=c.OUT/'innovation/C0'/c.taskname(task)/'seed2024/manifest.json'
    while manifest.exists() and c.json.loads(manifest.read_text()).get('status')=='RUNNING':time.sleep(10)
    fit(task,'C0',2024,'innovation',lock)
    c.jwrite(c.OUT/'CANDIDATE_TASK3.json',{'status':'COMPLETE','task':task,
        'same_locked_runner':True,'new_trials':False,'fit_inner_assessment_count':2,
        'extra_inner_assessments_beyond_registered_run':0})

if __name__=='__main__':main()
