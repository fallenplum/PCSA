"""Reuse six already registered task-2 fits after the native queue releases GPU."""
import time
import n44b_common as c
from run_n44b import fit

def main():
    c.torch.set_num_threads(4)
    lock=c.json.loads(c.LOCK.read_text())
    for path,digest in lock['source_code_sha256'].items():
        assert c.sha(c.ROOT/path)==digest
    while not (c.OUT/'NATIVE_ABS_STATUS.json').exists() or c.json.loads((c.OUT/'NATIVE_ABS_STATUS.json').read_text()).get('status')!='COMPLETE':
        time.sleep(10)
    task=lock['tasks'][2]
    cells=['M4','M5','M6','M7','S0','S1']
    for i,cell in enumerate(cells):
        manifest=c.OUT/'diagnostic'/cell/c.taskname(task)/'seed2024/manifest.json'
        # Never fit a cell already running in the other queue.
        while manifest.exists() and c.json.loads(manifest.read_text()).get('status')=='RUNNING':
            time.sleep(10)
        fit(task,cell,2024,'diagnostic',lock)
        c.jwrite(c.OUT/'REMAINING_QUEUE.json',{'status':'RUNNING','completed':i+1,'planned':6,
            'task':task,'same_locked_runner':True,'new_trials':False})
    c.jwrite(c.OUT/'REMAINING_QUEUE.json',{'status':'COMPLETE','completed':6,'task':task})

if __name__=='__main__':main()
