"""Second serial queue for the last internal task; same locked fit, no new trials."""
import n44b_common as c
from run_n44b import fit

def main():
    c.torch.set_num_threads(4);lock=c.json.loads(c.LOCK.read_text());task=lock['tasks'][3]
    for p,h in lock['source_code_sha256'].items():assert c.sha(c.ROOT/p)==h
    cells=['M0','M1','M2','M3','M4','M5','M6','M7','S0','S1']
    for index,cell in enumerate(cells):
        fit(task,cell,2024,'diagnostic',lock)
        c.jwrite(c.OUT/'INDEPENDENT_TASK3.json',{'status':'RUNNING','completed':index+1,'planned':10,
            'task':task,'same_locked_runner':True,'no_protocol_or_architecture_change':True})
    c.jwrite(c.OUT/'INDEPENDENT_TASK3.json',{'status':'COMPLETE','completed':10,'task':task})

if __name__=='__main__':main()
