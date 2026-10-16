"""A second serial queue for four already registered task-3 replays."""
import json
import n44b_common as c
from run_n44m_replay import replay,OUT

def main():
    c.torch.set_num_threads(4);task=json.loads(c.LOCK.read_text())['tasks'][3]
    for i,cell in enumerate(('M0','M4','M6','M7')):
        replay(task,cell);c.jwrite(OUT/'INDEPENDENT_STATUS.json',{'status':'RUNNING','completed':i+1,'planned':4})
    c.jwrite(OUT/'INDEPENDENT_STATUS.json',{'status':'COMPLETE','completed':4,'new_trials':False})

if __name__=='__main__':main()
