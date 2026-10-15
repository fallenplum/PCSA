"""Genuinely native absolute-coordinate BatteryMFormer control, all native auxiliaries."""
import copy,time
import n44b_common as c
import run_n44b as engine

LOCK=c.ROOT/'configs/N44_BMF_NATIVE_ABS_LOCK.json'

class NativeAbsolute(c.torch.nn.Module):
    def __init__(self,native):super().__init__();self.native=native
    def forward(self,curves,physical,mask,anchor,target=None,target_mask=None):
        args=dict(cycle_curve_data=curves[:,:,:3],curve_attn_mask=mask,
            aging_condition_embedding=c.torch.zeros(curves.shape[0],1,1024,device=curves.device),
            soc_input=curves[:,:,3],soh_input=physical[:,:,:1],cycle_level_features=physical[:,:,1:])
        if self.training:
            out=self.native(**args,soh_trajectory=target,trajectory_mask=target_mask,
                life_labels=c.torch.zeros(curves.shape[0],device=curves.device))
            return out[0].float(),{'recovery':out[1],'alignment':out[3]}
        return self.native(**args).float(),{}

def build(cell,seed,device):
    assert cell=='N0';c.prior.seed(seed);native=c.NativeBMF(c.native_config()).to(device)
    return NativeAbsolute(native),c.thash(native.state_dict())

def main():
    c.torch.set_num_threads(4)
    if not LOCK.exists():
        parent=c.json.loads(c.LOCK.read_text());lock=copy.deepcopy(parent)
        lock['experiment']='N44 Full native absolute-coordinate control'
        lock['created_unix']=time.time();lock['parent_lock_sha256']=c.sha(c.LOCK)
        lock['training']['anchor']='native ABS output, no final state addition'
        lock['source_code_sha256']['scripts/run_n44b_native_absolute.py']=c.sha(c.ROOT/'scripts/run_n44b_native_absolute.py')
        lock['reason']='Native full auxiliary training and state-anchored target coordinate can interact; do not weaken the mature-model control.'
        c.jwrite(LOCK,lock)
    lock=c.json.loads(LOCK.read_text())
    while not (c.OUT/'INDEPENDENT_TASK3.json').exists() or c.json.loads((c.OUT/'INDEPENDENT_TASK3.json').read_text()).get('status')!='COMPLETE':time.sleep(10)
    engine.LOCK=LOCK;engine.build=build;rows=[]
    for i,t in enumerate(lock['tasks'][:4]):
        r=engine.fit(t,'N0',2024,'native_absolute',lock)
        r.update(task_index=i,manifest=(c.OUT/'native_absolute/N0'/c.taskname(t)/'seed2024/manifest.json').relative_to(c.ROOT).as_posix())
        rows.append(r);c.cwrite(c.OUT/'NATIVE_ABS_MATRIX.csv',rows)
        c.jwrite(c.OUT/'NATIVE_ABS_STATUS.json',{'status':'RUNNING','complete':len(rows),'planned':4})
    c.jwrite(c.OUT/'NATIVE_ABS_STATUS.json',{'status':'COMPLETE','complete':4,'lock_sha256':c.sha(LOCK)})

if __name__=='__main__':main()
