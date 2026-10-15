"""N43 source-only data with full native BatteryMFormer forecasts."""
from n40_common import *
import n40_common as old
from n38_common import Dataset as SourceDataset
import sys,types,os
VENDOR=ROOT/'baselines/BatteryMFormer'
sys.path.insert(0,str(VENDOR))
from models.BatteryMFormer import Model as NativeBMF
from src.models.n44_bmf_core import BMFIntervention,SADTDense,SOHOnlyMLP
OUT=ROOT/'results/n44_bmf_core'
LOCK=ROOT/'configs/N44_BMF_CORE_LOCK.json'
LABELS={'M0':'Full BatteryMFormer + native auxiliary objectives','M1':'No SOC raw view',
 'M2':'No temporal raw view; SOH retained','M3':'No RAW; SOH retained',
 'M4':'No MDPM or alignment','M5':'No SOC and no MDPM','M6':'No alignment supervision',
 'M7':'Trajectory-only full architecture','S0':'SADT budget-matched dense loss',
 'S1':'SOH-only MLP budget-matched dense loss',
 'C0':'Patch statistics restoration','C1':'Equal-parameter normalized-token correction',
 'C2':'Equal-parameter shuffled-statistics restoration'}
DATA_CACHE={}

def get_data(task):
    name=taskname(task)
    if name not in DATA_CACHE:
        DATA_CACHE.clear();prior.n14.DATA_CACHE.clear();gc.collect()
        cache=Path(os.environ.get('PCSA_N44_CORPUS_CACHE',str(ROOT/'cache/fold_corpora')))
        if not (cache/f"{task['outer_fold']}.npz").exists():
            cache=ROOT.parent/'_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora'
        assert (cache/f"{task['outer_fold']}.npz").is_file(),'EXISTING_FOLD_CORPUS_REQUIRED'
        previous=prior.n14.ROOT
        try:
            prior.n14.ROOT=cache.parent.parent
            data,tr,va,inner,path=prior.n14.load_task(task)
        finally:prior.n14.ROOT=previous
        audit=prior.n32.split_audit(task,data,tr,va,inner)
        assert not np.any(data['canonical_dataset_id'].astype(str)==task['outer_fold'])
        stats=prior.n1.fit_stats(data,tr)
        sets={k:SourceDataset(data,ix,stats) for k,ix in [('train',tr),('val',va),('inner',inner)]}
        DATA_CACHE[name]=sets,audit,sha(path),stats
    return DATA_CACHE[name]

def native_config():
    config=json.loads((ROOT/'configs/baselines.json').read_text())['BatteryMFormer'].copy()
    for k in ['learning_rate','batch_size','train_epochs','patience','weight_decay','lambda_recovery','lambda_mem','lambda_life_loss']:config.pop(k,None)
    config.update(seq_len=1,early_cycle_threshold=100,pred_len=5000,stride=config['kernel_size'],
        charge_discharge_length=300,dropout=.2,activation='gelu',factor=1,phase4_trajectory_only=False)
    return types.SimpleNamespace(**config)

def build(cell,s,device):
    prior.seed(s)
    if cell=='S0':
        base,initial,shared=old.build('E0',s,device)
        return SADTDense(base,prior.n1a.interpolate_queries).to(device),initial
    if cell=='S1':
        model=SOHOnlyMLP().to(device);return model,thash(model.state_dict())
    native=NativeBMF(native_config()).to(device);initial=thash(native.state_dict())
    return BMFIntervention(native,cell).to(device),initial

def evaluate_dense(model,loader,device):
    model.eval();rows=[]
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device);pred,_=model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            assert torch.isfinite(pred).all();mask=b['target_mask'].clone();mask[:,:100]=0
            rr,_=metrics_prior.metrics(pred.cpu().numpy(),b['target'].cpu().numpy(),mask.cpu().numpy(),b['battery_id'],b['dataset']);rows.extend(rr)
    return rows,prior.n32.metric_summary(rows)
