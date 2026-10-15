"""N44 inherits the unchanged N40 data, loss, metric and model selection."""
from n40_common import *
import n40_common as old
from src.models.n44_state_differential import StateDifferentialModel,DifferentialCorrection
OUT=ROOT/'results/n44'
LOCK=ROOT/'configs/N44_STATE_DIFFERENTIAL_LOCK.json'
LABELS={'C0':'SADT','C1':'N41 A8 strong MLP control','C2':'Matched additive retrieval',
 'C3':'Unbalanced differential correction','C4':'Zero-sum differential correction',
 'C5':'State-matched zero-sum correction','C6':'Permuted-state zero-sum correction'}
MODES={'C2':'add','C3':'unbalanced','C4':'balanced','C5':'state','C6':'wrong_state'}
CURRENT={}

def get_data(task):
    result=old.get_data(task)
    CURRENT['health_scale']=float(np.asarray(result[3]['physical_std'])[0])*.2
    return result

def build(cell,s,device):
    if cell in ('C0','C1'):return old.build('E0' if cell=='C0' else 'E5',s,device)
    baseline,initial,shared=old.build('E0',s,device)
    rng=torch.get_rng_state();crng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None
    torch.manual_seed(s+4400)
    model=StateDifferentialModel(baseline,MODES[cell],CURRENT['health_scale']).to(device)
    torch.set_rng_state(rng)
    if crng is not None:torch.cuda.set_rng_state_all(crng)
    return model,initial,shared

def decoder_diagnostics(model,loader,device):
    model.eval(); records=[]
    if not isinstance(model,StateDifferentialModel):return {'correction_present':False}
    for block in model.base.history_blocks:block.attn.capture=True
    with torch.no_grad():
        for raw in loader:
            b=bdev(raw,device)
            model(b['curves'],b['physical'],b['cycle_mask'],b['anchor_soh'])
            for layer,block in enumerate(model.base.history_blocks):
                r=block.attn.last;a,ref,mix=r['a'],r['reference'],r['mix']
                records.append({'layer':layer,'batteries':a.shape[0],
                  'reference_entropy':float(-(ref*ref.clamp_min(1e-30).log()).sum(-1).mean()),
                  'map_l1_difference':float((a-ref).abs().sum(-1).mean()),
                  'mean_row_mass':float(mix.sum(-1).mean()),
                  'max_constant_value_response':float(mix.sum(-1).abs().max()),
                  'negative_entry_fraction':float((mix<0).float().mean()),
                  'correction_rms':float(r['correction'].float().square().mean().sqrt()),
                  'baseline_attention_rms':float(r['baseline'].float().square().mean().sqrt()),
                  'correction_weight_l2':float(block.attn.correction.weight.norm())})
    for block in model.base.history_blocks:block.attn.capture=False;block.attn.last=None
    return {'scope':'all source-validation batteries, selected state only','used_for_selection':False,
     'mode':model.mode,'health_bandwidth_real_soh':.01,'statistics':records,
     'interpretation':'attention topology and conditional algebra only, not identified laboratory noise'}
