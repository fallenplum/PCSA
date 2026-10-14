"""Freeze all information tests before labels are evaluated."""
import subprocess
from n43_common import *


def main():
    assert not LOCK.exists(),'preserve the existing lock'
    old=json.loads((ROOT/'configs/N42_CRDF_LOCK.json').read_text())
    paths=['scripts/n43_common.py','scripts/audit_n43_conditions.py','scripts/run_n43_simple_models.py',
        'scripts/run_n43_condition_subsets.py','scripts/finalize_n43.py','scripts/prepare_n43.py']
    lock={'experiment':'N43 Early-Prefix Information Conditions','parent_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'cutoffs':[10,25,50,100],'tasks':old['tasks'][:4],'seeds':[42,2024,3407],
        'source_contracts':{taskname(t):old['source_contracts'][taskname(t)] for t in old['tasks'][:4]},
        'source_code_sha256':{p:sha(ROOT/p) for p in paths},'inherited_source_code_sha256':old['source_code_sha256'],
        'features_sha256':sha(FEATURES),'ridge_alphas':[1.,10.,100.,1000.],
        'ridge_selection':'source-val full post-K decoded MAPE, same4 candidates every cell',
        'MLP':{'layers':['input->64','64->64','64->128'],'activation':'GELU','dropout':.1,
            'optimizer':'AdamW','lr':.0003,'weight_decay':.0001,'epochs':40,'patience':10,'batch_size':32,
            'selection':'source-val decoded full post-K MAPE','loss':'original masked128query MSE'},
        'labels':'original trajectory arrays; restore K:100 label mask from observed cycle mask, input remains1:K',
        'metrics':['full post-K real SOH MAPE','common post100 real SOH MAPE','tau50/100/200'],
        'reference':{'early_cycles':8,'OT_bins':24,'epsilon':.08,'temperature':.15,'iterations':50,
            'cross_channel_cost':.25,'representation':'fixed normalized raw curves; not full DITING reproduction'},
        'condition_subset_rule':{'source_train_only':True,'minimum_batteries':20,'minimum_condition_bins':2,
            'minimum_batteries_per_bin':5,'minimum_field_completeness':.8,
            'temperature':'observed prefix >=80% cycles; 10C fixed bins','rate':'rounded log2 prefix p95 current C-rate',
            'material':'actual archived cathode field; no inferred material',
            'protocol':'actual archived charge protocol fingerprint; no filename extraction',
            'split':'within one dataset, stratified per condition bin,20%heldout, seeds42/2024/3407'},
        'pair_calipers':{'latest_soh_abs':.01,'history_rms':.005,'nearest_neighbors':3,
            'selection':'prefix only, within same inner dataset; future divergence scored after pair selection'},
        'gate':{'primary_feature':'P4','comparators':['P1','P3','P5','P6'],
            'minimum_mean_gain_pp':.03,'minimum_positive_tasks':3,'minimum_positive_seed_macros':2,
            'require_Ridge_and_MLP':True,'minimum_matched_batteries':20,
            'meaning':'recommend architecture study only; no causal or publication guarantee'},
        'outputs':'compact tables, per-battery metrics, selected-state hashes; no saved neural checkpoints or raw arrays'}
    jwrite(LOCK,lock);print(json.dumps({'lock_sha256':sha(LOCK),'Ks':lock['cutoffs'],'tasks':4}))


if __name__=='__main__':main()
