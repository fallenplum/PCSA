"""Create immutable lock, before any diagnostic probe or model training."""
from n35_common import *
import platform,subprocess

def main():
    if LOCKPATH.exists():raise RuntimeError('lock already exists; never overwrite')
    parent=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tasks=json.loads((ROOT/'configs/N31_0_ARCHITECTURE_ATTRIBUTION_LOCK.json').read_text())['tasks']
    domains=json.loads((ROOT/'configs/N13_OUTER_LODO_LOCK.json').read_text())['folds']
    pairs=[{'outer_fold':a,'inner_holdout':b} for a in sorted(domains) for b in sorted(domains) if a!=b and {'outer_fold':a,'inner_holdout':b} not in tasks]
    pairs.sort(key=lambda p:hashlib.sha256(('3407|'+','.join(sorted(domains))+'|'+taskname(p)).encode()).hexdigest())
    extra=[]
    for p in pairs:
        if p['outer_fold'] not in {v['outer_fold'] for v in extra} and p['inner_holdout'] not in {v['inner_holdout'] for v in extra}:extra.append(p)
        if len(extra)==4:break
    counts={}
    for cell in B_CELLS+L_CELLS+F_CELLS+EXTRA:
        model,_,_=build(cell,2024,torch.device('cpu'));counts[cell]=sum(p.numel() for p in model.parameters())
    code=['scripts/n35_common.py','scripts/prepare_n35.py','scripts/run_n35_p0.py','scripts/run_n35_batch.py','scripts/run_n35_p3.py','scripts/audit_n35.py','src/models/n35_dual_axis/encoders.py','src/models/n35_dual_axis/model.py','tests/test_n35_encoder_contract.py']
    lock={'protocol':'N35_DUAL_AXIS_ENCODER_V1','status':'LOCKED_BEFORE_PROBES_OR_FITS','parent_actual_remote_head':parent,'primary_cells':B_CELLS+L_CELLS+F_CELLS,'supplementary_controls':EXTRA,'tasks':tasks,'extra_p2_tasks':extra,'extra_task_generation':'SHA256(3407|sorted domains|taskname), distinct outer+inner; exclude original pairs','seeds':[2024,42,3407],'optimizer':{'lr':.0003,'weight_decay':.0001,'batch':32,'epochs':40,'patience':10,'clip':1},'gates':{'baseline_pp':.05,'control_pp':.03,'positive_tasks':3,'worst_pp':-.15},'budget_gpu_hours':48,'query_positions_sha256':hashlib.sha256(n7.build_base(torch.device('cpu')).query_positions.numpy().tobytes()).hexdigest(),'parameter_counts_total':counts,'necessary_controls':NECESSARY,'priority':['B0_EXACT_SADT','B1_SOH_ONLY_SAME_BACKBONE','B2_SHARED_FIXED_CYCLE_SHUFFLE','B3_PER_BATTERY_CYCLE_SHUFFLE','L0_PATCH_STATIC','L1_PATCH_K1','L2_PATCH_TEMP_CONV5','L3_PATCH_DILATED_TCN','L6_TCN_SHUFFLED_CYCLES','L7_TCN_BROKEN_PATCH_ALIGNMENT','L8_TCN_NO_PATCH_ID','L9_TCN_EARLY_PATCH_MEAN','F0_GLOBAL_NULL_BRANCH','F1_DUAL_TCN_LATE','F3_GLOBAL_CAPACITY_MATCHED','F9_DUAL_WRONG_BATTERY_RAW','F10_DUAL_LOCAL_NULL_CONTROL','F11_DUAL_SOH_ONLY','F12_DUAL_CYCLE_SHUFFLE'],'code_sha256':{p:sha(ROOT/p) for p in code},'physical_alignment':'BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE','inactive_base_modules':'legacy query_attention/time_embedding/absolute_head/semantic_heads retained to preserve base initialization; not counted as active','capacity_policy':'total and active matched comparisons +-5%; F2/F8 require valid static equal-capacity control else no promotion','local':{'patch_size':20,'width':64,'readout_hidden':320,'tcn_kernel':5,'tcn_dilations':[1,2,4],'receptive_field':29,'patch_readout':'nonlinear per-patch then mean: no hidden flatten slot identity','L0':'static per-cycle feedforward, no temporal neighbor mixing','L1':'three pointwise residual maps using summed k5 coefficients; no temporal neighbor mixing'},'fusion':'before shared 4-layer history Transformer: additive cycle tokens; F8 cross attention to local patch tokens','checkpoint_cache':'.cache/n35_states','claim_scope':'SOURCE_INTERNAL_DEVELOPMENT_ONLY','environment':{'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    lock['priority'].insert(12,'L3C_LOCAL_CAPACITY_MATCHED')
    lock['supplementary_rationale']='L3C adds active global-size capacity to local-only, avoiding a >5% local-only versus dual mismatch; F3 hidden315 matches local branch80,896 active parameters.'
    lock['p3_cells']=['B0_EXACT_SADT','L3_PATCH_DILATED_TCN','F1_DUAL_TCN_LATE','F10_DUAL_LOCAL_NULL_CONTROL','F11_DUAL_SOH_ONLY']
    lock['p3_random_control']='same architecture, same inputs, random seed3407 untrained weights; plus feature-permuted controls'
    lock['pretraining']='NONE';lock['resume']='epoch checkpoint with optimizer/scaler/all RNGs; never repeat interrupted inner assessment'
    lock['donor_policy']='same dataset and source split, cyclic sorted-battery derangement; entire F9 cell blocked if any split contains singleton'
    lock['source_dependencies_sha256']={p:sha(ROOT/p) for p in ['scripts/run_n1_candidate_screen.py','scripts/run_n1a_input_attribution.py','scripts/run_n6_factorized_decoder.py','scripts/run_n7_pretraining_audit.py','scripts/run_n14_source_holdout_coordinates.py','scripts/run_n32_local_cycle_attribution.py','src/models/n1_history_query/model.py']}
    lock['corpus_sha256']={t['outer_fold']:sha(ROOT/'cache/fold_corpora'/f"{t['outer_fold']}.npz") for t in tasks}
    jwrite(LOCKPATH,lock)
    jwrite(OUT/'STATUS.json',{'status':'REGISTERED','primary_slots':104,'supplementary_slots':len(EXTRA)*4})
    print(json.dumps({'lock':sha(LOCKPATH),'parameters':counts,'extra_tasks':extra},indent=2))
if __name__=='__main__':main()
