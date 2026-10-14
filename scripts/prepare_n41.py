"""Freeze N41 ablations, reuse references and the stop rule before training."""
import csv
import subprocess
from n41_common import *


def main():
    if LOCK.exists():
        raise RuntimeError('LOCK_ALREADY_EXISTS_DO_NOT_OVERWRITE')
    old_path = ROOT / 'configs/N40_E3_CONFIRMATION_LOCK.json'
    old = json.loads(old_path.read_text(encoding='utf-8-sig'))
    with (ROOT / 'results/n40_confirmation/DOMAIN_SEED_RESULTS.csv').open(encoding='utf-8-sig', newline='') as f:
        previous = list(csv.DictReader(f))
    reuse = []
    mapping = {'SADT':'A0','N40_E3':'A1','N39_D3R':'A2','N39_D1R':'A3'}
    for row in previous:
        path = ROOT / row['manifest_path']
        assert sha(path) == row['manifest_sha256']
        reuse.append({'task':row['task'],'seed':int(row['seed']),'cell':mapping[row['cell']],
                      'manifest':row['manifest_path'],'sha256':sha(path)})
    for task in old['tasks'][:4]:
        path = ROOT/'results/n40/screen/E5'/taskname(task)/'seed2024/manifest.json'
        reuse.append({'task':taskname(task),'seed':2024,'cell':'A8',
                      'manifest':path.relative_to(ROOT).as_posix(),'sha256':sha(path)})
    for entry in reuse:
        path = ROOT/entry['manifest']
        m = json.loads(path.read_text(encoding='utf-8-sig'))
        assert m['status'] == 'COMPLETE'
        for name, digest in m['artifact_sha256'].items():
            assert sha(path.parent/name) == digest
    sources = dict(old['source_code_sha256'])
    for name in ['src/models/n41_mechanism.py','scripts/n41_common.py',
                 'scripts/run_n41.py','scripts/prepare_n41.py','scripts/check_n41_architecture.py']:
        sources[name] = sha(ROOT/name)
    result = {**{k:old[k] for k in ['tasks','seeds','training','prediction','source_contracts','fold_arrays']},
              'protocol':'N41_HETEROGENEOUS_REFINEMENT_MECHANISM_V1',
              'parent_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'parent_lock_sha256':sha(old_path),'source_code_sha256':sources,
              'cells':LABELS,'reuse':reuse,
              'matrix':{'total':180,'reused':76,'new':104},
              'capacity_tolerance_fraction':.005,
              'capacity_tolerance_scope':'decoder parameters; original E5 is 0.296 percent larger, not reduced',
              'gate':{'primary_controls':['A6','A7','A8'],
                      'gain_definition':'control MAPE minus A1 MAPE; equal task and seed weights',
                      'requirements_each_control':{'mean_gain_pp':'>0','positive_domain_means':'>=4/6',
                                                   'positive_seed_macro_means':'>=2/3',
                                                   'paired_two_way_task_seed_bootstrap_95ci_lower':'>0'},
                      'bootstrap':{'replicates':20000,'rng_seed':41041,
                                   'method':'resample six tasks and three seed indices independently, shared indices across cells'},
                      'if_failed':'core claim insufficient; stop expansion; no outer LODO assessment',
                      'if_passed':'freeze E3 unchanged; proceed to outer LODO and matched baseline comparison'},
              'ablation_details':{
                  'A2_A3':'exact N39 single branch after renormalizing remaining branch weight to1; dual gate modulation absent',
                  'A4':'MHA replaced by equal-parameter tokenwise QKV gated map; FFN/norms retained',
                  'A5':'joint 3-feature predicted coarse preview replaced with three fixed time coordinates; MLP coarse input retained',
                  'A6_A7':'two independent initializations; no duplicate coarse head; same static gates and branch feature modulation',
                  'A8':'exact N40 E5; original four seed2024 reused',
                  'A9':'both weights fixed at .5; signed modulation equals zero; 680 ineffective parameters omitted'},
              'selection_policy':'source-val only; no hyperparameter tuning or favorable domain exclusions',
              'CALCE_limit':'5 inner batteries; descriptive only; retained with equal domain weight'}
    jwrite(LOCK,result)
    print(json.dumps({'lock':str(LOCK),'sha256':sha(LOCK),'matrix':result['matrix']}))


if __name__ == '__main__':
    main()
