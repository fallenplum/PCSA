"""Seal literature-derived hypotheses and controls before any N44 fitting."""
import csv,subprocess,time
import n44_common as c

def main():
    assert not c.LOCK.exists(),'LOCK_ALREADY_EXISTS'
    parent_path=c.ROOT/'configs/N41_MECHANISM_LOCK.json';parent=c.json.loads(parent_path.read_text())
    check=c.json.loads((c.OUT/'STRUCTURE_CHECK.json').read_text());assert check['status']=='PASS'
    with (c.ROOT/'results/n41/MATRIX.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    reuse=[]
    for row in rows:
        if row['cell'] in ('A0','A8'):
            path=c.ROOT/row['manifest']
            reuse.append({'task':c.taskname(parent['tasks'][int(row['task_index'])]),
                'cell':{'A0':'C0','A8':'C1'}[row['cell']],'seed':int(row['seed']),
                'manifest':row['manifest'],'sha256':c.sha(path)})
    sources=dict(parent['source_code_sha256'])
    for path in ['src/models/n44_state_differential.py','scripts/n44_common.py','scripts/run_n44.py',
                 'scripts/prepare_n44.py','scripts/check_n44_structure.py']:
        sources[path]=c.sha(c.ROOT/path)
    lock={'experiment':'N44 Literature-guided state-matched differential history screening',
        'created_unix':time.time(),'parent_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip(),
        'parent_lock_sha256':c.sha(parent_path),'tasks':parent['tasks'],'seeds':[42,2024,3407],
        'training':parent['training'],'prediction':parent['prediction'],'source_contracts':parent['source_contracts'],
        'fold_arrays':parent['fold_arrays'],'source_code_sha256':sources,'reuse':reuse,'cells':c.LABELS,
        'architecture':{'preserved':'RAW+SOH cycle encoder, four history FFNs/norms/attention paths, direct128 head, SOH100 anchor',
            'added_per_layer':'reference Q/K128 projections and bias-free zero-init128 output projection',
            'maps':{'C2':'.5(A+B)','C3':'A-.5B','C4':'A-B','C5':'A-B_state','C6':'A-B_permuted_state'},
            'state_reference':'content logits minus (real_soh_i-real_soh_j)^2/(2*.01^2)',
            'state_permutation':'fixed random bijection of observed100states, seed44044; only reference prior changed',
            'normalization':'physical_std from source-train; SOH differences multiply by.2; offset cancels',
            'initial_forecast':'exact baseline, verified on real source-train inputs for all three seeds',
            'not_claimed':['identified laboratory noise','physical degradation decomposition','new general attention function class','full DIFF/DITING replication']},
        'storage':'no neural checkpoint or optimizer files; selected state hashes and metrics retained',
        'gate':{'screen_seed':2024,'screen_tasks':4,'candidate':'C5','comparators':['C0','C1','C2','C4','C6'],
            'minimum_mean_paired_gain_pp':.03,'minimum_positive_tasks':3,'maximum_single_task_harm_pp':.20,
            'promotion':'every comparator passes; then six tasks xthree seeds for all cells',
            'failure':'stop state-matched mechanism; preserve all negative findings',
            'confirmation':'mean gain>=.03pp;>=4/6 positive domains;>=2/3 positive seed macros; no domain harm>.20pp; paired task/seed bootstrap descriptive only'},
        'literature_protocol_sha256':c.sha(c.ROOT/'report/n44/DESIGN_AND_LITERATURE.md')}
    c.jwrite(c.LOCK,lock)
    print(c.json.dumps({'lock_sha256':c.sha(c.LOCK),'screen_reused':8,'screen_new':20,'baseline_reproduction_fits':1}))

if __name__=='__main__':main()
