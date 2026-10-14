"""Prepare the compact existing prefix package; freeze N42 before forecasting."""
import argparse, csv, shutil, subprocess
import n42_common as c


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-features',type=c.Path)
    args=p.parse_args()
    if args.source_features:
        expected='eb05b98f7bb0dbcb8e37058b70ec885fc14e29347098c57de3fe5273c50fc1f0'
        assert c.sha(args.source_features)==expected, 'INPUT_VERSION_CHANGED'
        c.FEATURES.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(args.source_features,c.FEATURES)
    assert c.FEATURES.exists(), 'Supply --source-features with the existing prefix package'
    if c.LOCK.exists():
        raise RuntimeError('LOCK_ALREADY_EXISTS; preserve existing lock')
    parent_path=c.ROOT/'configs/N41_MECHANISM_LOCK.json'
    parent=c.json.loads(parent_path.read_text())
    with (c.ROOT/'results/n41/MATRIX.csv').open(encoding='utf-8-sig',newline='') as f:
        matrix=list(csv.DictReader(f))
    reuse=[]
    for row in matrix:
        if row['cell'] in ('A0','A8'):
            path=c.ROOT/row['manifest']
            reuse.append({'task':c.taskname(parent['tasks'][int(row['task_index'])]),
                'cell':{'A0':'B0','A8':'B1'}[row['cell']],'seed':int(row['seed']),
                'manifest':row['manifest'],'sha256':c.sha(path)})
    sources=dict(parent['source_code_sha256'])
    for path in ['scripts/n42_common.py','scripts/run_n42.py','scripts/prepare_n42.py',
                 'src/models/n42_crdf.py','scripts/extract_li_prefix_operating_features.py']:
        sources[path]=c.sha(c.ROOT/path)
    lock={'experiment':'N42 CRDF','parent_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=c.ROOT,text=True).strip(),
        'parent_lock_sha256':c.sha(parent_path),'tasks':parent['tasks'],'seeds':[42,2024,3407],
        'training':parent['training'],'prediction':parent['prediction'],
        'source_contracts':parent['source_contracts'],'fold_arrays':parent['fold_arrays'],
        'source_code_sha256':sources,'reuse':reuse,
        'features':{'path':c.FEATURES.relative_to(c.ROOT).as_posix(),'sha256':c.sha(c.FEATURES),
            'source':'existing li_prefix_operating_features, first100 raw cycles only',
            'numeric_channels':['mean_abs_C_rate','p95_abs_C_rate','duration_seconds',
                'temperature_mean_C','temperature_std_C','temperature_available'],
            'excluded':['dataset_id','filename-derived protocol/material','future cycles','future SOH','EOL'],
            'normalization':'source-train prefix moments only; missing temperature -> source mean'},
        'reference_training':{'window_reference':[1,5],'window_fit_targets':[6,10],
            'epochs':12,'selection':'none; fixed final epoch','seed':424242,
            'optimizer':'AdamW','lr':.001,'weight_decay':.001,'batch_size':32,
            'loss':'early descriptor MSE','descriptor':'3 V/I/Q channels x15 fixed index bins',
            'rho':'3*source-train std(early cycles6:10 minus cycles1:5 mean), floor std=.02',
            'frozen_during_forecasting':True,'shared_condition_encoder':'B2:B7 same frozen source-pretrained state',
            'current_curve_input_to_reference':False,'health_constancy':'assumption, not guaranteed'},
        'architecture':{'base':'exact N41 A8/N40 E5','input_adapter':{'B2_B6':[106,64,128],'B7':[106,71,128]},
            'zero_start':'adapter final linear weight and bias exactly zero',
            'B3':'ordinary first5 mean subtraction plus same direct conditions as B2',
            'B5':'unconditional reference MLP, same reference parameter count',
            'B6':'within-battery cycle6:100 condition permutation, first5 unchanged; all6 channels together',
            'B7':'ordinary [raw descriptor, early reference, condition embedding] MLP, no transport'},
        'gate':{'screen_tasks':4,'screen_seed':2024,
            'comparators':['B1','B2','B3','B5','B6','B7'],
            'minimum_mean_paired_gain_pp':.03,'minimum_positive_tasks':3,
            'maximum_single_task_harm_pp':.20,
            'rule':'ALL comparator gates must pass; single seed is promotion evidence only',
            'failure_action':'stop; preserve negative results; no six-domain multiseed or outer LODO',
            'confirmation':'only after screen pass, all8cells x6tasks x3seeds with exact reuse'}}
    c.jwrite(c.LOCK,lock)
    print(c.json.dumps({'lock_sha256':c.sha(c.LOCK),'reused_screen':8,'new_screen':24,
                       'source_files':len(sources),'feature_sha256':c.sha(c.FEATURES)}))


if __name__=='__main__':main()
