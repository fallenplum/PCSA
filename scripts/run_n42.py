"""Locked N42 forecast matrix, reusing the unchanged N40 fit/evaluation engine."""
import argparse, time, traceback
import n42_common as c
import run_n40 as engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['screen','confirmation'], default='screen')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    lock = c.json.loads(c.LOCK.read_text())
    for p,h in lock['source_code_sha256'].items():
        assert c.sha(c.ROOT/p)==h, ('SOURCE_CHANGED',p)
    assert c.sha(c.FEATURES)==lock['features']['sha256']
    reuse = {(e['task'],e['cell'],e['seed']):e for e in lock['reuse']}
    for e in reuse.values():
        p=c.ROOT/e['manifest'];assert c.sha(p)==e['sha256']
    if args.preflight:
        print(c.json.dumps({'status':'PASS','locked_code_files':len(lock['source_code_sha256']),
                           'reuse':len(reuse),'features_sha256':c.sha(c.FEATURES)}));return
    if args.stage=='confirmation':
        gate=c.json.loads((c.OUT/'SCREEN_GATE.json').read_text())
        assert gate['pass'] and gate['lock_sha256']==c.sha(c.LOCK), 'SCREEN_GATE_FAILED'
    assert c.torch.cuda.is_available();c.torch.set_num_threads(4)
    engine.OUT,engine.LOCK=c.OUT,c.LOCK
    engine.build,engine.get_data,engine.decoder_diagnostics=c.build,c.get_data,c.diagnostics
    tasks=lock['tasks'][:4] if args.stage=='screen' else lock['tasks']
    seeds=[2024] if args.stage=='screen' else lock['seeds']
    matrix=[];start=time.time()
    for task_i,task in enumerate(tasks):
        for seed in seeds:
            for cell in c.LABELS:
                key=(c.taskname(task),cell,seed)
                if key in reuse:
                    e=reuse[key];path=c.ROOT/e['manifest']
                    m=c.json.loads(path.read_text());assert m['status']=='COMPLETE'
                    for f,h in m['artifact_sha256'].items():assert c.sha(path.parent/f)==h
                    row=dict(m['summary_row'],cell=cell,result_reused=True,manifest=e['manifest'])
                else:
                    # Screen states are reused when confirmation is authorized by the gate.
                    stage='screen' if task_i<4 and seed==2024 else args.stage
                    c.CURRENT['cell']=cell
                    row=engine.fit(task,cell,seed,c.torch.device('cuda'),stage,lock)
                    run=c.OUT/stage/cell/c.taskname(task)/f'seed{seed}'
                    row=dict(row,result_reused=False,manifest=(run/'manifest.json').relative_to(c.ROOT).as_posix())
                row.update(task_index=task_i,cell_label=c.LABELS[cell])
                matrix.append(row);c.cwrite(c.OUT/f'{args.stage.upper()}_MATRIX.csv',matrix)
                c.jwrite(c.OUT/'RUN_STATUS.json',{'status':'RUNNING','stage':args.stage,'entries':len(matrix),
                    'planned_entries':len(tasks)*len(seeds)*8,'latest':key,'elapsed_seconds':time.time()-start,
                    'lock_sha256':c.sha(c.LOCK)})
                print(c.json.dumps({'entries':len(matrix),'task':key[0],'cell':cell,'seed':seed,
                    'mape':row['inner_holdout_mape_percent'],'reused':row['result_reused']}),flush=True)
    c.jwrite(c.OUT/'RUN_STATUS.json',{'status':'COMPLETE','stage':args.stage,'entries':len(matrix),
        'elapsed_seconds':time.time()-start,'lock_sha256':c.sha(c.LOCK)})


if __name__=='__main__':
    main()
