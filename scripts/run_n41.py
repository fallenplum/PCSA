"""Run the locked six-task/three-seed decoder ablations, with exact reuse."""
import argparse
import time
import n41_common as common
import run_n40 as engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cells',nargs='+',choices=list(common.LABELS),default=list(common.LABELS))
    parser.add_argument('--task-indices',nargs='+',type=int,default=list(range(6)))
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    lock = common.json.loads(common.LOCK.read_text(encoding='utf-8-sig'))
    for path, expected in lock['source_code_sha256'].items():
        assert common.sha(common.ROOT/path) == expected, ('SOURCE_CHANGED',path)
    for fold in lock['fold_arrays']:
        path = common.ROOT/'cache/fold_corpora'/f"{fold['outer']}.npz"
        assert common.sha(path) == fold['sha256'], ('CORPUS_CHANGED',path)
    reuse = {(e['task'],e['cell'],e['seed']):e for e in lock['reuse']}
    for entry in reuse.values():
        path = common.ROOT/entry['manifest']
        assert common.sha(path) == entry['sha256']
        m = common.json.loads(path.read_text(encoding='utf-8-sig'))
        for name,digest in m['artifact_sha256'].items():
            assert common.sha(path.parent/name) == digest
    if args.preflight:
        print(common.json.dumps({'status':'PASS','sources':len(lock['source_code_sha256']),
                                 'reuse':len(reuse),'new_fits':lock['matrix']['new']}))
        return
    assert common.torch.cuda.is_available()
    common.torch.set_num_threads(4)
    engine.OUT,engine.LOCK = common.OUT,common.LOCK
    engine.build,engine.decoder_diagnostics = common.build,common.diagnostics
    rows = []
    start = time.time()
    for task_i in args.task_indices:
        task = lock['tasks'][task_i]
        for seed in lock['seeds']:
            for cell in args.cells:
                key = (common.taskname(task),cell,seed)
                if key in reuse:
                    entry = reuse[key]
                    path = common.ROOT/entry['manifest']
                    m = common.json.loads(path.read_text(encoding='utf-8-sig'))
                    row = dict(m['summary_row'])
                    row.update(cell=cell,result_reused=True,manifest=entry['manifest'])
                else:
                    row = engine.fit(task,cell,seed,common.torch.device('cuda'),'mechanism',lock)
                    row = dict(row, result_reused=False,
                               manifest=(common.OUT/'mechanism'/cell/common.taskname(task)/f'seed{seed}/manifest.json').relative_to(common.ROOT).as_posix())
                row.update(task_index=task_i,cell_label=common.LABELS[cell])
                rows.append(row)
                common.cwrite(common.OUT/'MATRIX.csv',rows)
                common.jwrite(common.OUT/'RUN_STATUS.json',{'status':'RUNNING','entries':len(rows),
                              'latest':key,'elapsed_seconds':time.time()-start,'lock_sha256':common.sha(common.LOCK)})
                print(common.json.dumps({'entries':len(rows),'task':key[0],'cell':cell,'seed':seed,
                                         'mape':row['inner_holdout_mape_percent'],'reused':row['result_reused']}),flush=True)
    common.jwrite(common.OUT/'RUN_STATUS.json',{'status':'COMPLETE','entries':len(rows),
                  'elapsed_seconds':time.time()-start,'lock_sha256':common.sha(common.LOCK)})


if __name__ == '__main__':
    main()
