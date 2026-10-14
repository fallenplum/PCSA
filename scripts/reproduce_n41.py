"""Independently retrain a frozen N41 cell in a separate output tree.

Existing evidence is immutable. This entrypoint does not require distributed
checkpoint weights and never replaces the N41 matrix or parent results.
"""
import argparse
from n41_common import *
import run_n40 as engine


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cells',nargs='+',choices=list(LABELS),default=list(LABELS))
    parser.add_argument('--task-indices',nargs='+',type=int,default=list(range(6)))
    parser.add_argument('--seeds',nargs='+',type=int,choices=[42,2024,3407],default=[42,2024,3407])
    parser.add_argument('--output-dir',default='results/n41_reproduction')
    args=parser.parse_args()
    lock=json.loads(LOCK.read_text())
    for name,digest in lock['source_code_sha256'].items():
        assert sha(ROOT/name)==digest,('SOURCE_CHANGED',name)
    for fold in lock['fold_arrays']:
        assert sha(ROOT/'cache/fold_corpora'/f"{fold['outer']}.npz")==fold['sha256']
    output=(ROOT/args.output_dir).resolve()
    relative=output.relative_to(ROOT.resolve()).as_posix()
    assert relative.startswith('results/n41_reproduction'), 'USE_SEPARATE_REPRODUCTION_OUTPUT'
    assert all(0<=i<6 for i in args.task_indices)
    torch.set_num_threads(4)
    engine.OUT=output;engine.LOCK=LOCK
    engine.build=build;engine.decoder_diagnostics=diagnostics
    device=torch.device('cuda');assert torch.cuda.is_available()
    rows=[]
    for i in args.task_indices:
        for s in args.seeds:
            for c in args.cells:
                row=engine.fit(lock['tasks'][i],c,s,device,'independent_reproduction',lock)
                rows.append(dict(row,task_index=i))
                cwrite(output/'REPRODUCTION_RESULTS.csv',rows)
    jwrite(output/'REPRODUCTION_STATUS.json',{'status':'COMPLETE','entries':len(rows),
           'reference_evidence_modified':False,'outer_test_assessments':0,'lock_sha256':sha(LOCK)})


if __name__=='__main__':
    main()
