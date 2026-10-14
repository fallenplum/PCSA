"""New output namespace for exact N40 reruns; preflight runs no forecasting fit."""
import argparse,shutil,time
from n40_common import *
from n40_corrected_diagnostics import corrected_diagnostics
import run_n40 as engine
from run_n40_revision import build as revised_build


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--cache-source',type=Path)
    parser.add_argument('--stage',choices=['screen','revision'],default='screen')
    parser.add_argument('--cells',nargs='+')
    parser.add_argument('--seeds',nargs='+',type=int,default=[2024])
    parser.add_argument('--task-indices',nargs='+',type=int,default=[0,1,2,3])
    args=parser.parse_args()
    lockpath=LOCK if args.stage=='screen' else ROOT/'configs/N40_REVISION_LOCK.json'
    lock=json.loads(lockpath.read_text())
    for path,expected in lock['source_code_sha256'].items():assert sha(ROOT/path)==expected,('SOURCE_CHANGED',path)
    caches=[]
    for fold in lock['fold_arrays']:
        dest=ROOT/'cache/fold_corpora'/f"{fold['outer']}.npz"
        if not dest.exists():
            source=(args.cache_source/f"{fold['outer']}.npz" if args.cache_source else PARENT/'cache/fold_corpora'/dest.name)
            if not source.exists():raise RuntimeError(f'Missing licensed BatteryLife cache {dest.name}; provide --cache-source DIR. No raw data is bundled in Git.')
            assert sha(source)==fold['sha256']
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        assert sha(dest)==fold['sha256']
        caches.append({'outer':fold['outer'],'sha256':sha(dest)})
    tag=time.strftime('%Y%m%d_%H%M%S')
    out=ROOT/'results/n40_reproduction'/tag
    out.mkdir(parents=True,exist_ok=False)
    receipt={'status':'READY','stage':args.stage,'lock_sha256':sha(lockpath),
        'checked_source_files':len(lock['source_code_sha256']),'caches':caches,
        'forecasting_fits_executed':0,'preflight_is_not_a_reproduction_result':True,
        'corrected_routing_diagnostics_sha256':sha(ROOT/'scripts/n40_corrected_diagnostics.py')}
    jwrite(out/'PREFLIGHT.json',receipt)
    if args.preflight:
        print(json.dumps(receipt));return
    cells=args.cells or lock['cells']
    assert set(cells).issubset(lock['cells'])
    engine.LOCK=lockpath;engine.OUT=out
    engine.build=build if args.stage=='screen' else revised_build
    engine.decoder_diagnostics=corrected_diagnostics
    engine_stage='reproduce_'+args.stage+'_'+tag
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    reproduced=[]
    tasks=lock['tasks']+lock['extra_source_internal_tasks']
    for i in args.task_indices:
        for seed in args.seeds:
            for cell in cells:
                row=engine.fit(tasks[i],cell,seed,torch.device('cuda'),engine_stage,lock)
                original=OUT/args.stage/cell/taskname(tasks[i])/f'seed{seed}/manifest.json'
                match={}
                if original.exists():
                    reference=json.loads(original.read_text())['summary_row']
                    match={'mape_difference_pp':row['inner_holdout_mape_percent']-reference['inner_holdout_mape_percent'],
                        'selected_state_exact_match':row['selected_state_hash']==reference['selected_state_hash']}
                reproduced.append({**row,**match})
                cwrite(out/'ACTUAL_REPRODUCTION_FITS.csv',reproduced)
    jwrite(out/'DONE.json',{'status':'COMPLETE','forecasting_fits_executed':len(reproduced),
        'original_artifacts_modified':False,'lock_sha256':sha(lockpath)})
    print(json.dumps({'status':'COMPLETE','actual_fits':len(reproduced),'output':str(out)}))


if __name__=='__main__':main()
