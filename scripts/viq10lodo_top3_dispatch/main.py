import os,time,json,subprocess,hashlib
from pathlib import Path
from scripts.viq10lodo_top3_native import common as n
from scripts.viq10lodo_top3_ablation import common as a
ROOT=n.ROOT
PRIVATE=ROOT/'.cache/viq_only_10lodo_top3_comparison_v1'
PUBLIC=ROOT/'results/viq_only_10lodo_top3_comparison_v1'
REPORT=ROOT/'report/viq_only_10lodo_top3_comparison_v1'
def main():
    with n.process_lock(PRIVATE/'PROCESS_LOCK'):
        lock=REPORT/'EVALUATION_LOCK.json'
        if not lock.exists():
            code={p.relative_to(ROOT).as_posix():n.sha(p) for p in (ROOT/'scripts/viq10lodo_top3_dispatch').glob('*.py')}
            n.write(lock,dict(status='FROZEN_BEFORE_NEW_TARGET_ACCESS',code_sha256=code,seeds=[31415,2024,1234],source_gate='both_source_seals_required',new_fits=92,main_units=180,posthoc_target_selected_seeds=True,unix=time.time()))
        for rel,h in n.read(lock)['code_sha256'].items():assert n.sha(ROOT/rel)==h
        while not all((c.PUBLIC/'SOURCE_SELECTIONS_SEALED.json').exists() for c in (n,a)):
            n.write(PRIVATE/'STATE.json',dict(status='WAITING_ALL_92_SOURCE_FITS_AND_BOTH_SEALS',target_scored=False,unix=time.time()))
            time.sleep(30)
        n.verify_source_seal();a.verify_source_seal()
        n.write(PUBLIC/'GLOBAL_SOURCE_SELECTIONS_SEALED.json',dict(native_seal_sha256=n.sha(n.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),ablation_seal_sha256=a.sha(a.PUBLIC/'SOURCE_SELECTIONS_SEALED.json'),new_fits=92,selected_seeds=[31415,2024,1234],target_used_for_new_checkpoint_selection=False,unix=time.time()))
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        choices=[tuple(map(int,x.split(','))) for x in rows.strip().splitlines()]
        device=max((x for x in choices if x[0] not in (3,7)),key=lambda x:x[1]);assert device[1]>=23000,'EVALUATION_GPU_MEMORY_UNAVAILABLE'
        os.environ['CUDA_VISIBLE_DEVICES']=str(device[0])
        from .native_evaluate import eval_one as native_eval
        from .ablation_evaluate import eval_one as ablation_eval
        for c,evaluate in ((n,native_eval),(a,ablation_eval)):
            for u in c.units():
                print('EVALUATE',u['name'],flush=True);evaluate(u)
                n.write(PRIVATE/'STATE.json',dict(status='UNIFIED_TARGET_EVALUATION',last_unit=u['name'],unix=time.time()))
        from .report import generate
        generate()
        n.write(PRIVATE/'STATE.json',dict(status='ALL_92_NEW_EVALUATIONS_AND_88_REUSED_UNITS_REPORTED',new_evaluations=92,main_units=180,unix=time.time()))
if __name__=='__main__':main()
