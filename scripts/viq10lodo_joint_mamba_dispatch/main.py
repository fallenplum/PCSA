import os
import subprocess
import time
from . import registry
from scripts.viq10lodo_factorial_extension import common as factor
from scripts.viq10lodo_official_mamba import common as official

ROOT = factor.ROOT
STAGE = 'viq_only_10lodo_official_mamba_factorial_comparison_v1'
PRIVATE = ROOT / '.cache' / STAGE
PUBLIC = ROOT / 'results' / STAGE
REPORT = ROOT / 'report' / STAGE
CONFIG = ROOT / 'configs' / STAGE

def main():
    with factor.process_lock(PRIVATE / 'PROCESS_LOCK'):
        lock_path = REPORT / 'EVALUATION_LOCK.json'
        if not lock_path.exists():
            files = {path.relative_to(ROOT).as_posix(): factor.sha(path)
                     for path in (ROOT / 'scripts/viq10lodo_joint_mamba_dispatch').glob('*.py')}
            factor.write(lock_path, dict(status='FROZEN_BEFORE_NEW_TARGET_EVALUATION',
                         code_sha256=files, statistics_sha256=factor.sha(CONFIG / 'STATISTICS.json'),
                         new_fits=216, main_units=420, factor_units=240, unix=time.time()))
        lock = factor.read(lock_path)
        for relative, digest in lock['code_sha256'].items():
            assert factor.sha(ROOT / relative) == digest
        assert factor.sha(CONFIG / 'STATISTICS.json') == lock['statistics_sha256']
        while not all((context.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json').exists() for context in (factor, official)):
            factor.write(PRIVATE / 'STATE.json', dict(status='WAITING_ALL216_SOURCE_FITS_AND_BOTH_SEALS',
                         target_scored=False, unix=time.time()))
            time.sleep(30)
        factor.verify_source_seal()
        official.verify_source_seal()
        factor.write(PUBLIC / 'GLOBAL_SOURCE_SELECTIONS_SEALED.json', dict(new_fits=216,
                     factor_source_seal_sha256=factor.sha(factor.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                     official_source_seal_sha256=official.sha(official.PUBLIC / 'SOURCE_SELECTIONS_SEALED.json'),
                     target_used_for_new_checkpoint_selection=False, unix=time.time()))
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
        devices = [tuple(map(int, line.split(','))) for line in rows.strip().splitlines()]
        chosen = max((row for row in devices if row[0] not in (3, 7)), key=lambda row: row[1])
        assert chosen[1] >= 12000, 'EVALUATION_GPU_MEMORY_UNAVAILABLE'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(chosen[0])
        from .factorial_evaluate import eval_one as factor_evaluate
        from .flow_evaluate import eval_one as flow_evaluate
        from .native_evaluate import eval_one as native_evaluate
        for context in (factor, official):
            for unit in context.units():
                evaluate = factor_evaluate if context is factor else flow_evaluate if unit['arm'] == 'Mamba3-Flow' else native_evaluate
                print('UNIFIED_EVALUATE', unit['name'], flush=True)
                evaluate(unit)
                factor.write(PRIVATE / 'STATE.json', dict(status='UNIFIED_TARGET_EVALUATION',
                             last_unit=unit['name'], unix=time.time()))
        from .report import generate
        generate()
        factor.write(PRIVATE / 'STATE.json', dict(status='ALL216_NEW_AND204_REUSED_UNITS_REPORTED',
                     main_units=420, new_fits=216, unix=time.time()))

if __name__ == '__main__':
    main()
