"""Entry point for the entire fixed condition-generalization research contract."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.condition_generalization import common as c
from scripts.condition_generalization.driver import run_all,prepare

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','all'])
    parser.add_argument('--config',default='configs/CONDITION_GENERALIZATION_20261028.json')
    args=parser.parse_args()
    c.require((c.ROOT/args.config).resolve()==c.CONFIG.resolve(),'FIXED_STUDY_CONFIG_REQUIRED')
    if args.stage=='prepare':
        lock=prepare();print('FROZEN',len(lock['units']),lock['included_sources'])
    else:run_all()
