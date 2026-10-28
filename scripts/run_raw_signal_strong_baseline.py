"""Execute the frozen 16-grid/8-MLP experiment through its final report."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.raw_signal_strong_baseline import common as c
from scripts.raw_signal_strong_baseline.driver import prepare,run_all
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','all']);p.add_argument('--config',default='configs/RAW_SIGNAL_STRONG_BASELINE_V1.json');a=p.parse_args()
    c.require((c.ROOT/a.config).resolve()==c.CONFIG.resolve(),'FIXED_EXPERIMENT_CONFIG_REQUIRED')
    if a.stage=='prepare':print('FROZEN',len(prepare()['units']),'MLP,16Ridge')
    else:run_all()
