"""CLI for the registered causal-prefix bridge execution queue."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.causal_delta_bridge import common as c
from scripts.causal_delta_bridge.execution import freeze,pipeline

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=c.CONFIG)
    parser.add_argument('--stage',choices=('freeze','pipeline','p1a','p1b'),default='pipeline')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    c.require(args.config.resolve()==c.CONFIG.resolve(),'ONLY_REGISTERED_CONFIG_ALLOWED')
    if args.stage=='freeze':freeze()
    else:pipeline(resume=args.resume,requested_stage=args.stage)

if __name__=='__main__':main()
