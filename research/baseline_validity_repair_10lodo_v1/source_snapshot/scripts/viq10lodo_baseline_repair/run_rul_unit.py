"""RUL-Mamba worker with the user-confirmed common masked-MSE objective.

The independent engine snapshot retains the locked common recovery, optimizer
and selection logic. Its sole objective change removes the native SMAPE branch.
Existing architecture locks continue to refer to their unchanged engine.
"""
import argparse

from . import common as c
from .rul_train_native import fit


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    unit=next(unit for unit in c.units() if unit['name']==args.name)
    if unit['arm']!='RUL-Mamba-VIQ':
        raise ValueError('RUL_WORKER_REQUIRES_RUL_UNIT')
    with c.process_lock(c.PRIVATE/'locks'/(unit['name']+'.lock')):
        result=fit(unit,device=args.device)
    print('UNIT_COMPLETE',unit['name'],result['successful_updates'],flush=True)
