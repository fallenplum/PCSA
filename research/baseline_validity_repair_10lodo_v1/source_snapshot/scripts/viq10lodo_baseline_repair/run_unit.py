"""One locked baseline unit with an exclusive per-unit process lock."""
import argparse

from . import common as c
from .train_native import fit


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    unit=next(unit for unit in c.units() if unit['name']==args.name)
    with c.process_lock(c.PRIVATE/'locks'/(unit['name']+'.lock')):
        result=fit(unit,device=args.device)
    print('UNIT_COMPLETE',unit['name'],result['successful_updates'],flush=True)


if __name__=='__main__':
    main()
