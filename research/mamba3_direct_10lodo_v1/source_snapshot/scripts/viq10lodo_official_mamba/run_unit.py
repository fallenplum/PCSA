import argparse
import time
from . import common as c

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    arguments = parser.parse_args()
    unit = next(unit for unit in c.units() if unit['name'] == arguments.name)
    print('FORMAL_SOURCE_TRAIN_START', unit, flush=True)
    if unit['arm'] == 'Mamba3-Flow':
        from .train_flow import fit
        fit(unit)
    else:
        from .train_native import fit
        def progress(current, row):
            c.write(c.PUBLIC / 'progress' / (current['name'] + '.json'),
                    dict(epoch=row['epoch'], update=row['update'], best_epoch=row['best_epoch'],
                         target_scored=False, unix=time.time()))
        fit(unit, on_epoch=progress)

if __name__ == '__main__':
    main()
