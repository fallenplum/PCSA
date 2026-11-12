import argparse
from . import common as c
from .train import fit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    arguments = parser.parse_args()
    unit = next(unit for unit in c.units() if unit['name'] == arguments.name)
    print('FORMAL_SOURCE_TRAIN_START', unit, flush=True)
    fit(unit)

if __name__ == '__main__':
    main()
