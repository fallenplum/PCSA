import argparse
import traceback
from . import common as c
from .train import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    unit = next(row for row in c.units() if row['name'] == args.name)
    try:
        fit(unit)
    except Exception as error:
        c.write(c.PUBLIC / 'failures' / (unit['name'] + '.json'),
                dict(unit=unit, exception=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
