import argparse
import traceback
from . import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('source', 'target'), required=True)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    unit = next(row for row in c.units() if row['name'] == args.name)
    try:
        if args.phase == 'source':
            from .train import fit
            fit(unit)
            from .evaluate import replay_source
            replay_source(unit)
        else:
            from .evaluate import evaluate_target
            evaluate_target(unit)
    except Exception as error:
        c.write(c.PUBLIC / 'failures' / (args.phase + '_' + unit['name'] + '.json'),
                dict(unit=unit, phase=args.phase, exception=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
