"""Finite study entrypoint; publication has a separate text-only watcher."""
import argparse
from scripts.mamba_flow_fair_confirmation import driver,publication


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--publish-watch',action='store_true')
    parser.add_argument('--publish-name')
    args=parser.parse_args()
    if args.publish_watch:
        publication.watch()
    elif args.publish_name:
        publication.publish(args.publish_name)
    elif args.prepare_only:
        driver.settings()
        driver.prepare()
    else:
        result=driver.run_all()
        print('FINITE_FAIR_STUDY_RETURNED',result['status'],flush=True)


if __name__=='__main__':
    main()
