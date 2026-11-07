"""Record the actual Linux environment of each frozen source encoder."""
import argparse
import os
import time

import torch

from . import common as c
from .cache import ensure
from scripts.normalized_clock_flow.runtime_entry import runtime_environment, require_linux_environment, set_math_flags


def run(fold, seed):
    set_math_flags()
    environment, private = runtime_environment()
    require_linux_environment(environment)
    start = time.time()
    for role in ('train', 'val'):
        ensure(fold, seed, role)
    c.write(c.PUBLIC / 'cache_runtime' / f'{fold}_PM16_seed{seed}.json', dict(
        status='COMPLETE', fold=fold, seed=seed, environment=environment,
        unix_start=start, unix_end=time.time(), optimizer_updates=0,
        cache_precision='FP32', base_always_eval=True))
    c.write(c.PRIVATE / 'cache_runtime' / f'{fold}_PM16_seed{seed}.json', dict(
        status='COMPLETE', private_process=private, pid=os.getpid()))
    print('FNC_SOURCE_BASE_CACHE_COMPLETE', fold, seed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold', choices=c.FOLDS, required=True)
    parser.add_argument('--seed', type=int, choices=c.SEEDS, required=True)
    args = parser.parse_args()
    run(args.fold, args.seed)
