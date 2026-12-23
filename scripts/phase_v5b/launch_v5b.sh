#!/usr/bin/env bash
# Run inside a new private directory containing the V5b scripts and the supplied attribution helper.
set -euo pipefail
umask 077
export V5_DATA="${V5_DATA:-/data1/chen_home/phase6_ce_mamba}"
export V5_OUT="${V5_OUT:-$PWD}"
export PYTHONPATH="$V5_DATA:$V5_OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$V5_OUT" TRITON_CACHE_DIR="$V5_OUT/triton"
PY="${PY:-/data1/chen_home/envs/qemamba/bin/python}"
cd "$V5_OUT"
"$PY" ElectroSSM_V5b_跨度归因.py --self-test
if [[ ! -f prepared.json ]]; then
    "$PY" -u prepare_oof.py
fi
if [[ ! -f preflight.json ]]; then
    CUDA_VISIBLE_DEVICES="${1:?GPU index required}" "$PY" -u train_oof.py check
fi
"$PY" test_analysis.py
exec "$PY" -u supervise.py "$@"
