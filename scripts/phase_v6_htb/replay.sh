#!/usr/bin/env bash
# Reproduce stage 0 in a new directory. Never start training.
set -euo pipefail
umask 077
repo="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo"
export B="${B:-/data1/chen_home/phase6_v5b_3abf27c}"
export C="${C:-/data1/chen_home/phase6_v5c_05e0be5}"
export V5_DATA="${V5_DATA:-/data1/chen_home/phase6_ce_mamba}"
PY="${PY:-/data1/chen_home/envs/qemamba/bin/python}"
export V6="${V6:?set V6 to a fresh absolute output directory}"
[[ "$V6" == /* && ! -e "$V6" ]]
mkdir -m 700 "$V6"
mkdir "$V6/out"
cp scripts/phase_v6_htb/{quick,extract,scores,risk_stats,screen,diagnostics,finalize}.py "$V6/"
cp ElectroSSM_V6_risk.py reports/phase_v6_htb/preregistration.json "$V6/"
export V5_OUT="$V6" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$V6" TRITON_CACHE_DIR="$V6/triton"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" scripts/phase_v5b/verify_results.py
"$PY" scripts/phase_v5c/verify_summary.py
cmp scripts/phase_v5c/frozen.py "$C/frozen.py"
cmp ElectroSSM_V5c_cache_check.py "$C/ElectroSSM_V5c_cache_check.py"
cmp reports/phase_v5b/preflight.json "$B/preflight.json"
export PYTHONPATH="$V6:$C:$B:$V5_DATA"
cd "$V6"
"$PY" ElectroSSM_V6_risk.py --report "$C/reports/phase_v5c" >out/risk_test.txt
for stage in quick extract scores screen diagnostics finalize; do
    "$PY" -u "$stage.py" | tee "$stage.log"
done
