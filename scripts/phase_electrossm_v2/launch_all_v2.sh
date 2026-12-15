#!/usr/bin/env bash
# ElectroSSM v2: One-command launch & resume script (RTX A6000 multi-GPU server)
# Usage:
#   bash scripts/phase_electrossm_v2/launch_all_v2.sh
# Safe to re-run at any time: uses --skip-existing and --resume to recover from the last valid checkpoint.
set -euo pipefail

PY="${PY:-/data1/chen_home/envs/qemamba/bin/python}"
ROOT="${ROOT:-/data1/chen_home/phase6_ce_mamba}"
cd "$ROOT"

LOGDIR="runs/phase_electrossm_v2/logs"
mkdir -p "$LOGDIR" "reports/phase_electrossm_v2"

echo "=== [1/4] Pre-Training Hard Verification Gates (Section 6) ==="
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/phase_electrossm_v2/run_electrossm_v2.py \
  --mode precheck --device cuda:0 --expected-gpu "RTX A6000"

run_wave() {
  local pids=()
  local names=()
  while [ "$#" -ge 3 ]; do
    local gpu="$1"; local var="$2"; local sd="$3"
    shift 3
    echo "  [LAUNCH] GPU=${gpu} ${var} seed=${sd}"
    CUDA_VISIBLE_DEVICES="${gpu}" "$PY" scripts/phase_electrossm_v2/run_electrossm_v2.py \
      --mode train --variant "${var}" --only-seed "${sd}" \
      --skip-existing --resume --device cuda:0 --expected-gpu "RTX A6000" \
      > "${LOGDIR}/${var}_s${sd}.log" 2>&1 &
    pids+=("$!")
    names+=("${var}_s${sd}")
  done
  local fail=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "  [ERROR] ${names[$i]} failed! Check ${LOGDIR}/${names[$i]}.log"
      fail=1
    else
      echo "  [OK] ${names[$i]} finished."
    fi
  done
  if [ "$fail" -ne 0 ]; then
    exit 1
  fi
}

echo "=== [2/4] Phase 1 Training: Seeds {42, 2024} x {B1..B5} (10 runs) ==="
run_wave \
  0 B1 42  1 B2 42  2 B3 42  3 B4 42 \
  4 B5 42  5 B1 2024  6 B2 2024  7 B3 2024
run_wave \
  0 B4 2024  1 B5 2024

echo "=== [3/4] Phase 2 Training: Seeds {7, 123, 3407} x {B1..B5} (15 runs) ==="
run_wave \
  0 B1 7  1 B2 7  2 B3 7  3 B4 7 \
  4 B5 7  5 B1 123  6 B2 123  7 B3 123
run_wave \
  0 B4 123  1 B5 123  2 B1 3407  3 B2 3407 \
  4 B3 3407  5 B4 3407  6 B5 3407

echo "=== [4/4] Full 5-Seed Evaluation, Shared-Index Bootstrap & Section 8 Diagnostics ==="
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/phase_electrossm_v2/eval_and_diagnose_v2.py \
  --device cuda:0 --expected-gpu "RTX A6000"

echo "=== ELECTROSSM V2 COMPLETE ==="
