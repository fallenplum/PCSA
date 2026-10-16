# Run from the isolated repository root. Original dataset and worktrees are read-only inputs.
$ErrorActionPreference = 'Stop'
$stage = 'research/life_stage1_20261016'
$py = 'D:/Anaconda/envs/tslib/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'

# Expensive audit was completed once. Reuse its artifacts unless deliberately reproducing from scratch.
# & $py -u "$stage/audit.py" --code D:/develop/patchtst/BatteryLife --data D:/develop/patchtst/BatteryLife/dataset
# & $py -u "$stage/finalize_audit.py"

# These are the original exact runner invocations. Do not overwrite completed result files.
# Initial result matches ca0f5f365f3e5ebe829dff041d6ea22ab819149f code.
# Current compatibility flag restores its uncentered log target and max_iter=200.
# & $py -u "$stage/baselines.py" --legacy-mlp-target
# & $py -u "$stage/baselines.py" --mlp-repair-only
# & $py -u "$stage/neural_smoke.py"

# Prefix tests, retaining the original unit_tests.log:
& $py -m unittest discover -s $stage -p test_prefix.py -v
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Dependency build/install commands are retained in prepare_dependencies.py and dependency_resolution.json.
# Additional target-only official PyPI installs:
# & $py -m pip --isolated install --no-deps --target "$stage/local_private/isolated_deps" --index-url https://pypi.org/simple addict==2.4.0 fire==0.7.1
# & $py -m pip --isolated install --no-deps --target "$stage/local_private/isolated_deps" --index-url https://pypi.org/simple numba==0.60.0 llvmlite==0.43.0 termcolor==3.1.0
# & $py -u "$stage/followup_checks.py"
