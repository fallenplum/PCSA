# Existing environment only. Outputs belong to this unique round; no old worktree writes.
$ErrorActionPreference = 'Stop'
$py = 'D:/Anaconda/envs/tslib/python.exe'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
# prepare_round.py creates new lock/config files and refuses overwriting them.
# It was executed before tests and fitting; retain the published immutable manifests.
# & $py -B ./prepare_round.py
# Preflight suites were run from their original module directories with -B;
# their complete logs and counts are published alongside PREFLIGHT.json.
& $py -B -m unittest -v test_controls
& $py -B ./fit_features.py
& $py -B ./profile_neural.py
& $py -B ./analyze_controls.py
# write_report.py is a one-time aggregate export; it refuses overwriting outputs.
# & $py -B ./write_report.py
# Completed phases return REUSE_COMPLETED rather than repeat seed/config fits.
# Raw curves, labels/predictions and private caches remain under local_private/.
