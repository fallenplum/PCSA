# N3 Decision

**Final status: `N3_MIXED_OR_INCONCLUSIVE`**

H0 is the best runnable development baseline and remains operationally retained. H2 fails Gate MS (mean gain −0.097442 pp; 1/4 positive folds). H1 is not run because the required Mamba2 dependency could not be installed in the available CUDA environment, so the Transformer-versus-Mamba comparison is incomplete. No multi-seed or formal outer-test result is claimed.

Next action: repair the CUDA/Mamba2 dependency, rerun only the locked H1 cells, then decide whether the final status can be narrowed. Do not promote H2 from this screen.
