# Published wave round: existing completed results

This package archives wave_gain_20261016_171722Z without retraining. The frozen scientific parent is c68da35b947e6ff870fd3efc044aa492e3084367 on research/20261016-life-prefix-audit. REPORT_ZH.md records NO_GO_THIS_CONDITIONAL_GAIN_SCREEN; publication does not change that decision.

The six Python sources, protocol.json and execution/implementation hashes describe the completed K100 experiment. TESTS_DONE.json and input_tests.log document the 11 existing input/OOF tests. RUN_DONE.json and the unit records document all 50 fits (8 full feature fits, 18 OOF fits, 24 neural fits). Both source-specific unit_records files preserve all original 50 unit JSON records with their filenames. CSV files contain all reported role/seed metrics and paired bootstrap summaries. Public screen progress is split into numbered parts; concatenate them in numerical order to recover the original screen_run.log exactly. Detailed epoch losses, individual labels/predictions, physical input arrays and weights remain private.

The reported intervals are exploratory, unadjusted 95% paired-cell bootstrap intervals. They are not multiplicity-adjusted confirmation, and development has already been exposed. The fixed primary comparison remains stats_wave against ExtraTrees and stats_mlp in both sources; the residual diagnostic does not replace it. No ET+statistics residual or capacity-matched residual counterfactual was run, so residual gains cannot be attributed specifically to waveform shape.

The current feature models train only on FIT cells (HUST28/MATR61). The prior pilot refit used FIT+selection (37/81); its ET MAPE 8.861/9.339 is contextual and is not a matched comparison to this round's 11.755/11.318.

Reproduction requires authorized access to the frozen v10 data and private engineered-feature cache whose hashes are declared in protocol.json. Source paths are retained as executed. This package intentionally does not contain those inputs or a complete distributable environment. Historical execution order was prepare_protocol.py, test_wave_inputs.py, cache_waveforms.py, run_screen.py, evaluate_screen.py. Do not rerun completed units in the live round; protocol/result guards preserve the original record. No experiments or tests were rerun during this publication.

PUBLICATION_INDEX.json lists the SHA256 and Git blob SHA1 of every other published file. It is a prepared-content inventory; actual remote commit/readback verification is retained in the local publication receipt.
