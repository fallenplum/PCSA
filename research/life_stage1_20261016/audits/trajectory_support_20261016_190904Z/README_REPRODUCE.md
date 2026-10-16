# Coverage audit archive and reproduction

This archive contains the completed local target/mask/support audit, not a model experiment. The original REPORT_ZH.md and AUDIT_DONE.json describe the pre-publication local completion state; this later publication adds only documentation and an inventory, without changing the findings or rerunning statistics.

Only audit source, four synthetic reader tests, aggregate tables, completion evidence and conclusions are included. No raw arrays, actual battery identifiers, absolute private paths, private input hash inventory, model states, model predictions or previously rejected private manifests are included or repackaged.

## Environment

The completed audit used Windows, Python3.11.14 and NumPy1.26.4 with one CPU thread. It did not import the research project, torch or model code. The four unittest cases use synthetic in-memory compressed arrays and do not access research data. Existing registered N46 source files and lock metadata are checked as plain files; no runner/model module is imported or executed.

## Reproduction prerequisites

Authorized access is required to the existing N46 workspace and the exact four fold archives referenced in its E02 execution lock. The supplied script checks their identities against the existing lock and refuses mismatched inputs; it does not materialize replacements. Those private inputs are not part of this repository archive, and this is not a self-contained distributable dataset.

Set N46_ROOT to the authorized local N46 workspace and AUDIT_OUTPUT to a new, empty directory outside that workspace. Copy AUDIT_PROTOCOL.json to AUDIT_OUTPUT before the audit. Do not overwrite the completed live audit directory. Install no new dependency into the research environment merely to replay this archive.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
python -B -m unittest -v test_audit_reader.py
python -B audit_support.py --n46-root "$env:N46_ROOT" --out "$env:AUDIT_OUTPUT"
```

H is the one-based position in the processed SOH array; the CSV field physical_cycle retains the historical name. Read COORDINATE_CLARIFICATION.md before interpreting it as a raw hardware cycle number. Mask support is not certification of raw observation or a physical failure event. The two last-trajectory zero-SOH points excluded by the historical evaluation threshold are retained as data, not corrected or rescored.

The reader interprets numeric target/mask rows only for registered exposed source-train/source-validation/inner roles. Archive hashing and ZIP seeking may read or decompress other bytes; it does not claim zero outer bytes pass the OS. No extra dataset, weight or prediction file is opened.

## Outputs

REPORT_ZH.md provides all ten domains and the three risk estimands. fixed_horizon_support.csv gives point support, fixed-grid intersections and complete-interval intersections. coverage_patterns.csv contains domain/count combinations only. endpoint_and_padding_summary.csv and role_exposure_summary.csv contain aggregates only. Existing N46 segmented support is referenced, not rerun. reader_tests.log and TESTS_DONE.json record four passing synthetic tests; audit_run.log and AUDIT_DONE.json record completion.

PUBLICATION_INDEX.json hashes only these public archive files, not private inputs. Local publication receipts retain the actual remote commit/content/parent/tree verification. A separate subsequent lineage trace, if completed, is a distinct local audit and does not alter this archived conclusion.
