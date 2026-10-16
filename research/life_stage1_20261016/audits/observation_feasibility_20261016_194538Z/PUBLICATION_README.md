# Current observation-feasibility audit archive

This package archives the completed audit of ten preselected exposed development records, one per domain. It adds no new sample, read, target, model, test run or measurement. REPORT_ZH.md, AUDIT_DONE.json and README_REPRODUCE.md retain their original local-completion wording; this later publication is authorized separately and does not change their findings.

The audit/helper/selection sources and test_feasibility.py are included. synthetic_tests.log and TESTS_DONE.json record nine passing unittest cases. supplement_metadata.py contains two additional synthetic assertions; METADATA_SUPPLEMENT.json records their completion and the same-identity metadata checks. No scientific audit or synthetic test was rerun for publication.

DOMAIN_FEASIBILITY.csv contains the deidentified domain summaries. DOMAIN_RESULTS.part01.json and part02.json partition the original DOMAIN_RESULTS.json by domain; concatenate the two JSON arrays in order to recover its records without changing any value. There is one fixed representative per domain, so these summaries must not be generalized to all batteries in a domain.

Raw-record capacity contract PASS means the supplied record fields satisfy the checked operational interface. It does not certify instrument-level measurements, physical cell independence, a common full-capacity/RPT definition, historical preprocessing, or strict processed-SOH prefix causality. Complete provenance remains UNKNOWN.

No private selection, located paths, input snapshots or input-file hash inventory is included. No raw or processed arrays, actual battery IDs, private absolute paths, weights or model predictions are included. LOCATION_SUMMARY and resource files containing selected-input size metadata are also kept local. Previously rejected private manifests are neither included nor repackaged.

Reproduction requires separately authorized local data and a new output directory. Read README_REPRODUCE.md and the one-shot guards first; do not rerun the completed live audit to obtain different records or results. PUBLICATION_INDEX.json hashes only the public files in this archive. Final remote content/blob/parent/tree verification is retained in the local publication receipt.
