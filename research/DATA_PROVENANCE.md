# Data provenance

The server package is built from already materialized, read-only local corpora. It does not redownload raw repositories and does not place protected/raw data in Git.

Source artifacts and their live SHA-256 values are recorded by `scripts/build_paper_canonical_corpus.py` in the generated corpus manifest. The Li source originated from the clean K=100 canonical corpus; Na-ion and Zn-ion targets originated from the official BatteryMFormer loader compatibility pipeline. The paper corpus stores only the first 100 raw/resampled cycles and future SOH labels.

