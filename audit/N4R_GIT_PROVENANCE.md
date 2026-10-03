# N4R Git Provenance

- Repository: fallenplum/PCSA
- Branch: codex/n4r-optimization-vs-readout-capacity
- Current local SHA before commit: 924d499cb262683e982b959df5748a97f990ac96
- Parent SHA: b096edea6f65db702c9dc8bf2e7411dae386291f
- N4 parent branch: codex/n4-recent-global-history-readout
- Working tree before final commit: contains N4R artifacts pending commit
- Python: 3.11.14
- PyTorch: 2.4.1+cu121
- CUDA available: True
- Outer test accessed: False

## Original H0 checkpoint hashes

- HUST: D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\HUST\seed2024\best_model.pt SHA256 eb42170e66b50e9d5c4077b57e96ad1d15bad9661b5ad5a521e52e0c89dee46a
- ISU_ILCC: D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\ISU_ILCC\seed2024\best_model.pt SHA256 f133cdfb2d9f5ae368558afe5f25cf2a3670351f54b12a91b0d82127f4dc4cb9
- RWTH: D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\RWTH\seed2024\best_model.pt SHA256 00068a7ae83f5b9d5dbf30d727f5646fa5b2ccb69038baffadf96f9a22234800
- MATR: D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\MATR\seed2024\best_model.pt SHA256 f59288ac02ebc51d37e10bc9a44552c161b213a2ba4aca110c5475bfb4a5a4ee

## Locked implementation

- Reuses the N4 R1 global-only residual adapter from src/models/n4_readout.
- Adds no recent windows, contrasts, new backbone, new loss, or hyperparameter sweep.
- Track A cells load the same validation-selected H0 checkpoint and use a newly initialized AdamW state; they are second-stage restart fine-tuning, not exact continuation.
- Track B uses matched fresh initialization, data order, training RNG, and zero-initialized adapter output.
