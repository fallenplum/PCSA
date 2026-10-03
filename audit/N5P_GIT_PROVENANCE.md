# N5P Git Provenance

- Repository: fallenplum/PCSA
- Parent branch: codex/n5r-masked-lifetime-normalized-geometry
- Parent SHA: ac81537e76b1b794e5ba61456c0b631c2aa186ac
- Current branch at run start: codex/n5p-history-to-lifetime-shape-predictability
- Current SHA at run start: ac81537e76b1b794e5ba61456c0b631c2aa186ac
- H0 model source: `src/models/n1_history_query/model.py::N1HistoryQueryModel`
- H0 input source: `scripts/n5p_pipeline.py::HistoryOnlyDataset`, N1A-V4_SOH_RAW contract
- H0 readout: history_norm token masked mean using cycle_attn_mask
- N5R target/PCA source: `scripts/n5r_pipeline.py::normalized_batch`, `view_arrays`, `pca_fit`; B-SHAPE exactly `q_norm-q_norm[0]`
- Target/lifetime source: `soh_trajectory`, `trajectory_mask`, `eol_index`; endpoint=eol_index-1 when boundary consistent
- Level mode: PREDICTED_FIRST_TARGET
- Outer test accessed: False
- Python: 3.11.14
- NumPy: 1.26.4
- PyTorch: 2.4.1+cu121
- scikit-learn: 1.7.2

## Split hashes

- HUST: 34a21b759c927f786484b3fb96aeda7d987759e2402657b8601832e56ab838c6
- ISU_ILCC: 6f4493ab125507730101ccd23d70c28e3ab97f93a05446106441af1b47e59640
- RWTH: ab0a2aae6ff4d05b27f81587fa80d913714d5d9838e3932849b40be679b9731e
- MATR: 603a654838cf6bd1f071e9853a9c7187b2a7913bcb69c34520d15574e82b8089

## H0 checkpoints

- HUST: `D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\HUST\seed2024\best_model.pt`; SHA256 `eb42170e66b50e9d5c4077b57e96ad1d15bad9661b5ad5a521e52e0c89dee46a`; state hash `54ef4d21f887ac755e6cd27b2bde032a92d6cc41755ccc2ff960cfedeca8c420`
- ISU_ILCC: `D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\ISU_ILCC\seed2024\best_model.pt`; SHA256 `f133cdfb2d9f5ae368558afe5f25cf2a3670351f54b12a91b0d82127f4dc4cb9`; state hash `6d0d6a2e0f823bf3dcc8535512ede0efe264770c298a762fcfef032646068080`
- RWTH: `D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\RWTH\seed2024\best_model.pt`; SHA256 `00068a7ae83f5b9d5dbf30d727f5646fa5b2ccb69038baffadf96f9a22234800`; state hash `84558b1e1b4222715f7ec96e1ce07c6ce4939908f173b08967afca8814406509`
- MATR: `D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper\results\n1a_input_attribution\N1A-V4_SOH_RAW\MATR\seed2024\best_model.pt`; SHA256 `f59288ac02ebc51d37e10bc9a44552c161b213a2ba4aca110c5475bfb4a5a4ee`; state hash `7f7a56e96824326108277252cbf36201a0add3b80f8b924feb5fd8197005af3f`
