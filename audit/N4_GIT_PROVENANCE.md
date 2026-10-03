# N4 Git Provenance

- Repository: `fallenplum/PCSA`
- Parent branch: `codex/n3r-capacity-matched-multiscale`
- Parent remote SHA: `29556bc45e4286a5edfc2d33ad9776f09cfdb2f9`
- Current branch: `codex/n4-recent-global-history-readout`
- Current local SHA: `b096edea6f65db702c9dc8bf2e7411dae386291f`
- Working tree at artifact generation: `contains the new N4 artifacts pending commit`

## Frozen source contract

- Cycle encoder: `src/models/n1_history_query/model.py::CycleEncoder`, exact N1A-V4/S0 graph.
- Transformer history: `src/models/n1_history_query/model.py::HistoryBlock`, four pre-norm blocks plus `history_norm`.
- Direct head: `N1HistoryQueryModel.direct_head`, unchanged.
- H0 reference: `results/n3_dev/N3-H0_TRANSFORMER`, reused without retraining.
- Input: RAW curve, normalized within-cycle coordinate, observed SOH; CE/EE zeroed.
- Outer test accessed: `False`.

## Source/config hashes

- `configs/N4_READOUT_LOCK.json`: `a286b2b675b128aeae4d893f13e4e84ed0da3d013bcc8c416b35194c649b1952`
- `configs/N3_BACKBONE_LOCK.json`: `3878c4e8675fbebfa4c612e993925aaaae59b1741a2996e58beebd2c006f7653`
- `configs/N1_CANDIDATE_CONFIG.json`: `9645da68e46d802574000c51975d7eefa27a8bf3123d3de22ebbe693db458247`
- `src/models/n1_history_query/model.py`: `532155990787149100f666a6afd47b78e4b14b3bf65e6e8037ba3e1502c0505d`
- `src/models/n4_readout/recent_global_readout.py`: `a9a653e4d819234c8f5984cc1499c2cad99cc90fbe42caec325bd7dbfdf24e2c`
- `src/models/n4_readout/residual_adapter.py`: `764847da3f1bc276301601144b43cf7cc3cf2663716acc166fabd3a0c23bdb29`

## Locked H0 checkpoint hashes (read from the existing nested checkout)

- `HUST`: `eb42170e66b50e9d5c4077b57e96ad1d15bad9661b5ad5a521e52e0c89dee46a`
- `ISU_ILCC`: `f133cdfb2d9f5ae368558afe5f25cf2a3670351f54b12a91b0d82127f4dc4cb9`
- `RWTH`: `00068a7ae83f5b9d5dbf30d727f5646fa5b2ccb69038baffadf96f9a22234800`
- `MATR`: `f59288ac02ebc51d37e10bc9a44552c161b213a2ba4aca110c5475bfb4a5a4ee`

No prior N1/N2/N3 artifact was rewritten. N4 outputs are confined to `audit/`, `configs/`, `report/`, `results/n4_*`, `scripts/run_n4_*`, `scripts/n4_common.py`, and `src/models/n4_readout/`.
