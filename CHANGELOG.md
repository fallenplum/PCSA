# Changelog

## 2026-09-17 — Initial public handover

- Consolidated the leakage-safe Full PCSA implementation and experiment tooling.
- Added locked K=100 Li LODO and Li→Na/Zn protocols.
- Added completed Li, Na/Zn and mechanism-ablation result tables.
- Preserved negative-transfer, failed-gating and retired-GRU evidence.
- Added a resumable three-baseline local runner and an immutable progress snapshot.
- Replaced per-seed pair barriers with persistent BatteryMFormer/iTransformer queues, while keeping CPTransformer serial for the 8 GB VRAM safety bound.
- Added outsider-oriented architecture, lineage, reproduction and roadmap documents.
