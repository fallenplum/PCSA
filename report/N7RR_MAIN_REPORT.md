# N7RR fixed-epoch MCRM protocol repair

## Protocol

Reuse the exact N7 MCRM encoder: source-train only, fixed final epoch 12, zero pretraining validation selection.
Stage 2 reproduces N7 A1 including initialization and every epoch's loss/MAPE, then saves its source-validation-selected full state.
Stage 3 strictly reloads that file into N4-R0_MEAN and calls n4r_common.train_cell, the B0 restart trainer: new AdamW, LR 3e-4, weight decay 1e-4, 40 epoch cap, patience 10, batch size 32, clip 1.0.
B0 and B1 each have two supervised checkpoint-selection stages. Pretraining adds compute, so only supervised optimization budgets are matched.

## Results

| Fold | A1 replay MAPE (%) | B0 MAPE (%) | B1 MAPE (%) | B1 relative reduction |
|---|---:|---:|---:|---:|
| HUST | 1.576811 | 1.502899 | 1.559061 | -3.7369% |
| ISU_ILCC | 1.947063 | 1.667336 | 1.656546 | +0.6471% |
| RWTH | 2.012633 | 1.992590 | 1.870382 | +6.1331% |
| MATR | 1.666791 | 1.577633 | 1.610455 | -2.0805% |

Mean B0: 1.685114%; B1: 1.674111%; relative reduction: +0.6530%; positive folds: 2/4.

## Evidence and limits

Runner: scripts/run_n7rr_protocol_repair.py. Stage-2 selected checkpoints and SHA-256, restart loaded full-state SHA-256, bitwise equality, empty new optimizer, and actual per-epoch train-order hashes are persisted.
Actual B1 order hashes equal the independently replayed B0 DataLoader recipe. Historical B0 did not save per-epoch order traces; no claim of archived-log comparison is made.
N7R was confounded by extra pretraining validation selection and is superseded for matched inference. Its original results are retained for historical audit.
Advantages: exact fixed-epoch encoder and A1 replay; one shared restart implementation; checkpoint handoff is proven from disk.
Risks: single seed, development-fold validation reuse, no outer test, and additional pretraining compute. Do not infer statistical significance or universal gains.

## Reproduction

From the repository root, provide the external canonical corpus at data/paper_canonical_data_v1/corpus.npz; then run:

```powershell
D:\Anaconda\envs\tslib\python.exe scripts/run_n7rr_protocol_repair.py
```

Parent commit: `8ef2d32ef7c62865f972fe742ccf6178377c8c91`. Exact N7 encoder sources are recorded in configs/N7RR_PROTOCOL_LOCK.json.
