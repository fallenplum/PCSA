# No-LoRA PCSA rerun (2026-09-22)

This directory records a fresh seed-42 validation-only no-LoRA run. The battery-LoRA checkpoint was deliberately omitted (`no_battery_lora=true`). Test evaluation remained sealed throughout.

## Protocol

- PCSA stage: `stage_conditioned_pattern` + `dual_coordinate`, 40 epochs, validation MAPE checkpoint selection.
- Integrated stage: causal token residual correction, no battery LoRA, fit-validation mode.
- Evaluated splits: train and validation only for the PCSA prediction audit; integrated lock reports validation only.
- Device: NVIDIA GeForce RTX 4060 Laptop GPU.
- Source feature SHA256: `cd544443567597a722ce62966b16a6ec3b07471eb4795e7b9ba062a93e133f78`.

## Results

| Stage | Metric | Value |
|---|---|---:|
| PCSA | validation micro MAPE | 1.9156734704% |
| PCSA | validation family-macro MAPE | 1.3431095247% |
| Integrated no-LoRA | validation micro MAPE | 1.8759264274% |
| Integrated no-LoRA | validation family-macro MAPE | 1.2462462418% |
| Integrated no-LoRA | forward equivalence | PASS (max abs diff 0.0009135 <= 0.002) |

The integrated lock is `VALIDATION_PASS`, `test_accessed=false`, and `no_battery_lora=true`. The PCSA checkpoint selection epoch was 32; the integrated correction epoch was 11.

## Reproduction boundary

The feature archive, prediction arrays, and model checkpoints remain local and are intentionally excluded from this Git commit. The JSON/CSV evidence here is sufficient to audit the recorded metrics and protocol, but a full rerun still requires the local data and model assets.
