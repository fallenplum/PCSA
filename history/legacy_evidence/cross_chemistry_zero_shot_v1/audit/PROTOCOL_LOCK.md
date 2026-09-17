# Protocol Lock

Seeds: `42`, `2024`, `3407`.

The model follows the locked Candidate A architecture: battery-LoRA Moirai,
degradation-structured PCSA with visible-pattern conditioning and dual-coordinate
decoder, then the bounded multiplicative causal residual calibration.

Locked source-only selection configuration:

- LoRA: 3 epochs, batch 256, LR 0.0003, rank 8, alpha 16, mask ratio 0.30.
- PCSA: 40 epochs maximum, patience 15, batch 512, LR 0.0005, hidden 128,
  anchors 128, two temporal/decoder layers, dropout 0.2.
- Residual: projection 32, hidden 64, anchors 32, bound 0.08, 15 epochs maximum,
  patience 5, batch 4, LR 0.0002.

For each seed, validation locking completes before either target corpus is read.
Target feature extraction must pass the corresponding source feature manifest via
`--normalization-manifest`; therefore target curve statistics cannot affect the
encoder. Target labels are read only by the sealed evaluator after predictions
are generated. No Na/Zn test partition, validation partition, or target-based
model selection exists.
