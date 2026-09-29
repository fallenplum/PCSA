# PCSA Minimal Model R4 M3

- status: **COMPLETE**
- outer test: **sealed**
- MINIMAL-ABS -> MINIMAL-REL-TRUE anchor effect: mean `0.438851 pp`, positive `6/6`
- parameter counts: `[('MINIMAL-ABS', 493824, 493824), ('MINIMAL-REL-TRUE', 493824, 493824)]`
- contract: frozen z_t only, ordinary 2-layer pre-norm Transformer, masked mean, anchor MLP; physical/state/pattern/stage/delta/population-prior/dual-gate inputs are excluded.

## Per-cell K=100 results

| Fold | Seed | Variant | Val K=100 MAPE (%) | Best epoch |
|---|---:|---|---:|---:|
| CALCE | 42 | MINIMAL-ABS | 2.272736 | 27 |
| CALCE | 2024 | MINIMAL-ABS | 2.625074 | 4 |
| CALCE | 3407 | MINIMAL-ABS | 2.192080 | 24 |
| CALCE | 42 | MINIMAL-REL-TRUE | 1.911453 | 5 |
| CALCE | 2024 | MINIMAL-REL-TRUE | 1.957632 | 4 |
| CALCE | 3407 | MINIMAL-REL-TRUE | 1.796658 | 5 |
| MICH | 42 | MINIMAL-ABS | 2.562779 | 4 |
| MICH | 2024 | MINIMAL-ABS | 2.279382 | 18 |
| MICH | 3407 | MINIMAL-ABS | 2.485123 | 8 |
| MICH | 42 | MINIMAL-REL-TRUE | 1.995451 | 4 |
| MICH | 2024 | MINIMAL-REL-TRUE | 2.056785 | 4 |
| MICH | 3407 | MINIMAL-REL-TRUE | 2.066092 | 9 |

The M3 result is a minimal-model development result. It does not open the outer test or by itself establish the 10-fold/M5/M6 conclusions.
