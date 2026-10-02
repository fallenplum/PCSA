# N2 Localized Morphology Report

N2-C1_LEPE replaces the global convolution and adaptive pooling cycle encoder with 12 non-overlapping 25-point patches, a 64-dimensional local Transformer, learned patch positions, and attention pooling.

The mean C0-to-C1 gain is `-0.056388` percentage points and only 2 of 4 folds improve. Gate L therefore fails. The result does not support a localized patch encoder as a standalone replacement under the locked single-seed protocol. C1 remains a necessary control for interpreting the later absolute/deformation candidates.
