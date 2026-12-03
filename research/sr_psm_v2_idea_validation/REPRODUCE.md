# SR-PSM V2 Reproduction Guide

## Environment & Hardware Disclosure
- Branch: `codex/sr-psm-v2-idea-validation`
- Precision: Strict `FP32` with `TF32` disabled (`allow_tf32 = False`)
- Compute Hardware: Local `NVIDIA GeForce RTX 4060 Laptop GPU` (remote GPU server unavailable/unconfigured; executed locally in 2 parallel 4-worker waves with `--threads 4` per worker and ~`295 MB` peak VRAM per worker).
- Certified Scorer: `scripts/signal_only_4lodo_epo/metrics.py` (`SHA256 = 1b9613456328199fff0d99458b7df7a189a3e91a34ddec0320db91dfb7f1dcdc`).

## Pipeline Execution Order

### 1. Unit Tests & Preflight Verification (`target_reads = 0`)
```bash
pytest tests/test_sr_psm_v2.py -q
python -m scripts.sr_psm_v2.preflight
```
Produces:
- `research/sr_psm_v2_idea_validation/EXECUTION_LOCK.json`
- `research/sr_psm_v2_idea_validation/PREFLIGHT_REPORT_ZH.md`

### 2. Formal Source Training (8 Locked New Units, `target_reads = 0`)
Run all 8 units sequentially or in parallel waves:
```bash
# Wave 1 (ISU_ILCC)
python -m scripts.sr_psm_v2.trainer --units ISU_ILCC__V2-C1__2024 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units ISU_ILCC__V2-C1__1234 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units ISU_ILCC__V2-C2__2024 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units ISU_ILCC__V2-C2__1234 --threads 4 --device cuda

# Wave 2 (MATR)
python -m scripts.sr_psm_v2.trainer --units MATR__V2-C1__2024 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units MATR__V2-C1__1234 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units MATR__V2-C2__2024 --threads 4 --device cuda
python -m scripts.sr_psm_v2.trainer --units MATR__V2-C2__1234 --threads 4 --device cuda
```
Or run all 8 sequentially:
```bash
python -m scripts.sr_psm_v2.trainer --threads 4 --device cuda
```

### 3. Source Seal -> Single-Pass Target Access -> Certified Score Replay
```bash
python -m scripts.sr_psm_v2.evaluate
```
Produces:
- `research/sr_psm_v2_idea_validation/SOURCE_SELECTIONS_SEALED.json`
- `research/sr_psm_v2_idea_validation/TARGET_ACCESS_GATE.json`
- `research/sr_psm_v2_idea_validation/INDEPENDENT_SCORE_REPLAY.json`

### 4. Mechanism Diagnostics & Hypothesis Verdict
```bash
python -m scripts.sr_psm_v2.diagnostics
```
Produces:
- `MAIN_METRICS.csv`
- `ANCHOR_CHANGE_DECOMPOSITION.csv`
- `OUTSIDE_SUPPORT_METRICS.csv`
- `REGIME_ANALYSIS.csv`
- `PHYSICAL_STATE_DIAGNOSTICS.csv`
- `AUTONOMOUS_DYNAMICS_DIAGNOSTICS.csv`
- `TRAINING_COST.csv`
- `RESEARCH_DECISION.json`
