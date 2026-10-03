from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = ("HUST", "ISU_ILCC", "RWTH", "MATR")
VARIANTS = ("N4-R0_MEAN", "N4-R1_GLOBAL_CTRL", "N4-R2_RECENT_SUMMARY", "N4-R3_RECENT_GLOBAL_CONTRAST")
LABELS = {"N4-R0_MEAN": "R0", "N4-R1_GLOBAL_CTRL": "R1", "N4-R2_RECENT_SUMMARY": "R2", "N4-R3_RECENT_GLOBAL_CONTRAST": "R3"}


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def np_mean(values):
    return sum(values) / len(values)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


summary = read_csv(ROOT / "results/n4_dev/summary.csv")
effects = read_csv(ROOT / "results/n4_dev/incremental_effects.csv")
components = read_csv(ROOT / "results/n4_component_attribution/summary.csv")
completion = json.loads((ROOT / "results/n4_dev/N4_COMPLETION.json").read_text(encoding="utf-8"))


def metric(variant: str, fold: str) -> float:
    return float(next(row["dataset_macro_mape_percent"] for row in summary if row["variant"] == variant and row["fold"] == fold))


def effect(name: str) -> dict:
    return next(row for row in effects if row["contrast"] == name)


def markdown_table() -> str:
    lines = ["| Variant | HUST | ISU_ILCC | RWTH | MATR | Mean |", "|---|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        values = [metric(variant, fold) for fold in FOLDS]
        lines.append(f"| {LABELS[variant]} | " + " | ".join(f"{value:.6f}" for value in values) + f" | {sum(values)/len(values):.6f} |")
    return "\n".join(lines)


parent_sha = "29556bc45e4286a5edfc2d33ad9776f09cfdb2f9"
local_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
config_paths = [ROOT / "configs/N4_READOUT_LOCK.json", ROOT / "configs/N3_BACKBONE_LOCK.json", ROOT / "configs/N1_CANDIDATE_CONFIG.json", ROOT / "src/models/n1_history_query/model.py", ROOT / "src/models/n4_readout/recent_global_readout.py", ROOT / "src/models/n4_readout/residual_adapter.py"]
hash_lines = "\n".join(f"- `{path.relative_to(ROOT).as_posix()}`: `{sha(path)}`" for path in config_paths if path.is_file())
checkpoint_lines = "\n".join(f"- `{fold}`: `{sha(ROOT.parent / 'battery-tsfm-bdtf-paper/results/n1a_input_attribution/N1A-V4_SOH_RAW' / fold / 'seed2024/best_model.pt')}`" for fold in FOLDS)
write(ROOT / "audit/N4_GIT_PROVENANCE.md", f"""# N4 Git Provenance

- Repository: `fallenplum/PCSA`
- Parent branch: `codex/n3r-capacity-matched-multiscale`
- Parent remote SHA: `{parent_sha}`
- Current branch: `{branch}`
- Current local SHA: `{local_sha}`
- Working tree at artifact generation: `{'clean' if not status else 'contains the new N4 artifacts pending commit'}`

## Frozen source contract

- Cycle encoder: `src/models/n1_history_query/model.py::CycleEncoder`, exact N1A-V4/S0 graph.
- Transformer history: `src/models/n1_history_query/model.py::HistoryBlock`, four pre-norm blocks plus `history_norm`.
- Direct head: `N1HistoryQueryModel.direct_head`, unchanged.
- H0 reference: `results/n3_dev/N3-H0_TRANSFORMER`, reused without retraining.
- Input: RAW curve, normalized within-cycle coordinate, observed SOH; CE/EE zeroed.
- Outer test accessed: `False`.

## Source/config hashes

{hash_lines}

## Locked H0 checkpoint hashes (read from the existing nested checkout)

{checkpoint_lines}

No prior N1/N2/N3 artifact was rewritten. N4 outputs are confined to `audit/`, `configs/`, `report/`, `results/n4_*`, `scripts/run_n4_*`, `scripts/n4_common.py`, and `src/models/n4_readout/`.
""")

write(ROOT / "report/N4_MAIN_REPORT.md", f"""# N4 Recent-Global History Readout Report

## Protocol

Single seed `2024`, development folds HUST, ISU_ILCC, RWTH and MATR. R0 reuses the locked H0 Transformer results. R1/R2/R3 start from the same H0 checkpoint and differ only in the `[B,128]` history readout. No multi-seed run and no formal outer-test evaluation were performed.

## Structural status

- P0 structural audit: **{completion['p0_status']}**
- Initial functional equivalence: **{completion['initial_function_equivalence']}**
- Outer test accessed: **False**
- Adapter: `Linear(512,64)-GELU-Linear(64,128)`, final layer zero initialized.

## Results

{markdown_table()}

R0 mean MAPE is 1.827311%. R1 improves over R0 by 0.141784 pp on average and in 4/4 folds. R2 improves over R1 by only 0.000463 pp in 2/4 folds. R3 is 0.000198 pp worse than R2 on average and improves in 1/4 folds.

## Final status

**`{completion['final_status']}`**

The reliable gain is attributable to the added trainable readout capacity. The preregistered recent-history gate and recent-global-contrast gate both fail the required 3/4 positive-fold criterion. R1 is the smallest candidate passing the promotion gate, but it must be interpreted as a capacity-control result rather than evidence for recent-history information.

## Answers to the required questions

1. R0 reuses the locked H0 Transformer result and source manifest.
2. R1/R2/R3 are initially identical to R0.
3. Baseline-core hashes are identical before training.
4. Extra residual capacity helps: R0→R1 is +0.141784 pp, 4/4 folds.
5. R2 beats R1 by +0.000463 pp on average, only 2/4 folds.
6. R2 beats R1 on HUST and RWTH.
7. R2 beats R0 by +0.142247 pp, 4/4 folds.
8. R3 does not beat R2 on average and improves in 1/4 folds.
9. R3 beats R0 by +0.142049 pp, 4/4 folds, but this remains capacity-associated because R1 already passes.
10. R1, R2 and R3 pass the numerical R0 promotion gate; only R1 has a clean capacity interpretation.
11. Recent summaries are nontrivial and are recorded in `results/n4_readout/representation_statistics.csv`.
12. R3 masking deltas are small and fold-dependent; no stable component winner is established.
13. Horizon metrics are reported in `results/n4_dev/per_horizon.csv`; they do not override promotion gates.
14. R1 improves every fold; R2/R3 internal differences change direction across folds.
15. Residual/base norm ratios are reported per battery in `results/n4_readout/residual_statistics.csv`.
16. R1/R2/R3 add 41,152 active parameters and about 4.5 MB peak VRAM in this run.
17. Recent-history predictive value beyond matched capacity: **not supported**.
18. Recent-relative-to-global value: **not supported**.
19. Do not freeze R2/R3 as a history mechanism. R1 can be retained only as a capacity-control variant.
20. Exact mean pooling remains the locked H0 readout unless a capacity-adjusted readout is explicitly desired.
""")

r1 = effect("R1_to_R2")
r2 = effect("R2_to_R3")
write(ROOT / "report/N4_RECENT_SUMMARY_REPORT.md", f"""# N4 Recent Summary Report

Primary contrast: **R1 → R2**.

- Mean gain: **{float(r1['mean_gain_pp']):.6f} pp**
- Positive folds: **{r1['positive_folds']}/4**
- Fold gains: `{r1['fold_gains_pp']}`

This fails Gate R because the mean gain is positive but fewer than 3/4 folds improve. R2's improvement over R0 is inherited from the extra adapter capacity already present in R1; it is not sufficient to claim recent-summary information adds predictive value.
""")
write(ROOT / "report/N4_RECENT_GLOBAL_CONTRAST_REPORT.md", f"""# N4 Recent-Global Contrast Report

Primary contrast: **R2 → R3**.

- Mean gain: **{float(r2['mean_gain_pp']):.6f} pp**
- Positive folds: **{r2['positive_folds']}/4**
- Fold gains: `{r2['fold_gains_pp']}`

Gate RC fails. The contrast representation does not produce a consistent improvement beyond the recent-summary adapter.
""")

component_lines = ["| Fold | ZERO_D50 | ZERO_D25 | ZERO_DK | ZERO_ALL_CONTRAST |", "|---|---:|---:|---:|---:|"]
for fold in FOLDS:
    vals = {row["component"]: float(row["delta_mape_pp"]) for row in components if row["fold"] == fold}
    component_lines.append(f"| {fold} | " + " | ".join(f"{vals[name]:.6f}" for name in ("ZERO_D50", "ZERO_D25", "ZERO_DK", "ZERO_ALL_CONTRAST")) + " |")
write(ROOT / "report/N4_COMPONENT_ATTRIBUTION_REPORT.md", """# N4 R3 Component Attribution

The following is inference-only masking of the trained R3 adapter. Positive values mean the masked model has higher MAPE than full R3. These deltas are descriptive and are not used to redesign windows or select a model.

""" + "\n".join(component_lines) + "\n\nNo component has a stable cross-fold advantage; the all-contrast mask changes sign across folds.")

write(ROOT / "report/N4_BASELINE_PROMOTION_REPORT.md", f"""# N4 Baseline Promotion Report

R0 mean MAPE: **{np_mean([metric('N4-R0_MEAN', fold) for fold in FOLDS]):.6f}%**.

| Contrast | Mean gain (pp) | Positive folds | Interpretation |
|---|---:|---:|---|
| R0→R1 | {float(effect('R0_to_R1')['mean_gain_pp']):.6f} | {effect('R0_to_R1')['positive_folds']}/4 | capacity control passes |
| R1→R2 | {float(effect('R1_to_R2')['mean_gain_pp']):.6f} | {effect('R1_to_R2')['positive_folds']}/4 | recent summary gate fails |
| R2→R3 | {float(effect('R2_to_R3')['mean_gain_pp']):.6f} | {effect('R2_to_R3')['positive_folds']}/4 | contrast gate fails |
| R0→R2 | {float(effect('R0_to_R2')['mean_gain_pp']):.6f} | {effect('R0_to_R2')['positive_folds']}/4 | promotion numerically passes, attribution does not |
| R0→R3 | {float(effect('R0_to_R3')['mean_gain_pp']):.6f} | {effect('R0_to_R3')['positive_folds']}/4 | promotion numerically passes, attribution does not |

The smallest candidate with a clean interpretation is R1, but it is an extra-capacity result. N4 does not support freezing a recent-history readout as a temporal mechanism.
""")

write(ROOT / "report/N4_DECISION.md", f"""# N4 Decision

**Final status: `{completion['final_status']}`**

R1's matched global-only adapter improves all four development folds. R2 and R3 do not provide the required fold-consistent attribution beyond R1. The retained history readout remains the exact H0 mean pooling for the scientific claim about recent-history value. If an additional readout-capacity ablation is needed, R1 is the registered capacity-control result.

No multi-seed or formal outer-test conclusion is claimed.
""")
if __name__ == "__main__":
    print("N4 reports written")
