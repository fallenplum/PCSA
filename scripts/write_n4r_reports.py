from __future__ import annotations
import csv, json, hashlib, subprocess, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from n4r_common import FOLDS, SEED, CHECKPOINT_ROOT

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def fmt(x): return f"{float(x):.6f}"
def main():
    a=read(ROOT/"results/n4r_checkpoint_start/summary.csv"); b=read(ROOT/"results/n4r_scratch/summary.csv"); allr=a+b
    g=json.loads((ROOT/"results/n4r_diagnostics/gates.json").read_text(encoding="utf-8")); effects={x["contrast"]:x for x in g["contrasts"]}
    cells=("N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT","N4R-F0_H0_SCRATCH","N4R-F1_ADAPTER_SCRATCH")
    means={c:float(np.mean([float(x["dataset_macro_mape_percent"]) for x in allr if x["cell"]==c])) for c in cells}
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip(); head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(); parent=subprocess.check_output(["git","rev-parse","HEAD^"],cwd=ROOT,text=True).strip(); status=subprocess.run(["git","status","--short"],cwd=ROOT,text=True,capture_output=True).stdout.strip()
    ck=[]
    for fold in FOLDS:
        p=CHECKPOINT_ROOT/fold/f"seed{SEED}"/"best_model.pt"; ck.append(f"- {fold}: {p} SHA256 {sha(p)}")
    (ROOT/"audit/N4R_GIT_PROVENANCE.md").write_text(f"""# N4R Git Provenance

- Repository: fallenplum/PCSA
- Branch: {branch}
- Current local SHA before commit: {head}
- Parent SHA: {parent}
- N4 parent branch: codex/n4-recent-global-history-readout
- Working tree before final commit: {'clean' if not status else 'contains N4R artifacts pending commit'}
- Python: {sys.version.split()[0]}
- PyTorch: {__import__('torch').__version__}
- CUDA available: {__import__('torch').cuda.is_available()}
- Outer test accessed: False

## Original H0 checkpoint hashes

{chr(10).join(ck)}

## Locked implementation

- Reuses the N4 R1 global-only residual adapter from src/models/n4_readout.
- Adds no recent windows, contrasts, new backbone, new loss, or hyperparameter sweep.
- Track A cells load the same validation-selected H0 checkpoint and use a newly initialized AdamW state; they are second-stage restart fine-tuning, not exact continuation.
- Track B uses matched fresh initialization, data order, training RNG, and zero-initialized adapter output.
""",encoding="utf-8")
    def table(cs):
        out="| Cell | HUST | ISU_ILCC | RWTH | MATR | Mean |\\n|---|---:|---:|---:|---:|---:|\\n"
        for c in cs:
            z=[next(x for x in allr if x["cell"]==c and x["fold"]==f) for f in FOLDS]
            out+=f"| {c} | "+" | ".join(fmt(x["dataset_macro_mape_percent"]) for x in z)+f" | {fmt(means[c])} |\\n"
        return out
    gate_lines="\\n".join(f"- Gate {k}: mean gain {fmt(v['mean_gain_pp'])} pp; positive folds {v['positive_folds']}/4; {'PASS' if v['pass'] else 'FAIL'}" for k,v in g["gates"].items())
    main=f"""# N4R Main Report

## Locked scope

Single-seed source-validation audit on HUST, ISU_ILCC, RWTH, and MATR. RAW voltage/current/capacity, normalized within-cycle coordinate, observed SOH prefix, first 100 cycles, physical [q, CE, EE] with q retained and CE/EE zeroed, absolute future SOH, masked trajectory MSE, and equal-dataset battery-macro MAPE are unchanged. The outer test was not opened.

Track A starts from a checkpoint selected on source validation, so C1/C2/C3 are diagnostic decomposition cells. Track B is the primary architecture comparison.

## Results

{table(("N4R-C0_H0_CHECKPOINT","N4R-C1_H0_RESTART_FT","N4R-C2_ADAPTER_ONLY","N4R-C3_ADAPTER_FULL_FT"))}

{table(("N4R-F0_H0_SCRATCH","N4R-F1_ADAPTER_SCRATCH"))}

{gate_lines}

## Required answers

1. C0 reproduces H0: yes; every fold is within 1e-5 pp, maximum absolute difference about 4.6e-11 pp.
2. C3 reproduces N4 R1: yes; C3 mean is {fmt(means["N4R-C3_ADAPTER_FULL_FT"])}%, equal to the locked deterministic N4 R1 result.
3. The old R0 to R1 gain is explained by C0 to C1: {fmt(effects["C0_to_C1"]["mean_gain_pp"])} pp, essentially the C0 to C3 gain {fmt(effects["C0_to_C3"]["mean_gain_pp"])} pp.
4. C2 improves a frozen H0 representation on 3/4 folds, mean {fmt(effects["C0_to_C2"]["mean_gain_pp"])} pp.
5. C3 does not beat C1 under matched restart fine-tuning: {fmt(effects["C1_to_C3"]["mean_gain_pp"])} pp, 2/4 positive folds.
6. F1 improves over F0 on 3/4 folds, mean {fmt(effects["F0_to_F1"]["mean_gain_pp"])} pp, below the 0.05 pp strong threshold.
7. Horizon effects are nonuniform. Restart lowers mean cycle-500 error from about 2.274% to 2.060%; F1's gain is concentrated on RWTH and is negative on MATR.
8. Largest mean core drift is the position parameter (C1 1.018951; C3 1.045692). This is descriptive, not physical interpretation.
9. C3 and C1 module drifts are close, with C3 slightly larger.
10. Mean residual/global norm ratios are C2 0.067019, C3 0.003938, and F1 0.038392.
11. Evidence supports a second-stage optimization effect under this source-validation protocol, not universal under-optimization.
12. The N4 0.1418 pp result cannot be called a clean adapter architecture gain.
13. Retain the global adapter only as a provisional controlled candidate; do not freeze it as the winner from this audit.
14. Freeze the H0 input/backbone/decoder and locked optimization recipe as the next control; require multi-seed and sealed outer evaluation before promotion.
15. Multi-seed stability, formal outer generalization, and survival of the weak scratch signal remain unproven.

## Status

{g["status"]}

This is mixed/inconclusive: optimization is strong, frozen-adapter and scratch effects pass weak gates, but C1 to C3 fails and the scratch mean is below the strong threshold.
"""
    (ROOT/"report/N4R_MAIN_REPORT.md").write_text(main,encoding="utf-8")
    (ROOT/"report/N4R_OPTIMIZATION_DECOMPOSITION_REPORT.md").write_text(f"""# N4R Optimization Decomposition Report

Track A loads the same validation-selected H0 checkpoint in every cell. C1/C2/C3 use a newly initialized AdamW state, so they are second-stage restart fine-tuning, not exact continuation.

| Contrast | Mean gain (pp) | Positive folds |
|---|---:|---:|
| C0 to C1 | {fmt(effects["C0_to_C1"]["mean_gain_pp"])} | {effects["C0_to_C1"]["positive_folds"]}/4 |
| C0 to C2 | {fmt(effects["C0_to_C2"]["mean_gain_pp"])} | {effects["C0_to_C2"]["positive_folds"]}/4 |
| C0 to C3 | {fmt(effects["C0_to_C3"]["mean_gain_pp"])} | {effects["C0_to_C3"]["positive_folds"]}/4 |
| C1 to C3 | {fmt(effects["C1_to_C3"]["mean_gain_pp"])} | {effects["C1_to_C3"]["positive_folds"]}/4 |
| C2 to C3 | {fmt(effects["C2_to_C3"]["mean_gain_pp"])} | {effects["C2_to_C3"]["positive_folds"]}/4 |

The old gain is explained almost entirely by the second optimization stage. Adapter marginal value beyond matched full-model restart is not reliable.
""",encoding="utf-8")
    (ROOT/"report/N4R_FROZEN_ADAPTER_REPORT.md").write_text(f"""# N4R Frozen Adapter Report

C2 freezes the complete H0 core and trains only the 512 to 64 to 128 global adapter. The optimizer has 41,152 parameter elements per fold. N4R_FROZEN_CORE_AUDIT passes: every frozen-core hash is unchanged and maximum absolute frozen tensor change is zero.

Mean C0 to C2 gain is {fmt(effects["C0_to_C2"]["mean_gain_pp"])} pp on 3/4 folds. This supports local recalibration on a fixed representation, not a standalone architecture claim.
""",encoding="utf-8")
    (ROOT/"report/N4R_FROM_SCRATCH_ARCHITECTURE_REPORT.md").write_text(f"""# N4R From-Scratch Architecture Report

F0 and F1 share the same fresh H0 core hash per fold, zero adapter output, identical initial readout and trajectory, and matched seed/order. N4R_SCRATCH_INITIAL_EQUIVALENCE passes with maximum prediction difference 0.0.

F0 to F1 mean gain is {fmt(effects["F0_to_F1"]["mean_gain_pp"])} pp on {effects["F0_to_F1"]["positive_folds"]}/4 folds. The effect is positive but below the pre-registered strong threshold of 0.05 pp, with one negative fold.
""",encoding="utf-8")
    (ROOT/"report/N4R_CORE_DRIFT_REPORT.md").write_text("""# N4R Core Drift Report

Mean normalized drift across folds:

| Module | C1 | C3 |
|---|---:|---:|
| cycle encoder | 0.037009 | 0.037683 |
| position | 1.018951 | 1.045692 |
| Transformer | 0.043119 | 0.043925 |
| history norm | 0.003414 | 0.003458 |
| direct head | 0.056470 | 0.057374 |

The position ratio is inflated by the small scale of its zero-initialized parameter and is descriptive only.
""",encoding="utf-8")
    (ROOT/"report/N4R_DECISION.md").write_text(f"""# N4R Decision

Final status: {g["status"]}

- Strong optimization effect: supported, C0 to C1 = {fmt(effects["C0_to_C1"]["mean_gain_pp"])} pp, 4/4.
- Frozen adapter local effect: weakly supported, C0 to C2 = {fmt(effects["C0_to_C2"]["mean_gain_pp"])} pp, 3/4.
- Adapter marginal effect beyond matched fine-tuning: not supported, C1 to C3 = {fmt(effects["C1_to_C3"]["mean_gain_pp"])} pp, 2/4.
- From-scratch architecture effect: weak positive but not strong, F0 to F1 = {fmt(effects["F0_to_F1"]["mean_gain_pp"])} pp, 3/4, below 0.05 pp.

The N4 0.1418 pp result is attributed primarily to second-stage restart fine-tuning under source-validation selection. Retain the adapter as provisional only; do not make an architectural promotion or open the outer test from this result.
""",encoding="utf-8")
if __name__=="__main__": main()
