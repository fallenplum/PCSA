"""Independent synthetic FP64 Jacobian/projection check; no data fitting."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import electrode as implementation
from ..shared_degradation_state_v1.data import ROOT, read, sha, write


def run():
    torch.set_num_threads(2)
    lock_path = ROOT/"research/electrode_sensitive_update_v1/SOURCE_EXECUTION_LOCK.json"
    lock = read(lock_path)
    key = "scripts/electrode_sensitive_update/electrode.py"
    if sha(implementation.__file__) != lock["code"][key]:
        raise ValueError("The original locked observation implementation changed")
    random = np.random.default_rng(7211)
    bank, bank_identity = implementation.prior_bank("cpu")
    bank = bank.double()
    batches, points = 9, 32
    family = torch.tensor([0, 1, 2]*3)
    params = torch.tensor(np.tile([np.log(2.4), np.log(2.2), np.log(2.1),
                                   .28, .72, .015, .01], (batches, 1)), dtype=torch.float64)
    params[:, :3] += torch.tensor(random.normal(0., .015, (batches, 3)))
    q = torch.tensor(np.sort(random.uniform(.02, .42, (batches, 2, points)), axis=-1), dtype=torch.float64)
    current = (torch.tensor(random.uniform(.8, 1.7, (batches, 2, points)), dtype=torch.float64)
               * torch.tensor([1., -1.])[None, :, None])
    _, cache = implementation.voltage(params, q, current, bank, family)
    tp, tn, dp, dn, signed, relax = cache
    cp, cn, lithium = (params[:, k, None, None].exp() for k in range(3))
    start = params[:, 3:5, None]
    # Chain rule derived independently from theta_n=a+sigma*q/Cn and
    # theta_p=(L-Cn*a-sigma*q)/Cp, in unscaled log state coordinates.
    health = torch.stack((-tp*dp, -cn/cp*start*dp+signed/cn*dn, lithium/cp*dp), -1)
    phase = torch.eye(2, dtype=torch.float64)[None, :, None]
    nuisance = torch.cat(((-cn/cp*dp-dn)[..., None]*phase,
                          current[..., None], relax[..., None]), -1)
    analytical = torch.cat((health, nuisance), -1)
    automatic = []
    for column in range(7):
        tangent = torch.zeros_like(params)
        tangent[:, column] = 1.
        _, derivative = torch.autograd.functional.jvp(
            lambda value: implementation.voltage(value, q, current, bank, family)[0], params, tangent)
        automatic.append(derivative)
    automatic = torch.stack(automatic, -1)
    automatic_error = float((automatic-analytical).abs().max())
    differences = []
    spacing = (implementation.THETA_MAX-implementation.THETA_MIN)/(len(implementation.THETA)-1)
    for step in (1e-6, 1e-7, 1e-8, 1e-9):
        numerical, same_intervals = [], []
        for column in range(7):
            left, right = params.clone(), params.clone()
            left[:, column] -= step
            right[:, column] += step
            lv, lc = implementation.voltage(left, q, current, bank, family)
            rv, rc = implementation.voltage(right, q, current, bank, family)
            numerical.append((rv-lv)/(2*step))
            positive = [((item[0]-implementation.THETA_MIN)/spacing).floor() for item in (lc, rc)]
            negative = [((item[1]-implementation.THETA_MIN)/spacing).floor() for item in (lc, rc)]
            same_intervals.append((positive[0] == positive[1]) & (negative[0] == negative[1]))
        numerical = torch.stack(numerical, -1)
        same_intervals = torch.stack(same_intervals, -1)
        absolute = (numerical-analytical).abs()
        differences.append(dict(step=step, all_entries_max_abs_V=float(absolute.max()),
                                same_interval_max_abs_V=float(absolute[same_intervals].max()),
                                knot_straddling_entries=int((~same_intervals).sum())))
    seen = torch.ones((batches, 2, points), dtype=torch.bool)
    seen[:, :, 10:13] = False
    fitting = seen & (torch.arange(points)[None, None] % 4 != 1)
    a = (.1*health*fitting[..., None]).flatten(1, 2)
    comparisons = []
    for multiplier in (1., 10., 100., 1000.):
        b = nuisance.clone()
        b[..., -2:] *= multiplier
        b = (b*fitting[..., None]).flatten(1, 2)
        gram = b.mT@b
        residual = a-b@(torch.linalg.pinv(gram, rtol=1e-10, hermitian=True)@(b.mT@a))
        references, ranks = [], []
        for batch in range(batches):
            matrix = b[batch]
            matrix = matrix/torch.linalg.vector_norm(matrix, dim=0).clamp_min(1e-30)
            axes, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
            rank = int((singular > singular[0]*1e-10).sum())
            ranks.append(rank)
            references.append(a[batch]-axes[:, :rank]@(axes[:, :rank].mT@a[batch]))
        reference = torch.stack(references)
        denominator = fitting.sum((1, 2))[:, None, None]*(.01**2)
        fisher, reference_fisher = residual.mT@residual/denominator, reference.mT@reference/denominator
        relative = (torch.linalg.matrix_norm(fisher-reference_fisher)
                    / torch.linalg.matrix_norm(reference_fisher).clamp_min(1e-30))
        eigenvalues = torch.linalg.eigvalsh(gram)
        normal_ranks = (eigenvalues > eigenvalues[:, -1:]*1e-10).sum(-1).tolist()
        comparisons.append(dict(normalized_current_multiplier=multiplier,
                                 max_F_relative_difference=float(relative.max()),
                                 normal_gram_ranks=normal_ranks, independent_normalized_SVD_ranks=ranks))
    all_interior = bool(((tp > implementation.THETA_MIN) & (tp < implementation.THETA_MAX)
                         & (tn > implementation.THETA_MIN) & (tn < implementation.THETA_MAX)).all())
    passed = (all_interior and automatic_error < 1e-10
              and differences[0]["same_interval_max_abs_V"] < 1e-7
              and differences[2]["knot_straddling_entries"] == 0
              and differences[2]["all_entries_max_abs_V"] < 1e-6
              and all(row["max_F_relative_difference"] < 1e-9
                      and row["normal_gram_ranks"] == row["independent_normalized_SVD_ranks"]
                      for row in comparisons))
    result = dict(status="PASS" if passed else "FAIL", synthetic_only=True, device="CPU", dtype="FP64",
                  verifier_code_sha256=sha(__file__), locked_electrode_code_sha256=sha(implementation.__file__),
                  source_execution_lock_sha256=sha(lock_path), certified_mohtat_artifact_sha256=bank_identity,
                  ocp_precision_note="Actual frozen FP32 prior-bank values promoted to FP64; not a different physical prior",
                  random_seed=7211, synthetic_batches=batches, phases=2, points_per_phase=points,
                  derivative_columns=["log_Cp", "log_Cn", "log_L", "phase0_start", "phase1_start", "R0", "Rp"],
                  derivative_entries=int(analytical.numel()), all_theta_strictly_inside_support=all_interior,
                  analytical_vs_autograd_max_abs_V=automatic_error,
                  finite_difference=differences, projected_information_comparisons=comparisons,
                  nondifferentiability_note="A central stencil crossing a linear-table knot need not equal either one-sided derivative; all errors and straddling counts are retained",
                  information_normalization="same 0.1 log scale and per-point 10mV denominator; synthetic residual error zero",
                  scope_limit="Checks implementation algebra and selected synthetic numerical cases; not inverse-fit convergence, real electrode truth, or forecasting benefit",
                  real_battery_array_reads=0, real_target_label_reads=0, optimizer_updates=0,
                  modified_locked_files=False)
    write(ROOT/"research/electrode_sensitive_update_v1/INDEPENDENT_JACOBIAN_CHECK.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not passed:
        raise AssertionError("Independent mathematical verification failed")
    return result


if __name__ == "__main__":
    run()
