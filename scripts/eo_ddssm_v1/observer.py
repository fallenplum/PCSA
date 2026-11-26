"""Geometry and visible-voltage observer primitives for EO-DDSSM.

This module deliberately contains no data loading and no trainable modules.  It
operates on the physical VIQ tensors returned by ``source_data.load_role``.
The functions are useful for both the acceptance checks and the model's
observation module.  In particular, ``voltage_prior`` is computed before the
optional innovation feedback, so the voltage loss cannot leak the observed V
back into its own prior.
"""
from __future__ import annotations

from typing import Dict

import torch


RECORDS = 100
PHASES = 2
POINTS = 150
REFERENCE_RECORDS = 20
CURRENT_EPS_AH_PER_H = 1e-4


def _previous(value: torch.Tensor) -> torch.Tensor:
    return torch.cat((torch.zeros_like(value[..., :1]), value[..., :-1]), dim=-1)


def _matrix_affine_scan(transition: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
    """Inclusive scan for ``z[t]=A[t]z[t-1]+b[t]``.

    ``transition`` is ``[B,T,D,D]`` and ``forcing`` is ``[B,T,D]``.  The
    implementation follows the associative composition rule and avoids an
    autograd-breaking in-place update.  It is intentionally local to this
    observer because the normal repository scan only supports diagonal A.
    """
    a, b = transition, forcing
    stride = 1
    steps = a.shape[1]
    while stride < steps:
        prefix_a = a[:, :stride]
        suffix_a = a[:, stride:]
        prefix_b = b[:, :stride]
        suffix_b = b[:, stride:]
        composed_a = torch.matmul(suffix_a, a[:, :-stride])
        composed_b = suffix_b + torch.matmul(suffix_a, b[:, :-stride, :, None]).squeeze(-1)
        a = torch.cat((prefix_a, composed_a), dim=1)
        b = torch.cat((prefix_b, composed_b), dim=1)
        stride *= 2
    return b


@torch.no_grad()
def qref_first20(
    physical_viq: torch.Tensor,
    point_mask: torch.Tensor,
    *,
    discharge_phase: int = 1,
    fallback: float | None = None,
) -> Dict[str, torch.Tensor]:
    """Compute the registered early discharge-span reference scale.

    The phase index is kept explicit because the VIQ archive does not certify
    that phase ``1`` is physically ``discharge``.  EO's locked contract must
    pass its registered phase index here.  Spans are calculated from the first
    20 records only and are never recomputed from later records.  A missing
    reference receives the source-train fallback supplied by the caller.
    """
    if discharge_phase not in (0, 1):
        raise ValueError("discharge_phase must be 0 or 1")
    if physical_viq.ndim != 5 or tuple(physical_viq.shape[1:]) != (RECORDS, PHASES, POINTS, 3):
        raise ValueError("physical_viq must have shape [B,100,2,150,3]")
    x = physical_viq.float()
    mask = point_mask.bool().clone()
    finite_iq = torch.isfinite(x[..., 1:]).all(-1)
    valid = mask & finite_iq
    q_abs = torch.where(valid, x[..., 2], torch.zeros_like(x[..., 2]))
    first = torch.where(valid, torch.arange(POINTS, device=x.device), POINTS).amin(-1)
    first_q = q_abs.gather(-1, first.clamp_max(POINTS - 1)[..., None])
    q = torch.where(valid, q_abs - first_q, torch.zeros_like(q_abs))
    sel = valid[:, :REFERENCE_RECORDS, discharge_phase]
    values = q[:, :REFERENCE_RECORDS, discharge_phase]
    count = sel.sum(-1)
    high = torch.where(sel, values, torch.full_like(values, -torch.inf)).amax(-1)
    low = torch.where(sel, values, torch.full_like(values, torch.inf)).amin(-1)
    spans = high - low
    spans = torch.where((count >= 2) & torch.isfinite(spans) & (spans > 1e-8), spans, torch.nan)
    qref = torch.nanmedian(spans, dim=1).values
    fallback_mask = ~torch.isfinite(qref)
    if fallback is None:
        fallback = 1.0
    qref = torch.where(fallback_mask, torch.full_like(qref, float(fallback)), qref)
    return {"qref": qref.clamp_min(1e-8), "fallback": fallback_mask, "spans": spans}


def build_q_u_dt(
    physical_viq: torch.Tensor,
    point_mask: torch.Tensor,
    qref: torch.Tensor,
    *,
    cutoff: int = 100,
    voltage_visible: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Build the legal charge-coordinate geometry from physical VIQ.

    Parameters
    ----------
    physical_viq:
        ``[B,100,2,150,3]`` in physical ``(V, I, Q)`` units.
    point_mask:
        Original point availability mask ``[B,100,2,150]``.
    qref:
        One positive early-reference charge scale per battery, ``[B]``.
        The caller is responsible for computing this from the registered
        source-only first-20-record rule and for supplying its fallback value.
    cutoff:
        Prefix length.  Values after the cutoff are masked before any
        recurrence, so changing them cannot affect a prefix representation.

    Notes
    -----
    ``q`` is a phase-local transferred-charge coordinate.  It is not SOC.
    ``dt_h`` uses only adjacent available points in one phase and one record.
    A missing point, current-direction change, reset (negative ``dq``), or
    near-zero mean current invalidates the edge and starts a new segment.
    """
    if physical_viq.ndim != 5 or tuple(physical_viq.shape[1:]) != (RECORDS, PHASES, POINTS, 3):
        raise ValueError("physical_viq must have shape [B,100,2,150,3]")
    if point_mask.shape != physical_viq.shape[:-1]:
        raise ValueError("point_mask shape does not match physical_viq")
    if qref.ndim != 1 or qref.shape[0] != physical_viq.shape[0]:
        raise ValueError("qref must have shape [B]")
    if cutoff not in (40, 60, 80, 100):
        raise ValueError("cutoff must be one of 40, 60, 80, 100")
    x = physical_viq.float()
    mask = point_mask.bool().clone()
    mask[:, cutoff:] = False
    finite_iq = torch.isfinite(x[..., 1:]).all(-1)
    valid = mask & finite_iq
    current = torch.where(valid, x[..., 1], torch.zeros_like(x[..., 1]))
    absolute_q = torch.where(valid, x[..., 2], torch.zeros_like(x[..., 2]))
    safe_ref = qref.float().abs().clamp_min(1e-8)
    first = torch.where(valid, torch.arange(POINTS, device=x.device), POINTS).amin(-1)
    first_q = absolute_q.gather(-1, first.clamp_max(POINTS - 1)[..., None])
    q = torch.where(valid, absolute_q - first_q, torch.zeros_like(absolute_q))
    u = torch.where(valid, current / safe_ref[:, None, None, None], torch.zeros_like(current))
    finite_v = torch.isfinite(x[..., 0])
    if voltage_visible is None:
        observed_voltage = torch.where(valid & finite_v, x[..., 0], torch.zeros_like(current))
        visible = valid & finite_v
    else:
        if voltage_visible.shape != point_mask.shape:
            raise ValueError("voltage_visible shape does not match point_mask")
        visible = voltage_visible.bool() & valid & finite_v
        observed_voltage = torch.where(visible, x[..., 0], torch.zeros_like(current))

    previous_valid = _previous(valid)
    previous_q = _previous(q)
    previous_current = _previous(current)
    dq = q - previous_q
    ubar = 0.5 * (u + _previous(u))
    same_direction = current * previous_current > 0
    # Adjacent storage positions are required.  Thus a hole is never bridged.
    edge_valid = (valid & previous_valid & same_direction & (dq >= 0)
                  & (ubar.abs() >= CURRENT_EPS_AH_PER_H))
    dt_h = torch.where(edge_valid, dq / ubar.abs().clamp_min(CURRENT_EPS_AH_PER_H),
                       torch.zeros_like(dq))
    segment_start = valid & ~edge_valid
    return {
        "q": q,
        "u": u,
        "current": current,
        "dt_h": dt_h,
        "dq": torch.where(edge_valid, dq, torch.zeros_like(dq)),
        "valid": valid,
        "edge_valid": edge_valid,
        "segment_start": segment_start,
        "qref": safe_ref,
        "voltage": observed_voltage,
        "voltage_visible": visible,
    }


def voltage_prior(
    geometry: Dict[str, torch.Tensor],
    reference_lookup: torch.Tensor,
    tau_Ah: torch.Tensor,
    resistance: torch.Tensor,
    mode_readout: torch.Tensor,
    *,
    feedback_gain: torch.Tensor | None = None,
    closed: bool = True,
) -> Dict[str, torch.Tensor]:
    """Roll out open/closed voltage observation states point by point.

    ``reference_lookup`` is the phase-local ``U_ref`` at each observed point,
    ``[B,100,2,150]``.  ``tau_Ah`` is positive ``[B,5]``.  ``resistance`` is
    ``[B]`` or ``[B,100]`` and ``mode_readout`` is ``[B,2,5]``.  The open
    state is a stable charge-coordinate response

    ``z_prior = exp(-dt/tau) z_prev + (1-exp(-dt/tau)) u``.

    With ``closed=True`` the observed innovation is applied only *after*
    computing ``voltage_prior``.  The feedback gain can be ``[B,5]`` or
    ``[B,2,5]``.  Invalid edges and segment starts reset the state to zero.
    The function returns clean tensors and an innovation mask, so missing V
    is never replaced by a numerical zero and treated as an observation.
    """
    q = geometry["q"]
    u = geometry["u"]
    dt_h = geometry["dt_h"]
    valid = geometry["valid"]
    edge_valid = geometry["edge_valid"]
    if reference_lookup.shape != q.shape:
        raise ValueError("reference_lookup must have shape [B,100,2,150]")
    b, records, phases, points = q.shape
    if tau_Ah.shape != (b, 5) or (tau_Ah <= 0).any():
        raise ValueError("tau_Ah must be positive [B,5]")
    if mode_readout.shape != (b, phases, 5):
        raise ValueError("mode_readout must have shape [B,2,5]")
    if resistance.ndim == 1 and resistance.shape == (b,):
        resistance = resistance[:, None, None, None].expand(-1, records, -1, -1)
    elif resistance.shape == (b, records):
        resistance = resistance[:, :, None, None]
    else:
        raise ValueError("resistance must have shape [B] or [B,100]")
    gain = None
    if feedback_gain is not None:
        if feedback_gain.shape == (b, 5):
            gain = feedback_gain[:, None, :].expand(-1, phases, -1)
        elif feedback_gain.shape == (b, phases, 5):
            gain = feedback_gain
        else:
            raise ValueError("feedback_gain must have shape [B,5] or [B,2,5]")
    voltage = reference_lookup + resistance * u
    innovation = torch.zeros_like(voltage)
    innovation_mask = geometry.get("voltage_visible", valid & torch.isfinite(reference_lookup))
    innovation_mask = innovation_mask & valid & torch.isfinite(reference_lookup)
    if not closed or gain is None:
        # Open propagation is diagonal across modes and can therefore use the
        # repository's differentiable affine scan instead of a Python loop per
        # point.  A zero coefficient at every invalid edge resets a segment.
        from scripts.shared_degradation_state_v1.model import affine_scan

        z_rows = []
        v_rows = []
        for record in range(records):
            z_phase = []
            v_phase = []
            for phase in range(phases):
                delta = dt_h[:, record, phase]
                alpha = torch.exp(-delta[:, None, :] / tau_Ah[:, :, None])
                edge = edge_valid[:, record, phase]
                alpha = torch.where(edge[:, None, :], alpha, torch.zeros_like(alpha))
                forcing = torch.where(
                    edge[:, None, :],
                    (1. - alpha) * u[:, record, phase][:, None, :],
                    torch.zeros_like(alpha),
                )
                z = affine_scan(alpha, forcing).transpose(1, 2)
                vp = reference_lookup[:, record, phase] + (
                    resistance[:, record, 0, 0, None] * u[:, record, phase]
                    + (z * mode_readout[:, phase, None, :]).sum(-1))
                z_phase.append(z)
                v_phase.append(vp)
            z_rows.append(torch.stack(z_phase, 1))
            v_rows.append(torch.stack(v_phase, 1))
        z_prior = torch.stack(z_rows, 1)
        v_prior = torch.stack(v_rows, 1)
        return {"z_prior": z_prior, "voltage_prior": v_prior,
                "innovation": innovation, "innovation_mask": innovation_mask}
    # Closed feedback is a rank-one correction of the diagonal open
    # transition.  The matrix scan keeps the exact ``predict -> innovate ->
    # correct`` order while remaining differentiable and fast enough for a
    # training minibatch.
    z_rows = []
    v_rows = []
    identity = torch.eye(5, dtype=q.dtype, device=q.device)[None]
    for record in range(records):
        z_phase = []
        v_phase = []
        for phase in range(phases):
            delta = dt_h[:, record, phase]
            alpha = torch.exp(-delta[:, None, :] / tau_Ah[:, :, None])
            edge = edge_valid[:, record, phase]
            current_u = u[:, record, phase]
            base = reference_lookup[:, record, phase] + resistance[:, record, 0, 0, None] * current_u
            cvec = mode_readout[:, phase]
            lvec = gain[:, phase]
            mfull = identity - lvec[:, :, None] * cvec[:, None, :]
            visible = innovation_mask[:, record, phase]
            mfull = torch.where(visible[:, :, None, None],
                                mfull[:, None].expand(-1, points, -1, -1),
                                identity[:, None].expand(-1, points, -1, -1))
            # A = M @ diag(alpha), b = M(beta*u) + L(V-base).
            transition = mfull * alpha.transpose(1, 2)[:, :, None, :]
            beta_u = (1. - alpha) * current_u[:, None, :]
            forcing = torch.matmul(mfull, beta_u.transpose(1, 2)[..., None]).squeeze(-1)
            observed = torch.where(torch.isfinite(geometry["voltage"][:, record, phase]),
                                   geometry["voltage"][:, record, phase],
                                   torch.zeros_like(base))
            forcing = forcing + torch.where(visible[..., None],
                                             lvec[:, None, :] * (observed - base)[..., None],
                                             torch.zeros_like(forcing))
            transition = torch.where(edge[:, :, None, None], transition,
                                     torch.zeros_like(transition))
            forcing = torch.where(edge[:, :, None], forcing, torch.zeros_like(forcing))
            z_closed = _matrix_affine_scan(transition, forcing)
            previous = torch.cat((torch.zeros_like(z_closed[:, :1]), z_closed[:, :-1]), dim=1)
            z_prior_phase = alpha.transpose(1, 2) * previous + beta_u.transpose(1, 2)
            z_prior_phase = torch.where(edge[:, :, None], z_prior_phase, torch.zeros_like(z_prior_phase))
            vp = reference_lookup[:, record, phase] + resistance[:, record, 0, 0, None] * current_u
            vp = vp + (z_prior_phase * cvec[:, None, :]).sum(-1)
            innovation[:, record, phase] = torch.where(visible, observed - vp,
                                                        torch.zeros_like(vp))
            z_phase.append(z_prior_phase)
            v_phase.append(vp)
        z_rows.append(torch.stack(z_phase, 1))
        v_rows.append(torch.stack(v_phase, 1))
    z_prior = torch.stack(z_rows, 1)
    v_prior = torch.stack(v_rows, 1)
    return {"z_prior": z_prior, "voltage_prior": v_prior,
            "innovation": innovation, "innovation_mask": innovation_mask}
    outputs = []
    for record in range(records):
        for phase in range(phases):
            # Each record and phase is a separate charge-coordinate segment.
            state = torch.zeros((b, 5), dtype=q.dtype, device=q.device)
            for point in range(points):
                if point == 0:
                    state = torch.zeros_like(state)
                e = edge_valid[:, record, phase, point]
                delta = dt_h[:, record, phase, point, None]
                alpha = torch.exp(-delta / tau_Ah.clamp_min(1e-8))
                proposed = alpha * state + (1. - alpha) * u[:, record, phase, point, None]
                state_prior = torch.where(e[:, None], proposed, torch.zeros_like(proposed))
                v_prior = reference_lookup[:, record, phase, point] + (
                    resistance[:, record, 0, 0] * u[:, record, phase, point]
                    + (state_prior * mode_readout[:, phase]).sum(-1))
                outputs.append((record, phase, point, state_prior, v_prior))
                visible = innovation_mask[:, record, phase, point]
                if closed and gain is not None:
                    residual = torch.where(visible,
                                           torch.where(torch.isfinite(geometry["voltage"][:, record, phase, point]),
                                                       geometry["voltage"][:, record, phase, point],
                                                       torch.zeros_like(v_prior))
                                           - v_prior,
                                           torch.zeros_like(v_prior))
                    state = state_prior + gain[:, phase] * residual[:, None]
                    innovation[:, record, phase, point] = torch.where(visible, residual,
                                                                      torch.zeros_like(residual))
                else:
                    state = state_prior
                voltage[:, record, phase, point] = v_prior
    # The explicit loops above preserve the recurrence and remain differentiable.
    z_prior = torch.zeros((b, records, phases, points, 5), dtype=q.dtype, device=q.device)
    v_prior = torch.zeros_like(voltage)
    for record, phase, point, state, vp in outputs:
        z_prior[:, record, phase, point] = state
        v_prior[:, record, phase, point] = vp
    return {"z_prior": z_prior, "voltage_prior": v_prior,
            "innovation": innovation, "innovation_mask": innovation_mask}


def xsafe_voltage(geometry, reference_lookup, resistance, mode_readout, record, phase, point):
    """Read observed V if supplied by the caller through ``geometry['voltage']``."""
    if "voltage" not in geometry:
        raise ValueError("closed observer requires geometry['voltage']")
    observed = geometry["voltage"][:, record, phase, point]
    return torch.where(torch.isfinite(observed), observed, torch.zeros_like(observed))


