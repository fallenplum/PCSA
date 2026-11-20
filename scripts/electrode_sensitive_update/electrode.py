"""Fit effective electrode coordinates from permitted voltage observations only."""
from __future__ import annotations



import numpy as np
import torch

from ..shared_degradation_state_v1.data import PRIVATE, ROOT, read, sha
from ..shared_degradation_state_v1.observations import observation_segment

POINTS = 32
BATCH_CELLS = 12
STEPS = 72
THETA_MIN, THETA_MAX = .002, .998
THETA = np.linspace(THETA_MIN, THETA_MAX, 1993)
FAMILIES = ("Mohtat2020", "Chen2020", "Prada2013_hybrid")
KEYS = ("electrode_state", "electrode_gain", "electrode_gain_root", "electrode_valid")
PROBE_ROOT = PRIVATE / "electrode_observability_v1"
PROBE_RECEIPT = ROOT / "research/electrode_observability_v1/ELECTRODE_REFERENCE_REPLAY.json"


def prior_bank(device):
    """Use one replayed pair and two fixed public PyBaMM 25.10.2 candidates."""
    asset = PROBE_ROOT / "ELECTRODE_REFERENCE.npz"
    receipt = read(PROBE_RECEIPT)
    identity = sha(asset)
    if identity != receipt["artifact_sha256"]:
        raise ValueError("Replayed Mohtat OCP archive differs")
    with np.load(asset, allow_pickle=False) as data:
        grid = data["ocp_theta_grid"]
        mohtat = [np.interp(THETA, grid, data[f"ocp_{side}_V"]) for side in ("p", "n")]
    t = THETA
    graphite = (1.9793*np.exp(-39.3631*t) + .2482
                - .0909*np.tanh(29.8538*(t-.1234))
                - .04478*np.tanh(14.9159*(t-.2769))
                - .0205*np.tanh(30.4444*(t-.6103)))
    nmc = (4.4875-.8090*t-.0428*np.tanh(18.5138*(t-.5542))
           -17.7326*np.tanh(15.7890*(t-.3117))+17.5842*np.tanh(15.9308*(t-.3120)))
    lfp = 3.4077-.020269*t+.5*np.exp(-150*t)-.9*np.exp(-30*(1-t))
    bank = np.asarray([mohtat, [nmc, graphite], [lfp, graphite]])
    return torch.as_tensor(bank, dtype=torch.float32, device=device), identity


def visible_segments(physical, mask, held):
    """No interpolation across gaps, phase resets or hidden V observations."""
    if held is None:
        held = np.zeros_like(mask)
    n, records, phases, _, _ = physical.shape
    points = np.zeros((n, records, phases, POINTS, 3), dtype=np.float32)
    seen = np.zeros(points.shape[:-1], dtype=bool)
    spans = np.zeros((n, records, phases), dtype=np.float32)
    for b, k, p in np.ndindex(n, records, phases):
        v, current, charge = physical[b, k, p].T
        valid = mask[b, k, p] & np.isfinite(current) & np.isfinite(charge)
        valid &= current*(1-2*p) > .005
        index = observation_segment(charge, current, valid)
        if len(index) < 16:
            continue
        # Thin in observed sample order and preserve physical Ah and sign.
        sample = index[np.linspace(0, len(index)-1, min(POINTS, len(index))).astype(int)]
        visible = ~held[b, k, p, sample] & np.isfinite(v[sample])
        q = charge[sample]-charge[index[0]]
        if visible.sum() < 12 or len(np.unique(q[visible])) < 10 or q[-1] <= 1e-5:
            continue
        size = len(sample)
        points[b, k, p, :size, 0] = np.where(visible, v[sample], 0.)
        points[b, k, p, :size, 1] = current[sample]
        points[b, k, p, :size, 2] = q
        seen[b, k, p, :size] = visible
        spans[b, k, p] = q[-1]
    # The scale is an observed early-span unit, shared across both phases and all cutoffs.
    # It is not a rated-capacity or SOH estimate.
    scale = np.ones(n, np.float32)
    available = np.zeros(n, dtype=bool)
    for b in range(n):
        values = spans[b, :20].max(-1)
        nonzero = values > 0
        if nonzero.sum() >= 3:
            scale[b] = np.median(values[nonzero])
            available[b] = True
    seen &= available[:, None, None, None]
    return points, seen, spans, scale, available


def evaluate(theta, table, family, electrode):
    grid = (theta.clamp(THETA_MIN, THETA_MAX)-THETA_MIN)*((len(THETA)-1)/(THETA_MAX-THETA_MIN))
    left = grid.long().clamp_max(len(THETA)-2)
    lo = table[family[:, None, None], electrode, left]
    hi = table[family[:, None, None], electrode, left+1]
    return lo+(hi-lo)*(grid-left), (hi-lo)*((len(THETA)-1)/(THETA_MAX-THETA_MIN))


def voltage(params, q, current, table, family):
    cp, cn, li = params[:, :3].exp().unbind(-1)
    signed = q*q.new_tensor([1., -1.])[None, :, None]
    start = params[:, 3:5, None]
    tn = start + signed/cn[:, None, None]
    tp = (li[:, None, None]-cn[:, None, None]*start-signed)/cp[:, None, None]
    vp, dp = evaluate(tp, table, family, 0)
    vn, dn = evaluate(tn, table, family, 1)
    relax = current*(-torch.expm1(-q/.15))
    prediction = vp-vn + params[:, 5, None, None]*current + params[:, 6, None, None]*relax
    return prediction, (tp, tn, dp, dn, signed, relax)


@torch.enable_grad()
def fit(points, seen, spans, scale, bank, family):
    q = points[..., 2]/scale[:, None, None]
    current = points[..., 1]/scale[:, None, None]
    measured = points[..., 0]
    # Held checks are disjoint from the voltage fit. They are not future-SOH targets.
    held = seen & (torch.arange(POINTS, device=q.device) % 4 == 1)
    fitting = seen & ~held
    support = fitting.sum((1, 2)).clamp_min(1)
    phase_span = spans/scale[:, None]
    start = .50 - q.new_tensor([1., -1.])*.35*phase_span/1.6
    guess = q.new_tensor([np.log(1.6), np.log(1.5), np.log(1.55), .0, .0, .025, .015])
    guess = guess[None].repeat(len(q), 1)
    guess[:, 3:5] = start.clamp(.04, .96)
    limits = q.new_tensor([[np.log(.65), np.log(.65), np.log(.55), .01, .01, 0., 0.],
                           [np.log(8.), np.log(8.), np.log(8.), .99, .99, .3, .3]])
    x = guess.clone().requires_grad_(True)
    optimizer = torch.optim.Adam((x,), lr=.025)
    best, best_loss = guess.clone(), torch.full_like(support, float("inf"), dtype=q.dtype)
    for step in range(STEPS+1):
        pred, (tp, tn, *_) = voltage(x, q, current, bank, family)
        overrun = ((tp-tp.clamp(THETA_MIN,THETA_MAX)).square()
                   +(tn-tn.clamp(THETA_MIN,THETA_MAX)).square())
        losses = (((pred-measured).square()+4*overrun)*fitting).sum((1, 2))/support
        with torch.no_grad():
            improved = losses < best_loss
            best_loss = torch.where(improved, losses, best_loss)
            best = torch.where(improved[:, None], x, best)
        if step != STEPS:
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            optimizer.step()
            with torch.no_grad():
                x.clamp_(limits[0],limits[1])
    with torch.no_grad():
        pred, cache = voltage(best, q, current, bank, family)
        tp, tn, dp, dn, signed, relax = cache
        error = (((pred-measured).square()*held).sum((1,2))/held.sum((1,2)).clamp_min(1)).sqrt()
        in_support = ((tp >= THETA_MIN)&(tn >= THETA_MIN)&(tp <= THETA_MAX)&(tn <= THETA_MAX)) | ~seen
        valid = (held.sum((1,2)) >= 3) & in_support.flatten(1).all(1) & torch.isfinite(error)

        cp, cn, li = (best[:, k, None, None].exp() for k in range(3))
        start = best[:, 3:5, None]
        j = torch.stack((-tp*dp, -cn/cp*start*dp + signed/cn*dn, li/cp*dp), -1)
        start_grad = -cn/cp*dp-dn
        phases = torch.eye(2, device=q.device, dtype=q.dtype)[None,:,None]
        nuisance = torch.cat((start_grad[..., None]*phases, current[..., None], relax[..., None]), -1)
        # Projection removes the data-space directions of the two phase starts
        # and current responses. Double precision avoids false rank from cancellation.
        a = (.1*j*fitting[..., None]).flatten(1,2).double()
        b = (nuisance*fitting[..., None]).flatten(1,2).double()
        gram = b.mT @ b
        inverse = torch.linalg.pinv(gram, rtol=1e-10, hermitian=True)
        residual = a-b @ (inverse @ (b.mT @ a))
        information = (residual.mT @ residual) / (support*(.01**2+error.square()))[:, None, None]
        eye = torch.eye(3, device=q.device, dtype=information.dtype)
        gain = torch.linalg.solve(eye+information, information)
        return best[:, :3], gain.to(q.dtype), error, valid


def extract(pack, held, device, bank):
    n = len(pack["ids"])
    output = {k: [] for k in KEYS}
    selected, quality, spectra, counts = [], [], [], []
    for first in range(0, n, BATCH_CELLS):
        indices = slice(first, first+BATCH_CELLS)
        points, seen, spans, scale, available = visible_segments(
            pack["physical"][indices], pack["point_mask"][indices], None if held is None else held[indices].numpy())
        m = len(points)
        available = torch.from_numpy(available).to(device)
        points, seen, spans, scale = (torch.from_numpy(x).to(device) for x in (points,seen,spans,scale))
        # Fit each fixed prior against early observed V only. The later records
        # may not participate in family selection or in the reference center.
        early_view = (points[:, :20].flatten(0,1), seen[:, :20].flatten(0,1),
                      spans[:, :20].flatten(0,1), scale.repeat_interleave(20))
        errors = []
        for family in range(len(FAMILIES)):
            _, _, err, ok = fit(*early_view, bank, torch.full((m*20,),family,device=device))
            err, ok = err.view(m,20), ok.view(m,20)
            cost = torch.where(ok, err, .5)
            errors.append(torch.where(ok.sum(1)>=3, cost.mean(1), torch.inf))
        errors = torch.stack(errors, -1)
        available = available & torch.isfinite(errors).any(-1)
        selected_family = errors.argmin(-1)
        params, gain, err, ok = fit(points.flatten(0,1),seen.flatten(0,1),spans.flatten(0,1),
                                    scale.repeat_interleave(100),bank,selected_family.repeat_interleave(100))
        params, gain, err, ok = (x.unflatten(0,(m,100)) for x in (params,gain,err,ok))
        ok = ok & available[:, None]
        early_ok = ok[:, :20]
        available = available & (early_ok.sum(1) >= 3)
        ok = ok & available[:, None]
        ref = torch.where(early_ok[..., None], params[:, :20], 0.).sum(1)/early_ok.sum(1).clamp_min(1)[:,None]
        output["electrode_state"].append(torch.where(ok[...,None], (params-ref[:,None])/.1, 0.).cpu())
        output["electrode_gain"].append(torch.where(ok[...,None,None], gain, 0.).cpu())
        eig, axes = torch.linalg.eigh(gain.double().cpu())
        root = (axes * eig.clamp_min(0).sqrt()[..., None, :]) @ axes.mT
        output["electrode_gain_root"].append(torch.where(ok.cpu()[...,None,None],root.float(),0.))
        output["electrode_valid"].append(ok.cpu())
        selected.extend(selected_family[available].cpu().tolist())
        quality.append(err[ok].cpu())
        spectra.append(torch.linalg.eigvalsh(gain[ok].double().cpu()).float())
        counts.extend(ok.sum(1).cpu().tolist())
    values = {k: torch.cat(xs, dim=0) for k,xs in output.items()}
    quality, spectra = torch.cat(quality), torch.cat(spectra)
    median = lambda a: a.median(dim=0).values.tolist() if a.numel() else None
    stats = dict(cells=n, cells_with_observations=int(sum(c>0 for c in counts)), legal_records=sum(counts),
                 reference_family_counts={name:selected.count(i) for i,name in enumerate(FAMILIES)},
                 held_voltage_RMSE_mV_median=median(quality*1000),
                 gain_eigenvalues_ascending_median=median(spectra),
                 records_per_cell_median=float(np.median(counts)) if n else None)
    return values, stats
