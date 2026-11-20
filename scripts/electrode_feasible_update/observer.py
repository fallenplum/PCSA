"""Dual selection on the unchanged historical 72-update observation trajectory.

The soft branch reproduces the original observer. The repaired branch selects
the lowest original fitting objective among geometrically feasible iterates.
The historical seen mask, bounds, initialization and family rule are unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from ..electrode_sensitive_update import electrode as old


KEYS = old.KEYS
FAMILIES = old.FAMILIES
prior_bank = old.prior_bank
visible_segments = old.visible_segments


def _violations(tp, tn, seen):
    values = torch.stack((tp, tn), dim=2)  # sample, phase, electrode(p,n), point
    mask = seen[:, :, None]
    under = torch.where(mask, (old.THETA_MIN-values).clamp_min(0.), 0.)
    over = torch.where(mask, (values-old.THETA_MAX).clamp_min(0.), 0.)
    return under.amax(-1), over.amax(-1), (under > 0).sum(-1), (over > 0).sum(-1)


def _readout(params, q, current, measured, seen, fitting, held, support, bank, family, found=None):
    pred, (tp,tn,dp,dn,signed,relax) = old.voltage(params,q,current,bank,family)
    error = (((pred-measured).square()*held).sum((1,2))/held.sum((1,2)).clamp_min(1)).sqrt()
    in_support = ((tp >= old.THETA_MIN)&(tn >= old.THETA_MIN)
                  &(tp <= old.THETA_MAX)&(tn <= old.THETA_MAX)) | ~seen
    valid = (held.sum((1,2)) >= 3)&in_support.flatten(1).all(1)&torch.isfinite(error)
    if found is not None:
        valid &= found
    cp,cn,li = (params[:,k,None,None].exp() for k in range(3))
    start = params[:,3:5,None]
    j = torch.stack((-tp*dp,-cn/cp*start*dp+signed/cn*dn,li/cp*dp),-1)
    start_grad = -cn/cp*dp-dn
    phases = torch.eye(2,device=q.device,dtype=q.dtype)[None,:,None]
    nuisance = torch.cat((start_grad[...,None]*phases,current[...,None],relax[...,None]),-1)
    a = (.1*j*fitting[...,None]).flatten(1,2).double()
    b = (nuisance*fitting[...,None]).flatten(1,2).double()
    inverse = torch.linalg.pinv(b.mT@b,rtol=1e-10,hermitian=True)
    residual = a-b@(inverse@(b.mT@a))
    information = (residual.mT@residual)/(support*(.01**2+error.square()))[:,None,None]
    eye = torch.eye(3,device=q.device,dtype=information.dtype)
    gain = torch.linalg.solve(eye+information,information)
    return params[:,:3],gain.to(q.dtype),error,valid


@torch.enable_grad()
def fit_dual(points, seen, spans, scale, bank, family):
    """One exact FP32 Adam trajectory, two recorded selection rules, no rescue."""
    q = points[...,2]/scale[:,None,None]
    current = points[...,1]/scale[:,None,None]
    measured = points[...,0]
    held = seen&(torch.arange(old.POINTS,device=q.device)%4 == 1)
    fitting = seen&~held
    support = fitting.sum((1,2)).clamp_min(1)
    phase_span = spans/scale[:,None]
    start = .50-q.new_tensor([1.,-1.])*.35*phase_span/1.6
    guess = q.new_tensor([np.log(1.6),np.log(1.5),np.log(1.55),.0,.0,.025,.015])
    guess = guess[None].repeat(len(q),1)
    guess[:,3:5] = start.clamp(.04,.96)
    limits = q.new_tensor([[np.log(.65),np.log(.65),np.log(.55),.01,.01,0.,0.],
                           [np.log(8.),np.log(8.),np.log(8.),.99,.99,.3,.3]])
    x = guess.clone().requires_grad_(True)
    optimizer = torch.optim.Adam((x,),lr=.025)
    best,best_loss = guess.clone(),torch.full_like(support,float("inf"),dtype=q.dtype)
    feasible_best,feasible_loss = guess.clone(),torch.full_like(best_loss,float("inf"))
    found = torch.zeros(len(q),dtype=torch.bool,device=q.device)
    first_feasible = torch.full_like(support,-1)
    soft_step,feasible_step = torch.full_like(support,-1),torch.full_like(support,-1)
    feasible_count = torch.zeros_like(support)
    shape = (len(q),2,2)
    under_steps = torch.zeros(shape,dtype=torch.int64,device=q.device)
    over_steps = torch.zeros_like(under_steps)
    max_under = q.new_zeros(shape)
    max_over = q.new_zeros(shape)
    for step in range(old.STEPS+1):
        pred,(tp,tn,*_) = old.voltage(x,q,current,bank,family)
        overrun = ((tp-tp.clamp(old.THETA_MIN,old.THETA_MAX)).square()
                   +(tn-tn.clamp(old.THETA_MIN,old.THETA_MAX)).square())
        losses = (((pred-measured).square()+4*overrun)*fitting).sum((1,2))/support
        with torch.no_grad():
            improved = losses < best_loss
            best_loss = torch.where(improved,losses,best_loss)
            best = torch.where(improved[:,None],x,best)
            soft_step = torch.where(improved,step,soft_step)
            under,over,_,_ = _violations(tp,tn,seen)
            feasible = ((tp >= old.THETA_MIN)&(tn >= old.THETA_MIN)
                        &(tp <= old.THETA_MAX)&(tn <= old.THETA_MAX) | ~seen).flatten(1).all(1)
            feasible &= torch.isfinite(losses)
            first_feasible = torch.where(feasible&~found,step,first_feasible)
            found |= feasible
            feasible_count += feasible.long()
            improve_feasible = feasible&(losses < feasible_loss)
            feasible_loss = torch.where(improve_feasible,losses,feasible_loss)
            feasible_best = torch.where(improve_feasible[:,None],x,feasible_best)
            feasible_step = torch.where(improve_feasible,step,feasible_step)
            under_steps += (under > 0).long()
            over_steps += (over > 0).long()
            max_under = torch.maximum(max_under,under)
            max_over = torch.maximum(max_over,over)
        if step != old.STEPS:
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            optimizer.step()
            with torch.no_grad():
                x.clamp_(limits[0],limits[1])
    with torch.no_grad():
        soft = _readout(best,q,current,measured,seen,fitting,held,support,bank,family)
        repaired = _readout(feasible_best,q,current,measured,seen,fitting,held,support,bank,family,found)
        _,(sp,sn,*_) = old.voltage(best,q,current,bank,family)
        su,so,suc,soc = _violations(sp,sn,seen)
        soft_geometry = ((su == 0)&(so == 0)).flatten(1).all(1)
        audit = dict(soft_step=soft_step,feasible_step=feasible_step,first_feasible_step=first_feasible,
                     feasible_iterates=feasible_count,found_feasible=found,soft_geometry_feasible=soft_geometry,
                     seen_points=seen.sum((1,2)),fit_points=fitting.sum((1,2)),held_points=held.sum((1,2)),
                     soft_objective=best_loss,feasible_objective=feasible_loss,
                     soft_valid=soft[3],feasible_valid=repaired[3],soft_held_error=soft[2],
                     feasible_held_error=repaired[2],under_steps=under_steps,over_steps=over_steps,
                     max_under=max_under,max_over=max_over,soft_selected_under=su,soft_selected_over=so,
                     soft_selected_under_points=suc,soft_selected_over_points=soc)
        audit = {key:value.cpu().numpy() for key,value in audit.items()}
    return dict(soft=soft,feasible=repaired),audit


def _features(output, available):
    params,gain,error,valid = output
    valid = valid&available[:,None]
    early = valid[:,:20]
    available = available&(early.sum(1) >= 3)
    valid = valid&available[:,None]
    reference = torch.where(early[...,None],params[:,:20],0.).sum(1)/early.sum(1).clamp_min(1)[:,None]
    eig,axes = torch.linalg.eigh(gain.double().cpu())
    root = (axes*eig.clamp_min(0).sqrt()[...,None,:])@axes.mT
    result = dict(electrode_state=torch.where(valid[...,None],(params-reference[:,None])/.1,0.).cpu(),
                  electrode_gain=torch.where(valid[...,None,None],gain,0.).cpu(),
                  electrode_gain_root=torch.where(valid.cpu()[...,None,None],root.float(),0.),
                  electrode_valid=valid.cpu())
    return result,valid,reference,available


def _combine(full, changed, selected, branch):
    output = list(full[branch])
    if changed is not None:
        for index,value in enumerate(output):
            value = value.clone()
            value[selected] = changed[branch][index]
            output[index] = value
    return tuple(output)


def _record_audit(rows, audit, cell_indices, records, families, stage, ids):
    for j,(cell,record) in enumerate(zip(cell_indices,records)):
        row = dict(cell=str(ids[cell]),record=int(record)+1,stage=stage,family=FAMILIES[int(families[j])])
        for key,value in audit.items():
            item = value[j]
            if np.ndim(item) == 0:
                raw = item.item()
                row[key] = None if isinstance(raw,float) and not np.isfinite(raw) else raw
            else:
                for phase,electrode in np.ndindex(2,2):
                    row[f"{key}_phase{phase}_{('p','n')[electrode]}"] = item[phase,electrode].item()
        rows.append(row)


def extract_dual(pack, held, device, bank):
    n = len(pack["ids"])
    arrays = {branch:{key:[] for key in KEYS} for branch in ("soft","feasible")}
    record_rows,battery_rows,quality_rows = [],[],[]
    branch_stats = {branch:dict(errors=[],spectra=[],counts=[],families=[]) for branch in arrays}
    for first in range(0,n,old.BATCH_CELLS):
        indices = slice(first,first+old.BATCH_CELLS)
        hidden = None if held is None else held[indices].detach().cpu().numpy()
        points,seen,spans,scale,available = old.visible_segments(pack["physical"][indices],pack["point_mask"][indices],hidden)
        m = len(points)
        available = torch.from_numpy(available).to(device)
        points,seen,spans,scale = (torch.from_numpy(x).to(device) for x in (points,seen,spans,scale))
        early_view = (points[:,:20].flatten(0,1),seen[:,:20].flatten(0,1),spans[:,:20].flatten(0,1),scale.repeat_interleave(20))
        family_costs = {branch:[] for branch in arrays}
        for family in range(len(FAMILIES)):
            output,audit = fit_dual(*early_view,bank,torch.full((m*20,),family,device=device))
            for branch in arrays:
                err,ok = output[branch][2].view(m,20),output[branch][3].view(m,20)
                cost = torch.where(ok,err,.5)
                family_costs[branch].append(torch.where(ok.sum(1)>=3,cost.mean(1),torch.inf))
            cells = np.repeat(np.arange(first,first+m),20)
            records = np.tile(np.arange(20),m)
            _record_audit(record_rows,audit,cells,records,np.full(m*20,family),"family_early",pack["ids"])
        costs = {branch:torch.stack(value,-1) for branch,value in family_costs.items()}
        selected = {branch:cost.argmin(-1) for branch,cost in costs.items()}
        branch_available = {branch:available&torch.isfinite(costs[branch]).any(-1) for branch in arrays}
        full_view = (points.flatten(0,1),seen.flatten(0,1),spans.flatten(0,1),scale.repeat_interleave(100))
        full,audit = fit_dual(*full_view,bank,selected["soft"].repeat_interleave(100))
        full = {branch:tuple(value.unflatten(0,(m,100)) for value in values) for branch,values in full.items()}
        cells = np.repeat(np.arange(first,first+m),100)
        records = np.tile(np.arange(100),m)
        _record_audit(record_rows,audit,cells,records,selected["soft"].repeat_interleave(100).cpu().numpy(),"soft_family_full",pack["ids"])
        changed_cells = selected["soft"] != selected["feasible"]
        changed = None
        if changed_cells.any():
            choice = changed_cells.nonzero().squeeze(-1)
            changed_view = (points[choice].flatten(0,1),seen[choice].flatten(0,1),spans[choice].flatten(0,1),scale[choice].repeat_interleave(100))
            changed,changed_audit = fit_dual(*changed_view,bank,selected["feasible"][choice].repeat_interleave(100))
            count = len(choice)
            changed = {branch:tuple(value.unflatten(0,(count,100)) for value in values) for branch,values in changed.items()}
            cells = np.repeat((choice.cpu().numpy()+first),100)
            _record_audit(record_rows,changed_audit,cells,np.tile(np.arange(100),count),
                          selected["feasible"][choice].repeat_interleave(100).cpu().numpy(),"feasible_family_full",pack["ids"])
        outputs = dict(soft=full["soft"],feasible=_combine(full,changed,changed_cells,"feasible"))
        raw_found = audit["found_feasible"].reshape(m,100).copy()
        if changed is not None:
            raw_found[changed_cells.cpu().numpy()] = changed_audit["found_feasible"].reshape(-1,100)
        soft_features,soft_valid,soft_ref,soft_available = _features(outputs["soft"],branch_available["soft"])
        feasible_features,valid,ref,feasible_available = _features(outputs["feasible"],branch_available["feasible"])
        _,fixed_valid,fixed_ref,_ = _features(full["feasible"],branch_available["soft"])
        for branch,features,ok,avail in (("soft",soft_features,soft_valid,soft_available),
                                       ("feasible",feasible_features,valid,feasible_available)):
            for key in KEYS:arrays[branch][key].append(features[key])
            branch_stats[branch]["errors"].append(outputs[branch][2][ok].cpu())
            branch_stats[branch]["spectra"].append(torch.linalg.eigvalsh(outputs[branch][1][ok].double().cpu()).float())
            branch_stats[branch]["counts"].extend(ok.sum(1).cpu().tolist())
            branch_stats[branch]["families"].extend(selected[branch][avail].cpu().tolist())
        for j in range(m):
            paired = soft_valid[j]&valid[j]
            recovered = ~soft_valid[j]&valid[j]
            paired_error = lambda branch:float(outputs[branch][2][j][paired].mean().cpu()*1000) if paired.any() else None
            row = dict(cell=str(pack["ids"][first+j]),scale_available=bool(available[j]),
                       soft_family=FAMILIES[int(selected["soft"][j])],feasible_family=FAMILIES[int(selected["feasible"][j])],
                       family_changed=bool(changed_cells[j]),soft_valid_records=int(soft_valid[j].sum()),
                       feasible_valid_records=int(valid[j].sum()),paired_records=int(paired.sum()),
                       recovered_records=int(recovered.sum()),lost_records=int((soft_valid[j]&~valid[j]).sum()),
                       fixed_family_feasible_records=int(fixed_valid[j].sum()),
                       soft_reference_records=int(soft_valid[j,:20].sum()),feasible_reference_records=int(valid[j,:20].sum()),
                       paired_soft_held_RMSE_mV_mean=paired_error("soft"),paired_feasible_held_RMSE_mV_mean=paired_error("feasible"),
                       recovered_only_held_RMSE_mV_mean=float(outputs["feasible"][2][j][recovered].mean().cpu()*1000) if recovered.any() else None,
                       fixed_family_reference_log_shift_norm=float(torch.linalg.vector_norm(fixed_ref[j]-soft_ref[j]).cpu()) if soft_available[j] else None,
                       final_reference_log_shift_norm=float(torch.linalg.vector_norm(ref[j]-soft_ref[j]).cpu()) if soft_available[j] and feasible_available[j] else None)
            battery_rows.append(row)
            for record in range(100):
                soft_ok,feasible_ok = bool(soft_valid[j,record]),bool(valid[j,record])
                if soft_ok and feasible_ok:group="paired"
                elif not soft_ok and feasible_ok:group="recovered_only"
                elif soft_ok and not feasible_ok:group="lost_after_family_or_reference"
                elif not raw_found[j,record]:group="none_ever_feasible"
                else:group="invalid_reference_family_or_held_support"
                quality_rows.append(dict(cell=str(pack["ids"][first+j]),record=record+1,group=group,
                                         soft_valid=soft_ok,feasible_valid=feasible_ok,
                                         raw_feasible_found=bool(raw_found[j,record]),
                                         soft_family=FAMILIES[int(selected["soft"][j])],
                                         feasible_family=FAMILIES[int(selected["feasible"][j])],
                                         family_changed=bool(changed_cells[j]),
                                         fixed_family_feasible_valid=bool(fixed_valid[j,record]),
                                         held_points=int(audit["held_points"].reshape(m,100)[j,record]),
                                         soft_held_RMSE_mV=float(outputs["soft"][2][j,record].cpu()*1000),
                                         feasible_held_RMSE_mV=float(outputs["feasible"][2][j,record].cpu()*1000)))
    values = {branch:{key:torch.cat(items) for key,items in fields.items()} for branch,fields in arrays.items()}
    stats = {}
    for branch,data in branch_stats.items():
        errors,spectra = torch.cat(data["errors"]),torch.cat(data["spectra"])
        stats[branch] = dict(cells=n,cells_with_observations=sum(count>0 for count in data["counts"]),
                            legal_records=sum(data["counts"]),records_per_cell_median=float(np.median(data["counts"])),
                            reference_family_counts={name:data["families"].count(i) for i,name in enumerate(FAMILIES)},
                            held_voltage_RMSE_mV_median=float(errors.median()*1000) if errors.numel() else None,
                            gain_eigenvalues_ascending_median=spectra.median(dim=0).values.tolist() if spectra.numel() else None)
    return values,stats,dict(records=record_rows,batteries=battery_rows,quality=quality_rows)
