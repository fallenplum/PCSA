"""Fit only the new electrode projection and optional matrix gate."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from time import perf_counter

import numpy as np
import torch

from ..electrode_sensitive_update.run import geometry_view
from ..shared_degradation_state_v1.data import read, sha, write
from ..voltage_state_mamba import train as pilot


@contextmanager
def feature_views():
    original = pilot.geometry_view
    pilot.geometry_view = geometry_view
    try:
        yield
    finally:
        pilot.geometry_view = original


def selected_score(model, local, geometry, val, device):
    q, a = pilot.predict(model, local, geometry, device)
    return pilot.point_mape(q, val), q, a


def require_frozen(model, frozen):
    if model.parent.training or any(p.requires_grad or p.grad is not None for p in model.parent.parameters()):
        raise ValueError("The selected FlexibleQuery parameters must stay frozen in eval mode")
    if model.parent_state_sha256() != frozen:
        raise ValueError("The selected FlexibleQuery state changed")


def fit(model, unit, source, local, geo, lock, lock_path, fits, device, parent_checkpoint_sha):
    """Reuse parent supervision, batch order, diagnostics and native source selection."""
    train, val = source
    lt, lv, lm = local
    gt, gv, gm = geo
    path = fits / unit["name"]
    path.mkdir(parents=True, exist_ok=True)
    result_path = path / "fit.json"
    selected_path = path / "selected.pt"
    checkpoint_path = path / "resume.pt"
    lock_digest = sha(lock_path)
    frozen = model.parent_state_sha256()
    require_frozen(model, frozen)
    if result_path.exists():
        existing = read(result_path)
        if (existing["unit"]!=unit or existing["lock_sha256"]!=lock_digest
                or existing["parent_checkpoint_sha256"]!=parent_checkpoint_sha
                or existing["frozen_parent_sha256"]!=frozen
                or sha(selected_path)!=existing["selected_checkpoint_sha256"]
                or sha(path/"source_predictions.npz")!=existing["source_predictions_sha256"]):
            raise ValueError("Existing fit does not match the registered unit")
        return existing

    adapter = list(model.adaptation_parameters())
    count = sum(p.numel() for p in adapter)
    if count != lock["trainable_by_arm"][unit["arm"]] or any(not p.requires_grad for p in adapter):
        raise ValueError("Optimizer must contain only the registered electrode adapter parameters")
    optimizer = torch.optim.AdamW(adapter, lr=3e-4, weight_decay=.01, betas=(.9,.999), eps=1e-8)
    steps = lock["max_steps"]
    start, seen, v_seen, time_offset = 0, 0, 0, 0.
    if checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if (saved["lock_sha256"]!=lock_digest or saved["unit"]!=unit
                or saved["frozen_parent_sha256"]!=frozen or saved["parent_checkpoint_sha256"]!=parent_checkpoint_sha):
            raise ValueError("Resume state does not belong to the frozen parent and source lock")
        model.load_state_dict(saved["model"])
        require_frozen(model,frozen)
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["gpu_rng"].cpu(),device)
        start, seen, v_seen, time_offset = (saved[k] for k in ("update","samples","voltage_points","seconds"))
        best, best_update, history = (saved[k] for k in ("best","best_update","history"))
        if not selected_path.exists() or sha(selected_path)!=saved["selected_sha256"]:
            payload = saved["selected_bytes"].cpu().numpy().tobytes()
            if hashlib.sha256(payload).hexdigest()!=saved["selected_sha256"]:
                raise ValueError("Resume and selected adapter recovery bytes differ")
            temporary = selected_path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(selected_path)
    else:
        best, _, _ = selected_score(model,lv,gv,val,device)
        best_update = 0
        history = [dict(update=0, source_native_point_MAPE=best, samples=0, seconds=0.)]
        pilot.atomic_save(selected_path, dict(model=model.state_dict(),update=0))

    began = perf_counter()
    order = pilot.batches(len(train["ids"]),unit["seed"],start)
    metrics = np.zeros(4)
    for step in range(start+1,steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        indices = next(order)
        part, (_,_,vden) = pilot.objective(model,lt,gt,indices,train,pilot.CUTOFFS[(step-1)%3],device)
        grad = torch.nn.utils.clip_grad_norm_(adapter,1.,error_if_nonfinite=True)
        optimizer.step()
        seen += len(indices)
        v_seen += vden
        metrics += part
        if step%pilot.VALIDATE_EVERY and step!=steps:
            continue
        require_frozen(model,frozen)
        mape, _, _ = selected_score(model,lv,gv,val,device)
        if mape < best-pilot.SOURCE_TIE:
            best, best_update = mape, step
            pilot.atomic_save(selected_path,dict(model=model.state_dict(),update=step))
        seconds = time_offset+perf_counter()-began
        history.append(dict(update=step,source_native_point_MAPE=mape,samples=seen,seconds=seconds,
                            last_gradient_norm=float(grad),mean_loss_terms=(metrics/pilot.VALIDATE_EVERY).tolist()))
        metrics.fill(0.)
        write(path/"history.json",history)
        pilot.atomic_save(checkpoint_path,dict(lock_sha256=lock_digest,unit=unit,
            parent_checkpoint_sha256=parent_checkpoint_sha,frozen_parent_sha256=frozen,
            update=step,samples=seen,voltage_points=v_seen,seconds=seconds,best=best,best_update=best_update,
            selected_sha256=sha(selected_path),selected_bytes=torch.frombuffer(bytearray(selected_path.read_bytes()),dtype=torch.uint8),
            history=history,model=model.state_dict(),optimizer=optimizer.state_dict(),
            cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(device)))
        print("SOURCE",unit["name"],step,"MAPE",round(mape,8),"seconds",round(seconds,2),flush=True)

    selected = torch.load(selected_path,map_location=device,weights_only=True)
    model.load_state_dict(selected["model"])
    require_frozen(model,frozen)
    replay, q, a = selected_score(model,lv,gv,val,device)
    if selected["update"]!=best_update or abs(replay-best)>1e-10:
        raise ValueError("Selected adapter failed source prediction replay")
    predictions = path/"source_predictions.npz"
    pilot.atomic_archive(predictions,queries=q,anchor=a,ids=val["ids"])
    diagnostic = pilot.source_voltage(model,lm,gm,device)
    result = dict(status="COMPLETE",unit=unit,lock_sha256=lock_digest,steps=steps,samples=seen,
        train_seconds=history[-1]["seconds"],voltage_targets_seen=v_seen,parameters_trainable=count,
        selected_checkpoint_sha256=sha(selected_path),best_update=best_update,source_native_point_MAPE=replay,
        source_predictions_sha256=sha(predictions),diagnostics=dict(voltage=diagnostic),
        neutral_source_native_point_MAPE=history[0]["source_native_point_MAPE"],
        parent_checkpoint_sha256=parent_checkpoint_sha,frozen_parent_sha256=frozen,
        frozen_parent_exact=True, optimizer_parameter_count=count, resumed=start>0)
    write(result_path,result)
    return result
