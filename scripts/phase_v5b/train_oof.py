"""Fixed-epoch V5b training. Only completion and timing are printed before all units finish."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from prepare_oof import ARMS, CHECKS, OUT, PREFIX, SEEDS, digest, lite, save
from v5b_models import V5B_MODEL_SPECS, build_v5b_model, count_v5b_params
from scripts.phase4_1.part1_feature_attribution import evaluate_delta_at_S_exact

DEVICE = torch.device("cuda:0")
UNITS = [(k, seed, arm) for seed in SEEDS for k in range(5) for arm in ARMS]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_fold(k, data):
    fold = load(OUT / f"fold{k}.pt")
    fit = fold["fit"]
    held = fold["held"]
    assert np.array_equal(fit, np.flatnonzero(data["fold"] != k))
    assert np.array_equal(held, np.flatnonzero(data["fold"] == k))
    assert not set(data["groups"][fit]) & set(data["groups"][held])
    matrix = torch.from_numpy(lite.build_b3_interp_matrix_fp64().astype(np.float32)).to(DEVICE)
    labels = {key:v[fit] for key,v in data["labels"].items()}
    gram = lite.precompute_cell_prefix_gram({"train": labels},
        torch.as_tensor(data["anchor"][fit], dtype=torch.float32), matrix, DEVICE)
    def subset(idx):
        return {key:v[idx].to(DEVICE) for key,v in data["wave"].items()}
    return dict(stats={key:v.to(DEVICE) for key,v in fold["stats"].items()},
                fit=fit, held=held, train=subset(fit), outer=subset(held),
                tr=fold["tr"].to(DEVICE), ev=fold["ev"].to(DEVICE), gram=gram, matrix=matrix)


def step(model, fold, idx, opt, check=False):
    opt.zero_grad(set_to_none=True)
    ci, si = idx // 4, idx % 4
    lengths = torch.tensor(PREFIX, device=DEVICE)[si]
    width = int(lengths.max())
    bt = lite._build_batch_tensors(fold["train"], fold["tr"], fold["stats"], ci, si, width)
    knots, _ = model.forward_b3_knots(bt["pt_in"], bt["dt_sec"], bt["step_id"], bt["z_raw"],
                                     bt["bypass"], bt["cyc_valid"], bt["x_macro"], lengths)
    main = lite._compute_soh_loss(knots, fold["gram"], ci, si)
    main.backward()
    encoder = model.shared_encoder_params()
    primary = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in encoder]
    for p in encoder:
        p.grad = None
    use = bt["cyc_valid"] & (torch.arange(width, device=DEVICE)[None, :] < lengths[:, None])
    aux = lite._run_aux_packed(model, bt, *torch.where(use))
    aux["loss_aux"].backward()
    secondary = [p.grad if p.grad is not None else torch.zeros_like(p) for p in encoder]
    def norm(grads):
        return math.sqrt(sum(torch.stack([g.square().sum() for g in grads]).tolist()))
    nm, na = norm(primary), norm(secondary)
    cap = min(1., lite.AUX_GRAD_CAP_RATIO*nm/na) if na > 1e-12 and nm > 0 else 0.
    if check:
        assert nm > 0 and na > 0 and aux["n_sup_pts"] > 0
        for layer in model.cycle_backbone.layers:
            positions = [i for i,p in enumerate(encoder) if any(p is q for q in layer.parameters())]
            for grads in (primary, secondary):
                assert norm([grads[i] for i in positions]) > 0
    for p, a, b in zip(encoder, primary, secondary):
        p.grad = a + cap*b
    torch.nn.utils.clip_grad_norm_(model.parameters(), lite.MAX_GRAD_NORM, error_if_nonfinite=True)
    assert torch.isfinite(main.detach()) and torch.isfinite(aux["loss_aux"].detach())
    opt.step()
    return nm, na, cap*na/max(nm, 1e-12)


def optimizer(model):
    groups = lite.build_intramamba_param_groups(model, wd_main=lite.WD_MAIN, wd_b3=lite.WD_B3)
    return torch.optim.AdamW(groups, lr=lite.LR)


def local_check(backbone):
    x = torch.randn(3, 24, 64, device=DEVICE, requires_grad=True)
    mask = torch.arange(24, device=DEVICE)[None,:] < torch.tensor([24, 18, 13],device=DEVICE)[:,None]
    p = [x] + [a for a in backbone.parameters() if a.requires_grad]
    fast = backbone(x, mask)
    ref = backbone.forward_explicit_zero_state_ref(x, mask)
    probe = torch.randn_like(x)*mask.unsqueeze(-1)/100
    ga = torch.autograd.grad((fast*probe).sum(), p)
    gb = torch.autograd.grad((ref*probe).sum(), p)
    torch.testing.assert_close(fast, ref, atol=2e-5, rtol=2e-5)
    for a, b in zip(ga, gb):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        altered = x.clone()
        altered[:, :10] += torch.randn_like(x[:, :10])
        diff = (fast-backbone(altered, mask)).abs()
        assert diff[:2,16].max() == 0 and diff[:2,9].max() > 0 and fast[~mask].abs().max() == 0
    return dict(valid_max=float((fast[mask]-ref[mask]).abs().max().detach()),
                gradient_max=max(float((a-b).abs().max()) for a,b in zip(ga,gb)),
                token16_change=float(diff[:2,16].max()), positive_control=float(diff[:2,9].max()))


def preflight(data):
    fold = load_fold(0, data)
    info = {}
    for name in ARMS:
        torch.manual_seed(7)
        model = build_v5b_model(name, 7, DEVICE)
        stats = count_v5b_params(model)
        for key, val in stats.items():
            assert val == V5B_MODEL_SPECS[name]["expected_"+key], (name,key,val)
        if name == "A0":
            initial = {k:v.clone() for k,v in model.state_dict().items()}
        else:
            for key, value in model.state_dict().items():
                if name == "Local" or not key.startswith("cycle_backbone."):
                    assert torch.equal(value, initial[key]), key
        if name == "Local":
            stats.update(local_check(model.cycle_backbone))
        idx = torch.arange(8, device=DEVICE)
        stats["main_aux_norms_and_ratio"] = step(model, fold, idx, optimizer(model), True)
        info[name] = stats
        print("checked",name,stats,flush=True)
    info["prepared"] = digest(OUT/"prepared.json")
    info["code"] = {p.name:digest(p) for p in Path(__file__).resolve().parent.glob("*.py")
                    if p.name in ("train_oof.py","prepare_oof.py","v5b_models.py")}
    info["gpu"] = torch.cuda.get_device_name(0)
    info["torch"] = torch.__version__
    (OUT/"preflight.json").write_text(json.dumps(info,indent=2))


def score(data, ids, pred):
    split = {k:v[ids] for k,v in data["labels"].items()}
    split.update(file_name=ids, dataset=data["domains"][ids])
    result = []
    for j,s in enumerate(PREFIX):
        ev = evaluate_delta_at_S_exact(pred[:,j].astype(float),split,data["anchor"][ids,j],s)
        result.append(ev["cell"]["eq_cell_chg_mse"]*1e6)
    return np.stack(result,axis=1)


def train(data, k, seed, name, folder, lock):
    fold = load_fold(k, data)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_v5b_model(name, seed, DEVICE)
    opt = optimizer(model)
    n = len(fold["fit"])*4
    total = math.ceil(n/lite.BATCH_SIZE)*lite.EPOCHS
    warmup = max(1,round(lite.WARMUP_FRAC*total))
    def factor(i):
        if i < warmup:
            return (i+1)/warmup
        decay = .5*(1+math.cos(math.pi*(i-warmup)/(total-warmup)))
        return lite.ETA_MIN/lite.LR + (1-lite.ETA_MIN/lite.LR)*decay
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    rng = torch.Generator().manual_seed(seed+10007)
    start, elapsed = 1, 0.
    resume = folder/"resume.pt"
    if resume.exists():
        state = load(resume)
        assert state["lock"] == lock
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.set_state(state["sampler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        start, elapsed = state["epoch"]+1, state["elapsed"]
    t0 = time.monotonic()
    order = hashlib.sha256()
    for epoch in range(start,61):
        model.train()
        perm = torch.randperm(n, generator=rng)
        order.update(perm.numpy().tobytes())
        for batch in perm.to(DEVICE).split(lite.BATCH_SIZE):
            step(model,fold,batch,opt)
            sched.step()
        if epoch in CHECKS:
            outputs = {}
            for role, macro, ids in (("train","tr","fit"),("outer","ev","held")):
                pred,_ = lite._eval_variant_predictions(model,fold[role],fold[macro],fold["stats"],fold["matrix"],DEVICE)
                assert np.isfinite(pred).all()
                outputs[role] = score(data,fold[ids],pred)
                if role == "outer" and epoch == 60:
                    outputs["delta"] = pred
            save(outputs, folder/f"e{epoch}.pt")
        if epoch % 5 == 0 or epoch == 1:
            seconds = time.monotonic()-t0+elapsed
            save(dict(lock=lock,model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                      sampler=rng.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                      epoch=epoch,elapsed=seconds),resume)
            print(folder.name, "epoch",epoch,"sec",round(seconds,1),flush=True)
    assert sched.last_epoch == total
    check = torch.Generator().manual_seed(seed+10007)
    full = hashlib.sha256()
    for epoch in range(1,61):
        perm = torch.randperm(n,generator=check)
        full.update(perm.numpy().tobytes())
    assert torch.equal(check.get_state(),rng.get_state())
    if start == 1:
        assert full.digest() == order.digest()
    done = dict(fold=k,arm=name,seed=seed,epochs=60,steps=total,lock=lock,order=full.hexdigest(),
                files={p.name:digest(p) for p in [resume]+[folder/f"e{e}.pt" for e in CHECKS]})
    tmp = folder/"done.tmp"
    tmp.write_text(json.dumps(done))
    tmp.replace(folder/"done.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check","worker"])
    args = parser.parse_args()
    lite.set_strict_fp32_determinism()
    assert torch.cuda.is_available()
    manifest = json.loads((OUT/"prepared.json").read_text())
    for key, h in manifest["files"].items():
        assert digest(OUT/key) == h
    data = load(OUT/"train.pt")
    if args.action == "check":
        preflight(data)
        return
    gate = json.loads((OUT/"preflight.json").read_text())
    for filename, h in gate["code"].items():
        assert digest(Path(__file__).parent/filename) == h
    assert gate["prepared"] == digest(OUT/"prepared.json")
    lock = digest(OUT/"preflight.json")
    for k,seed,name in UNITS:
        folder = OUT/f"f{k}_s{seed}_{name}"
        folder.mkdir(exist_ok=True)
        with (folder/"worker.lock").open("a") as stream:
            try:
                fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder/"done.json").exists():
                assert json.loads((folder/"done.json").read_text())["lock"] == lock
                continue
            print("start",folder.name,flush=True)
            train(data,k,seed,name,folder,lock)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
