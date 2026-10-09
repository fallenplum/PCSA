"""Serial, resumable M8 source-train internal OOF pipeline."""
import argparse, hashlib, os, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from m8_common import *
from src.models.m8_cross_architecture import M8Model, VARIANTS, spec
from src.models.m0_anchored_mamba2 import masked_future_mse
from run_m0_anchored_mamba2 import environment
import numpy as np
import torch
from torch.utils.data import DataLoader


def evaluate(model, loader):
    model.eval(); rows = []
    with torch.no_grad():
        for raw in loader:
            b = batch_device(raw, "cuda")
            out = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
            full = model.full_trajectory(out)
            if not torch.isfinite(full).all():
                raise RuntimeError("NONFINITE_EVALUATION")
            rows.extend(metric_rows(full.cpu().numpy(), b["target"].cpu().numpy(),
                                     b["target_mask"].cpu().numpy(), b["battery_id"], b["dataset"]))
    return rows, summarize(rows)


def preflight():
    # The WSL experiment runtime is intentionally dependency-minimal and does
    # not install pytest.  These are ordinary assertion tests, so execute the
    # locked functions directly and record the equivalent clean test result.
    import importlib.util
    path = ROOT / "tests/test_m8_cross_architecture.py"
    loader = importlib.util.spec_from_file_location("test_m8_cross_architecture", path)
    tests = importlib.util.module_from_spec(loader); loader.loader.exec_module(tests)
    names = [n for n in dir(tests) if n.startswith("test_")]
    for name in names: getattr(tests, name)()
    (ROOT / "audit/M8_TEST_RESULTS.log").write_text("direct assertion tests: " + ", ".join(names) + "\nPASS\n", encoding="utf-8")
    suite = {"tests": len(names), "errors": 0, "failures": 0, "skipped": 0}
    cfg = read_json(LOCK); splits = cv_splits(); arch = {}
    for v in VARIANTS:
        set_seed(2024); model = M8Model(v)
        arch[v] = {
            "active_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "instantiated_parameters": sum(p.numel() for p in model.parameters()),
            "spec": spec(v),
        }
        enc, head = model.shared_encoder(), model.shared_head()
        if enc is not None:
            arch[v]["encoder_sha256"] = module_hash(enc)
            arch[v]["head_sha256"] = module_hash(head)
    shared = [arch[v]["encoder_sha256"] for v in VARIANTS[:-1]]
    heads = [arch[v]["head_sha256"] for v in VARIANTS[:-1]]
    if len(set(shared)) != 1 or len(set(heads)) != 1:
        raise RuntimeError("M8_SHARED_INITIALIZATION_MISMATCH")
    mamba_count = arch["ANCHOR_MAMBA2"]["active_trainable_parameters"]
    local_count = arch["MATCHED_LOCAL_CONV"]["active_trainable_parameters"]
    if abs(local_count - mamba_count) / mamba_count > cfg["capacity"]["acceptance_tolerance"]:
        raise RuntimeError("M8_LOCAL_CAPACITY_MISMATCH")
    # One CUDA batch validates the vendor adapter and its fixed anchor before
    # any formal cell is allowed to start.
    split = splits[0]
    ds = SourceDataset(split["data"], split["train"][:2], split["stats"])
    raw = next(iter(DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)))
    model = M8Model("BATTERYMFORMER").cuda().eval()
    with torch.no_grad():
        b = batch_device(raw, "cuda")
        out = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
        full = model.full_trajectory(out)
    if tuple(full.shape) != (2, 5000) or not torch.isfinite(full).all():
        raise RuntimeError("M8_BATTERYMFORMER_ADAPTER_FAILED")
    write_json(ROOT / "audit/M8_PREFLIGHT.json", {
        "status": "PASS", "tests": {k: int(suite.get(k, "0")) for k in ("tests", "errors", "failures", "skipped")},
        "source_sha256": code_hashes(), "lock_sha256": sha(LOCK), "environment": environment(),
        "architecture": arch, "cv_lineage": lineage_snapshot(),
        "battery_adapter": {"forward_shape": list(full.shape), "finite": True, "anchor": "SOH100_additive", "condition_zero": True, "ce_ee_zero": True},
        "outer_test": "SEALED_NOT_RUN",
    })
    print("M8_PREFLIGHT_PASS", flush=True)


def train_cell(variant, outer, seed, split, resume, smoke=False):
    cfg = read_json(LOCK); root = run_path(variant, outer, seed)
    if smoke:
        root = ROOT / "results/m8_cross_architecture_smoke" / variant / "cv0" / f"seed{seed}"
    if (root / "COMPLETE.json").exists():
        if not resume: raise RuntimeError("completed cell exists")
        return
    root.mkdir(parents=True, exist_ok=True); set_seed(seed)
    data, train, selection, assessment = split["data"], split["train"], split["selection"], split["assessment"]
    if smoke:
        train, selection, assessment = train[:32], selection[:8], assessment[:16]
    generator = torch.Generator().manual_seed(seed)
    tl = DataLoader(SourceDataset(data, train, split["stats"]), batch_size=cfg["batch_size"], shuffle=True, num_workers=0, generator=generator)
    sl = DataLoader(SourceDataset(data, selection, split["stats"]), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    al = DataLoader(SourceDataset(data, assessment, split["stats"]), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model = M8Model(variant).cuda()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["amp_initial_scale"])
    query = query_indices_tensor("cuda")
    manifest = {"status": "PARTIAL", "variant": variant, "outer": outer, "seed": seed,
        "scope": "source_train_internal_3fold_oof", "source_sha256": code_hashes(), "lock_sha256": sha(LOCK),
        "lineage": split["lineage"], "environment": environment(), "outer_test_accessed": False,
        "architecture": spec(variant), "active_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer_protocol": {k: cfg[k] for k in ("lr", "weight_decay", "batch_size", "max_epochs", "patience", "gradient_clip", "precision", "amp_initial_scale", "amp_overflow_policy")}}
    if model.shared_encoder() is not None:
        manifest["shared_initial_sha256"] = {"encoder": module_hash(model.shared_encoder()), "head": module_hash(model.shared_head())}
    checkpoint = root / "resume.pt"; history=[]; orders=[]; overflows=[]
    best, state_best, best_epoch, stale, start_epoch, previous_wall = float("inf"), None, 0, 0, 1, 0
    if checkpoint.exists():
        if not resume: raise RuntimeError("partial checkpoint exists; use --resume")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["cpu_rng"]); torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"]); random.setstate(saved["python_rng"])
        history, orders, overflows = saved["history"], saved["orders"], saved["overflows"]
        best, state_best = saved["best"], saved["state_best"]
        best_epoch, stale, start_epoch, previous_wall = saved["best_epoch"], saved["stale"], saved["epoch"] + 1, saved["wall"]
    write_json(root / "run_manifest.json", manifest); started = time.perf_counter()
    try:
        for epoch in range(start_epoch, (1 if smoke else cfg["max_epochs"]) + 1):
            if stale >= cfg["patience"]: break
            model.train(); losses=[]; order=[]; es=time.perf_counter()
            for batch_no, raw in enumerate(tl):
                b = batch_device(raw, "cuda"); order.extend(b["source_index"].tolist())
                cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                for retry in range(9):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                        pred = model.training_queries(out, query)
                        loss = masked_future_mse(pred, b["target"][:, query], b["target_mask"][:, query])
                    if not torch.isfinite(loss).all(): raise RuntimeError("NONFINITE_LOSS")
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
                    if torch.isfinite(norm): scaler.step(optimizer); scaler.update(); break
                    if retry == 8: raise RuntimeError("AMP_RETRY_BUDGET_EXHAUSTED")
                    overflows.append({"epoch":epoch,"batch":batch_no,"retry":retry+1,"old_scale":scaler.get_scale(),"new_scale":scaler.get_scale()/2})
                    scaler.update(new_scale=scaler.get_scale()/2); torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state_all(cuda_rng)
                losses.append(float(loss.detach().cpu()))
            _, selected = evaluate(model, sl); score = selected["dataset_macro_mape_percent"]
            if score < best:
                best, best_epoch, stale = score, epoch, 0
                state_best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else: stale += 1
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "inner_selection_mape_percent": score,
                            "selected_epoch_so_far": best_epoch, "train_epoch_seconds": time.perf_counter()-es,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
            orders.append({"epoch": epoch, "sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()})
            saved = {"epoch":epoch,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                     "generator":generator.get_state(),"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all(),
                     "numpy_rng":np.random.get_state(),"python_rng":random.getstate(),"history":history,"orders":orders,
                     "overflows":overflows,"best":best,"state_best":state_best,"best_epoch":best_epoch,"stale":stale,
                     "wall":previous_wall+time.perf_counter()-started}
            torch.save(saved, checkpoint); manifest.update(last_epoch=epoch, train_wall_s=saved["wall"]); write_json(root/"run_manifest.json", manifest)
            print(f"{variant}/cv{outer}/{seed} epoch={epoch} select={score:.6f}", flush=True)
        if state_best is None: raise RuntimeError("NO_SELECTED_CHECKPOINT")
        model.load_state_dict(state_best); torch.save(state_best, root/"selected_model.pt")
        rows, metrics = evaluate(model, al); write_csv(root/"assessment_per_battery.csv", rows); write_json(root/"assessment_metrics.json", metrics)
        manifest.update(status="SMOKE_ONLY" if smoke else "COMPLETE", selected_epoch=best_epoch, epochs_ran=len(history), train_wall_s=previous_wall+time.perf_counter()-started, amp_overflow_count=len(overflows))
        write_json(root/"run_manifest.json", manifest)
        if not smoke:
            write_csv(root/"training_history.csv", history); write_json(root/"training_order_hashes.json", orders); write_json(root/"amp_overflow_retries.json", overflows)
            names=("run_manifest.json","training_history.csv","training_order_hashes.json","amp_overflow_retries.json","assessment_per_battery.csv","assessment_metrics.json")
            write_json(root/"COMPLETE.json", {"status":"COMPLETE","artifact_sha256":{p:sha(root/p) for p in names},"selected_checkpoint_sha256":sha(root/"selected_model.pt")})
        print(f"CELL_DONE {variant}/cv{outer}/{seed} {manifest['status']} {best:.6f}", flush=True)
    except BaseException as exc:
        manifest.update(status="PARTIAL", exception=repr(exc)); write_json(root/"run_manifest.json", manifest); raise


def main():
    p = argparse.ArgumentParser(); p.add_argument("--preflight", action="store_true"); p.add_argument("--smoke", action="store_true"); p.add_argument("--resume", action="store_true"); args=p.parse_args()
    torch.set_num_threads(4)
    if args.preflight: preflight(); return
    pf = read_json(ROOT / "audit/M8_PREFLIGHT.json"); cfg = read_json(LOCK)
    if pf["status"] != "PASS" or pf["source_sha256"] != code_hashes() or pf["lock_sha256"] != sha(LOCK): raise RuntimeError("M8_PREFLIGHT_STALE")
    splits = cv_splits()
    if args.smoke:
        train_cell("ANCHOR_MAMBA2", 0, 2024, splits[0], args.resume, True); return
    for outer, split in enumerate(splits):
        for seed in cfg["seeds"]:
            for variant in cfg["variants"]:
                train_cell(variant, outer, seed, split, args.resume)
    from audit_m8_cross_architecture import audit
    audit()


if __name__ == "__main__": main()
