"""Serial, resumable M5 factorial. No post-training deletions or future tuning."""
import argparse
import hashlib
import os
import random
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CC = ROOT / "cache/m0_toolchain/cc"
if not CC.exists():
    original = ROOT.parent / "_m0_anchored_mamba2_worktree/cache/m0_toolchain/cc"
    if original.exists():
        CC.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, CC)
        CC.chmod(0o755)
if CC.exists():
    os.environ.setdefault("CC", str(CC))
import numpy as np
import torch
from torch.utils.data import DataLoader
from m5_common import *
from src.models.m5_local_gating import M5Model, VARIANTS, spec
from src.models.m0_anchored_mamba2 import masked_future_mse, query_indices
from run_m0_anchored_mamba2 import environment


def evaluate(model, loader):
    model.eval()
    rows = []
    with torch.no_grad():
        for raw in loader:
            b = batch_device(raw, "cuda")
            out = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
            full = model.full_trajectory(out)
            if not torch.isfinite(full).all():
                raise RuntimeError("NONFINITE_EVALUATION")
            rows.extend(metric_rows(full.cpu().numpy(), b["target"].cpu().numpy(), b["target_mask"].cpu().numpy(), b["battery_id"], b["dataset"]))
    return rows, summarize(rows)


def preflight():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT.parent / "_m0_anchored_mamba2_worktree/cache/m0_test_dependencies"), env.get("PYTHONPATH", "")])
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/test_m5_local_gating.py", "-q", "--junitxml=audit/M5_TEST_RESULTS.xml"], cwd=ROOT, env=env, capture_output=True, text=True)
    (ROOT / "audit/M5_TEST_RESULTS.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError("M5_PREFLIGHT_FAILED")
    suite = ET.parse(ROOT / "audit/M5_TEST_RESULTS.xml").getroot().find("testsuite")
    assert all(int(suite.get(k, "0")) == 0 for k in ("skipped", "errors", "failures"))
    config = read_json(LOCK)
    assert tuple(config["variants"]) == VARIANTS and config["formal_fit_budget"] == 48
    architectures = {}
    for v in VARIANTS:
        set_seed(2024)
        m = M5Model(v)
        active = sum(p.numel() for p in m.parameters() if p.requires_grad)
        architectures[v] = {"active_trainable_parameters": active, "instantiated_parameters": sum(p.numel() for p in m.parameters()),
            "encoder_sha256": module_hash(m.base.core.cycle_encoder), "head_sha256": module_hash(m.base.core.direct_head),
            "control": spec(v), "SSM_carry": False, "receptive_field": 13 if spec(v)["local"] else 1,
            "compensator_parameters": sum(p.numel() for b in m.base.mamba.blocks for p in b.mixer.compensators.parameters()),
            "frozen_inactive_A_log": 16}
    baseline = architectures["A"]["active_trainable_parameters"]
    for value in architectures.values():
        value["relative_parameter_difference"] = (value["active_trainable_parameters"] - baseline) / baseline
        assert abs(value["relative_parameter_difference"]) <= config["capacity_max_relative_error"]
    assert len(set(v["encoder_sha256"] for v in architectures.values())) == len(set(v["head_sha256"] for v in architectures.values())) == 1
    lineage = {f: load_fold(f)[-1] for f in FOLDS}
    old = read_json(ROOT / "audit/M1_PREFLIGHT.json")["lineage"]
    assert lineage == old, "M1/M5 canonical data lineage drift"
    write_json(ROOT / "audit/M5_ARCHITECTURE_AUDIT.json", {"status": "PASS", "architectures": architectures, "capacity_label_access": False,
        "capacity_note": "all trainable tensors have finite nonzero gradients in AMP test; equal counts do not mean equal function classes"})
    write_json(ROOT / "audit/M5_PREFLIGHT.json", {"status": "PASS", "tests": {k: int(suite.get(k, "0")) for k in ("tests", "errors", "failures", "skipped")},
        "source_sha256": code_hashes(), "lock_sha256": sha(LOCK), "environment": environment(), "lineage": lineage, "outer_test": "SEALED_NOT_RUN"})
    print("M5_PREFLIGHT_PASS", flush=True)


def train_cell(variant, fold, seed, fold_data, resume, smoke=False):
    cfg = read_json(LOCK)
    root = run_path(variant, fold, seed) if not smoke else ROOT / "results/m5_local_gating_smoke" / variant / fold / f"seed{seed}"
    if (root / "COMPLETE.json").exists():
        if not resume:
            raise RuntimeError("completed cell exists")
        verify(root)
        return
    root.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    data, train, val, stats, lineage = fold_data
    if smoke:
        train, val = train[:32], val[:16]
    generator = torch.Generator().manual_seed(seed)
    tl = DataLoader(SourceDataset(data, train, stats), batch_size=cfg["batch_size"], shuffle=True, num_workers=0, generator=generator)
    vl = DataLoader(SourceDataset(data, val, stats), batch_size=cfg["batch_size"], shuffle=False, num_workers=0)
    model = M5Model(variant).cuda()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["amp_initial_scale"])
    query = torch.tensor(query_indices(), device="cuda")
    manifest = {"status": "PARTIAL", "variant": variant, "fold": fold, "seed": seed, "scope": "development_source_validation",
        "source_commit": read_json(ROOT / "audit/M5_EXECUTION_SOURCE_COMMIT.json")["head"], "source_sha256": code_hashes(), "lock_sha256": sha(LOCK),
        "lineage": lineage, "environment": environment(), "outer_test_accessed": False, "started_at": time.time(),
        "shared_initial_sha256": {"encoder": module_hash(model.base.core.cycle_encoder), "head": module_hash(model.base.core.direct_head)},
        "initial_full_state_sha256": module_hash(model), "active_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "optimizer_protocol": {k: cfg[k] for k in ("lr", "weight_decay", "batch_size", "max_epochs", "patience", "gradient_clip", "precision", "amp_initial_scale", "amp_overflow_policy")}}
    checkpoint = root / "resume.pt"
    history, orders, overflows = [], [], []
    best, state_best, best_epoch, stale, start_epoch, previous_wall = float("inf"), None, 0, 0, 1, 0
    if checkpoint.exists():
        assert resume
        prior = read_json(root / "run_manifest.json")
        assert all(prior[k] == manifest[k] for k in ("source_sha256", "lock_sha256", "lineage", "shared_initial_sha256", "initial_full_state_sha256"))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["numpy_rng"])
        random.setstate(saved["python_rng"])
        history, orders, overflows = saved["history"], saved["orders"], saved["overflows"]
        best, state_best, best_epoch, stale = saved["best"], saved["state_best"], saved["best_epoch"], saved["stale"]
        start_epoch, previous_wall, manifest = saved["epoch"] + 1, saved["wall"], prior
    write_json(root / "run_manifest.json", manifest)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(start_epoch, (1 if smoke else cfg["max_epochs"]) + 1):
            if stale >= cfg["patience"]:
                break
            model.train()
            losses, order = [], []
            es = time.perf_counter()
            for batch_no, raw in enumerate(tl):
                b = batch_device(raw, "cuda")
                order.extend(b["source_index"].tolist())
                cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                for retry in range(9):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                        loss = masked_future_mse(out.trajectory_queries, b["target"][:, query], b["target_mask"][:, query])
                    if not torch.isfinite(loss):
                        raise RuntimeError("NONFINITE_LOSS")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
                    if torch.isfinite(norm):
                        scaler.step(optimizer)
                        scaler.update()
                        break
                    if retry == 8:
                        raise RuntimeError("AMP_RETRY_BUDGET_EXHAUSTED")
                    overflows.append({"epoch": epoch, "batch": batch_no, "retry": retry + 1, "old_scale": scaler.get_scale(), "new_scale": scaler.get_scale() / 2})
                    scaler.update(new_scale=scaler.get_scale() / 2)
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state_all(cuda_rng)
                losses.append(float(loss.detach().cpu()))
            epoch_s = time.perf_counter() - es
            _, metrics = evaluate(model, vl)
            score = metrics["dataset_macro_mape_percent"]
            if score < best:
                best, best_epoch, stale = score, epoch, 0
                state_best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "source_val_mape_percent": score,
                "train_epoch_seconds": epoch_s, "selected_epoch_so_far": best_epoch,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
            orders.append({"epoch": epoch, "sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()})
            write_csv(root / "training_history.csv", history)
            write_json(root / "training_order_hashes.json", orders)
            write_json(root / "amp_overflow_retries.json", overflows)
            saved = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "generator": generator.get_state(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), "history": history, "orders": orders, "overflows": overflows,
                "best": best, "state_best": state_best, "best_epoch": best_epoch, "stale": stale, "wall": previous_wall + time.perf_counter() - started}
            temp = checkpoint.with_suffix(".tmp")
            torch.save(saved, temp)
            temp.replace(checkpoint)
            manifest.update(status="PARTIAL", last_epoch=epoch, train_wall_s=saved["wall"])
            write_json(root / "run_manifest.json", manifest)
            print(f"{variant}/{fold}/{seed} epoch={epoch} val={score:.6f}", flush=True)
        assert state_best is not None
        model.load_state_dict(state_best)
        torch.save(state_best, root / "selected_model.pt")
        rows, metrics = evaluate(model, vl)
        write_csv(root / "validation_per_battery.csv", rows)
        write_json(root / "validation_metrics.json", metrics)
        manifest.update(status="SMOKE_ONLY" if smoke else "COMPLETE", selected_epoch=best_epoch, epochs_ran=len(history),
                        train_wall_s=previous_wall + time.perf_counter() - started, amp_overflow_count=len(overflows))
        write_json(root / "run_manifest.json", manifest)
        if not smoke:
            names = ("run_manifest.json", "training_history.csv", "training_order_hashes.json", "amp_overflow_retries.json", "validation_per_battery.csv", "validation_metrics.json")
            write_json(root / "COMPLETE.json", {"status": "COMPLETE", "artifacts": {p: sha(root / p) for p in names}, "selected_checkpoint_sha256": sha(root / "selected_model.pt")})
        print(f"CELL_DONE {variant}/{fold}/{seed} {manifest['status']} {best:.6f}", flush=True)
    except BaseException as exc:
        manifest.update(status="PARTIAL", exception=repr(exc))
        write_json(root / "run_manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.preflight:
        preflight()
        return
    cfg, pf = read_json(LOCK), read_json(ROOT / "audit/M5_PREFLIGHT.json")
    assert pf["status"] == "PASS" and pf["source_sha256"] == code_hashes() and pf["lock_sha256"] == sha(LOCK)
    if args.smoke:
        train_cell(args.variant or "A", "HUST", 2024, load_fold("HUST"), args.resume, True)
        return
    for fold in FOLDS:
        fold_data = load_fold(fold)
        assert fold_data[-1] == pf["lineage"][fold]
        for seed in cfg["seeds"]:
            for variant in cfg["variants"]:
                train_cell(variant, fold, seed, fold_data, args.resume)
        del fold_data
    from audit_m5_local_gating import aggregate
    aggregate()


if __name__ == "__main__":
    main()
