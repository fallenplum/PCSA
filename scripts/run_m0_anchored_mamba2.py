"""M0 single auditable entry point. P0 -> real P1 -> gated P2 only."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / "cache/m0_toolchain/cc").is_file():
    os.environ.setdefault("CC", str(ROOT / "cache/m0_toolchain/cc"))

import numpy as np
import torch
from torch.utils.data import DataLoader

from m0_common import (OUT, LOCK, FOLDS, SourceDataset, batch_device, code_hashes,
    load_fold, metric_rows, module_hash, read_json, set_seed, sha, summarize, verify_complete, write_csv, write_json)
from src.models.m0_anchored_mamba2 import M0Model, masked_future_mse, query_indices


def environment():
    versions = {}
    for name in ("torch", "numpy", "mamba-ssm", "causal-conv1d", "transformers", "triton"):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    import importlib
    official_sources = {}
    for name in ("mamba_ssm.modules.mamba2", "mamba_ssm.modules.block", "mamba_ssm.models.mixer_seq_simple"):
        try:
            path = Path(importlib.import_module(name).__file__)
            official_sources[name] = {"path": str(path), "sha256": sha(path)}
        except ImportError: official_sources[name] = None
    return {"python": sys.version, "executable": sys.executable, "versions": versions,
        "official_mamba_source": official_sources, "CC": os.environ.get("CC"),
        "CC_wrapper_sha256": sha(Path(os.environ["CC"])) if os.environ.get("CC") and Path(os.environ["CC"]).is_file() else None,
        "compiler_audit_sha256": sha(ROOT / "audit/M0_LOCAL_COMPILER_HEADERS.json") if (ROOT / "audit/M0_LOCAL_COMPILER_HEADERS.json").exists() else None,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "torch_threads": torch.get_num_threads(), "cpu_only": not torch.cuda.is_available()}


def evaluate(model, loader, device, diagnostic=None):
    model.eval(); rows = []
    with torch.no_grad():
        for raw in loader:
            b = batch_device(raw, device)
            if diagnostic is None:
                output = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                full = model.full_trajectory(output)
            else:
                curves, physical, mask = b["curves"].clone(), b["physical"].clone(), b["cycle_mask"].clone()
                # Keep positional slots and the original SOH100 anchor. Window
                # masking zeros content at existing slots, not a variable-K fit.
                if diagnostic.startswith("FIRST_"):
                    n = int(diagnostic.split("_")[1]); curves[:, n:] = 0; physical[:, n:] = 0
                elif diagnostic.startswith("LAST_"):
                    n = int(diagnostic.split("_")[1]); curves[:, :-n] = 0; physical[:, :-n] = 0
                elif diagnostic in {"REVERSE_CONTENT", "SHUFFLE_CONTENT"}:
                    order = torch.arange(99, -1, -1, device=device) if diagnostic == "REVERSE_CONTENT" else torch.randperm(100, generator=torch.Generator().manual_seed(3407)).to(device)
                    curves = curves[:, order]; physical = physical[:, order]
                h = model.encode_history(curves, physical, mask)
                weight = mask.to(h.dtype).unsqueeze(-1)
                pooled = (h * weight).sum(1) / weight.sum(1).clamp_min(1)
                q = model.core.direct_head(pooled) + b["soh_prefix"][:, 99, None]
                from src.models.n1_history_query.model import interpolate_queries
                full = interpolate_queries(q.float(), model.query_positions.float(), 5000)
            if not torch.isfinite(full).all(): raise RuntimeError("NONFINITE_VALIDATION_OUTPUT")
            batch_rows = metric_rows(full.cpu().numpy(), b["target"].cpu().numpy(), b["target_mask"].cpu().numpy(), b["battery_id"], b["dataset"])
            prefix = b["soh_prefix"].float().cpu().numpy()
            hidden = output.history if diagnostic is None else h
            hidden_rms = hidden.float().square().mean(dim=(1, 2)).sqrt().cpu().tolist()
            for i, row in enumerate(batch_rows):
                row["observable_prefix_slope_20_real_soh_per_cycle"] = float(np.polyfit(np.arange(20), prefix[i, -20:] * 0.2 + 0.8, 1)[0])
                row["history_rms"] = hidden_rms[i]
            rows.extend(batch_rows)
    return rows, summarize(rows)


def benchmark(model, device):
    records = []; model.eval()
    for batch_size in (1, 16, 32):
        args = (torch.randn(batch_size, 100, 4, 300, device=device), torch.randn(batch_size, 100, 3, device=device),
                torch.ones(batch_size, 100, dtype=torch.bool, device=device), torch.randn(batch_size, 100, device=device))
        values = []
        with torch.no_grad():
            for _ in range(5): model(*args)
            torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            for _ in range(30):
                start = time.perf_counter(); model(*args); torch.cuda.synchronize(device)
                values.append((time.perf_counter() - start) * 1000)
        records.append({"batch_size": batch_size, "context": 100, "precision": "fp32_evaluation_for_all",
            "iterations": 30, "median_ms": float(np.median(values)),
            "iqr_ms": float(np.percentile(values, 75) - np.percentile(values, 25)),
            "batteries_per_second": batch_size * 1000 / float(np.median(values)),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device), "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
    return records


def shared_hashes(model):
    return {"cycle_encoder": module_hash(model.core.cycle_encoder), "direct_head": module_hash(model.core.direct_head)}


def train_cell(variant, fold, seed, config, resume=False, smoke=False):
    device = torch.device("cuda")
    root = (ROOT / "results/m0_anchored_mamba2_smoke" if smoke else OUT) / variant / fold / f"seed{seed}"
    if (root / "COMPLETE.json").exists():
        if not resume: raise RuntimeError("completed cell exists; use --resume")
        return verify_complete(root)
    root.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    data, train, val, stats, lineage = load_fold(fold)
    if smoke: train, val = train[:32], val[:16]
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(SourceDataset(data, train, stats), batch_size=32, shuffle=True, num_workers=0, generator=generator)
    val_loader = DataLoader(SourceDataset(data, val, stats), batch_size=32, shuffle=False, num_workers=0)
    model = M0Model(variant, config.get("capacity")).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["lr"], weight_decay=config["weight_decay"])
    use_amp = config["precision"] == "amp_float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    query = torch.tensor(query_indices(), device=device)
    checkpoint = root / "resume.pt"
    manifest = {"status": "PARTIAL", "stage": "SMOKE" if smoke else ("P1" if seed == 2024 else "P2"),
        "source_commit": read_json(ROOT / "audit/M0_EXECUTION_SOURCE_COMMIT.json")["head"] if (ROOT / "audit/M0_EXECUTION_SOURCE_COMMIT.json").exists() else "UNCOMMITTED_SMOKE_ONLY",
        "variant": variant, "fold": fold, "seed": seed, "scope": "development_source_validation",
        "lock_sha256": sha(LOCK), "source_sha256": code_hashes(), "initial_shared_sha256": shared_hashes(model),
        "initial_mixer_sha256": module_hash(model.mamba if model.mamba is not None else model.core.history_blocks),
        "initial_full_core_sha256": module_hash(model.core), "environment": environment(),
        "lineage": lineage, "hyperparameters": config, "outer_test_accessed": False,
        "active_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "instantiated_parameters": sum(p.numel() for p in model.parameters()), "started_at": time.time(),
        "checkpoint_artifacts_retained": True, "batch_order_seed": seed}
    first_epoch = 1; best = float("inf"); best_epoch = 0; stale = 0
    history = []; order_hashes = []; best_state = None; previous_wall = 0
    if resume and checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        prior = read_json(root / "run_manifest.json")
        if prior["lock_sha256"] != sha(LOCK) or prior["source_sha256"] != code_hashes() or prior["lineage"] != lineage:
            raise RuntimeError("resume protocol, source or data identity mismatch")
        model.load_state_dict(saved["model"]); optimizer.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator"]); torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"]); np.random.set_state(saved["numpy_rng"])
        first_epoch = saved["epoch"] + 1; best = saved["best"]; best_epoch = saved["best_epoch"]; stale = saved["stale"]
        best_state = saved["best_state"]; history = saved["history"]; order_hashes = saved["order_hashes"]
        previous_wall = saved["wall_seconds"]; manifest = prior
    elif checkpoint.exists():
        raise RuntimeError("partial fit exists; use --resume")
    write_json(root / "run_manifest.json", manifest)
    started = time.perf_counter(); torch.cuda.reset_peak_memory_stats(device)
    max_epochs = 1 if smoke else config["max_epochs"]
    import hashlib
    try:
        for epoch in range(first_epoch, max_epochs + 1):
            if stale >= config["patience"]: break
            model.train(); losses = []; order = []; loader_s = 0; fb_s = 0
            epoch_start = time.perf_counter(); wait_start = epoch_start
            for raw in train_loader:
                loader_s += time.perf_counter() - wait_start
                b = batch_device(raw, device); order.extend(b["source_index"].tolist())
                optimizer.zero_grad(set_to_none=True); torch.cuda.synchronize(device); fb_start = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    output = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                    target, mask = b["target"][:, query], b["target_mask"][:, query]
                    loss = masked_future_mse(output.trajectory_queries, target, mask)
                if not torch.isfinite(loss): raise RuntimeError(f"NONFINITE_LOSS epoch={epoch} batch={len(losses)}")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
                if not torch.isfinite(grad_norm): raise RuntimeError(f"NONFINITE_GRADIENT epoch={epoch} batch={len(losses)}")
                scaler.step(optimizer); scaler.update(); torch.cuda.synchronize(device)
                fb_s += time.perf_counter() - fb_start; losses.append(float(loss.detach().cpu()))
                wait_start = time.perf_counter()
            training_s = time.perf_counter() - epoch_start
            _, metrics = evaluate(model, val_loader, device)
            score = metrics["dataset_macro_mape_percent"]
            if score < best:
                best = score; best_epoch = epoch; stale = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else: stale += 1
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "source_val_mape_percent": score,
                "train_epoch_seconds": training_s, "dataloader_seconds": loader_s, "forward_backward_seconds": fb_s,
                "best_epoch": best_epoch, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
            order_hashes.append({"epoch": epoch, "sha256": hashlib.sha256(np.asarray(order, dtype=np.int64).tobytes()).hexdigest()})
            write_csv(root / "training_history.csv", history); write_json(root / "training_order_hashes.json", order_hashes)
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "generator": generator.get_state(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                "numpy_rng": np.random.get_state(), "epoch": epoch, "best": best, "best_epoch": best_epoch, "stale": stale,
                "best_state": best_state, "history": history, "order_hashes": order_hashes,
                "wall_seconds": previous_wall + time.perf_counter() - started}
            tmp = checkpoint.with_suffix(".tmp"); torch.save(state, tmp); tmp.replace(checkpoint)
            manifest.update({"status": "PARTIAL", "last_epoch": epoch, "best_epoch": best_epoch,
                "train_wall_seconds": state["wall_seconds"]})
            write_json(root / "run_manifest.json", manifest)
            print(json.dumps({"stage": manifest["stage"], "variant": variant, "fold": fold, "seed": seed,
                "epoch": epoch, "loss": history[-1]["train_loss"], "val_mape": score, "epoch_seconds": training_s}), flush=True)
        if best_state is None: raise RuntimeError("no finite selected state")
        model.load_state_dict(best_state)
        train_wall = previous_wall + time.perf_counter() - started
        selected = root / "selected_model.pt"; torch.save(best_state, selected)
        rows, metrics = evaluate(model, val_loader, device)
        write_csv(root / "validation_per_battery.csv", rows); write_json(root / "validation_metrics.json", metrics)
        if smoke:
            manifest.update({"status": "SMOKE_ONLY", "epochs_ran": len(history), "train_wall_seconds": train_wall})
            write_json(root / "run_manifest.json", manifest)
            return manifest, metrics
        diagnostic_rows = []
        for diagnostic in ("FULL_100", "FIRST_25", "FIRST_50", "LAST_25", "LAST_50", "REVERSE_CONTENT", "SHUFFLE_CONTENT"):
            _, result = evaluate(model, val_loader, device, None if diagnostic == "FULL_100" else diagnostic)
            diagnostic_rows.append({"diagnostic": diagnostic, "history_content_policy": "zero normalized evidence, retain all positional slots and SOH100 anchor", **result})
        write_json(root / "inference_diagnostics.json", diagnostic_rows)
        write_json(root / "runtime_profile.json", benchmark(model, device))
        manifest.update({"status": "COMPLETE", "selected_epoch": best_epoch, "epochs_ran": len(history),
            "train_wall_seconds": train_wall, "finished_at": time.time(), "selected_model_sha256": sha(selected),
            "selected_state_sha256": module_hash(model), "peak_allocated_bytes": max(h["peak_allocated_bytes"] for h in history),
            "peak_reserved_bytes": max(h["peak_reserved_bytes"] for h in history)})
        write_json(root / "run_manifest.json", manifest)
        artifacts = ("run_manifest.json", "training_history.csv", "training_order_hashes.json", "validation_per_battery.csv",
                     "validation_metrics.json", "runtime_profile.json", "inference_diagnostics.json")
        write_json(root / "COMPLETE.json", {"status": "COMPLETE", "scope": "development_source_validation",
            "artifact_sha256": {p: sha(root / p) for p in artifacts}, "selected_checkpoint_sha256": sha(selected)})
        return manifest, metrics
    except BaseException as exc:
        manifest.update({"status": "PARTIAL", "exception": repr(exc), "train_wall_seconds": previous_wall + time.perf_counter() - started})
        write_json(root / "run_manifest.json", manifest)
        raise


def capacity_freeze():
    config = read_json(LOCK)
    if config["status"] == "LOCKED_BEFORE_P1": return config
    if any(OUT.glob("**/run_manifest.json")): raise RuntimeError("cannot change protocol after P1 starts")
    set_seed(2024); r0 = M0Model("R0")
    target = sum(p.numel() for p in r0.parameters() if p.requires_grad)
    grid = []
    for expand in config["capacity_grid"]["expand"]:
        for d_state in config["capacity_grid"]["d_state"]:
            try:
                model = M0Model("R3", {"expand": expand, "d_state": d_state})
                params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                grid.append({"expand": expand, "d_state": d_state, "active_trainable_parameters": params,
                    "relative_difference": abs(params - target) / target, "status": "LEGAL"})
            except Exception as exc:
                grid.append({"expand": expand, "d_state": d_state, "status": "BLOCKED", "reason": repr(exc)})
    legal = [r for r in grid if r["status"] == "LEGAL" and r["relative_difference"] <= 0.05]
    selected = min(legal, key=lambda r: (r["relative_difference"], r["active_trainable_parameters"], r["expand"], r["d_state"])) if legal else None
    config["capacity"] = {k: selected[k] for k in ("expand", "d_state")} if selected else None
    if selected: config["variants"] = ["R0", "R1", "R2", "R3"]
    config["status"] = "LOCKED_BEFORE_P1"
    write_json(ROOT / "audit/M0_CAPACITY_CANDIDATE_GRID.json", {"status": "SELECTED" if selected else "NOT_AVAILABLE_CAPACITY_MATCH",
        "label_access": False, "R0_active_parameters": target, "candidates": grid, "selected": selected})
    write_json(LOCK, config)
    return config


def preflight():
    config = capacity_freeze()
    audit = ROOT / "audit"; audit.mkdir(exist_ok=True)
    test_env = dict(os.environ)
    test_env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "cache/m0_test_dependencies"), test_env.get("PYTHONPATH", "")])
    test_env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/test_m0_anchored_mamba2.py", "-q",
        "--junitxml=audit/M0_TEST_RESULTS.xml"], cwd=ROOT, env=test_env, capture_output=True, text=True)
    (audit / "M0_TEST_RESULTS.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    print(result.stdout, flush=True)
    if result.returncode: raise RuntimeError("P0_UNIT_TEST_FAILURE; inspect audit/M0_TEST_RESULTS.log")
    import xml.etree.ElementTree as ET
    suite = ET.parse(audit / "M0_TEST_RESULTS.xml").getroot().find("testsuite")
    if int(suite.get("skipped", "0")): raise RuntimeError("P0_BLOCKED_REQUIRED_TEST_SKIPPED")
    lineage = {}
    for fold in FOLDS:
        _, _, _, _, item = load_fold(fold); lineage[fold] = item
    write_json(audit / "M0_DATA_LINEAGE.json", {"status": "PASS", "folds": lineage})
    architectures = {}; shared = None
    for variant in config["variants"]:
        set_seed(2024); model = M0Model(variant, config["capacity"]).cuda()
        init = shared_hashes(model)
        if shared is None: shared = init
        if init != shared: raise RuntimeError("shared initialization mismatch")
        model.train(); x = (torch.randn(2, 100, 4, 300, device="cuda"), torch.randn(2, 100, 3, device="cuda"),
            torch.ones(2, 100, dtype=torch.bool, device="cuda"), torch.randn(2, 100, device="cuda"))
        model(*x).trajectory_queries.square().mean().backward()
        active = sum(p.numel() for p in model.parameters() if p.grad is not None)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if active != trainable: raise RuntimeError("active trainable count is not observed in backward")
        architectures[variant] = {"instantiated_parameters": sum(p.numel() for p in model.parameters()),
            "active_forward_parameters": active, "trainable_parameters": trainable, "shared_init_sha256": init,
            "learned_position": variant in ("R0", "R2"),
            "module_parameters": {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()},
            "mamba_wrapper": "official Block residual carry and final residual + LayerNorm" if variant != "R0" else None}
        del model; torch.cuda.empty_cache()
    write_json(audit / "M0_ARCHITECTURE_AUDIT.json", {"status": "PASS", "variants": architectures,
        "query_grid_sha256": __import__("hashlib").sha256(query_indices().tobytes()).hexdigest(),
        "target_coordinate": "real SOH = 0.8 + 0.2 * encoded SOH", "anchor_index": 99,
        "first_future_index": 100, "mask_policy": "nonempty contiguous prefix; gaps hard fail; canonical training K100 fully visible"})
    from src.models.n1_history_query.model import N1HistoryQueryModel
    set_seed(2024); original = N1HistoryQueryModel("N1-C0_DIRECT")
    current_hash = module_hash(original)
    old_path = ROOT / "results/t1_target_coordinate_matched/A1_true_anchor/HUST/seed2024/run_manifest.json"
    prior = read_json(old_path)
    write_json(audit / "M0_R0_REPRODUCTION_PROBE.json", {"graph_and_initial_forward_replay": "PASS",
        "initial_core_sha256": current_hash, "historical_initial_sha256": prior["initial_model_state_hash"],
        "historical_initial_identity": current_hash == prior["initial_model_state_hash"],
        "historical_artifact_sha256": sha(old_path), "exact_historical_metric_replay": "NOT_ESTABLISHED",
        "historical_checkpoint_retained": False, "decision": "RETRAIN_R0_ALL_FOLDS_IN_MATCHED_RUNNER",
        "runtime_difference": "historical T1 runtime versions absent in run manifests; WSL official Mamba2 current runtime recorded",
        "precision_difference": "float32 masked reduction now explicit for all candidates; historical function reduced in pred dtype",
        "first_formal_R0_fit_is_reproduction_probe": "HUST seed2024; historical 1.687502513075767 source-val MAPE reference only"})
    protocol = {"status": "PASS", "environment": environment(), "lock_sha256": sha(LOCK), "source_sha256": code_hashes(),
        "tests": {k: int(suite.get(k, "0")) for k in ("tests", "failures", "errors", "skipped")},
        "data_hashes": {fold: {k: row[k] for k in ("corpus_sha256", "split_sha256", "statistics_sha256")} for fold, row in lineage.items()},
        "outer_test_accessed": False, "stage": "P0_ONLY", "p1_fits_completed": 0}
    write_json(audit / "M0_PROTOCOL_AUDIT.json", protocol)
    print(json.dumps({"P0": "PASS", "tests": protocol["tests"], "variants": config["variants"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true"); parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage", choices=("p1", "p2")); parser.add_argument("--resume", action="store_true")
    parser.add_argument("--folds", nargs="+", choices=FOLDS); parser.add_argument("--variants", nargs="+", choices=("R0", "R1", "R2", "R3"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError("BLOCKED_CUDA_UNAVAILABLE")
    if args.preflight: preflight(); return 0
    config = read_json(LOCK)
    if args.smoke:
        for variant in args.variants or config["variants"]:
            train_cell(variant, "HUST", 2024, config, resume=args.resume, smoke=True)
        return 0
    if not args.stage: parser.error("one of --preflight, --smoke or --stage is required")
    p0 = read_json(ROOT / "audit/M0_PROTOCOL_AUDIT.json")
    if p0["status"] != "PASS" or p0["lock_sha256"] != sha(LOCK) or p0["source_sha256"] != code_hashes():
        raise RuntimeError("P0 not passed for current source/protocol")
    from audit_m0_anchored_mamba2 import aggregate
    variants = args.variants or config["variants"]; seeds = [2024]
    if args.stage == "p2":
        aggregate()
        gate = read_json(OUT / "P1_GATE.json")
        if gate["status"] != "M0_P1_PASS_TO_P2": raise RuntimeError("P2_NOT_RUN_P1_GATE_NOT_PASS")
        variants = ["R0", gate["selected_candidate"]]; seeds = [42, 3407]
        if args.variants and set(args.variants) != set(variants): raise RuntimeError("P2 candidate is frozen by P1")
    failures = []
    for seed in seeds:
        for fold in args.folds or FOLDS:
            for variant in variants:
                try: train_cell(variant, fold, seed, config, resume=args.resume)
                except Exception as exc:
                    failures.append({"variant": variant, "fold": fold, "seed": seed, "status": "BLOCKED_CELL", "reason": repr(exc)})
                    write_json(OUT / "FAILURES.json", failures)
                    print(json.dumps(failures[-1]), flush=True)
                    # Numerical or kernel failures invalidate the shared runtime
                    # gate; do not silently alter precision or keep comparing.
                    if "NONFINITE" in str(exc) or "CUDA" in str(exc): break
    aggregate()
    return 1 if failures else 0


if __name__ == "__main__": raise SystemExit(main())
