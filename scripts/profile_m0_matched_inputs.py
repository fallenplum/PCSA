"""Supplemental resource audit: identical synthetic inputs, no labels/fitting."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from m0_common import OUT, LOCK, FOLDS, array_hash, read_json, sha, verify_complete, write_json
from src.models.m0_anchored_mamba2 import M0Model
from run_m0_anchored_mamba2 import environment


def main():
    torch.set_num_threads(4)
    config = read_json(LOCK); records = []
    templates = {}
    for batch in (1, 16, 32):
        gen = torch.Generator().manual_seed(20261008 + batch)
        curves = torch.randn(batch, 100, 4, 300, generator=gen)
        physical = torch.randn(batch, 100, 3, generator=gen); physical[:, :, 1:] = 0
        mask = torch.ones(batch, 100, dtype=torch.bool)
        prefix = torch.randn(batch, 100, generator=gen)
        templates[batch] = (curves, physical, mask, prefix)
    input_hashes = {str(b): [array_hash(t.numpy()) for t in args] for b, args in templates.items()}
    for variant in config["variants"]:
        for fold in FOLDS:
            run = OUT / variant / fold / "seed2024"
            verify_complete(run)
            torch.cuda.empty_cache()
            model = M0Model(variant, config["capacity"]).cuda().eval()
            model.load_state_dict(torch.load(run / "selected_model.pt", map_location="cpu", weights_only=True))
            for batch, cpu_args in templates.items():
                args = tuple(t.cuda() for t in cpu_args)
                for mode in ("queries128", "trajectory5000"):
                    def infer():
                        result = model(*args)
                        return model.full_trajectory(result) if mode == "trajectory5000" else result.trajectory_queries
                    with torch.no_grad():
                        for _ in range(5): infer()
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                        times = []
                        for _ in range(30):
                            started = time.perf_counter(); infer(); torch.cuda.synchronize()
                            times.append((time.perf_counter() - started) * 1000)
                    records.append({"variant": variant, "fold": fold, "seed": 2024, "batch_size": batch,
                        "mode": mode, "precision": "FP32", "device": "same CUDA GPU", "warmup_iterations": 5,
                        "iterations": 30, "median_ms": float(np.median(times)),
                        "iqr_ms": float(np.percentile(times, 75) - np.percentile(times, 25)),
                        "batteries_per_second": batch * 1000 / float(np.median(times)),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "input_sha256": input_hashes[str(batch)], "selected_checkpoint_sha256": sha(run / "selected_model.pt")})
                del args
            print(f"profiled {variant}/{fold}", flush=True)
            del model
    write_json(ROOT / "audit/M0_MATCHED_INPUT_RUNTIME_PROFILE.json", {"status": "PASS", "scope": "SYNTHETIC_RESOURCE_ONLY",
        "environment": environment(), "lock_sha256": sha(LOCK), "input_sha256": input_hashes, "records": records,
        "training": "original per-cell training wall/epoch/loader/forward-backward measurements retained unchanged",
        "timing_spread": "IQR across 30 technical inference repeats, not battery/domain uncertainty"})


if __name__ == "__main__": main()
