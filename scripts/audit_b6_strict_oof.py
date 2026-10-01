"""Validate completed B6 OOF coverage and fit provenance, without retraining."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run_b6_p1_gate_c_strict import FOLDS, FEATURE_ROOT, ROOT, group_for, meta_split


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    evidence = []
    memberships = []
    root = ROOT / "results/b6_gate_c_dev"
    for fold in FOLDS:
        raw = np.load(FEATURE_ROOT / fold / "features/moirai_features.npz", allow_pickle=False)
        source = np.flatnonzero(raw["split"] == "train")
        oof = np.load(root / fold / "source_train_oof.npz", allow_pickle=False)
        assert np.array_equal(source, oof["source_rows"]), f"OOF source coverage: {fold}"
        assert len(np.unique(raw["file_name"][source])) == len(source), f"Duplicate ids: {fold}"
        for key in ("b0_prediction", "b5_prediction", "b0_prefix", "b5_coefficients", "alpha_mse"):
            assert len(oof[key]) == len(source) and np.isfinite(oof[key]).all(), (fold, key)
        groups = np.asarray([group_for(str(raw["file_name"][i])) for i in source])
        for inner in range(3):
            held = source[groups == inner]
            fit, meta = meta_split(source[groups != inner], raw["file_name"])
            cache = root / fold / f"inner{inner}/inner_feature.npz"
            split = np.load(cache, allow_pickle=False)["split"]
            assert (split[held] == "test").all()
            assert np.array_equal(np.flatnonzero(split == "train"), np.sort(fit))
            assert np.array_equal(np.flatnonzero(split == "val"), np.sort(meta))
            assert not set(fit) & set(meta) and not set(held) & set(np.r_[fit, meta])
            for role, indices in (("fit", fit), ("meta", meta), ("heldout", held)):
                memberships.extend({"fold": fold, "inner": inner, "battery_id": str(raw["file_name"][i]), "global_index": int(i), "role": role} for i in indices)
            cache_hash = sha256(cache)
            for branch in ("B0", "B5_init1_b4_projection", "B5_init2_deterministic_random"):
                out = root / fold / f"inner{inner}" / branch
                summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
                manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf8"))
                assert manifest["status"] == "complete" and manifest["feature_sha256"] == cache_hash
                assert summary["test_status"] == "sealed_not_evaluated" and summary["test_metrics"] is None
                assert summary["seed"] == 2024 and summary["total_epochs"] > 1
                assert summary["outer_test"] == "sealed"
                assert (out / "training_history.csv").is_file() and (out / "best_model.pt").is_file()
                if branch != "B0":
                    assert Path(manifest["mean_residual_path"]).resolve() == (root / fold / f"inner{inner}/basis_fit_only/mean_residual.npy").resolve()
                    assert manifest["train_count"] == len(fit) and manifest["validation_count"] == len(meta)
                else:
                    assert manifest["fold_split_counts"]["train"] == len(fit) and manifest["fold_split_counts"]["val"] == len(meta)
                evidence.append({"fold": fold, "inner": inner, "branch": branch, "status": "PASS", "total_epochs": summary["total_epochs"], "best_epoch": summary["best_epoch"], "fit_wall_seconds": summary["seconds"], "peak_vram_mb": summary.get("peak_vram_mb"), "gpu_kernel_seconds": None, "feature_sha256": cache_hash, "checkpoint_sha256": sha256(out / "best_model.pt")})
    payload = {"protocol": "B6_DSAD_V1_STRICT_OOF_AUDIT", "status": "PASS", "fit_count": len(evidence), "fold_count": len(FOLDS), "fit_wall_seconds_sum": sum(r["fit_wall_seconds"] for r in evidence), "maximum_reported_peak_vram_mb": max(r["peak_vram_mb"] for r in evidence if r["peak_vram_mb"] is not None), "resource_measurement_limit": "B0 peak VRAM and separate GPU kernel time were not instrumented; null is not zero. Fit wall times are GPU-based runner elapsed times, not kernel profiling.", "checks": ["OOF exactly covers each locked source-train row", "battery ids unique within each configuration", "fit/meta/heldout disjoint with fixed deterministic hash", "heldout rows assigned test and never evaluated during fitting", "all 36 fits complete with sealed test metrics", "fit manifest hashes match exact inner split feature caches", "B5 mean/basis paths are inner-fit-local", "all OOF branch predictions and alpha labels finite"], "fits": evidence, "outer_test": "sealed_not_evaluated"}
    path = ROOT / "audit/B6_STRICT_OOF_AUDIT.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")
    with (root / "battery_memberships.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fold", "inner", "battery_id", "global_index", "role"])
        writer.writeheader(); writer.writerows(memberships)
    (ROOT / "audit/B6_STRICT_OOF_AUDIT.md").write_text(f"# B6 严格 OOF 完成审计\n\n**PASS**：4 配置 × 3 inner folds × (1 B0 + 2 B5) = {len(evidence)} fits。\n\n拟合 wall time 总和：{payload['fit_wall_seconds_sum']/3600:.4f} 小时；已记录的最大峰值显存：{payload['maximum_reported_peak_vram_mb']:.2f} MiB。\n\n优势：电池级留出、fit/meta/heldout 互斥、完整 OOF 覆盖、实际完成 manifest/hash 可追溯。\n\n劣势（风险）：独立 GPU kernel time 与 B0 峰值显存未测量，JSON 为 null；该审计证明完成与数据边界，不证明 B6 性能。\n\n置信度：高（由完整预测数组、36 个完成 manifest 与精确 split cache 验证）。\n", encoding="utf8")
    print(json.dumps({k: v for k, v in payload.items() if k != "fits"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
