from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PAPER_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PAPER_ROOT.parent
BUNDLE_NAME = "mentor_progress_20260914"
BUNDLE_ROOT = WORKSPACE / "deliverables" / BUNDLE_NAME
ZIP_PATH = WORKSPACE / "deliverables" / f"{BUNDLE_NAME}.zip"
TEXT_EXTENSIONS = {
    ".py", ".json", ".csv", ".md", ".txt", ".yaml", ".yml",
    ".toml", ".ini", ".sh",
}
FORBIDDEN_EXTENSIONS = {
    ".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz", ".pkl",
    ".pickle", ".parquet", ".zip", ".7z", ".rar",
}
LI_DATASETS = (
    "CALCE", "HUST", "ISU_ILCC", "MATR", "MICH", "RWTH", "SNL",
    "Stanford_2", "Tongji", "UL_PUR",
)
SEEDS = (42, 2024, 3407)
source_rows: list[dict[str, str]] = []


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in TEXT_EXTENSIONS
        and not any(part in {"__pycache__", ".pytest_cache", ".git"} for part in path.parts)
    )


def copy_one(source: Path, destination: Path, category: str) -> None:
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() in FORBIDDEN_EXTENSIONS:
        raise RuntimeError(f"Forbidden large/binary artifact selected: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    source_rows.append({
        "category": category,
        "bundle_path": destination.relative_to(BUNDLE_ROOT).as_posix(),
        "source_path": source.relative_to(WORKSPACE).as_posix(),
    })


def copy_tree(source: Path, destination: Path, category: str) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    for path in sorted(source.rglob("*")):
        if eligible(path):
            copy_one(path, destination / path.relative_to(source), category)


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=PAPER_ROOT, capture_output=True, text=True,
        check=False,
    )
    return result.stdout.strip()


def copy_current_code() -> None:
    destination = BUNDLE_ROOT / "01_current_protocol_code"
    for name in ("src", "scripts", "configs", "tests", "compat"):
        copy_tree(PAPER_ROOT / name, destination / name, "current_code")
    copy_tree(
        PAPER_ROOT / "baselines/BatteryMFormer",
        destination / "baselines/BatteryMFormer",
        "current_baseline_code",
    )
    for name in (
        "README.md", "environment.yml", "requirements-lock.txt", "pytest.ini",
    ):
        copy_one(PAPER_ROOT / name, destination / name, "current_code")
    copy_tree(
        PAPER_ROOT / "data/paper_canonical_data_v1/splits",
        destination / "protocol_splits",
        "current_protocol_splits",
    )


def copy_current_aggregate_results() -> None:
    destination = BUNDLE_ROOT / "02_current_moirai_and_ablation_results"
    copy_tree(PAPER_ROOT / "results", destination / "results", "current_results")
    copy_tree(PAPER_ROOT / "report", destination / "report", "current_reports")
    copy_tree(PAPER_ROOT / "audit", destination / "audit", "current_audits")


def selected_current_output(path: Path) -> bool:
    relative = path.relative_to(PAPER_ROOT / "outputs")
    parts = relative.parts
    if len(parts) < 3 or not eligible(path):
        return False
    stage, dataset, model = parts[:3]
    if stage == "li_lodo" and dataset in LI_DATASETS:
        if model in {"A0-PM", "Full", "Final"}:
            return any(f"seed{seed}" in parts for seed in SEEDS)
        if model in {"A0-FM", "PCSA-NoPattern"}:
            return "seed2024" in parts
        if model == "_shared":
            return path.name.endswith("manifest.json")
    if stage == "crosschem" and dataset in {"Na-ion", "Zn-ion"}:
        if model in {"A0-PM", "Full"}:
            return any(f"seed{seed}" in parts for seed in SEEDS)
        if model in {"A0-FM", "PCSA-NoPattern"}:
            return "seed2024" in parts
        if model == "_shared":
            return path.name.endswith("manifest.json")
    return False


def copy_current_run_evidence() -> None:
    source = PAPER_ROOT / "outputs"
    destination = BUNDLE_ROOT / "03_current_run_level_evidence"
    for path in sorted(source.rglob("*")):
        if selected_current_output(path):
            copy_one(
                path,
                destination / path.relative_to(source),
                "current_run_evidence",
            )


def copy_historical_results() -> None:
    selections = (
        (
            WORKSPACE / "experiments/tsfm_paperlock_v1/family_exclusive_official_baselines",
            BUNDLE_ROOT / "04_historical_li_three_fold_baselines_seed2024/family_exclusive_official_baselines",
            "historical_li_baselines",
        ),
        (
            WORKSPACE / "experiments/tsfm_paperlock_v1/family_exclusive_batterymformer",
            BUNDLE_ROOT / "04_historical_li_three_fold_baselines_seed2024/family_exclusive_batterymformer",
            "historical_li_batterymformer",
        ),
        (
            WORKSPACE / "experiments/tsfm_paperlock_v1/cross_chemistry_baselines_repaired_v1",
            BUNDLE_ROOT / "05_historical_nazn_transfer/cross_chemistry_baselines_repaired_v1",
            "historical_crosschem_baselines",
        ),
        (
            WORKSPACE / "experiments/tsfm_paperlock_v1/cross_chemistry_zero_shot_v1",
            BUNDLE_ROOT / "05_historical_nazn_transfer/cross_chemistry_zero_shot_v1",
            "historical_crosschem_moirai",
        ),
    )
    for source, destination, category in selections:
        copy_tree(source, destination, category)

    historical_code = BUNDLE_ROOT / "06_historical_experiment_code"
    script_names = (
        "run_batterymformer_official_baselines.py",
        "summarize_family_exclusive_official_baselines.py",
        "compare_candidate_a_official_baselines_family_exclusive.py",
        "build_cross_chemistry_zero_shot_corpora.py",
        "run_cross_chemistry_zero_shot_seed.py",
        "evaluate_cross_chemistry_zero_shot.py",
        "finalize_cross_chemistry_zero_shot.py",
        "evaluate_official_baseline_cross_chemistry.py",
        "summarize_cross_chemistry_baselines_repaired.py",
        "write_cross_chemistry_repaired_report.py",
        "pretrain_moirai_battery_lora.py",
        "extract_moirai_cycle_features_v1.py",
        "run_moirai_battery_adapter_probe.py",
        "run_integrated_causal_pcsa.py",
    )
    for name in script_names:
        copy_one(
            WORKSPACE / "scripts" / name,
            historical_code / "scripts" / name,
            "historical_code",
        )
    copy_tree(
        WORKSPACE / "third_party/BatteryMFormer",
        historical_code / "third_party/BatteryMFormer",
        "historical_baseline_code",
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_bundle_documents() -> None:
    status = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "paper_repository": str(PAPER_ROOT),
        "paper_git_commit": git_value("rev-parse", "HEAD"),
        "paper_git_branch": git_value("branch", "--show-current"),
        "current_protocol": {
            "moirai_li_lodo": {
                "status": "COMPLETE",
                "completed": 90,
                "total": 90,
                "definition": "10 Li datasets x 3 models (A0-PM, Full, retired Final) x 3 seeds",
            },
            "moirai_nazn": {
                "status": "COMPLETE",
                "completed": 12,
                "total": 12,
                "definition": "2 chemistries x 2 models (A0-PM, Full) x 3 seeds",
            },
            "mechanism_ablation": {
                "status": "COMPLETE",
                "completed": 24,
                "total": 24,
                "definition": "Li 10 LODO plus Na/Zn, A0-FM and PCSA-NoPattern, seed2024",
            },
            "formal_li_baselines": {
                "status": "NOT_RUN",
                "completed": 0,
                "total": 180,
            },
            "formal_nazn_baselines": {
                "status": "NOT_RUN",
                "completed": 0,
                "total": 36,
            },
        },
        "historical_protocol": {
            "li_three_fold_baselines": {
                "status": "COMPLETE_HISTORICAL_ONLY",
                "folds": ["HUST", "MATR", "Stanford"],
                "seed": 2024,
                "models": [
                    "BatteryMFormer", "CPMLP", "CPTransformer", "PatchTST",
                    "iTransformer", "DLinear",
                ],
                "warning": "Single-seed three-fold historical protocol; not current 10-dataset three-seed K100 LODO.",
            },
            "nazn_baselines": {
                "status": "COMPLETE_WITH_PROTOCOL_WARNINGS",
                "seeds": list(SEEDS),
                "models": ["iTransformer", "CPTransformer", "BatteryMFormer"],
                "warning": "BatteryMFormer config lock failed; historical target exposure prevents a fully pristine claim.",
            },
        },
        "excluded_artifacts": [
            "raw/protected battery data",
            "LoRA and model checkpoints",
            "Moirai feature caches",
            "NPY/NPZ prediction arrays",
            "all pre-existing ZIP archives",
        ],
    }
    status_path = BUNDLE_ROOT / "00_README_AND_STATUS/STATUS_SNAPSHOT.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    source_rows.append({
        "category": "bundle_document",
        "bundle_path": status_path.relative_to(BUNDLE_ROOT).as_posix(),
        "source_path": "generated_from_live_status_audit",
    })

    readme = """# 电池 TSFM/PCSA 实验进度导师汇报包（2026-09-14）

## 先看这里：结果口径

本包把结果分为“当前论文协议”和“历史探索协议”。二者不可直接拼成同一张可发表主表。

### 当前论文协议：已完成

| 实验组 | 完成度 | 主指标/范围 |
|---|---:|---|
| Moirai Li LODO 三种子 | 90/90 | 10 个 Li 数据集；A0-PM、Full、历史 Final；K=100 主指标 |
| Moirai Na/Zn 三种子迁移 | 12/12 | Na/Zn；A0-PM、Full；K=100 主指标 |
| 特征 vs 算法机制消融 | 24/24 | A0-FM、PCSA-NoPattern；seed=2024；Li/Na/Zn |

Li K=100 dataset-macro MAPE：A0-PM 4.993%，Full 3.673%，历史 Final 3.614%。当前最终模型选择为 Full PCSA；Final/GRU 已退出后续实验。

Na/Zn K=100 battery-macro MAPE（mean±std，三种子）：Na A0-PM 6.091±1.394%，Full 0.906±0.083%；Zn A0-PM 14.592±1.363%，Full 13.793±1.042%。Zn 的配对区间跨零，不能声称稳定改善。

机制消融显示：Li/Na 的主要增益更接近结构算法贡献，而非纯特征工程；显式 pattern 分支在 Li 上不确定、Na 上略有负贡献、Zn K=100 上有正贡献。该消融只有一个 seed，不能替代三种子稳定性验证。

### 当前论文协议：尚未完成

- Li baseline：0/180（10 数据集 × 6 baseline × 3 seed）。
- Na/Zn baseline：0/36（2 chemistry × 6 baseline × 3 seed）。

因此本包没有把历史 baseline 改名为“当前同协议 baseline”。

### 历史实验：随包保留但必须标注

- Li baseline 是 HUST/MATR/Stanford 三个 family-exclusive fold、seed=2024 的历史结果，共 6 个模型；它不是三种子，也不是当前 10 数据集固定 K=100 LODO。
- Na/Zn 历史 baseline 包含 iTransformer、CPTransformer、BatteryMFormer 的三种子结果；BatteryMFormer 存在 config-lock fail，且历史开发曾观察目标域，因此只可作进度/诊断材料。

## 目录

- `01_current_protocol_code/`：当前论文仓库代码、配置、测试、baseline vendor、split 清单。
- `02_current_moirai_and_ablation_results/`：正式聚合结果、报告和审计。
- `03_current_run_level_evidence/`：当前 Moirai/消融逐运行 CSV/JSON 证据，不含权重与预测数组。
- `04_historical_li_three_fold_baselines_seed2024/`：历史 Li 三留一 baseline。
- `05_historical_nazn_transfer/`：历史 Na/Zn 迁移及 baseline。
- `06_historical_experiment_code/`：历史实验运行脚本与 baseline 实现。
- `00_README_AND_STATUS/`：状态快照、来源映射、文件哈希清单。

## 安全与复现边界

包内不含原始电池数据、模型权重、LoRA checkpoint、Moirai 特征缓存、NPY/NPZ 预测数组或旧 ZIP。结果文件均保留来源路径；`BUNDLE_MANIFEST.csv` 可用于逐文件 SHA256 校验。
"""
    readme_path = BUNDLE_ROOT / "00_README_AND_STATUS/导师汇报摘要.md"
    readme_path.write_text(readme, encoding="utf-8")
    source_rows.append({
        "category": "bundle_document",
        "bundle_path": readme_path.relative_to(BUNDLE_ROOT).as_posix(),
        "source_path": "generated_from_verified_reports_and_status",
    })


def write_manifests() -> dict[str, object]:
    source_map = BUNDLE_ROOT / "00_README_AND_STATUS/SOURCE_MAP.csv"
    write_csv(source_map, source_rows)

    source_mapped_files = [
        path for path in sorted(BUNDLE_ROOT.rglob("*"))
        if path.is_file()
    ]
    categories = Counter(row["category"] for row in source_rows)
    info = {
        "bundle_name": BUNDLE_NAME,
        "source_mapped_files": len(source_mapped_files),
        "source_mapped_bytes": sum(path.stat().st_size for path in source_mapped_files),
        "category_counts": dict(sorted(categories.items())),
        "forbidden_extensions_present": sorted({
            path.suffix.lower() for path in BUNDLE_ROOT.rglob("*")
            if path.is_file() and path.suffix.lower() in FORBIDDEN_EXTENSIONS
        }),
    }
    info_path = BUNDLE_ROOT / "00_README_AND_STATUS/BUNDLE_INFO.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if info["forbidden_extensions_present"]:
        raise RuntimeError(f"Forbidden artifacts entered bundle: {info}")

    files = [
        path for path in sorted(BUNDLE_ROOT.rglob("*"))
        if path.is_file() and path.name != "BUNDLE_MANIFEST.csv"
    ]
    manifest_rows = [{
        "path": path.relative_to(BUNDLE_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    } for path in files]
    manifest_path = BUNDLE_ROOT / "00_README_AND_STATUS/BUNDLE_MANIFEST.csv"
    write_csv(manifest_path, manifest_rows)
    return {
        **info,
        "files_excluding_manifest": len(files),
        "bytes_excluding_manifest": sum(path.stat().st_size for path in files),
    }


def make_and_verify_zip() -> dict[str, object]:
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(BUNDLE_ROOT.rglob("*")):
            if path.is_file():
                archive.write(path, Path(BUNDLE_NAME) / path.relative_to(BUNDLE_ROOT))
    with zipfile.ZipFile(ZIP_PATH) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP CRC verification failed")
        names = set(archive.namelist())
        disk_files = {
            (Path(BUNDLE_NAME) / path.relative_to(BUNDLE_ROOT)).as_posix()
            for path in BUNDLE_ROOT.rglob("*") if path.is_file()
        }
        if names != disk_files:
            raise RuntimeError("ZIP member list differs from bundle directory")
        manifest_name = f"{BUNDLE_NAME}/00_README_AND_STATUS/BUNDLE_MANIFEST.csv"
        if manifest_name not in names:
            raise RuntimeError("ZIP is missing BUNDLE_MANIFEST.csv")
        manifest_path = BUNDLE_ROOT / "00_README_AND_STATUS/BUNDLE_MANIFEST.csv"
        with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
            manifest_rows = list(csv.DictReader(handle))
        for row in manifest_rows:
            member = f"{BUNDLE_NAME}/{row['path']}"
            payload = archive.read(member)
            if len(payload) != int(row["bytes"]):
                raise RuntimeError(f"ZIP size mismatch for {member}")
            if sha256_bytes(payload) != row["sha256"]:
                raise RuntimeError(f"ZIP SHA256 mismatch for {member}")
    return {
        "zip_path": str(ZIP_PATH),
        "zip_bytes": ZIP_PATH.stat().st_size,
        "zip_sha256": sha256(ZIP_PATH),
        "zip_members": len(names),
        "crc_check": "PASS",
        "member_set_check": "PASS",
        "manifest_hash_check": "PASS",
        "manifest_hash_entries": len(manifest_rows),
    }


def main() -> int:
    if BUNDLE_ROOT.exists() or ZIP_PATH.exists():
        raise SystemExit(
            f"Refusing to overwrite existing bundle: {BUNDLE_ROOT} or {ZIP_PATH}"
        )
    BUNDLE_ROOT.mkdir(parents=True)
    copy_current_code()
    copy_current_aggregate_results()
    copy_current_run_evidence()
    copy_historical_results()
    write_bundle_documents()
    info = write_manifests()
    verification = make_and_verify_zip()
    print(json.dumps({**info, **verification}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
