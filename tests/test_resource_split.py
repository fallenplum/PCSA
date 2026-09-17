from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import export_result_pack as exporter
import import_result_pack as importer
import run_li_lodo_matrix as matrix
import run_crosschem_matrix as crosschem


def test_locked_group_counts_and_membership():
    dataset_count = len(matrix.datasets())
    assert dataset_count == 10
    assert matrix.models_for_group("all") == matrix.MANDATORY_MODELS
    assert matrix.models_for_group("baselines") == matrix.EXPECTED_BASELINES
    assert matrix.models_for_group("paper") == matrix.EXPECTED_PAPER
    assert dataset_count * len(matrix.models_for_group("all")) * len(matrix.SEEDS) == 270
    assert dataset_count * len(matrix.models_for_group("baselines")) * len(matrix.SEEDS) == 180
    assert dataset_count * len(matrix.models_for_group("paper")) * len(matrix.SEEDS) == 90
    assert matrix.phases_for_group("all") == (
        matrix.EXPECTED_BASELINES, ("A0-PM",), ("Full",), ("Final",),
    )
    assert matrix.phases_for_group("baselines") == (matrix.EXPECTED_BASELINES,)
    assert matrix.phases_for_group("paper") == (("A0-PM",), ("Full",), ("Final",))


def test_crosschem_retires_gru_and_keeps_dependency_order():
    assert crosschem.models_for_group("paper") == ("A0-PM", "Full")
    assert "Final" not in crosschem.models_for_group("all")
    assert crosschem.phases_for_group("paper") == (("A0-PM",), ("Full",))
    assert len(crosschem.TARGETS) * len(crosschem.models_for_group("paper")) * len(crosschem.SEEDS) == 12


def test_crosschem_paper_prerequisite_does_not_require_server_baselines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(crosschem, "ROOT", tmp_path)
    _write(tmp_path / "results/PAPER_GROUP_COMPLETE.json", b"{}")
    _write(
        tmp_path / "results/LI_LODO_PAPER_K100.json",
        json.dumps({
            "status": "COMPLETE",
            "primary_context_cycles": 100,
            "primary_model_bootstrap": {"A0-PM": {}, "Full": {}},
        }).encode(),
    )
    crosschem.require_li_prerequisite("paper")
    with pytest.raises(SystemExit, match="full-matrix"):
        crosschem.require_li_prerequisite("baselines")


def _write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_done_rejects_smoke_and_accepts_formal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    monkeypatch.setattr(matrix, "DATA", tmp_path / "data")
    monkeypatch.setattr(matrix, "OUTPUTS", tmp_path / "outputs")
    dataset, model, seed = "CALCE", "A0-PM", 42
    fold = tmp_path / "cache/fold_corpora/CALCE.npz"
    split = tmp_path / "data/splits/li_lodo/CALCE.json"
    config = tmp_path / "configs/paper_models.json"
    artifact = tmp_path / "outputs/li_lodo/CALCE/A0-PM/seed42/test_predictions/test_per_cell.csv"
    marker = artifact.parents[1] / "DONE.json"
    for path, value in ((fold, b"fold"), (split, b"{}"), (config, b"{}"), (artifact, b"id,value\na,1\n")):
        _write(path, value)
    base = {
        "status": "complete",
        "data_sha256": _sha(fold),
        "split_sha256": _sha(split),
        "config_sha256": _sha(config),
        "primary_artifact": str(artifact.relative_to(tmp_path)).replace("\\", "/"),
        "primary_artifact_sha256": _sha(artifact),
    }
    _write(marker, json.dumps({**base, "formal_table_eligible": False}).encode())
    assert matrix.done(dataset, model, seed) is False
    _write(marker, json.dumps({**base, "formal_table_eligible": True}).encode())
    assert matrix.done(dataset, model, seed) is True


def test_smoke_audit_is_explicitly_non_formal():
    audit = json.loads((ROOT / "audit/SMOKE_TEST_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["smoke_excluded_from_paper_statistics"] is True
    assert all(cell["formal_table_eligible"] is False for cell in audit["cells"].values())


def test_export_allowlist_excludes_checkpoints_and_arrays(tmp_path: Path):
    cell = tmp_path / "outputs/li_lodo/CALCE/A0-PM/seed42"
    for relative in (
        "DONE.json", "run_manifest.json", "head/summary.json",
        "test_predictions/test_per_cell.csv", "test_predictions/k_slices_per_cell.csv",
        "checkpoints/model.pt", "features.npy",
    ):
        _write(cell / relative, b"small")
    selected = exporter.allowed_cell_files(cell, "A0-PM")
    assert {path.name for path in selected} == {
        "DONE.json", "run_manifest.json", "summary.json", "test_per_cell.csv",
        "k_slices_per_cell.csv",
    }
    assert not any(path.suffix in exporter.FORBIDDEN_SUFFIXES for path in selected)


def test_baseline_export_retains_per_sample_context_rows(tmp_path: Path):
    cell = tmp_path / "outputs/li_lodo/CALCE/DLinear/seed42"
    for relative in (
        "DONE.json", "run_manifest.json", "test_predictions/per_cell.csv",
        "test_predictions/per_sample.csv", "test_predictions/prediction_arrays.npz",
    ):
        _write(cell / relative, b"small")
    selected = exporter.allowed_cell_files(cell, "DLinear")
    assert cell / "test_predictions/per_sample.csv" in selected
    assert cell / "test_predictions/prediction_arrays.npz" not in selected


def _make_pack(path: Path, payload: bytes, commit: str = "abc123", relative: str = "outputs/li_lodo/CALCE/A0-PM/seed42/DONE.json") -> None:
    entry = {
        "relative_path": relative,
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "dataset": "CALCE", "model": "A0-PM", "seed": 42, "stage": "li_lodo",
        "formal_table_eligible": True, "source_git_commit": commit,
    }
    manifest = {
        "schema_version": "result_pack_v1", "group": "paper", "stage": "li_lodo",
        "complete_group": True, "source_git_commit": commit, "entries": [entry],
    }
    with tarfile.open(path, "w:gz") as archive:
        manifest_bytes = json.dumps(manifest).encode()
        manifest_info = tarfile.TarInfo("RESULT_PACK_MANIFEST.json")
        manifest_info.size = len(manifest_bytes)
        archive.addfile(manifest_info, io.BytesIO(manifest_bytes))
        payload_info = tarfile.TarInfo(relative)
        payload_info.size = len(payload)
        archive.addfile(payload_info, io.BytesIO(payload))


def test_import_hash_identical_skip_and_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    local = tmp_path / "local"
    archive = tmp_path / "pack.tar.gz"
    _make_pack(archive, b'{"formal_table_eligible": true}')
    monkeypatch.setattr(importer, "ROOT", local)
    first = importer.import_archive(archive, "abc123")
    assert first["imported_files"] == 1
    second = importer.import_archive(archive, "abc123")
    assert second["identical_files_skipped"] == 1
    target = local / "outputs/li_lodo/CALCE/A0-PM/seed42/DONE.json"
    target.write_bytes(b"different")
    with pytest.raises(RuntimeError, match="RESULT-PACK-CONFLICT"):
        importer.import_archive(archive, "abc123")


def test_import_rejects_hash_mismatch_and_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(importer, "ROOT", tmp_path / "local")
    archive = tmp_path / "unsafe.tar.gz"
    _make_pack(archive, b"payload", relative="outputs/../escape/DONE.json")
    with pytest.raises(RuntimeError, match="Unsafe result-pack path"):
        importer.import_archive(archive, "abc123")

    archive2 = tmp_path / "bad-hash.tar.gz"
    _make_pack(archive2, b"payload")
    with tarfile.open(archive2, "r:gz") as source:
        manifest = json.loads(source.extractfile("RESULT_PACK_MANIFEST.json").read())
    manifest["entries"][0]["sha256"] = "0" * 64
    with tarfile.open(archive2, "w:gz") as target:
        encoded = json.dumps(manifest).encode()
        info = tarfile.TarInfo("RESULT_PACK_MANIFEST.json"); info.size = len(encoded)
        target.addfile(info, io.BytesIO(encoded))
        info = tarfile.TarInfo(manifest["entries"][0]["relative_path"]); info.size = len(b"payload")
        target.addfile(info, io.BytesIO(b"payload"))
    with pytest.raises(RuntimeError, match="hash/size mismatch"):
        importer.import_archive(archive2, "abc123")
