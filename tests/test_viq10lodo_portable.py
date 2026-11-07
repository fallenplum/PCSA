"""Portable cached labels retain source-seal and local identity guards."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pytest

from scripts.viq10lodo import common as c, data


def _synthetic_pack(private):
    directory = private / "data/folds/HUST"
    directory.mkdir(parents=True)
    c.write(directory / "roles.json", dict(train=[], val=[], test=["synthetic_probe"]))
    c.write(directory / "scaler.json", dict(synthetic=True))
    c.write(directory / "reference_scaler.json", dict(synthetic_reference=True))
    scaler_sha = c.sha(directory / "scaler.json")
    values = dict(raw=np.zeros((1, 100, 2, 150, 3), np.float32),
        point_mask=np.ones((1, 100, 2, 150), bool), ids=np.asarray(["synthetic_probe"]),
        domains=np.asarray(["HUST"]), query_records=c.QUERY.copy(),
        scaler_sha256=np.asarray(scaler_sha), target_encoded=np.zeros((1, 5000), np.float32),
        loss_mask=np.zeros((1, 5000), bool), score_mask=np.zeros((1, 5000), bool),
        legacy_score_mask=np.zeros((1, 5000), bool), anchor_label_encoded=np.zeros(1, np.float32),
        anchor_capacity_state=np.ones(1, np.uint8), original_target_mask=np.zeros((1, 5000), bool))
    path = directory / "test.npz"
    c.save_npz(path, **values)
    receipt = dict(status="COMPLETE", fold="HUST", role="test", cells=1,
        archive=dict(path=path.relative_to(private).as_posix(), sha256=c.sha(path)),
        signal_manifest_sha256=data.SIGNAL_MANIFEST_SHA, split_sha256=data.SPLIT_SHAS["HUST"],
        scaler_sha256=scaler_sha, reference_scaler_sha256=c.sha(directory / "reference_scaler.json"),
        field_array_sha256=dict(query_records=data._array_sha(values["query_records"])))
    c.write(directory / "test.json", receipt)
    return receipt


def test_existing_label_pack_does_not_reopen_historical_sources(monkeypatch):
    checks = c.PRIVATE / "portability_checks"
    checks.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checks) as temporary:
        private = Path(temporary).resolve()
        assert private.is_relative_to(checks.resolve())
        receipt = _synthetic_pack(private)
        monkeypatch.setattr(c, "PRIVATE", private)
        with patch.object(c, "verify_source_seal", return_value={"synthetic_seal": True}) as seal, \
             patch.object(data, "_manifest", side_effect=AssertionError("HISTORICAL_MANIFEST_ACCESSED")), \
             patch.object(data, "_states", side_effect=AssertionError("HISTORICAL_SUPPORT_ACCESSED")), \
             patch.object(data, "_bindings", side_effect=AssertionError("PRIVATE_HISTORICAL_LOCATOR_ACCESSED")):
            assert data.prepare_target("HUST") == receipt
            loaded = data.load_pack("HUST", "test")
            np.testing.assert_array_equal(loaded["query_records"], c.QUERY)
            assert seal.call_count >= 2


def test_existing_label_pack_still_requires_source_seal(monkeypatch):
    checks = c.PRIVATE / "portability_checks"
    checks.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checks) as temporary:
        private = Path(temporary).resolve()
        assert private.is_relative_to(checks.resolve())
        _synthetic_pack(private)
        monkeypatch.setattr(c, "PRIVATE", private)
        with patch.object(c, "verify_source_seal", side_effect=RuntimeError("SOURCE_NOT_SEALED")):
            with pytest.raises(RuntimeError, match="SOURCE_NOT_SEALED"):
                data.prepare_target("HUST")
