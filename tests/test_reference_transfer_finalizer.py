"""Artificial saved metrics and prediction barriers, without training."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/finalize_reference_transfer.py"
SPEC = importlib.util.spec_from_file_location("reference_transfer_finalizer_tested", PATH)
f = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)


def artificial():
    history = np.ones((2, 100), np.float32)
    values = {"ids": np.array(["fake_a", "fake_b"]), "domains": np.array(["fake_domain", "fake_domain"]),
              "z100": history[:, -1].copy(), "soh_encoded": history}
    query = np.stack((np.linspace(1., -.5, 128), np.linspace(.8, -.8, 128))).astype(np.float32)
    prediction = f.c.old.dense_from_queries(query, history)
    target = np.zeros_like(prediction)
    mask = np.zeros_like(prediction, bool); mask[0, :520] = True; mask[1, :900] = True
    mask[0, 123] = False; mask[1, 149] = False
    # Unsupported future NaNs are legal and may not poison errors/denominators.
    target[~mask] = np.nan
    values.update(target=target, mask=mask)
    pack = {"queries": query, "prediction": prediction, "ids": values["ids"], "domains": values["domains"],
            "anchor_encoded": values["z100"], "query_positions": f.c.old.query_positions().numpy()}
    return pack, values


def test_saved_query_dense_relation_and_independent_fsum_all_windows():
    pack, values = artificial()
    f.verify_saved_prediction(pack, values)
    summary, rows, mask = f.c.old.score_predictions(pack["prediction"], values)
    result = f.independently_check_rows(pack["prediction"], values, rows)
    assert result["checks"] > 100 and result["max_absolute_difference"] < 1e-12
    assert not mask[:, :100].any()
    assert summary["full"]["batteries"] == 2
    for row in rows:
        if row["support"]:
            assert abs(row["mse"]-row["level_mse"]-row["residual_mse"]-row["cross_term"]) < 1e-12


def test_metric_change_detected_independently():
    pack, values = artificial()
    _, rows, _ = f.c.old.score_predictions(pack["prediction"], values)
    rows[0]["mae"] += .001
    with pytest.raises(RuntimeError, match="RECOMPUTATION_MISMATCH"):
        f.independently_check_rows(pack["prediction"], values, rows)


def test_unscored_artifact_rejects_label_payload():
    pack, values = artificial()
    with pytest.raises(RuntimeError, match="LABELS_INCLUDED"):
        f.verify_saved_prediction({**pack, "mask": values["mask"]}, values)


def test_prediction_identity_anchor_and_dense_tampering_rejected():
    pack, values = artificial()
    for key, message in (("anchor_encoded", "ANCHOR"), ("query_positions", "QUERY_GRID"), ("prediction", "DENSE_QUERY")):
        other = {k: v.copy() for k, v in pack.items()}
        other[key].flat[-1] += np.float32(.1)
        with pytest.raises(RuntimeError, match=message):
            f.verify_saved_prediction(other, values)
    other = {k: v.copy() for k, v in pack.items()}; other["ids"] = other["ids"][::-1]
    with pytest.raises(RuntimeError, match="ORDER"):
        f.verify_saved_prediction(other, values)


def test_barrier_missing_publication_rejected_before_receipts_or_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(f.c, "PUBLIC", tmp_path / "pub"); monkeypatch.setattr(f.c, "PRIVATE", tmp_path / "priv")
    f.c.jwrite(f.c.PUBLIC / "SOURCE_COMPLETION.json", {"status": "COMPLETE_288_UNITS_416_FITS_UNSCORED", "lock_sha256": "fake"})
    f.c.jwrite(f.c.PRIVATE / "SOURCE_COMPLETION_PUBLICATION.json", {"sha256": "not_the_hash"})
    monkeypatch.setattr(f.runner, "checked_receipt", lambda *args: pytest.fail("RECEIPT_READ_BEFORE_PUBLICATION_CHECK"))
    with pytest.raises(RuntimeError, match="PUBLICATION"):
        f.verify_barrier({}, "fake")
