"""Artificial saved-array fixtures only; no TabPFN, fits, forward or real labels."""
import ast
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_kim_tabpfn_results as verifier


def cases(n=6):
    return [dict(uid=f"artificial-{i}", group=f"artificial-group-{i}",
                 fold=i % 3, first_category="LMFH"[i % 4]) for i in range(n)]


def grids(target):
    out = {key: target + .6 for key in verifier.raw_keys()}
    for seed in verifier.SEEDS:
        out[f"GRU_H_SEED{seed}"] = target + .2
        for info in verifier.INFOS:
            out[f"MLP_{info}_SEED{seed}"] = target + (.7 if seed == 42 else -.7)
    for info, error in zip(verifier.INFOS, (.5, .4, .3, .2)):
        out[f"TABPFN_{info}"] = target + error
    return out


def test_pure_imports_registry_and_no_production_helper_dependency():
    for module in (verifier, verifier.independent):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        imported += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        assert not any(any(token in str(name) for token in
                           ("torch", "sklearn", "joblib", "score_kim", "training", "metrics")) for name in imported)
    assert len(verifier.raw_keys()) == 21 and len(verifier.units()) == 12
    assert sum(u["expected_fits"] for u in verifier.units()) == 12


def test_26_models_all_secondary_windows_unit_summaries_and_exact_ties():
    y = np.full((6, 20), 3.)
    result, risk = verifier.calculate_expected(grids(y), y, np.ones_like(y, bool), cases(), nboot=80)
    assert len(result["models"]) == 26 and len(result["unit_metrics"]) == 12
    assert len(result["models"]["TABPFN_HO"]["windows"]) == 6
    assert len(result["secondary"]["information_chain"]) == 3
    assert len(result["secondary"]["same_information_direct"]) == 8
    assert len(result["secondary"]["ho_vs_gru_seed"]) == 2
    assert len(result["secondary"]["history_function_context"]) == 3
    main = result["primary"]["primary_result"]
    assert main["unchanged_cells"] == 6 and main["improved_cells"] == main["worsened_cells"] == 0
    assert main["absolute_gain"] == 0 and main["absolute_gain_ci95"] == [0., 0.]
    assert result["models"]["MLP_HO"]["windows"]["full"]["mae"] == pytest.approx(.7)
    assert result["models"]["MLP_HO"]["windows"]["full"]["bias"] == pytest.approx(0.)
    assert result["models"]["MLP_HO"]["windows"]["full"]["shape"]["level_mse"] == pytest.approx(.49)
    assert risk["MLP_HO"]["full"]["mse"][0] == pytest.approx(.49)
    assert "gates" not in result and result["legacy_STOP_decisions_preserved"] is True
    assert "by_group" not in main


def test_detects_primary_tampering_without_disclosing_values():
    y = np.full((6, 20), 3.)
    expected, _ = verifier.calculate_expected(grids(y), y, np.ones_like(y, bool), cases(), nboot=50)
    actual = copy.deepcopy(expected)
    actual["primary"]["primary_result"]["new_mae"] += .01
    audit = verifier.independent.ComparisonAudit()
    audit.compare(expected, actual)
    assert audit.failures == [dict(path="public/primary/primary_result/new_mae", reason="NUMERIC_TOLERANCE_EXCEEDED")]
    assert "actual" not in audit.failures[0] and "expected" not in audit.failures[0]


def test_six_window_shape_decomposition_and_masked_support():
    y = np.full((2, 20), 3.)
    error = np.tile(np.r_[-1., 1., np.full(12, 2.), np.full(6, 4.)], (2, 1))
    mask = np.ones_like(y, bool)
    mask[1] = False
    mask[1, 0] = True
    risk = verifier.independent.error_risks(y + error, y, mask)
    assert risk["near"]["level_mse"][0] == 0 and risk["near"]["residual_mse"][0] == 1
    assert risk["order_ambiguous_15_20"]["support"].tolist() == [6, 0]
    assert risk["full"]["shape_support"].tolist() == [20, 0]
    assert risk["order_ambiguous_15_20"]["level_mse"][0] == 16


def test_saved_21_grid_pack_has_exact_keys_and_boolean_mask(tmp_path):
    directory = tmp_path / "scoring"
    directory.mkdir()
    target = np.full((72, 20), 3.)
    path = directory / "SCORED_PREDICTIONS_LABELS_MASKS.npz"
    raw = {"prediction_" + k: v for k, v in grids(target).items()}
    np.savez_compressed(path, target_Ah=target, mask=np.ones_like(target, bool), **raw)
    loaded, y, mask = verifier.saved_arrays(tmp_path)
    assert set(loaded) == verifier.raw_keys() and np.array_equal(y, target) and mask.all()
    np.savez_compressed(path, target_Ah=target, mask=np.ones_like(target, int), **raw)
    with pytest.raises(ValueError, match="SAVED_SHAPE_OR_SUPPORTED_VALUES"):
        verifier.saved_arrays(tmp_path)


def test_incomplete_scoring_decodes_no_array_and_cannot_auto_retry(tmp_path, monkeypatch):
    p, u = tmp_path / "private", tmp_path / "public"
    u.mkdir()
    (u / "SCORING_DONE.json").write_text(json.dumps(dict(status="NOT_COMPLETE")), encoding="utf-8")
    (u / "TABPFN_RESULTS.json").write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(verifier.np, "load", lambda *a, **kw: calls.append(a))
    checksum = verifier.sha(u / "SCORING_DONE.json")
    with pytest.raises(ValueError, match="COMPLETED_TABPFN_SCORE_REQUIRED"):
        verifier.verify(p, u, scoring_done_sha256=checksum)
    assert not calls
    assert (p / "independent_recomputation/FAILURE.json").exists()
    with pytest.raises(FileExistsError):
        verifier.verify(p, u, scoring_done_sha256=checksum)
