"""Independent complete-package and real-model engineering contracts.

All arrays in this file are synthetic. Passing these checks does not establish
real-cohort eligibility, learnability, source selection or a research effect.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "experiment_packages/hcld_v1"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from hcld_common import parameter_groups, query_indices
from hcld_factory import create_model
from run_hcld import effective_update
from src.models.hcld import HCLD
from src.models.hcld.bmf import HCLDBatteryMFormer
from src.models.hcld.patch import extract_patches


@pytest.fixture(autouse=True)
def fixed_cpu_rng():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7182026)
        yield
    torch.set_num_threads(previous)


def proposal():
    return json.loads((PACKAGE / "protocol_proposal.json").read_text(encoding="utf-8"))


def point_inputs(batch=2):
    """Canonical point mask replicated over VIQ, without channel imputation."""
    S = torch.randn(batch, 100)
    anchor = torch.randn(batch)
    raw = torch.randn(batch, 100, 2, 3, 150)
    point_valid = torch.ones(batch, 100, 2, 150, dtype=torch.bool)
    point_valid[:, :70, 0, :73] = False
    point_valid[:, :25, 1, :43] = False
    observed = point_valid.unsqueeze(3).expand_as(raw)
    raw[~observed] = float("nan")
    return S, anchor, raw, point_valid, observed


def test_complete_package_bytes_and_ten_file_manifest_contract():
    manifest = json.loads((PACKAGE / "MANIFEST.json").read_text(encoding="utf-8"))
    # CODEX mentions TEST_MATRIX conceptually; the supplied complete package
    # enumerates its actual ten files and embeds tests in CODEX/03 instead.
    assert len(manifest["files"]) == 9
    assert {p.name for p in PACKAGE.iterdir() if p.is_file()} == set(manifest["files"]) | {"MANIFEST.json"}
    for name, record in manifest["files"].items():
        data = (PACKAGE / name).read_bytes()
        assert len(data) == record["bytes"], name
        assert hashlib.sha256(data).hexdigest() == record["sha256"], name


def test_proposal_keeps_fixed_matrix_information_and_followup_boundaries():
    p = proposal()
    assert p["base_commit"] == "4693f62003df1e5febeaa036e16e584580de3ae0"
    assert p["phase_P1"]["variants"] == ["B_S", "B_R", "B_CAT", "H_FIXED", "H_ALIGN", "H_FULL", "B_BMF"]
    assert p["training"]["seed_screen"] == [42, 2024]
    assert len(p["tasks"]) * len(p["phase_P1"]["variants"]) * len(p["training"]["seed_screen"]) == 56
    assert p["phase_P1"]["all_source_selections_before_inner"]
    assert not p["data"]["metadata_condition_input"]
    assert p["data"]["future_input_forbidden"]
    assert not p["decision"]["simple_probe_success_required_before_network"]
    assert not any(p["followup"][k] for k in ("P2_automatically_authorized", "P3_automatically_authorized", "outer_automatically_authorized"))


def test_point_mask_adapter_preserves_coverage_exactly_and_invalid_nan():
    _, _, raw, point_valid, observed = point_inputs()
    values, actual_coverage, actual_valid = extract_patches(raw, observed)
    expected = point_valid.reshape(2, 100, 2, 15, 10).float().mean(-1)
    torch.testing.assert_close(actual_coverage, expected, rtol=0., atol=0.)
    assert torch.equal(actual_valid, expected > 0)
    assert torch.isfinite(values).all()
    assert torch.equal(observed[:, :, :, 0], observed[:, :, :, 1])
    assert torch.equal(observed[:, :, :, 0], observed[:, :, :, 2])


def test_real_full_warmup_has_no_fusion_update_and_preserves_branch_adam_state():
    S, anchor, raw, _, observed = point_inputs(1)
    batch = dict(S=S, z100=anchor, RAW=raw, observed=observed,
                 target=torch.randn(1, 128), mask=torch.ones(1, 128, dtype=torch.bool))
    model = create_model("H_FULL", 42, dropout=0.)
    optimizer = torch.optim.AdamW(parameter_groups(model), lr=3e-4)
    before = {n: p.detach().clone() for n, p in model.fusion.named_parameters()}
    warm = effective_update(model, optimizer, batch, "H_FULL", 30, microbatch=1)
    assert warm["warmup"] and warm["optimizer_steps"] == 1
    assert all(torch.equal(p, before[n]) for n, p in model.fusion.named_parameters())
    assert all(p.grad is None and p not in optimizer.state for p in model.fusion.parameters())
    assert all(int(optimizer.state[p]["step"]) == 1 for p in model.soh_branch.parameters())
    joint = effective_update(model, optimizer, batch, "H_FULL", 31, microbatch=1)
    assert not joint["warmup"]
    assert all(int(optimizer.state[p]["step"]) == 2 for p in model.soh_branch.parameters())
    assert all(int(optimizer.state[p]["step"]) == 1 for p in model.fusion.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_actual_point_coverage_drives_both_quality_parameters():
    S, anchor, raw, _, observed = point_inputs(1)
    model = create_model("H_FULL", 2024, dropout=0.)
    output = model.forward_branches(S, anchor, raw, observed)
    output["joint"].square().mean().backward()
    assert model.region_reader.b_raw.grad.abs() > 0
    assert model.fusion.b_raw.grad.abs() > 0
    assert output["diagnostics"]["patch_coverage_std"] > 0


def test_quality_collapses_when_all_patch_coverage_is_constant():
    S, anchor, raw, _, observed = point_inputs(1)
    raw = torch.nan_to_num(raw)
    observed = torch.ones_like(observed)
    model = create_model("H_FULL", 2024, dropout=0.)
    output = model.forward_branches(S, anchor, raw, observed)
    output["joint"].square().mean().backward()
    assert model.region_reader.b_raw.grad.item() == 0.
    assert model.fusion.b_raw.grad.item() == 0.
    assert output["diagnostics"]["patch_coverage_std"].item() == 0.


def test_binary_patch_missingness_does_not_identify_region_soft_quality():
    S, anchor, raw, _, observed = point_inputs(1)
    raw = torch.nan_to_num(raw)
    observed = torch.ones_like(observed)
    observed[:, :70, 0, :, :70] = False
    observed[:, :25, 1, :, :40] = False
    model = create_model("H_FULL", 2024, dropout=0.)
    output = model.forward_branches(S, anchor, raw, observed)
    output["joint"].square().mean().backward()
    # The nonzero global std is misleading: all hard-valid region keys still
    # have coverage1, hence beta*log(coverage) is exactly zero on those keys.
    assert output["diagnostics"]["patch_coverage_std"].item() > 0.
    assert model.region_reader.b_raw.grad.item() == 0.


@pytest.mark.parametrize("cls", [HCLD, HCLDBatteryMFormer])
def test_no_external_labels_or_metadata_can_be_passed_to_inference(cls):
    allowed = {"self", "S", "z100", "RAW", "observed"}
    assert set(inspect.signature(cls.forward).parameters) == allowed
    assert set(inspect.signature(cls.forward_branches).parameters) == allowed


def test_no_future_length_scaling_in_health_horizon_query():
    model = create_model("H_ALIGN", 42, dropout=0.)
    time = model.fusion.horizon_features
    # Prediction support and all retained sequence lengths live outside forward.
    assert time.shape == (128, 3)
    assert torch.equal(time[:, 0], (torch.linspace(100., 4999., 128) - 99.) / 5000.)
    assert query_indices()[0].item() == 100 and query_indices()[-1].item() == 4999

