"""Synthetic source-boundary tests; not original-package or real-cohort validation."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hcld_data import (DataContractBlocked, EXPECTED_TASKS, RoleRegistry, extract_prefix_records,
                       ids_sha256, nominal_capacity_and_dod, numeric_record, observed_prefix_soh,
                       phase_sign_candidates, record_coordinates, require_c_contract,
                       resolve_registered_path)


def raw_fixture(n=103):
    return {"cell_id": "not a feature", "nominal_capacity_in_Ah": 2., "SOC_interval": [.2, .8],
            "EOL": 101, "material": "not a feature", "cycle_data": [
                {"cycle_number": i * 2 + 7, "time_in_s": [10., 11., 12., 13.],
                 "voltage_in_V": [3.2, 3.4, 3.5, 3.1], "current_in_A": [1., 1., -1., -1.],
                 "charge_capacity_in_Ah": [.0, 1.2, 1.2, 1.2],
                 "discharge_capacity_in_Ah": [0., 0., .6, 1.2], "temperature_in_C": [300.] * 4}
                for i in range(n)]}


def test_suffix_mutation_does_not_change_extracted_or_soh_prefix():
    before = raw_fixture()
    after = copy.deepcopy(before)
    after["cycle_data"][100:] = [{"everything": object()}]
    after["EOL"] = -999
    left, right = extract_prefix_records(before), extract_prefix_records(after)
    assert left.records == right.records
    assert left.metadata == right.metadata
    assert np.array_equal(observed_prefix_soh(left)[0], observed_prefix_soh(right)[0])


def test_poison_tail_never_processed():
    class Poison(dict):
        def __iter__(self):
            raise AssertionError("Tail observation was iterated")
        def __contains__(self, item):
            raise AssertionError("Tail observation was inspected")
        def __deepcopy__(self, memo):
            raise AssertionError("Tail observation was copied")
    raw = raw_fixture(100)
    raw["cycle_data"].append(Poison())
    assert len(extract_prefix_records(raw).records) == 100


def test_prefix_is_an_owned_copy_with_only_allowed_fields():
    raw = raw_fixture()
    extracted = extract_prefix_records(raw)
    raw["cycle_data"][0]["current_in_A"][0] = -1e9
    assert extracted.records[0]["current_in_A"][0] == 1
    assert "temperature_in_C" not in extracted.records[0]
    assert set(extracted.metadata) == {"nominal_capacity_in_Ah", "SOC_interval"}


def test_nominal_dod_soh_units_and_no_first_cycle_normalisation():
    prefix = extract_prefix_records(raw_fixture())
    nominal, dod = nominal_capacity_and_dod(prefix)
    values, valid = observed_prefix_soh(prefix)
    assert nominal == 2.
    assert dod == pytest.approx(.6)
    assert values.dtype == np.float32 and valid.all()
    np.testing.assert_allclose(values, 1.)


@pytest.mark.parametrize("bad", [0., -1., np.nan, np.inf])
def test_invalid_nominal_never_falls_back_to_first_capacity(bad):
    raw = raw_fixture()
    raw["nominal_capacity_in_Ah"] = bad
    with pytest.raises(DataContractBlocked):
        nominal_capacity_and_dod(extract_prefix_records(raw))


@pytest.mark.parametrize("interval", [[0., 0.], [.8, .2], [-.1, 1.], [0., 2.], [0., np.nan]])
def test_invalid_soc_interval_never_falls_back_to_one(interval):
    raw = raw_fixture()
    raw["SOC_interval"] = interval
    with pytest.raises(DataContractBlocked):
        nominal_capacity_and_dod(extract_prefix_records(raw))


def test_finite_masks_not_nan_times_zero_and_no_filled_observations():
    record = raw_fixture()["cycle_data"][0]
    record["voltage_in_V"][1] = np.nan
    record["current_in_A"][2] = np.inf
    values, masks = numeric_record(record)
    assert all(np.isfinite(value).all() for value in values.values())
    assert values["voltage_in_V"][1] == 0 and not masks["voltage_in_V"][1]
    assert not masks["current_in_A"][2]
    assert masks["charge_capacity_in_Ah"].all()


def test_bad_record_length_is_a_contract_error():
    record = raw_fixture()["cycle_data"][0]
    record["time_in_s"] = [1.]
    with pytest.raises(ValueError, match="inconsistent lengths"):
        numeric_record(record)


def test_invalid_capacity_observation_is_masked_not_repaired():
    raw = raw_fixture()
    raw["cycle_data"][99]["discharge_capacity_in_Ah"][-1] = np.nan
    values, valid = observed_prefix_soh(extract_prefix_records(raw))
    assert valid[:99].all() and not valid[99]
    assert values[99] == 0


def test_record_positions_are_not_renamed_physical_cycles():
    coords = record_coordinates(extract_prefix_records(raw_fixture(), k=3))
    assert coords["record_index_zero_based"] == [0, 1, 2]
    assert coords["supplied_cycle_number"] == [7, 9, 11]
    assert coords["supplied_record_start_seconds"] == [10., 10., 10.]


def test_phase_candidates_preserve_sign_rest_and_missing_distinction():
    record = {"current_in_A": [1., 0., -.5, np.nan, 1e-5]}
    phases = phase_sign_candidates(record, current_epsilon_a=1e-3)
    assert phases["charge_indices"].tolist() == [0]
    assert phases["discharge_indices"].tolist() == [2]
    assert phases["current_valid"].tolist() == [True, True, True, False, True]


def registry_fixture():
    return {"source_contracts": {task: {"roles": {
        role: {"count": 1, "ids": [role + ".pkl"], "id_sha256": ids_sha256([role + ".pkl"])}
        for role in ("train", "val", "inner")}} for task in EXPECTED_TASKS}}


def test_role_registry_seals_inner_future_and_forbids_outer():
    registry = RoleRegistry(registry_fixture())
    task = EXPECTED_TASKS[0]
    registry.assert_access(task, "train", "train.pkl", purpose="source_future")
    registry.assert_access(task, "inner", "inner.pkl", purpose="prefix")
    with pytest.raises(PermissionError, match="sealed"):
        registry.assert_access(task, "inner", "inner.pkl", purpose="source_future")
    with pytest.raises(PermissionError):
        registry.assert_access(task, "test", "test.pkl")


def test_role_registry_rejects_changed_or_overlapping_identity():
    fixture = registry_fixture()
    fixture["source_contracts"][EXPECTED_TASKS[0]]["roles"]["train"]["ids"] = ["inner.pkl"]
    with pytest.raises(ValueError):
        RoleRegistry(fixture)


def test_identity_resolution_records_explicit_tongji_alias_only():
    actual = Path("synthetic-directory") / "Tongji1_x-#y.pkl"
    assert resolve_registered_path({actual.name: [actual]}, "Tongji1_x--y.pkl") == actual
    with pytest.raises(DataContractBlocked):
        resolve_registered_path({}, "unknown.pkl")
    with pytest.raises(DataContractBlocked):
        resolve_registered_path({"x.pkl": [actual, actual]}, "x.pkl")


def test_missing_package_stays_blocked():
    with pytest.raises(DataContractBlocked, match="01_STUDY_AND_DATA"):
        require_c_contract(Path(__file__).resolve().parent / "__missing_contract_fixture_never_materialised__")
