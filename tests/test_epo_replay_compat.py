"""Synthetic-only tests for the separately registered post-lock QA adapter."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scripts.signal_only_4lodo_epo import common as c,replay


def _module(name):
    # Before registration, the exact candidate bytes are tested privately.
    # Once installed, all normal test runs load the public package files.
    path=c.ROOT/"scripts"/"signal_only_4lodo_epo"/(name+".py")
    if not path.is_file():
        path=Path(__file__).with_name(name+".py")
    spec=importlib.util.spec_from_file_location("scripts.signal_only_4lodo_epo._synthetic_"+name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


compatible=_module("replay_container_tolerance_v1")
finalizer=_module("finalize_qa_v1")
INSERTION=("        elif isinstance(expected, (list, tuple)):\n"
           "            c.require(type(actual) is type(expected), \"REPLAY_SEQUENCE_TYPE_MISMATCH_\" + context)\n"
           "            c.require(len(actual) == len(expected), \"REPLAY_SEQUENCE_LENGTH_MISMATCH_\" + context)\n"
           "            for index, (left, right) in enumerate(zip(actual, expected)):\n"
           "                self.compare(left, right, context + \"/\" + str(index))\n")


def test_only_container_branch_differs_from_frozen_replay_bytes():
    original=Path(replay.__file__).read_bytes()
    added=Path(compatible.__file__).read_bytes()
    assert added.count(INSERTION.encode())==1
    assert added.replace(INSERTION.encode(),b"",1)==original


def test_nested_roundoff_uses_original_scalar_tolerance():
    actual={"contexts":[{"fold":"synthetic","value":float(np.nextafter(1.,2.))}]}
    expected={"contexts":[{"fold":"synthetic","value":1.}]}
    with pytest.raises(RuntimeError,match="REPLAY_VALUE_MISMATCH"):
        replay.Checks().compare(actual,expected)
    checked=compatible.Checks();checked.compare(actual,expected)
    assert checked.max_numeric_difference==np.nextafter(1.,2.)-1.


@pytest.mark.parametrize("value",[0.,1.,-100.,1e6])
def test_scalar_behavior_unchanged(value):
    delta=5e-12*max(1.,abs(value))
    first,second=replay.Checks(),compatible.Checks()
    first.compare(value+delta,value);second.compare(value+delta,value)
    assert first.max_numeric_difference==second.max_numeric_difference
    with pytest.raises(RuntimeError,match="NUMERIC_MISMATCH"):
        compatible.Checks().compare([value+3e-11*max(1.,abs(value))],[value])


@pytest.mark.parametrize("actual,expected,marker",[
    ([{"value":1.01}],[{"value":1.}],"NUMERIC_MISMATCH"),
    ([1.,2.],[1.],"SEQUENCE_LENGTH_MISMATCH"),
    ((1.,),[1.],"SEQUENCE_TYPE_MISMATCH"),
    ([{"different":1.}],[{"value":1.}],"KEYS_MISMATCH"),
    ([{"fold":"RWTH"}],[{"fold":"HUST"}],"VALUE_MISMATCH"),
    (["B1","B3"],["B3","B1"],"VALUE_MISMATCH"),
])
def test_real_or_structural_mismatches_still_fail(actual,expected,marker):
    with pytest.raises(RuntimeError,match=marker):
        compatible.Checks().compare(actual,expected)


def _synthetic_index():
    neural=c.units(False)
    linear=[{"name":fold+"_"+arm,"fold":fold,"arm":arm,"seed":None}
            for fold in c.FOLDS for arm in ("RAW_SUMMARY","PATH_SUMMARY")]
    units=neural+linear
    return [{"unit":dict(unit),"family":"RIDGE" if unit["seed"] is None else "NEURAL"} for unit in units],{
        "confirmation_decision":"SKIP","expected_units":[unit["name"] for unit in units]}


def test_finalizer_requires_exact_all_unit_identities():
    records,seal=_synthetic_index()
    assert len(finalizer._verify_record_units(records,seal))==28
    records[0]["unit"]["seed"]=2024
    with pytest.raises(RuntimeError,match="UNIT_IDENTITY_CHANGED"):
        finalizer._verify_record_units(records,seal)


def test_finalizer_rejects_missing_or_wrong_model_family():
    records,seal=_synthetic_index()
    with pytest.raises(RuntimeError,match="EXACT_RECORD_COUNT"):
        finalizer._verify_record_units(records[:-1],seal)
    records[-1]["family"]="NEURAL"
    with pytest.raises(RuntimeError,match="MODEL_FAMILY_CHANGED"):
        finalizer._verify_record_units(records,seal)
