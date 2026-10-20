"""Synthetic directory tests for source isolation and fail-closed selection."""

import importlib.util
from pathlib import Path
import random

import pytest


SPEC = importlib.util.spec_from_file_location("eis_headers", Path(__file__).resolve().parents[1] / "scripts/autonomous_research_20261020/qualify_eis_headers.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def entries(cell, family="variable-discharge", block=2):
    keys = [(0, "a", 3, "GCPL"), (0, "a", 4, "GEIS"),
            (block, "", 1, "GEIS"), (block, "", 2, "GCPL"),
            (block, "", 3, "GEIS"), (block, "", 4, "GCPL")]
    return [{"name": f"raw-data/{family}/{cell}/{cell}_{number:03d}{formation}_{step:02d}_{kind}_CA1.txt", "directory": False}
            for number, formation, step, kind in keys]


def test_fixed_discharge_is_never_selected():
    directory = entries("cell-b") + entries("cell-c") + entries("cell-a", "fixed-discharge")
    result = MODULE.select_headers(directory)
    assert {item["cell"] for item in result} == {"cell-b", "cell-c"}
    assert len(result) == 12
    assert all("/variable-discharge/" in item["name"] for item in result)


def test_missing_first_cell_is_not_replaced_with_complete_third_cell():
    directory = entries("cell-a")[:-1] + entries("cell-b") + entries("cell-c")
    with pytest.raises(ValueError, match="missing required header"):
        MODULE.select_headers(directory)


def test_enumeration_order_does_not_change_selection():
    directory = entries("cell-c") + entries("cell-b") + entries("cell-a")
    expected = MODULE.select_headers(directory)
    random.Random(2024).shuffle(directory)
    assert MODULE.select_headers(directory) == expected


def test_duplicate_keys_are_rejected_before_reading_any_payload():
    directory = entries("cell-a") + entries("cell-b")
    directory.append(dict(directory[0]))
    with pytest.raises(ValueError, match="duplicate"):
        MODULE.select_headers(directory)


def test_missing_first_block_does_not_select_a_later_complete_block():
    directory = entries("cell-a")[:-1] + entries("cell-b") + entries("cell-a", block=3)[2:]
    with pytest.raises(ValueError, match="missing required header"):
        MODULE.select_headers(directory)


def test_parent_traversal_is_rejected_without_extracting():
    directory = entries("cell-a") + entries("cell-b")
    directory.append({"name": "../unexpected.txt", "directory": False})
    with pytest.raises(ValueError, match="unsafe"):
        MODULE.select_headers(directory)


def test_first_cell_with_only_unrecognized_file_is_not_silently_skipped():
    directory = [{"name": "raw-data/variable-discharge/cell-a/README.txt", "directory": False}]
    directory += entries("cell-b") + entries("cell-c")
    with pytest.raises(ValueError, match="lacks an ordinary block"):
        MODULE.select_headers(directory)


def test_first_empty_cell_directory_is_not_silently_skipped():
    directory = [{"name": "raw-data/variable-discharge/cell-a/", "directory": True}]
    directory += entries("cell-b") + entries("cell-c")
    with pytest.raises(ValueError, match="lacks an ordinary block"):
        MODULE.select_headers(directory)
