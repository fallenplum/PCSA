from pathlib import Path


def test_a1_loader_uses_only_source_splits_and_no_eol_feature():
    source = Path("scripts/a1_common.py").read_text(encoding="utf-8")
    assert 'allowed_splits: tuple[str, ...] = ("train", "val")' in source
    assert "eol_index" not in source
    assert "nominal_capacity" not in source
