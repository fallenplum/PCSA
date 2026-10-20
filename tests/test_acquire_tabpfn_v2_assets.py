"""Artificial archives/transports only; no network or real asset payload."""
from io import BytesIO
import hashlib
from pathlib import Path
import stat
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import acquire_tabpfn_v2_assets as acquire


def archive_bytes(entries):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, value in entries:
            archive.writestr(name, value)
    return buffer.getvalue()


@pytest.mark.parametrize("relative", ["../outside.py", "/absolute.py", "C:/outside.py", "src/../../outside.py"])
def test_metadata_rejects_unsafe_zip_paths(relative):
    name = "TabPFN-" + acquire.CODE_COMMIT + "/" + relative
    if relative.startswith(("/", "C:")):
        name = relative
    with zipfile.ZipFile(BytesIO(archive_bytes([(name, b"do not execute")]))) as archive:
        with pytest.raises(acquire.AcquisitionBlocked):
            acquire.metadata_inventory(archive)


def test_whitelist_does_not_open_attached_data_or_checkpoint(tmp_path, monkeypatch):
    prefix = "TabPFN-" + acquire.CODE_COMMIT + "/"
    project = b"[project]\nname = 'artificial-only'\n"
    entries = [(prefix + "pyproject.toml", project), (prefix + "LICENSE", b"fixture"),
               (prefix + "README.md", b"fixture"), (prefix + "src/pkg/module.py", b"raise RuntimeError('never execute')"),
               (prefix + "data/example.csv", b"DO NOT OPEN THIS MEMBER"),
               (prefix + "models/checkpoint.ckpt", b"DO NOT OPEN THIS MEMBER")]
    path = tmp_path / "artificial.zip"
    path.write_bytes(archive_bytes(entries))
    monkeypatch.setattr(acquire, "PYPROJECT_SHA", hashlib.sha256(project).hexdigest())
    original = zipfile.ZipFile.open
    opened = []

    def guarded(self, name, *args, **kwargs):
        member = name.filename if isinstance(name, zipfile.ZipInfo) else name
        assert not any(token in member for token in ("example.csv", "checkpoint.ckpt"))
        opened.append(member)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", guarded)
    result, ledger = acquire.extract_selected_source(path, tmp_path / "source")
    assert len(opened) == result["source_files_extracted"] == len(ledger) == 4
    assert result["unselected_member_payloads_opened"] == 0
    assert not (tmp_path / "source/data").exists()


def test_metadata_rejects_symlinks_and_payload_inside_src():
    prefix = "TabPFN-" + acquire.CODE_COMMIT + "/"
    info = zipfile.ZipInfo(prefix + "src/link.py")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(BytesIO(archive_bytes([(info, b"/outside")]))) as archive:
        with pytest.raises(acquire.AcquisitionBlocked, match="SYMLINK"):
            acquire.metadata_inventory(archive)
    with zipfile.ZipFile(BytesIO(archive_bytes([(prefix + "src/data.npy", b"DO NOT READ")]))) as archive:
        with pytest.raises(acquire.AcquisitionBlocked, match="PROHIBITED_PAYLOAD"):
            acquire.metadata_inventory(archive)


class FakeResponse(BytesIO):
    def __init__(self, data, declared=None):
        super().__init__(data)
        self.headers = {} if declared is None else {"Content-Length": str(declared)}


def test_one_bounded_stream_success_no_token_and_exact_hash(tmp_path, monkeypatch):
    data = b"artificial-checkpoint-not-a-model"
    calls = []

    def transport(request, timeout):
        calls.append(request)
        assert "Authorization" not in request.headers
        return FakeResponse(data, len(data))

    monkeypatch.setattr(acquire.urllib.request, "urlopen", transport)
    path = tmp_path / "fake.ckpt"
    result = acquire.download_once("https://example.invalid/fixed", path, 100,
                                   expected_bytes=len(data), expected_sha=hashlib.sha256(data).hexdigest())
    assert len(calls) == 1 and result["bytes"] == len(data)
    assert path.read_bytes() == data and not path.with_name("fake.ckpt.part").exists()


def test_stream_budget_and_wrong_hash_keep_part_without_retry(tmp_path, monkeypatch):
    calls = []

    def too_large(*args, **kwargs):
        calls.append(1)
        return FakeResponse(b"123456", 6)

    monkeypatch.setattr(acquire.urllib.request, "urlopen", too_large)
    path = tmp_path / "budget.ckpt"
    with pytest.raises(acquire.AcquisitionBlocked, match="EXCEEDS_FIXED_BYTE_LIMIT"):
        acquire.download_once("https://example.invalid/fixed", path, 5)
    assert len(calls) == 1 and path.with_name("budget.ckpt.part").stat().st_size == 0
    monkeypatch.setattr(acquire.urllib.request, "urlopen", lambda *a, **kw: FakeResponse(b"123", 3))
    path = tmp_path / "hash.ckpt"
    with pytest.raises(acquire.AcquisitionBlocked, match="LFS_SHA256_MISMATCH"):
        acquire.download_once("https://example.invalid/fixed", path, 10, expected_bytes=3, expected_sha="0" * 64)
    assert not path.exists() and path.with_name("hash.ckpt.part").read_bytes() == b"123"


def test_existing_claim_prevents_any_real_or_fake_request(tmp_path, monkeypatch):
    monkeypatch.setattr(acquire, "ASSETS", tmp_path)
    monkeypatch.setattr(acquire, "PUBLIC", tmp_path / "public.json")
    (tmp_path / "CLAIM.json").write_text("{}", encoding="utf-8")
    calls = []
    monkeypatch.setattr(acquire.urllib.request, "urlopen", lambda *a, **kw: calls.append(1))
    with pytest.raises(FileExistsError):
        acquire.acquire()
    assert not calls
