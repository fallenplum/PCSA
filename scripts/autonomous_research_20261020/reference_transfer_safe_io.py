"""Explicit, process-local I/O overlay; never installs itself on import.

Primary contracts checked 2026-10-23:
https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
https://docs.python.org/3.11/library/msvcrt.html#msvcrt.open_osfhandle
https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/open-osfhandle

FILE_SHARE_DELETE permits subsequent rename/delete access, not authorization
to new data. open_osfhandle transfers ownership to the descriptor; fdopen then
owns that descriptor. Only atomic REPLACE of an already-serialized temp file
is retried. No model operation or serialization is retried by this module.
The sharing flag alone does not guarantee os.replace succeeds with an open
target handle; read helpers close promptly and replacement retries are bounded.
https://learn.microsoft.com/en-us/windows/win32/fileio/moving-and-replacing-files
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import time


MAX_REPLACE_ATTEMPTS = 8  # Initial attempt plus at most seven retries.
RETRY_WINERRORS = (5, 32)
RETRY_DELAYS_SECONDS = (.02, .04, .08, .16, .2, .2, .2)
_INSTALLED = {}
_KNOWN_NAMES = frozenset((
    "ledger.json", "history.json", "orders.json", "selected.pt", "last.pt",
    "failed_last.pt", "gradient.json", "replay.json", "held_replay.json",
    "held_predictions.npz", "validation_predictions_labels_masks.npz",
    "validation_metrics.json", "DONE.json", "CLAIM.json", "FAILURE.json",
    "execution_receipt.json", "source_receipt.json", "ridge_grid.npz",
    "grid_selection.json", "selected_ridge.npz", "RUN_STATUS.json",
    "SOURCE_COMPLETION.json", "SOURCE_COMPLETION_PUBLICATION.json",
    "EXECUTION_LOCK.json", "DATA_READY.json", "DATA_READY_PUBLICATION.json",
    "IO_RECEIPT.json"))


def open_shared_read(path):
    """Open existing bytes; caller must close or use a with statement."""
    if os.name != "nt":
        return open(path, "rb")
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes, close.restype = (wintypes.HANDLE,), wintypes.BOOL
    handle = create(str(Path(path).resolve()), 0x80000000, 0x1 | 0x2 | 0x4,
                    None, 3, 0x80, None)  # GENERIC_READ, OPEN_EXISTING, NORMAL.
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close(handle)  # Ownership did not transfer.
        raise
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)  # Also closes the underlying Win32 handle.
        raise


def read_bytes(path):
    with open_shared_read(path) as stream:
        return stream.read()


def read(path):
    return json.loads(read_bytes(path).decode("utf-8"))


class SafeIO:
    """Bound write roots, memory-only events and reversible module patches."""
    def __init__(self, private, public, *, clean):
        self.private, self.public = Path(private).resolve(), Path(public).resolve()
        self.clean = clean
        self.events = []
        self.originals = []
        self._patched = set()
        self._owners = ()

    def _event(self, operation, path, attempt, outcome, error=None, delay=0.):
        name = Path(path).name
        # Unknown filenames could contain a battery identity: never copy them.
        suffix = Path(name).suffix
        suffix = suffix if suffix in (".json", ".npz", ".pt", ".csv", ".py", ".tmp") else ".bin"
        artifact = name if name in _KNOWN_NAMES else "OTHER" + suffix
        self.events.append({"operation": operation, "artifact": artifact,
                            "attempt": attempt, "outcome": outcome,
                            "error_class": type(error).__name__ if error is not None else None,
                            "winerror": getattr(error, "winerror", None),
                            "retry_delay_ms": int(round(delay * 1000))})

    def _write_path(self, path):
        path = Path(path).resolve()
        if not any(path.is_relative_to(root) and path != root for root in (self.private, self.public)):
            raise PermissionError("SAFE_IO_WRITE_OUTSIDE_REGISTERED_STAGE")
        return path

    def read_bytes(self, path):
        # Read authority/role/hash checks remain the original caller's duty.
        try:
            value = read_bytes(path)
        except BaseException as error:
            self._event("read_bytes", path, 1, "FAILED", error)
            raise
        self._event("read_bytes", path, 1, "COMPLETE")
        return value

    def read(self, path):
        return json.loads(self.read_bytes(path).decode("utf-8"))

    def _replace(self, temporary, path):
        for attempt in range(1, MAX_REPLACE_ATTEMPTS + 1):
            try:
                os.replace(temporary, path)
            except OSError as error:
                retry = getattr(error, "winerror", None) in RETRY_WINERRORS and attempt < MAX_REPLACE_ATTEMPTS
                delay = RETRY_DELAYS_SECONDS[attempt - 1] if retry else 0.
                self._event("replace", path, attempt, "RETRY" if retry else "FAILED", error, delay)
                if not retry:
                    raise
                time.sleep(delay)
            else:
                self._event("replace", path, attempt, "COMPLETE")
                return

    def _atomic(self, path, serialize, operation):
        path = self._write_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        self._write_path(temporary)
        try:
            serialize(temporary)  # Exactly once; closes before replacement.
        except BaseException as error:
            self._event(operation, path, 1, "SERIALIZATION_FAILED", error)
            raise
        self._event(operation, path, 1, "SERIALIZED")
        self._replace(temporary, path)

    def jwrite(self, path, payload):
        def serialize(temporary):
            with temporary.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(self.clean(payload), stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
        self._atomic(path, serialize, "jwrite")

    def save_npz(self, path, **arrays):
        import numpy as np
        def serialize(temporary):
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
        self._atomic(path, serialize, "save_npz")

    def save_torch(self, path, payload):
        import torch
        self._atomic(path, lambda temporary: torch.save(payload, temporary), "save_torch")

    def snapshot(self):
        return {"schema": "REFERENCE_TRANSFER_SAFE_IO_V1", "pid": os.getpid(),
                "max_replace_attempts": MAX_REPLACE_ATTEMPTS,
                "max_replace_retries": MAX_REPLACE_ATTEMPTS - 1,
                "retryable_winerrors": list(RETRY_WINERRORS),
                "events": [dict(event) for event in self.events],
                "model_fits": 0, "model_batches_retried": 0, "optimizer_steps_retried": 0,
                "payloads_logged": False, "read_authorization_expanded": False}

    def write_receipt(self, path):
        """Export memory audit privately, without logging/retrying its own I/O."""
        path = self._write_path(path)
        if not path.is_relative_to(self.private):
            raise PermissionError("IO_RECEIPT_MUST_REMAIN_PRIVATE")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        self._write_path(temporary)
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(self.snapshot(), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)  # Failure propagates; never recursive logging.

    def _patch(self, owner, name, replacement):
        key = (id(owner), name)
        if key not in self._patched:
            self.originals.append((owner, name, getattr(owner, name)))
            self._patched.add(key)
            setattr(owner, name, replacement)

    def uninstall(self):
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)
        self.originals.clear()
        self._patched.clear()
        for owner in self._owners:
            _INSTALLED.pop(owner, None)
        self._owners = ()


def install(c, *, aliases=()):
    """Explicit driver-only installation; no global builtins/open monkeypatch.

    Pass runner.c as an alias if the same common source was imported under two
    module names. Aliases must share this stage's exact private/public roots.
    qualified.read changes, qualified.jwrite never does. Original function
    objects are retained and restored by uninstall; frozen sources stay intact.
    """
    owners = (c, *tuple(aliases))
    if any(id(owner) in _INSTALLED for owner in owners):
        raise RuntimeError("SAFE_IO_ALREADY_INSTALLED")
    patch = SafeIO(c.PRIVATE, c.PUBLIC, clean=c.old.clean)
    for owner in owners:
        if Path(owner.PRIVATE).resolve() != patch.private or Path(owner.PUBLIC).resolve() != patch.public:
            raise RuntimeError("SAFE_IO_ALIAS_ROOTS_DIFFER")
    for owner in owners:
        patch._patch(owner, "read", patch.read)
        patch._patch(owner, "jwrite", patch.jwrite)
        patch._patch(owner.old, "jwrite", patch.jwrite)
        patch._patch(owner.old, "save_npz", patch.save_npz)
        patch._patch(owner.old, "save_torch", patch.save_torch)
        patch._patch(owner.qualified, "read", patch.read)
    patch._owners = tuple({id(owner) for owner in owners})
    for owner in patch._owners:
        _INSTALLED[owner] = patch
    return patch
