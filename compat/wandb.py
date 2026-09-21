"""Offline compatibility stub for optional BatteryMFormer logging."""

from typing import Any


class _Run:
    def __init__(self) -> None:
        self.summary: dict[str, Any] = {}


run: _Run | None = None


def init(**_: Any) -> _Run:
    global run
    run = _Run()
    return run


def log(*_: Any, **__: Any) -> None:
    return None


def finish(*_: Any, **__: Any) -> None:
    global run
    run = None

