"""A separate namespace over the byte-identical frozen V1 training engine."""
import importlib.util
from functools import lru_cache

from . import common as c
from .model import initialized_model


@lru_cache(maxsize=1)
def instance():
    path = c.ROOT / "scripts/viq10lodo_source_adaptation/train.py"
    name = "scripts.viq10lodo_source_adaptation._time_batched_v2_private_engine"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.c = c
    module.initialized_model = initialized_model
    return module


def fit(unit, device="cuda"):
    return instance().fit(unit, device)
