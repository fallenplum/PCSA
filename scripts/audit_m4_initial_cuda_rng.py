"""Reproduce V1 flaw before correction; keep the audit as negative evidence."""
import sys
import hashlib
import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m0_common import set_seed, write_json, sha
saved_source = ROOT / "audit/M4_INITIAL_MODEL_BEFORE_RNG_FIX.py"
module_spec = importlib.util.spec_from_file_location("m4_initial_rng_model", saved_source)
module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(module)
M4Model = module.M4Model
import torch


def digest(value):
    return hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()


torch.set_num_threads(4)
records = []
for variant in ("L1_B1_D1", "L1_B0_D1", "L0_B0_D0"):
    set_seed(2024)
    before = [digest(x) for x in torch.cuda.get_rng_state_all()]
    model = M4Model(variant)
    after = [digest(x) for x in torch.cuda.get_rng_state_all()]
    records.append({"variant": variant, "cuda_rng_before": before, "cuda_rng_after": after, "preserved": before == after})
assert records[0]["preserved"] and not records[1]["preserved"] and not records[2]["preserved"]
write_json(ROOT / "audit/M4_INITIAL_CUDA_RNG_AUDIT.json", {"status": "FAIL_SHARED_CUDA_RNG", "models": records,
    "original_source_sha256": sha(saved_source), "original_source_commit": "09cec901c408e1dc6b960b6be12db163b79fd364",
    "interpretation": "V1 compensator global manual_seed changes CUDA dropout stream; prior fits excluded from matched analysis",
    "correction_policy": "local CPU generator; architecture, CPU initial weights, gates and budget unchanged; all 120 formal cells rerun from scratch"})
print(records)
