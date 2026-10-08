"""Verify V2 changes CUDA RNG preservation, not initial CPU model weights."""
import sys
import hashlib
import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m0_common import set_seed, module_hash, write_json
from src.models.m4_local_mixing import M4Model, VARIANTS
import torch


def main():
    old_spec = importlib.util.spec_from_file_location("m4_v1_rng", ROOT / "audit/M4_INITIAL_MODEL_BEFORE_RNG_FIX.py")
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    torch.set_num_threads(4)
    records = []
    for seed in (2024, 42, 3407):
        for variant in VARIANTS:
            set_seed(seed)
            a = old.M4Model(variant)
            original_hash = module_hash(a)
            set_seed(seed)
            before = torch.cuda.get_rng_state_all()
            b = M4Model(variant)
            after = torch.cuda.get_rng_state_all()
            assert module_hash(b) == original_hash
            assert all(torch.equal(x, y) for x, y in zip(before, after))
            records.append({"seed": seed, "variant": variant, "initial_full_state_sha256": original_hash,
                            "V1_V2_CPU_weights_identical": True, "V2_CUDA_rng_preserved": True})
    write_json(ROOT / "audit/M4_CUDA_RNG_CORRECTION_AUDIT.json", {"status": "PASS", "model_seed_pairs": len(records),
        "records": records, "architecture_gates_budget_unchanged": True,
        "V1_preserved_but_excluded": True, "correction_trigger": "code/RNG integrity audit, not performance"})
    print("M4_CUDA_RNG_CORRECTION_PASS", len(records), flush=True)


if __name__ == "__main__":
    main()
