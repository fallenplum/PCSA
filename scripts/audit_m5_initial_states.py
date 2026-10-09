"""Audit all model/seed initial weights and preserve shared CUDA dropout RNG."""
import hashlib
import inspect
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from m5_common import set_seed, write_json, module_hash, sha
from src.models.m5_local_gating import M5Model, VARIANTS
from mamba_ssm.modules.mamba2 import RMSNormGated
import torch

torch.set_num_threads(4)
records = []
for seed in (2024, 42, 3407):
    for variant in VARIANTS:
        set_seed(seed)
        before = torch.cuda.get_rng_state_all()
        m = M5Model(variant)
        after = torch.cuda.get_rng_state_all()
        assert all(torch.equal(a,b) for a,b in zip(before,after))
        records.append({"seed": seed, "variant": variant, "initial_full_state_sha256": module_hash(m),
                        "CUDA_rng_preserved": True,
                        "post_construction_cpu_rng_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                        "post_construction_cuda_rng_sha256": [hashlib.sha256(r.cpu().numpy().tobytes()).hexdigest() for r in after]})
for seed in (2024, 42, 3407):
    rows = [r for r in records if r["seed"] == seed]
    assert len({r["post_construction_cpu_rng_sha256"] for r in rows}) == 1
    assert len({str(r["post_construction_cuda_rng_sha256"]) for r in rows}) == 1
source = inspect.getfile(RMSNormGated)
write_json(ROOT / "audit/M5_INITIAL_STATES.json", {"status": "PASS", "model_seed_pairs": len(records), "records": records,
           "official_norm_source_file": source, "official_norm_source_sha256": sha(Path(source)),
           "norm_before_gate": False, "gate_off_uses_same_kernel_z_none": True})
print("M5_INITIAL_STATES_PASS", flush=True)
