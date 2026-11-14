"""Exercise source-only operator capture on untrained registered architectures."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from scripts.signal_only_4lodo_epo.model import parameter_hash
from . import data, mechanism, runtime
from .model import build_for_runtime


def run(binding_path, spec_path, device):
    began = time.perf_counter()
    runtime.initialize_environment()
    binding, spec = data.read(binding_path), data.read(spec_path)
    context = spec["source_inner_contexts"][0]
    source = data.load(binding, context["name"], context["outer"], "train")
    ix = sorted(range(len(source["ids"])), key=lambda i: hashlib.sha256(str(source["ids"][i]).encode()).hexdigest())[:8]
    pack = mechanism._subset(source, ix)
    base = dict(feature_set="F1", view="ROUTE", route_bits="111", local="MAMBA", cross="MAMBA", decoder="FLOW")
    configurations = [dict(base, view="LEGACY_FUSION", route_bits="000"), base,
                      dict(base, view="FUSION", route_bits="000", local="TCN"), dict(base, feature_set="F4")]
    rows = []
    for config in configurations:
        model, meta = build_for_runtime(config, 2024, runtime.initializer(binding, 2024))
        model.to(device)
        before = parameter_hash(model)
        captured = mechanism.captured_forward(model, pack, device)
        gradients = mechanism.gradient_diagnostics(model, pack, device)
        assert parameter_hash(model) == before
        rows.append(dict(config=config, parameters=meta["parameters"],
                         local_ssm_present=bool(captured["local_ssm_present"]),
                         maximum_kernel_replay_abs_error=float(captured["maximum_kernel_replay_abs_error"]) if "maximum_kernel_replay_abs_error" in captured else None,
                         maximum_state_reconstruction_error=float(captured["maximum_state_reconstruction_error"]) if "maximum_state_reconstruction_error" in captured else None,
                         gradient_diagnostics=gradients, model_state_unchanged=True))
        del model, captured
    result = dict(status="PASS", scope="untrained_source_only_engineering_capture_and_gradient_paths",
                  source_cells=8, configurations=len(rows), rows=rows,
                  optimizer_updates=0, formal_training_units=0, target_or_inner_label_reads=0,
                  mechanism_sha256=data.sha(Path(mechanism.__file__)), model_sha256=data.sha(Path(__file__).with_name("model.py")),
                  response_bank_sha256=binding["response_bank_sha256"],
                  device=torch.cuda.get_device_name(torch.device(device)),
                  wall_seconds=time.perf_counter()-began,
                  independent_selected_model_diagnosis_still_required=True)
    data.write(Path(binding["public_root"])/"SOURCE_OPERATOR_ENGINEERING_ACCEPTANCE.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.binding, args.spec, args.device)
    print(result["status"], result["configurations"], flush=True)
