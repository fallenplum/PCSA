"""Zero-update GPU acceptance on a fixed authenticated source-train subset."""
import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from scripts.signal_only_4lodo_epo.model import parameter_hash
from . import data, runtime
from .model import build_for_runtime


def configurations():
    base = dict(feature_set="F1", view="ROUTE", route_bits="111", local="MAMBA", cross="MAMBA", decoder="FLOW")
    cases = []
    for family in ("F1", "F2", "F3", "F4"):
        cases.append(dict(base, feature_set=family, view="LEGACY_FUSION", route_bits="000"))
    for view in ("R_ONLY", "N_ONLY", "FUSION", "ROUTE"):
        cases.append(dict(base, view=view, route_bits="111" if view == "ROUTE" else "000"))
    for bits in ("000", "100", "010", "001", "110", "101", "011", "111"):
        cases.append(dict(base, route_bits=bits))
    for local in ("TCN", "TCN_MAMBA"):
        cases.append(dict(base, local=local, view="FUSION" if local == "TCN" else "ROUTE",
                          route_bits="000" if local == "TCN" else "111"))
    for cross in ("GRU", "TRANSFORMER", "MLP"):
        cases.append(dict(base, cross=cross))
    for decoder in ("QUERY_MLP", "ODE"):
        cases.append(dict(base, decoder=decoder))
    return cases


def run(binding_path, spec_path, device):
    began = time.perf_counter()
    runtime.initialize_environment()
    binding, spec = data.read(binding_path), data.read(spec_path)
    manifests = data.prepare(binding_path, spec_path)
    context = spec["source_inner_contexts"][0]
    pack = data.load(binding, context["name"], context["outer"], "train")
    selected = sorted(range(len(pack["ids"])), key=lambda index: hashlib.sha256(str(pack["ids"][index]).encode()).hexdigest())[:8]
    reduced = {key: value[selected] if isinstance(value, np.ndarray) and len(value) == len(pack["ids"]) else value
               for key, value in pack.items()}
    tensors = runtime.tensor_pack(reduced, device)
    arguments = runtime.inputs(tensors, slice(0, 2))
    qix = torch.as_tensor(data.QUERY - 1, device=device)
    truth = tensors["target_encoded"][:2, qix]
    loss_mask = tensors["loss_mask"][:2, qix]
    anchor = tensors["anchor_label_encoded"][:2]
    anchor_mask = tensors["anchor_capacity_state"][:2] == 1
    rows, view_hashes, route_hashes = [], [], []
    for config in configurations():
        model, metadata = build_for_runtime(config, 2024, runtime.initializer(binding, 2024))
        initial = parameter_hash(model)
        model = model.to(device).eval()
        before = parameter_hash(model)
        model.zero_grad(set_to_none=True)
        output = model(**arguments)
        objective = runtime.loss(output, truth, loss_mask, anchor, anchor_mask,
                                 int(loss_mask.sum()), int(anchor_mask.sum()))
        assert torch.isfinite(objective)
        objective.backward()
        gradients = runtime.gradient_report(model)
        assert all(row["finite"] for row in gradients.values() if "finite" in row)
        assert any(parameter.grad is not None and bool((parameter.grad != 0).any()) for parameter in model.parameters())
        assert parameter_hash(model) == before
        row = dict(config=config, parameters=metadata["parameters"], initial_state_sha256=initial,
                   source_batch=2, gradient_groups=gradients, weights_and_buffers_unchanged=True)
        if config["feature_set"] == "F1" and config["local"] == config["cross"] == "MAMBA" and config["decoder"] == "FLOW":
            if config["view"] in ("R_ONLY", "N_ONLY", "FUSION", "ROUTE"):
                view_hashes.append(initial)
            if config["view"] == "ROUTE":
                route_hashes.append(initial)
        with torch.no_grad():
            for cutoff in (40, 60, 80, 100):
                expected = model(**arguments, cutoff=cutoff)["queries"]
                changed = {key: value.clone() for key, value in arguments.items()}
                for key in ("raw", "reference", "shape_viq", "features"):
                    changed[key][:, cutoff:] = float("nan")
                actual = model(**changed, cutoff=cutoff)["queries"]
                assert torch.equal(expected, actual), ("REAL_PREFIX_ISOLATION", config, cutoff)
            permutation = torch.arange(127, -1, -1, device=device)
            expected = model(**arguments)["queries"]
            permuted = model(**arguments, query_records=model.query_records[permutation])["queries"]
            assert torch.allclose(permuted, expected[:, permutation], atol=2e-6, rtol=1e-5)
            separately = torch.cat([model(**{key: value[index:index+1] for key, value in arguments.items()})["queries"]
                                    for index in range(2)])
            assert torch.allclose(separately, expected, atol=2e-6, rtol=1e-5)
            row["query_permutation_maximum_encoded_error"] = float((permuted - expected[:, permutation]).abs().max())
            row["batch_partition_maximum_encoded_error"] = float((separately - expected).abs().max())
        rows.append(row)
        print("SOURCE_GPU_ACCEPTANCE", config, flush=True)
        del model
    assert len(set(view_hashes)) == len(set(route_hashes)) == 1
    private = Path(binding["private_root"])/"ENGINEERING_ACCEPTANCE_PRIVATE.json"
    public = Path(binding["public_root"])/"ENGINEERING_ACCEPTANCE.json"
    result = dict(status="PASS", configurations=len(rows), rows=rows,
                  source_cells_selected=8, actual_forward_backward_cells=2,
                  context=context["name"], same_capacity_view_and_factorial_initializations_verified=True,
                  source_scaler_contexts=len(manifests), response_bank_sha256=binding["response_bank_sha256"],
                  model_code_sha256=data.sha(Path(__file__).with_name("model.py")),
                  feature_code_sha256=data.sha(Path(__file__).with_name("features.py")),
                  stage_training_updates=0, debug_optimizer_updates=0, target_label_decodes=0,
                  source_legal_supervision_only=True, prefix_checks=4*len(rows),
                  query_and_batch_tolerance=dict(atol=2e-6, rtol=1e-5),
                  all_parameters_and_buffers_unchanged=True, device=torch.cuda.get_device_name() if device.startswith("cuda") else "CPU",
                  wall_seconds=time.perf_counter()-began,
                  maximum_allocated_GPU_bytes=torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0)
    data.write(private, dict(result, source_ids=[str(pack["ids"][index]) for index in selected]))
    data.write(public, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.binding, args.spec, args.device)
    print(result["status"], result["configurations"], flush=True)
