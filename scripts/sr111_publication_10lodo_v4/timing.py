"""Measure CUDA inference on a common authenticated HUST source boundary."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def measure(call, warmup=6, repeats=30):
    with torch.inference_mode():
        for _ in range(warmup):
            out = call()
        for value in out.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                raise ValueError("Nonfinite benchmark output")
        torch.cuda.synchronize()
        del out
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        durations = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            torch.cuda.synchronize()
            durations.append(1000*(time.perf_counter()-start))
        return dict(repeats=repeats, median_wall_ms=statistics.median(durations),
                    p95_wall_ms=float(np.percentile(durations, 95)),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    incremental_peak_bytes=torch.cuda.max_memory_allocated()-baseline)


def build(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.arm == "Mamba3-Direct":
        from scripts.viq10lodo_mamba3_direct.model import build as construct
        model, _ = construct(args.arm, 31415)
    elif args.arm == "TimeV2":
        # TimeV2 changes training representational routing. Its eval branch
        # calls this exact per-cell FFT representation implementation.
        from scripts.viq10lodo_extension.timemixerpp import build as construct
        model = construct()
    else:
        from scripts.sr111_publication_10lodo_v4.model import initialized_model
        from scripts.self_reference_selection.model import SelfReferenceFlow
        model, _ = initialized_model(dict(arm="F", seed=31415))
        if args.arm in ("F0", "O"):
            del model.physical_adapter
            model.__class__ = SelfReferenceFlow
            if args.arm == "O":
                del model.fusion
                model.sr_arm = "SR-111"
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    return model.cuda().eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("F_phys", "F0", "O", "Mamba3-Direct", "TimeV2"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha", required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--physical-pack", type=Path)
    parser.add_argument("--scalers", type=Path)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert digest(args.checkpoint) == args.checkpoint_sha
    sys.path.insert(0, str(args.repo))
    model = build(args)
    sizes = {"F_phys":110701, "F0":108781, "O":100525,"Mamba3-Direct":177109,"TimeV2":62462025}
    count = sum(x.numel() for x in model.parameters())
    assert count == sizes[args.arm]
    names = ["raw", "point_mask"]
    if args.arm in ("F_phys","F0","O"):
        names.append("reference")
    if args.arm == "F_phys":
        names.extend(("physical_features", "physical_mask"))
    with np.load(args.pack, allow_pickle=False) as pack:
        inputs = {name: pack[name][:8] for name in names}
    rows = []
    for batch in (1,8):
        options = {key: torch.as_tensor(np.ascontiguousarray(value[:batch])).cuda()
                   for key, value in inputs.items()}
        rows.append(dict(batch=batch, scope="GPU_resident_preprocessed_to_queries",
                         **measure(lambda: model(**options))))
        del options
    if args.arm == "F_phys" and args.physical_pack:
        with np.load(args.physical_pack, allow_pickle=False) as pack:
            raw, mask = pack["physical_viq"], pack["point_mask"]
        scalers = json.loads(args.scalers.read_text())
        with torch.inference_mode():
            online = model.forward_physical(raw[:1], mask[:1], scalers["raw"],
                                            scalers["reference"], scalers["physical"])
            cached = model(**{key: torch.as_tensor(np.ascontiguousarray(value[:1])).cuda()
                              for key, value in inputs.items()})
            for key in ("anchor", "queries"):
                torch.testing.assert_close(online[key], cached[key], atol=2e-6, rtol=1e-5)
        del online, cached
        for batch in (1,8):
            rows.append(dict(batch=batch, scope="physical_VIQ_to_queries_with_online_views",
                **measure(lambda: model.forward_physical(raw[:batch], mask[:batch], scalers["raw"],
                            scalers["reference"], scalers["physical"]), warmup=2, repeats=6)))
    result = dict(status="COMPLETE", arm=args.arm, outer_fold="HUST", seed=31415,
                  source_validation_example_rule="first_8_in_frozen_order", parameters=count,
                  model_checkpoint_sha256=args.checkpoint_sha, pack_sha256=digest(args.pack),
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda_runtime=torch.version.cuda, backend=("official_BF16_kernel_FP32_state"
                             if args.arm=="Mamba3-Direct" else "FP32"),
                  timings=rows, evaluation_only=True, shared_GPU_load_possible=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("TIMING_COMPLETE", args.arm, flush=True)


if __name__ == "__main__":
    main()
