"""Generate normal target predictions exactly once after all source selections."""
import argparse
import time

import numpy as np
import torch

from scripts.signal_only_4lodo_epo.metrics import score
from . import common as c, io
from .model import initialized_model


def evaluate(unit, pack, device):
    began = time.perf_counter()
    seal = c.verify_source_seal()
    name = unit["name"]
    result_path = c.PUBLIC / "evaluation_receipts" / f"{name}.json"
    destination = c.PRIVATE / "evaluations" / name / "target.npz"
    fit = c.read(c.PUBLIC / "fits" / f"{name}.json")
    identity = dict(unit=unit, lock_sha256=seal["lock_sha256"],
                    source_selection_seal_sha256=c.sha(c.REPORT / "SOURCE_SELECTIONS_SEALED.json"),
                    selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                    selected_update=fit["selected_update"])
    if result_path.exists():
        old = c.read(result_path)
        if not all(old[key] == value for key, value in identity.items()):
            raise ValueError("Existing target receipt has a different identity")
        if c.sha(destination) != old["outputs"]["target"]["archive_sha256"]:
            raise ValueError("Existing prediction array differs from its receipt")
        return old
    source = c.PRIVATE / "fits" / name
    checkpoint = torch.load(source / "selected.pt", map_location="cpu", weights_only=False)
    if checkpoint["state"]["update"] != fit["selected_update"] or checkpoint["unit"] != unit:
        raise ValueError("Selected checkpoint metadata mismatch")
    model, _ = initialized_model(unit, c.verify_lock())
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    source_pack = io.load_data(unit["fold"], "val")
    replay = io.predict(model, source_pack, device=device)
    with np.load(source / "source_validation.npz", allow_pickle=False) as original:
        for key in ("queries", "anchor", "prediction"):
            np.testing.assert_allclose(replay[key], original[key], atol=2e-6, rtol=1e-5)
        replay_error = max(float(np.max(np.abs(replay[key] - original[key])))
                           for key in ("queries", "anchor", "prediction"))
    output = io.predict(model, pack, device=device)
    output.update({key: pack[key] for key in (
        "target_encoded", "score_mask", "loss_mask", "ids", "domains", "query_records",
        "anchor_label_encoded", "anchor_capacity_state", "scaler_sha256",
        "valid_bins", "reference_records")})
    output["physical_supported_points"] = pack["physical_mask"].reshape(len(pack["ids"]), -1).sum(1)
    output["valid_VIQ_points"] = pack["point_mask"].reshape(len(pack["ids"]), -1).sum(1)
    io.store_pack(destination, output)
    scores, _ = score(output["prediction"], pack["target_encoded"], pack["score_mask"],
                      pack["domains"], pack["ids"])
    receipt = dict(status="COMPLETE", **identity, outputs={"target": dict(
        archive_sha256=c.sha(destination), cells=len(pack["ids"]), scoring=scores,
        scaler_sha256=str(pack["scaler_sha256"]))},
        source_replay_max_abs=replay_error, target_used_for_selection=False,
        new_optimizer_updates=0, wall_seconds=time.perf_counter() - began)
    c.write(result_path, receipt)
    print("TARGET_COMPLETE", name, flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", choices=c.FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c.seal_source()
    for fold in (args.fold,) if args.fold else c.FOLDS:
        pack = io.load_data(fold, "test")
        for unit in c.units():
            if unit["fold"] == fold:
                evaluate(unit, pack, args.device)


if __name__ == "__main__":
    main()
