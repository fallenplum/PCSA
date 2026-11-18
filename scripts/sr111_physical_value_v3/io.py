"""Read authenticated parent role packs without reconstructing observables."""
import numpy as np
import torch

from scripts.signal_only_4lodo_epo.metrics import dense_from_queries
from . import common as c


FIELDS = (
    "raw", "reference", "point_mask", "physical_mask", "ids", "domains", "query_records",
    "scaler_sha256", "target_encoded", "loss_mask", "score_mask",
    "anchor_label_encoded", "anchor_capacity_state", "capacity_state",
    "legacy_score_mask", "original_target_mask",
)


def load_data(fold, role):
    if fold not in c.FOLDS or role not in ("train", "val", "test"):
        raise ValueError("Registered fold and role required")
    path = c.ORIGINAL_PRIVATE / "data" / fold / (role + ".npz")
    sidecar = path.with_suffix(".json")
    if role == "test":
        c.verify_source_seal()
        expected = c.read(sidecar)["archive_sha256"]
    else:
        recorded = c.original_lock()["artifact_sha256"]
        if c.sha(sidecar) != recorded[sidecar.relative_to(c.ORIGINAL).as_posix()]:
            raise ValueError("Source role metadata differs from the parent lock")
        expected = recorded[path.relative_to(c.ORIGINAL).as_posix()]
    if c.sha(path) != expected:
        raise ValueError("Role archive differs from authenticated bytes")
    with np.load(path, allow_pickle=False) as archive:
        pack = {field: archive[field] for field in FIELDS}
    if not np.array_equal(pack["query_records"], c.QUERY):
        raise ValueError("Original 128 query coordinates required")
    if role == "test":
        original = c.ORIGINAL_PRIVATE / "evaluations" / f"{fold}_F_seed11" / "target.npz"
        receipt = c.read(c.ORIGINAL / "results/sr111_physical_view_v1/evaluation_receipts" / f"{fold}_F_seed11.json")
        if c.sha(original) != receipt["roles"]["target"]["archive_sha256"]:
            raise ValueError("Parent target prediction identity changed")
        with np.load(original, allow_pickle=False) as archive:
            for field in ("ids", "domains", "target_encoded", "score_mask",
                          "anchor_label_encoded", "anchor_capacity_state", "query_records"):
                np.testing.assert_array_equal(pack[field], archive[field])
    return pack


def inputs(pack, index, device):
    return {
        name: torch.as_tensor(np.ascontiguousarray(pack[name][index]), device=device)
        for name in ("raw", "reference", "point_mask", "physical_mask")
    }


def predict(model, pack, device="cuda", microbatch=8):
    model.eval()
    queries, anchors = [], []
    with torch.no_grad():
        for first in range(0, len(pack["ids"]), microbatch):
            out = model(**inputs(pack, slice(first, first + microbatch), device))
            queries.append(out["queries"].cpu().numpy().astype(np.float64))
            anchors.append(out["anchor"].cpu().numpy().astype(np.float64))
    query, anchor = np.concatenate(queries), np.concatenate(anchors)
    if query.shape != (len(pack["ids"]), 128) or not (
            np.isfinite(query).all() and np.isfinite(anchor).all()):
        raise ValueError("Invalid residual-control predictions")
    return dict(queries=query, anchor=anchor, learned_anchor=anchor,
                prediction=dense_from_queries(query))
