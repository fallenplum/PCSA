"""Synthetic data/identity/access checks; no real checkpoints or optimizer."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from scripts.c_v1_head_controls_20261027 import data

WORKTREE = Path(__file__).resolve().parents[1]


@contextmanager
def owned_temporary_directory():
    # Keep synthetic paths below Windows' legacy path limit. Production role
    # paths remain unchanged; metadata tests also use short mocked aliases.
    parent = (WORKTREE / ".cache/hcd").resolve()
    if not parent.is_relative_to(WORKTREE.resolve()):
        raise AssertionError("SYNTHETIC_TEMP_PATH_ESCAPES_WORKTREE")
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="data_", dir=parent) as name:
        resolved = Path(name).resolve()
        if not resolved.is_relative_to(parent):
            raise AssertionError("SYNTHETIC_TEMP_RESOLUTION_CHANGED")
        yield resolved


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def source_values(n=2, prefix="train"):
    mask = np.zeros((n, 5000), dtype=bool)
    mask[:, 100:220] = True
    encoded = np.ones((n, 100), dtype=np.float32)
    return dict(S=np.zeros((n, 100), dtype=np.float32), soh_encoded=encoded,
                z100=encoded[:, -1].copy(), target=np.ones((n, 5000), dtype=np.float32),
                mask=mask, ids=np.asarray([f"{prefix}_{i}" for i in range(n)]),
                domains=np.asarray(["SYNTHETIC_SOURCE"] * n))


def empty_ledger():
    return dict(source_npz_decode_opens=0, source_array_fields_decoded=0,
                encoder_forward_batches=0, encoder_samples_processed=0,
                old_val_replay_npz_decode_opens=0, old_val_replay_fields_decoded=0,
                old_head_replay_forward_batches=0, old_head_replay_samples=0)


class ToyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = torch.nn.Linear(1, 64)
        self.layers = torch.nn.ModuleList([torch.nn.Linear(64, 64)])
        self.head = torch.nn.Linear(64, 128)
        self.register_buffer("position_encoding", torch.zeros(100, 64))
        self.register_buffer("query_positions", torch.linspace(100., 4999., 128))
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)


def metadata_fixture(directory):
    src, corpus = directory / "source", directory / "corpus"
    model_path = src / data.MODEL_SOURCE
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text("# Synthetic public model source; not imported.\n", encoding="utf-8")
    tasks = []
    for task in data.TASKS:
        entry = {"name": task}
        for role in ("train", "val", "scaler", "manifest"):
            relative = f"{task}/{role}." + ("npz" if role in ("train", "val") else "json")
            path = corpus / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"Opaque synthetic bytes, intentionally not a valid NPZ or JSON.")
            entry[role] = {"path": relative, "sha256": data.file_sha256(path)}
            if role in ("train", "val"):
                entry[role]["count"] = 2
        tasks.append(entry)
    old = {"status": "FROZEN_READY_SOURCE_ONLY_CAPACITY_BASELINES", "source_root_alias": "HCLD_C_V1",
           "seeds": list(data.SEEDS), "tasks": tasks, "environment": data.runtime_environment(),
           "model_initialization": {task: {"SOH_TRANSFORMER": {str(seed): "b" * 64 for seed in data.SEEDS}}
                                    for task in data.TASKS},
           "source_code_sha256": {data.MODEL_SOURCE: data.file_sha256(model_path)}}
    old_path = src / data.OLD_LOCK_RELATIVE
    write(old_path, old)
    old_sha = data.file_sha256(old_path)
    completion = {"status": "COMPLETE_SOURCE_ONLY_STOP", "lock_sha256": old_sha,
                  "source_receipt_sha256": {}}
    for unit in data.encoder_units():
        artifacts = {}
        for name in ("selected.pt", "selected_source_val_predictions_labels_masks.npz"):
            path = src / data.OLD_PRIVATE / unit["old_unit_id"] / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"Opaque synthetic bytes; decoding must never occur in plan_inputs.")
            artifacts[name] = data.file_sha256(path)
        receipt = dict(status="COMPLETE", arm="SOH_TRANSFORMER", unit_id=unit["old_unit_id"],
            task=unit["task"], seed=unit["seed"], lock_sha256=old_sha,
            checkpoint_replay_max_query_difference=0., selected_epoch=1, completed_epochs=2,
            trainable_parameters=108416,
            selected_state_sha256="a" * 64, initial_state_sha256="b" * 64,
            attempt={"optimizer_updates": 2}, private_artifact_sha256=artifacts)
        path = src / data.OLD_PUBLIC / unit["old_unit_id"] / "source_receipt.json"
        write(path, receipt)
        completion["source_receipt_sha256"][unit["old_unit_id"]] = data.file_sha256(path)
    write(src / data.OLD_PUBLIC / "SOURCE_COMPLETION.json", completion)
    return src, corpus, old_sha


class HeadDataTests(unittest.TestCase):
    def setUp(self):
        self.optimizer_guard = mock.patch.object(torch.optim.AdamW, "__init__",
            side_effect=AssertionError("NO_OPTIMIZER_IN_DATA_TESTS"))
        self.optimizer_guard.start()
        self.addCleanup(self.optimizer_guard.stop)

    def test_plan_is_exact_metadata_only_and_public_safe(self):
        with owned_temporary_directory() as tmp, mock.patch.object(data, "OLD_PRIVATE", "p"), \
                mock.patch.object(data, "OLD_PUBLIC", "r"):
            source, corpus, lock_sha = metadata_fixture(tmp)
            with mock.patch.object(data, "ROOT", source), mock.patch.object(data, "OLD_LOCK_SHA256", lock_sha), \
                    mock.patch.object(np, "load", side_effect=AssertionError("NO_ARRAY_DECODE_IN_PLAN")), \
                    mock.patch.object(torch, "load", side_effect=AssertionError("NO_WEIGHT_DECODE_IN_PLAN")):
                plan = data.plan_inputs(source, corpus)
            self.assertEqual(len(plan["inputs"]), 32)
            self.assertEqual(sum(i["kind"] == "selected_checkpoint" for i in plan["inputs"]), 8)
            self.assertEqual(sum(i["kind"] == "selected_val_query_replay" for i in plan["inputs"]), 8)
            text = json.dumps(plan)
            self.assertNotIn(str(source), text)
            self.assertNotIn(str(corpus), text)
            self.assertTrue(all(not Path(i["relative_path"]).is_absolute() for i in plan["inputs"]))

    def test_plan_fails_on_changed_old_registered_bytes(self):
        with owned_temporary_directory() as tmp, mock.patch.object(data, "OLD_PRIVATE", "p"), \
                mock.patch.object(data, "OLD_PUBLIC", "r"):
            source, corpus, lock_sha = metadata_fixture(tmp)
            (corpus / data.TASKS[0] / "train.npz").write_bytes(b"changed")
            with mock.patch.object(data, "ROOT", source), mock.patch.object(data, "OLD_LOCK_SHA256", lock_sha):
                with self.assertRaisesRegex(RuntimeError, "REGISTERED_INPUT_CONTENT_CHANGED"):
                    data.plan_inputs(source, corpus)

    def test_unpublished_qualification_cannot_decode_or_construct(self):
        with mock.patch.object(np, "load", side_effect=AssertionError("FORBIDDEN")), \
                mock.patch.object(torch, "load", side_effect=AssertionError("FORBIDDEN")):
            with self.assertRaisesRegex(RuntimeError, "PUBLISHED_QUALIFICATION_AUTHORIZATION_REQUIRED"):
                data.qualify({}, WORKTREE, WORKTREE, WORKTREE / ".cache/not_created")

    def test_traversal_and_unknown_namespaces_are_rejected(self):
        synthetic_absolute = "".join(("D", ":", "/", "private/train.npz"))
        for relative in ("../train.npz", synthetic_absolute, "../inner/target.npz"):
            with self.assertRaises(RuntimeError):
                data._inside(WORKTREE, relative)
        with self.assertRaisesRegex(RuntimeError, "UNREGISTERED_SOURCE_NAMESPACE"):
            data._entry_path({"namespace": "INNER"}, WORKTREE, WORKTREE)

    def test_source_contract_anchor_and_mask_validation(self):
        values = source_values()
        data.validate_source(values, 2)
        bad = copy.deepcopy(values)
        bad["z100"][0] += 1
        with self.assertRaisesRegex(RuntimeError, "SAME_BATTERY_ANCHOR_REQUIRED"):
            data.validate_source(bad, 2)
        bad = copy.deepcopy(values)
        bad["target"][0, 100] = np.nan
        with self.assertRaisesRegex(RuntimeError, "NONFINITE_VALID_SOURCE_TARGET"):
            data.validate_source(bad, 2)

    def test_source_reader_only_decodes_registered_seven_keys(self):
        with owned_temporary_directory() as tmp:
            path = tmp / "train.npz"
            values = source_values()
            np.savez_compressed(path, **values, RAW=np.asarray([{"must_not_decode": True}], dtype=object))
            item = dict(namespace="C_V1", kind="train", task=data.TASKS[0], relative_path="train.npz",
                        sha256=data.file_sha256(path), decoded_fields=list(data.SOURCE_KEYS), count=2)
            ledger = empty_ledger()
            actual = data._load_source(item, tmp, tmp, ledger)
            self.assertEqual(set(actual), set(data.SOURCE_KEYS))
            self.assertEqual(ledger["source_npz_decode_opens"], 1)
            self.assertEqual(ledger["source_array_fields_decoded"], 7)

    def test_frozen_extraction_and_old_head_replay_no_training(self):
        with owned_temporary_directory() as tmp:
            model, values, ledger = ToyEncoder(), source_values(), empty_ledger()
            before = data.state_sha(model)
            H = data._extract(model, values, ledger)
            with torch.no_grad():
                expected = model.head(torch.from_numpy(H).mean(1)).float() + torch.from_numpy(values["z100"])[:, None]
            path = tmp / "val.npz"
            np.savez_compressed(path, queries=expected.numpy(), ids=values["ids"],
                query_positions=model.query_positions.numpy(), target=np.asarray([{"forbidden": True}], dtype=object))
            item = dict(namespace="SOURCE_RESEARCH", relative_path="val.npz", sha256=data.file_sha256(path),
                        decoded_fields=list(data.REPLAY_KEYS))
            replay = data._query_replay(model, H, values, item, tmp, tmp, ledger)
            self.assertTrue(replay["exact_equal"])
            self.assertEqual(data.state_sha(model), before)
            self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
            self.assertEqual(ledger["encoder_forward_batches"], 1)
            self.assertEqual(ledger["old_head_replay_forward_batches"], 1)

    def test_replay_disagreement_fails_without_tolerance_adaptation(self):
        with owned_temporary_directory() as tmp:
            model, values, ledger = ToyEncoder(), source_values(), empty_ledger()
            H = data._extract(model, values, ledger)
            path = tmp / "val.npz"
            np.savez_compressed(path, queries=np.full((2, 128), 1e6, dtype=np.float32), ids=values["ids"],
                                query_positions=model.query_positions.numpy())
            item = dict(namespace="SOURCE_RESEARCH", relative_path="val.npz", sha256=data.file_sha256(path),
                        decoded_fields=list(data.REPLAY_KEYS))
            with self.assertRaisesRegex(RuntimeError, "OLD_SELECTED_QUERY_REPLAY_FAILED_NO_RETRY"):
                data._query_replay(model, H, values, item, tmp, tmp, ledger)

    def test_cache_loader_reads_only_two_qualified_packs_and_verifies_hash(self):
        with owned_temporary_directory() as tmp:
            task, seed = data.TASKS[0], data.SEEDS[0]
            group_id = f"{task}__seed{seed}"
            grid = torch.linspace(100., 4999., 128).numpy()
            group = dict(task=task, seed=seed, encoder_id=group_id, query_positions=grid.tolist())
            identity = dict(task=task, seed=seed, qualification_protocol_sha256="a" * 64)
            for role, count in (("train", 2), ("val", 1)):
                path = tmp / "features" / group_id / f"{role}.npz"
                info = data._save_features(path, np.zeros((count, 100, 64), dtype=np.float32),
                                           source_values(count, prefix=role), grid)
                group[role] = dict(info, relative_path=path.relative_to(tmp).as_posix())
                identity[f"{role}_feature_sha256"] = info["sha256"]
            mpath = tmp / "features" / group_id / "FEATURE_MANIFEST.json"
            write(mpath, {"synthetic": True})
            group["feature_manifest_relative_path"] = mpath.relative_to(tmp).as_posix()
            group["feature_manifest_sha256"] = data.file_sha256(mpath)
            identity["feature_manifest_sha256"] = data.file_sha256(mpath)
            group["encoder_identity"] = identity
            groups = [group if u["task"] == task and u["seed"] == seed else
                      {"task": u["task"], "seed": u["seed"]} for u in data.encoder_units()]
            manifest = dict(status="PASS_FROZEN_ENCODER_FEATURE_QUALIFICATION", stage=data.STAGE,
                            feature_keys=list(data.FEATURE_KEYS), metadata_sha256="a" * 64, groups=groups)
            ledger = {}
            train, val, actual_identity = data.load_qualified_feature_packs(manifest, tmp, task, seed,
                                                                          access_ledger=ledger)
            self.assertEqual(train["H"].shape, (2, 100, 64))
            self.assertEqual(val["H"].shape, (1, 100, 64))
            self.assertEqual(actual_identity, identity)
            self.assertEqual(ledger["qualified_feature_npz_decode_opens"], 2)
            with (tmp / group["val"]["relative_path"]).open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(RuntimeError, "QUALIFIED_FEATURE_CACHE_BYTES_CHANGED"):
                data.load_qualified_feature_packs(manifest, tmp, task, seed)


if __name__ == "__main__":
    unittest.main()
