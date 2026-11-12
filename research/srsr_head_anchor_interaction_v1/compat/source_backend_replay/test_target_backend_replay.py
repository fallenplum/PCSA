"""Tiny CPU-only backend/array/authentication QA without battery arrays."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent


def main():
    specification = importlib.util.spec_from_file_location("target_backend_replay_qa", HERE / "target_backend_replay.py")
    replay = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(replay)
    initial = replay.backend_flags()
    configured = replay.source_backend()
    assert configured == {key: replay.POLICY[key] for key in configured}
    checks = ["explicit_source_backend_flags_threads2_TF32false_cudnn_deterministic"]
    left = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    same = replay.compare_array(left, left.copy())
    assert same["bitwise_equal"] and same["max_abs_difference"] == 0
    changed = left.copy()
    changed[1] = np.nextafter(changed[1], 2.0)
    difference = replay.compare_array(left, changed)
    assert not difference["bitwise_equal"] and difference["different_bitwise_elements"] == 1
    signed_zero = left.copy()
    signed_zero[0] = -0.0
    zero = replay.compare_array(left, signed_zero)
    assert zero["exact_values_equal"] and not zero["bitwise_equal"] and zero["max_abs_difference"] == 0
    assert not replay.compare_array(left, left.astype(np.float32))["bitwise_equal"]
    checks.append("bitwise_value_dtype_and_signed_zero_distinguished")
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def read(path):
        return json.loads(Path(path).read_text())
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="backend_qa_", dir=HERE) as temporary:
        root = Path(temporary).resolve()
        assert root.is_relative_to(HERE.resolve())
        unit = dict(name="synthetic", arm="RLinear-VIQ", fold="HUST", seed=2024)
        public, private = root / "public", root / "private"
        selected = private / "fits/synthetic/selected.pt"
        selected.parent.mkdir(parents=True)
        selected.write_bytes(b"synthetic_selected_not_torch")
        target = private / "evaluations/synthetic/target.npz"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"synthetic_opaque_target_not_npz")
        fit_path = public / "fits/synthetic.json"
        fit = dict(status="COMPLETE", unit=unit, selected_checkpoint_sha256=sha(selected), selected_update=100)
        write(fit_path, fit)
        seal_path = public / "SOURCE_SELECTIONS_SEALED.json"
        write(seal_path, dict(target_used_for_selection=False, fit_receipt_sha256={"synthetic": sha(fit_path)}))
        receipt_path = public / "evaluation_receipts/synthetic.json"
        receipt = dict(status="COMPLETE", unit=unit, target_used_for_selection=False,
            source_selection_seal_sha256=sha(seal_path), selected_checkpoint_sha256=sha(selected),
            selected_update=100, outputs=dict(target=dict(archive_sha256=sha(target))))
        write(receipt_path, receipt)
        c = SimpleNamespace(PUBLIC=public, PRIVATE=private, read=read, sha=sha,
                            verify_source_seal=lambda: read(seal_path))
        api = SimpleNamespace(c=c)
        with patch.object(np, "load", side_effect=AssertionError("REAL_ARRAY_DECODING_FORBIDDEN")) as decode:
            binding = replay.authenticate_original(unit, api)
            assert binding["original_path"] == target and decode.call_count == 0
            selected.write_bytes(b"tampered")
            try:
                replay.authenticate_original(unit, api)
            except ValueError as error:
                assert str(error) == "SELECTED_CHECKPOINT_SHA_MISMATCH"
            else:
                raise AssertionError("SHA_GATE_NOT_ENFORCED")
        checks.append("seal_receipt_target_and_selected_SHA_gates_before_array_decode")
    replay.torch.set_num_threads(initial["threads"])
    replay.torch.backends.cuda.matmul.allow_tf32 = initial["matmul_allow_tf32"]
    replay.torch.backends.cudnn.allow_tf32 = initial["cudnn_allow_tf32"]
    replay.torch.backends.cudnn.deterministic = initial["cudnn_deterministic"]
    replay.torch.backends.cudnn.benchmark = initial["cudnn_benchmark"]
    report = dict(status="PASS_SYNTHETIC_TARGET_BACKEND_REPLAY", checks=checks,
                  real_battery_arrays_read=0, CUDA_inference_calls=0, optimizer_updates=0,
                  policy_sha256=replay.POLICY_SHA,
                  code_sha256=sha(HERE / "target_backend_replay.py"))
    write(HERE / "TARGET_BACKEND_REPLAY_SYNTHETIC_ACCEPTANCE.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
