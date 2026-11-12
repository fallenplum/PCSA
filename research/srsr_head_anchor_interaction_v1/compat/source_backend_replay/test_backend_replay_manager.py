"""Synthetic 176-unit manager QA with fake GPU telemetry and subprocesses."""
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch


HERE = Path(__file__).resolve().parent


def main():
    specification = importlib.util.spec_from_file_location("backend_manager_qa", HERE / "backend_replay_manager.py")
    manager_module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(manager_module)
    with tempfile.TemporaryDirectory(prefix="bmqa_", dir=HERE) as temporary:
        root = Path(temporary).resolve()
        assert root.is_relative_to(HERE.resolve())
        stage = manager_module.STAGE
        public, private = root / "results" / stage, root / ".cache" / stage
        units = [dict(name="synthetic_" + str(index), arm="RLinear-VIQ", fold="HUST", seed=2024)
                 for index in range(176)]
        manager_module.save(root / "configs" / stage / "SPEC.json", dict(new_units=units))
        seal_path = public / "SOURCE_SELECTIONS_SEALED.json"
        manager_module.save(seal_path, dict(status="ALL_176_SOURCE_SELECTIONS_AND_REPLAYS_SEALED",
                                           target_used_for_selection=False))
        for unit in units:
            name = unit["name"]
            selected = private / "fits" / name / "selected.pt"
            selected.parent.mkdir(parents=True)
            selected.write_bytes((name + "selected").encode())
            target = private / "evaluations" / name / "target.npz"
            target.parent.mkdir(parents=True)
            target.write_bytes((name + "opaque_not_npz").encode())
            manager_module.save(public / "evaluation_receipts" / (name + ".json"),
                dict(status="COMPLETE", unit=unit, selected_checkpoint_sha256=manager_module.sha(selected),
                     outputs=dict(target=dict(archive_sha256=manager_module.sha(target))),
                     inference_cost=dict(cuda_peak_reserved_bytes=1024 * 1024 * 1024)))
        manager = manager_module.ReplayManager(root, poll_seconds=0.001)
        attempts, launched_gpus, max_active = {}, [], [0]
        by_name = {unit["name"]: unit for unit in units}
        class Process:
            def __init__(self, name, code):
                self.pid = 90000 + len(launched_gpus)
                self.code = code
            def poll(self):
                return self.code
        def launch(arguments, cwd, env, stdout, stderr):
            assert arguments[1] == str(manager_module.WORKER) and arguments[2] == "--name"
            assert str(cwd) == str(root)
            assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "2"
            assert env["PCSA_PROJECT_ROOT"] == str(root)
            name, gpu = arguments[-1], int(env["CUDA_VISIBLE_DEVICES"])
            assert gpu != 0
            launched_gpus.append(gpu)
            max_active[0] = max(max_active[0], len(manager.active) + 1)
            assert sum(row["gpu"] == gpu for row in manager.active.values()) == 0
            attempts[name] = attempts.get(name, 0) + 1
            if name == "synthetic_4" and attempts[name] == 1:
                return Process(name, 1)
            unit = by_name[name]
            original_path = public / "evaluation_receipts" / (name + ".json")
            original = manager_module.read(original_path)
            folder = private / "target_backend_replay" / name
            folder.mkdir(parents=True, exist_ok=True)
            strict = folder / "strict.npz"
            strict.write_bytes((name + "strict_not_npz").encode())
            manager_module.save(folder / "equivalence_receipt.json", dict(
                status="COMPLETE_TARGET_BACKEND_REPLAY", unit=unit,
                policy_sha256=manager.policy_sha, code_sha256=manager.worker_sha,
                original_target_receipt_sha256=manager_module.sha(original_path),
                source_selection_seal_sha256=manager_module.sha(seal_path),
                original_target_archive_sha256=original["outputs"]["target"]["archive_sha256"],
                selected_checkpoint_sha256=original["selected_checkpoint_sha256"],
                strict_archive_sha256=manager_module.sha(strict),
                all_prediction_arrays_bitwise_equal=int(name.split("_")[-1]) % 2 == 0,
                new_optimizer_updates=0, target_used_for_selection=False))
            return Process(name, 0)
        with patch.object(manager_module, "gpu_memory", return_value={0: 2000, 1: 3000, **{index: 40000 for index in range(2, 8)}}), \
                patch.object(manager_module.subprocess, "Popen", side_effect=launch):
            state = manager.run()
        assert state["status"] == "ALL176_STRICT_TARGET_BACKEND_REPLAYS_COMPLETE"
        assert state["completed"] == 176 and len(attempts) == 176 and attempts["synthetic_4"] == 2
        assert max_active[0] == 7 and len(launched_gpus) == 177
        assert state["effective_min_free_mib"] == 2560
        assert sum(row["bitwise_equal"] for row in state["units"].values()) == 88
        resumed = manager_module.ReplayManager(root, poll_seconds=0.001)
        with patch.object(manager_module.subprocess, "Popen", side_effect=AssertionError("RESUME_MUST_NOT_LAUNCH")), \
                patch.object(manager_module, "gpu_memory", return_value={index: 40000 for index in range(8)}):
            result = resumed.run()
        assert result["completed"] == 176
        assert manager_module.choose_gpu({0: 2500}, {}, per_gpu=2) is None
        assert manager_module.choose_gpu({0: 4000}, {"busy": dict(gpu=0)}, per_gpu=2) is None
        assert manager_module.choose_gpu({0: 10000}, {"busy": dict(gpu=0)}, per_gpu=2) == 0
        report = dict(status="PASS_SYNTHETIC_176_BACKEND_MANAGER", synthetic_units=176,
            synthetic_launches=177, injected_failures=1, max_active_workers=7,
            checks=["low_free_memory_GPU_skipped", "one_worker_per_GPU_default", "global8_bound",
                    "fixed_worker_environment", "two_attempt_failure_recovery", "all176_uniform_including_nonbitwise",
                    "SHA_validated_resume_launches_zero", "existing_inference_peak_used_for_memory_floor",
                    "two_slot_memory_reservation"],
            real_subprocesses_started=0, nvidia_smi_calls=0, real_battery_arrays_read=0, optimizer_updates=0)
        manager_module.save(HERE / "BACKEND_REPLAY_MANAGER_SYNTHETIC_ACCEPTANCE.json", report)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
