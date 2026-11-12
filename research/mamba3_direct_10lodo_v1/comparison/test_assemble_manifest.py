"""Regression checks for source gating and the added model's identity chain."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import assemble_manifest as m


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class ManifestChecks(unittest.TestCase):
    def setUp(self):
        temporary_parent = Path(__file__).resolve().parent / "_test_tmp"
        temporary_parent.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="case_", dir=temporary_parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.public = self.root / "results" / m.STAGE
        self.lock_path = self.root / "report" / m.STAGE / "EXPERIMENT_LOCK.json"
        self.seal_path = self.public / "SOURCE_SELECTIONS_SEALED.json"
        self.units = [dict(name="Direct_" + domain + "_" + str(seed), arm=m.ARM,
                           fold=domain, seed=seed, action="new_train")
                      for domain in m.DOMAINS for seed in m.SEEDS]
        configuration = dict(max_successful_updates=4000, batch_size=32, microbatch=8,
                             auxiliary_cutoffs=[40, 60, 80], auxiliary_cutoff_weight=0.25,
                             initial_state_eligible_for_selection=False)
        initializations = {}
        for seed in m.SEEDS:
            initializations[m.ARM + "/" + str(seed)] = dict(
                initial_state_sha256=digest("initial" + str(seed)),
                common_state_sha256=digest("common" + str(seed)),
                authenticated_Mamba3_Flow_initial_state_sha256=digest("flow" + str(seed)))
        self.lock = dict(status="IMMUTABLE_SOURCE_TRAIN_LOCK", new_fits=30,
                         units=self.units, configuration=configuration,
                         initializations=initializations)
        dump(self.lock_path, self.lock)
        self.lock_sha = m.sha(self.lock_path)
        seal = dict(status="ALL_30_SOURCE_SELECTIONS_AND_REPLAYS_SEALED",
                    lock_sha256=self.lock_sha, target_scored=False,
                    target_used_for_selection=False, fit_receipt_sha256={},
                    source_replay_sha256={})
        for unit in self.units:
            name = unit["name"]
            build = dict(initializations[m.ARM + "/" + str(unit["seed"])],
                         parameters=177109, active_parameters=177109,
                         direct_head_parameters=16512, pretrained_selected_weights_loaded=False,
                         observed_soh_input=False, metadata_input=False)
            fit = dict(status="COMPLETE", unit=unit, lock_sha256=self.lock_sha,
                       configuration=configuration, successful_updates=3000,
                       selected_update=2000, validation_count=30, cap_reached=False,
                       patience_reached=True, build=build,
                       selected_checkpoint_sha256=digest("selected" + name))
            fit_path = self.public / "fits" / (name + ".json")
            dump(fit_path, fit)
            array_root = self.root / ".cache" / m.STAGE / "evaluations" / name
            array_root.mkdir(parents=True)
            (array_root / "source.npz").write_bytes(b"synthetic digest fixture, no NPZ decoder")
            (array_root / "target.npz").write_bytes(b"synthetic digest fixture, no target values")
            replay = dict(status="COMPLETE_SOURCE_ONLY", unit=unit, lock_sha256=self.lock_sha,
                          fit_receipt_sha256=m.sha(fit_path), selected_update=2000,
                          selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                          selected_model_state_sha256=digest("state" + name),
                          validation_candidates_replayed=30, target_scored=False,
                          target_used_for_selection=False, new_optimizer_updates=0,
                          outputs=dict(source=dict(archive_sha256=m.sha(array_root / "source.npz"))))
            replay_path = self.public / "source_replay_receipts" / (name + ".json")
            dump(replay_path, replay)
            seal["fit_receipt_sha256"][name] = m.sha(fit_path)
            seal["source_replay_sha256"][name] = m.sha(replay_path)
        dump(self.seal_path, seal)
        for unit in self.units:
            name = unit["name"]
            fit = m.read(self.public / "fits" / (name + ".json"))
            replay = m.read(self.public / "source_replay_receipts" / (name + ".json"))
            archive = self.root / ".cache" / m.STAGE / "evaluations" / name / "target.npz"
            receipt = dict(status="COMPLETE", unit=unit, target_used_for_selection=False,
                           new_optimizer_updates=0, lock_sha256=self.lock_sha,
                           source_selection_seal_sha256=m.sha(self.seal_path), selected_update=2000,
                           selected_checkpoint_sha256=fit["selected_checkpoint_sha256"],
                           selected_model_state_sha256=replay["selected_model_state_sha256"],
                           outputs=dict(target=dict(archive_sha256=m.sha(archive))))
            dump(self.public / "evaluation_receipts" / (name + ".json"), receipt)
        self.base_path = self.root / "base_manifest.json"
        base = dict(domains=list(m.DOMAINS), seeds=list(m.SEEDS), final_candidate_pool_sealed=True,
                    models=[dict(name="Existing" + str(index), status="CERTIFIED_COMPLETE",
                                 units=deepcopy(self.units)) for index in range(12)])
        dump(self.base_path, base)
        self.base_sha = m.sha(self.base_path)

    def assemble(self):
        return m.assemble(self.base_path, self.root, self.base_sha, self.lock_sha)

    def test_complete_390_metadata_only(self):
        result = self.assemble()
        self.assertEqual(result["final_assembly"]["total_evaluated_units"], 390)
        self.assertEqual(len(result["models"][-1]["units"]), 30)
        self.assertEqual(result["final_assembly"]["arrays_decoded_by_assembly"], 0)

    def test_source_incomplete_rejects_before_any_target_receipt(self):
        seal = m.read(self.seal_path)
        del seal["source_replay_sha256"][self.units[-1]["name"]]
        dump(self.seal_path, seal)
        reads = []
        original = m.read

        def tracked(path):
            reads.append(str(path))
            return original(path)

        with patch.object(m, "read", side_effect=tracked):
            with self.assertRaisesRegex(ValueError, "SOURCE_SEAL_COORDINATES"):
                self.assemble()
        self.assertFalse(any("evaluation_receipts" in path for path in reads))

    def test_changed_target_selected_checkpoint_rejected(self):
        path = self.public / "evaluation_receipts" / (self.units[0]["name"] + ".json")
        receipt = m.read(path)
        receipt["selected_checkpoint_sha256"] = digest("different")
        dump(path, receipt)
        with self.assertRaisesRegex(ValueError, "SOURCE_SELECTED_TARGET_MODEL"):
            self.assemble()

    def test_source_target_label_exposure_rejected(self):
        seal = m.read(self.seal_path)
        seal["target_used_for_selection"] = True
        dump(self.seal_path, seal)
        with self.assertRaisesRegex(ValueError, "SOURCE_ONLY_DIRECT_SEAL"):
            self.assemble()

    def test_fit_hash_change_rejected(self):
        path = self.public / "fits" / (self.units[0]["name"] + ".json")
        fit = m.read(path)
        fit["successful_updates"] = 4100
        dump(path, fit)
        with self.assertRaisesRegex(ValueError, "SOURCE_RECEIPT_IDENTITY"):
            self.assemble()

    def test_wrong_registered_lock_rejected(self):
        with self.assertRaisesRegex(ValueError, "DIRECT_LOCK_CHANGED"):
            m.assemble(self.base_path, self.root, self.base_sha, digest("wrong lock"))

    def test_output_identity_cannot_be_overwritten(self):
        target = self.root / "output.json"
        m.save(target, {"version": 1})
        m.save(target, {"version": 1})
        with self.assertRaisesRegex(ValueError, "COMPARISON_IDENTITY_DIFFERS"):
            m.save(target, {"version": 2})
        self.assertEqual(m.read(target), {"version": 1})


if __name__ == "__main__":
    unittest.main()
