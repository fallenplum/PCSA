"""Final-gate synthetic tests and optional default-progress parity dry run."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import publish_final_candidate as candidate

VISUAL = candidate.TASK / "visualization"
sys.path.insert(0, str(VISUAL))
from test_final_manifest import fixture, digest


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def final_fixture(root):
    paths = fixture(root / "base")
    snapshot = paths["metadata"]
    results = snapshot / "results"
    merged_lock = read(snapshot / "report" / candidate.MERGED_STAGE / "EXPERIMENT_LOCK.json")
    seal_path = results / candidate.MERGED_STAGE / "ALL_SOURCE_SELECTIONS_SEALED.json"
    seal = read(seal_path)
    for item in merged_lock["registrations"]:
        unit, stage = item["unit"], item["execution_stage"]
        name = unit["name"]
        fit_path = results / stage / "fits" / (name + ".json")
        replay_path = results / stage / "source_replay_receipts" / (name + ".json")
        fit, replay = read(fit_path), read(replay_path)
        fit.update(successful_updates=2500, validations_completed=25)
        write(fit_path, fit)
        replay.update(fit_receipt_sha256=candidate.sha(fit_path), logical_step_ledger=dict(logical_updates=2500))
        write(replay_path, replay)
        seal["units"][name].update(fit_receipt_sha256=candidate.sha(fit_path), source_replay_receipt_sha256=candidate.sha(replay_path))
    write(seal_path, seal)
    seal_sha = candidate.sha(seal_path)
    for item in merged_lock["registrations"]:
        unit, stage = item["unit"], item["execution_stage"]
        path = results / stage / "evaluation_receipts" / (unit["name"] + ".json")
        target = read(path)
        target.update(source_selection_seal_sha256=seal_sha,
            fit_receipt_sha256=seal["units"][unit["name"]]["fit_receipt_sha256"])
        write(path, target)
    samba_root = paths["samba_public"]
    matrix_path = samba_root / "MATRIX_METADATA.json"
    matrix = read(matrix_path)
    for path in (samba_root / "target_receipts").glob("*.json"):
        row = read(path)
        row["target_release_seals"]["adapted120_source_seal_sha256"] = seal_sha
        write(path, row)
        matrix["units"]["target"][row["unit"]["name"]]["receipt_sha256"] = candidate.sha(path)
    write(matrix_path, matrix)
    old = read(paths["existing"])
    support = {fold:digest("support/"+fold) for fold in candidate.FOLDS}
    arrays = []
    for model in old["models"]:
        if model["name"] in candidate.FINAL_HISTORICAL_MODELS:
            arrays += [dict(model=model["name"], fold=u["fold"], seed=u["seed"],
                receipt_sha256=u["receipt"]["sha256"], archive_sha256=u["archive"]["sha256"],
                support_signature=support[u["fold"]], maximum_native_metric_difference=0.) for u in model["units"]]
    for item in merged_lock["registrations"]:
        u, stage = item["unit"], item["execution_stage"]
        path = results / stage / "evaluation_receipts" / (u["name"]+".json")
        target=read(path)
        arrays.append(dict(model=u["arm"], fold=u["fold"], seed=u["seed"], receipt_sha256=candidate.sha(path),
            archive_sha256=target["outputs"]["target"]["archive_sha256"], support_signature=support[u["fold"]], maximum_native_metric_difference=0.))
    for path in (samba_root / "target_receipts").glob("*.json"):
        target=read(path)
        u=target["unit"]
        arrays.append(dict(model=u["arm"], fold=u["fold"], seed=u["seed"], receipt_sha256=candidate.sha(path),
            archive_sha256=target["archive_sha256"], support_signature=support[u["fold"]], maximum_native_metric_difference=0.))
    visual = root / "final_visual"
    visual.mkdir()
    model_names = sorted({row["model"] for row in arrays} - {"SR-111"})
    ranking = [dict(model=name, rank=index, selected_for_figures=index<=5, window="full", complete_ten_domains=True, MAPE=float(index))
               for index,name in enumerate(model_names,1)]
    summary = dict(status="FINAL_COMPLETE_CANDIDATE_POOL", candidates_finalized=True, cohort_cells=576,
        domains=list(candidate.FOLDS), seeds=list(candidate.SEEDS), ranking=ranking,
        figure_models=["SR-111"]+model_names[:5], excluded_candidates=[])
    write(visual / "PUBLIC_SUMMARY.json", summary)
    write(visual / "ARRAY_REPLAY_AUTHENTICATION.json", dict(status="PASS",units=390,arrays=arrays,label_mask_scaler_support_by_fold=support))
    for filename in candidate.VISUAL_PUBLIC_FILES:
        path=visual / filename
        if path.exists() or filename in ("FINAL_VISUALIZATION_QA.json","EXISTING_VALIDATED_FINDINGS_ZH.md"):
            continue
        path.write_text("{}\n" if path.suffix==".json" else "synthetic aggregate metadata\n",encoding="utf-8")
    figure_sha={}
    for name in candidate.FIGURES:
        for suffix in ("png","svg","pdf"):
            path=visual / "figures" / (name+"."+suffix)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"SYNTHETIC_METADATA_ONLY_NOT_A_SCIENTIFIC_FIGURE")
            figure_sha[path.name]=candidate.sha(path)
    qa=dict(status="PASS",scientific_scope=summary["status"],checks=dict(synthetic_metadata_fixture=True),private_pngs=576,public_figure_families=17,
        public_artifact_sha256={path.name:candidate.sha(path) for path in visual.iterdir() if path.is_file()}, public_figure_sha256=figure_sha)
    write(visual / "FINAL_VISUALIZATION_QA.json",qa)
    strata=visual / "metadata_strata"
    strata.mkdir()
    for filename in candidate.FINAL_STRATA_FILES:
        path=strata / filename
        path.write_text("{}\n" if path.suffix==".json" else "synthetic metadata aggregate\n",encoding="utf-8")
    write(strata / "METADATA_STRATA_PROTOCOL.json",dict(exact_join_cells=576,cohort_cells=576,unmatched_cells=0,minimum_public_cells=2,
        selected_models=summary["figure_models"],input_sha256=dict(summary=candidate.sha(visual / "PUBLIC_SUMMARY.json"))))
    write(strata / "METADATA_STRATA_QA.json",dict(status="PASS_PUBLIC_METADATA_STRATA_INDEPENDENT_QA",checks=dict(synthetic=True)))
    budget=root / "budget"
    budget.mkdir()
    for filename in candidate.FINAL_BUDGET_FILES:
        (budget / filename).write_text("{}\n" if filename.endswith(".json") else "synthetic aggregate comparison\n",encoding="utf-8")
    write(budget / "BUDGET_COMPARISON_PROTOCOL.json",dict(status="PASS_MATCHED_AGGREGATE_BUDGET_COMPARISON",self_comparison=False,
        no_better_of_old_new_selection=True,arms=["CPMLP-VIQ","S-Mamba-VIQ","PatchTST-VIQ","TimeMixerPP-VIQ"],
        seeds=list(candidate.SEEDS),windows=list(candidate.FINAL_WINDOWS),input_csv_sha256=dict(new={filename:candidate.sha(visual / filename)
            for filename in ("DOMAIN_SEED_WINDOW_METRICS.csv","DOMAIN_WINDOW_METRICS.csv","ALL_VALID_OVERALL_WINDOW_METRICS.csv","GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv")})))
    cost=root / "cost"
    cost.mkdir()
    coverage=lambda value:dict(coverage_units=120,unknown_units=0,known_sum=value)
    locks={stage:candidate.sha(snapshot / "report" / stage / "EXPERIMENT_LOCK.json") for stage in (candidate.SOURCE_STAGE,candidate.TIME_STAGE)}
    write(cost / "EXECUTION_COST_SUMMARY.json",dict(status="READ_ONLY_JSON_EXECUTION_ACCOUNTING_SNAPSHOT",
        audit_code_sha256=candidate.sha(candidate.TASK / "execution_audit/audit.py"),
        archive_coverage_code_sha256=candidate.sha(candidate.TASK / "execution_audit/archive_coverage.py"),registration_lock_sha256=locks,
        current_source_training=dict(registered_units=120,completed_fits=120,source_evaluations_complete=120,target_evaluations_complete=120,
            source_score_pairs=dict(complete_pairs=120),logical_successful_updates=coverage(300000),
            known_physical_successful_updates=coverage(300000),uncertain_optimizer_steps=coverage(0)),
        source_debug_summary=dict(known_successful_discarded_updates=5,unknown_update_units=0),
        interrupted_TimeV1=dict(status="FINAL_ARCHIVE_COUNTS_AVAILABLE",proof_available=True,completed_steps=446,pending_steps=0,
            separately_preserved_checkpoint_files=6,checkpoint_current_size_matches=6),
        archive_coverage=dict(status="COMPLETE_METADATA_AND_SIZE_COVERAGE",registered_units=120),
        samba=dict(source_complete=30,target_complete=30)))
    report=root / "completed_report.md"
    report.write_text("# 合成最终报告\n\n"+"此文件仅用于元数据门禁合成验收，没有真实模型结果。"*100,encoding="utf-8")
    return dict(snapshot=snapshot,visual=visual,budget=budget,cost=cost,report=report)


class FinalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory(dir=HERE)
        cls.root=Path(cls.temporary.name)
        cls.paths=final_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def call(self):
        p=self.paths
        return candidate.final_validation([p["snapshot"]],p["visual"],p["cost"],p["budget"],p["report"])

    def change(self,path,update,expected):
        original=path.read_bytes()
        value=read(path)
        update(value)
        write(path,value)
        try:
            with self.assertRaisesRegex(ValueError,expected):
                self.call()
        finally:
            path.write_bytes(original)

    def test_complete390_metadata_gate(self):
        evidence,guards=self.call()
        self.assertEqual((evidence["included_models"],evidence["included_target_units"]),(13,390))
        self.assertEqual(evidence["new_adapted_logical_successful_updates"],300000)
        self.assertTrue(evidence["registered_target_matrix_complete"])
        self.assertFalse(evidence["target_arrays_opened"])
        self.assertGreater(len(guards),400)

    def test_template_rejected(self):
        p=self.paths["report"]
        original=p.read_bytes()
        p.write_text(original.decode()+"\n[待实际评分]\n",encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError,"TEMPLATE_OR_PENDING"):
                self.call()
        finally:
            p.write_bytes(original)

    def test_historical_candidate_pool_rejected(self):
        self.change(self.paths["visual"]/"PUBLIC_SUMMARY.json",lambda row:row.update(candidates_finalized=False),"CANDIDATE_POOL_NOT_SEALED")

    def test_wrong_array_count_rejected(self):
        self.change(self.paths["visual"]/"ARRAY_REPLAY_AUTHENTICATION.json",lambda row:row.update(units=389),"360_OR390_ARRAY")

    def test_plot_QA_failure_rejected(self):
        self.change(self.paths["visual"]/"FINAL_VISUALIZATION_QA.json",lambda row:row.update(status="FAIL"),"PLOT_AND_PRIVATE_ATLAS_QA")

    def test_incomplete_source_seal_rejected(self):
        path=self.paths["snapshot"]/"results"/candidate.MERGED_STAGE/"ALL_SOURCE_SELECTIONS_SEALED.json"
        self.change(path,lambda row:row.update(source_units=119),"ALL120_SOURCE")

    def test_missing_target_receipt_rejected(self):
        path=next((self.paths["snapshot"]/"results"/candidate.SOURCE_STAGE/"evaluation_receipts").glob("*.json"))
        hold=path.with_suffix(".withheld")
        path.rename(hold)
        try:
            with self.assertRaisesRegex(ValueError,"SNAPSHOT_FILE_MISSING"):
                self.call()
        finally:
            hold.rename(path)

    def test85fit_smoke_cost_rejected(self):
        self.change(self.paths["cost"]/"EXECUTION_COST_SUMMARY.json",lambda row:row["current_source_training"].update(completed_fits=85),"COMPLETE120_EXECUTION")

    def test_partial_archive_cost_rejected(self):
        self.change(self.paths["cost"]/"EXECUTION_COST_SUMMARY.json",lambda row:row["archive_coverage"].update(status="PARTIAL_METADATA_AND_SIZE_COVERAGE"),"ARCHIVE_AND_SAMBA_COSTS_INCOMPLETE")

    def test_self_budget_comparison_rejected(self):
        self.change(self.paths["budget"]/"BUDGET_COMPARISON_PROTOCOL.json",lambda row:row.update(self_comparison=True,status="PASS_SELF_COMPARISON_NO_NEW_RESULTS"),"REAL_BUDGET_COMPARISON")

    def test_incomplete_Samba29_rejected(self):
        path=self.paths["snapshot"]/"results"/candidate.SAMBA_STAGE/"MATRIX_METADATA.json"
        self.change(path,lambda row:row.update(status="IN_PROGRESS",eligible_for_main_table=False,target_units_complete=29),"SAMBA_UNIFORM30_COMPLETION")

    def test_source_target_model_change_rejected(self):
        path=next((self.paths["snapshot"]/"results"/candidate.SOURCE_STAGE/"evaluation_receipts").glob("*.json"))
        self.change(path,lambda row:row.update(selected_model_state_sha256=digest("WRONG_SELECTED_STATE")),"SOURCE_TARGET_SELECTED_MODEL_CHANGED")

    def check360(self,numerical_failure):
        p=self.paths
        files=[p["visual"]/"PUBLIC_SUMMARY.json",p["visual"]/"ARRAY_REPLAY_AUTHENTICATION.json",
            p["visual"]/"FINAL_VISUALIZATION_QA.json",p["visual"]/"metadata_strata/METADATA_STRATA_PROTOCOL.json",
            p["snapshot"]/"results"/candidate.SAMBA_STAGE/"MATRIX_METADATA.json",p["cost"]/"EXECUTION_COST_SUMMARY.json"]
        originals={path:path.read_bytes() for path in files}
        summary,authentication,qa,strata,matrix,cost=map(read,files)
        summary["ranking"]=[row for row in summary["ranking"] if row["model"]!="SambaMixer-VIQ"]
        for rank,row in enumerate(summary["ranking"],1):
            row.update(rank=rank,selected_for_figures=rank<=5)
        summary["figure_models"]=["SR-111"]+[row["model"] for row in summary["ranking"][:5]]
        summary["excluded_candidates"]=[dict(model="SambaMixer-VIQ",reason="UNIFORM_NUMERICAL_FAILURE")]
        authentication.update(units=360,arrays=[row for row in authentication["arrays"] if row["model"]!="SambaMixer-VIQ"])
        matrix.update(status="FAILED",eligible_for_main_table=False,target_units_complete=29,
            failures=[dict(numerical_nonfinite=numerical_failure,phase="target")])
        cost["samba"]["target_complete"]=29
        write(files[0],summary)
        write(files[1],authentication)
        qa["public_artifact_sha256"].update({path.name:candidate.sha(path) for path in files[:2]})
        strata.update(selected_models=summary["figure_models"],input_sha256=dict(summary=candidate.sha(files[0])))
        for path,value in zip(files[2:],(qa,strata,matrix,cost)):
            write(path,value)
        try:
            return self.call()
        finally:
            for path,payload in originals.items():
                path.write_bytes(payload)

    def test360_requires_actual_numerical_failure(self):
        with self.assertRaisesRegex(ValueError,"360_REQUIRES_EXPLICIT_UNIFORM_SAMBA_NUMERICAL_FAILURE"):
            self.check360(False)

    def test360_with_explicit_Samba_failure_accepted(self):
        evidence,_=self.check360(True)
        self.assertEqual((evidence["included_models"],evidence["included_target_units"]),(12,360))
        self.assertFalse(evidence["registered_target_matrix_complete"])
        self.assertTrue(evidence["Samba_uniform_arm_excluded"])


def default_parity(snapshot,visual,output):
    """Build both default paths from one frozen metadata-only snapshot."""
    import publish as original
    snapshot,visual,output=map(Path,(snapshot,visual,output))
    output.mkdir(parents=True,exist_ok=False)
    frozen=output/"snapshot"
    for path in snapshot.rglob("*"):
        if path.is_file() and path.suffix in (".json",".py"):
            relative=path.relative_to(snapshot)
            destination=frozen/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,destination)
    class FixedDatetime:
        @classmethod
        def now(cls,tz=None):
            return datetime(2026,11,11,12,0,0,tzinfo=tz or timezone.utc)
    previous=(original.datetime,candidate.datetime)
    original.datetime=candidate.datetime=FixedDatetime
    original_sha=original.sha(Path(original.__file__))
    try:
        first=original.build(output/"original",[frozen],visual)
        second=candidate.build(output/"candidate",[frozen],visual)
    finally:
        original.datetime,candidate.datetime=previous
    assert original.sha(Path(original.__file__))==original_sha
    assert set(first["files"])==set(second["files"])
    unexpected=[]
    for name in first["files"]:
        if name in ("tools/publish.py","PRIVACY_CHECK.json"):
            continue
        if (output/"original"/name).read_bytes()!=(output/"candidate"/name).read_bytes():
            unexpected.append(name)
    assert not unexpected,unexpected
    a=read(output/"original/PRIVACY_CHECK.json")
    b=read(output/"candidate/PRIVACY_CHECK.json")
    a["files"].pop("tools/publish.py")
    b["files"].pop("tools/publish.py")
    assert a==b
    assert first["issues"]==second["issues"]
    result=dict(status="PASS_DEFAULT_PROGRESS_PARITY_DRYRUN",files=len(first["files"]),
        unexpected_file_differences=unexpected,expected_source_difference="tools/publish.py and its privacy hash entry",
        running_publisher_sha256_unchanged=original_sha,git_commands_executed=0,apply_called=False,
        scientific_arrays_opened=0,default_progress_paths_and_contents_preserved=True)
    write(output/"DEFAULT_PARITY_ACCEPTANCE.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--default-parity",action="store_true")
    parser.add_argument("--snapshot",type=Path)
    parser.add_argument("--visual-public",type=Path)
    parser.add_argument("--output",type=Path)
    options,remaining=parser.parse_known_args()
    if options.default_parity:
        if not all((options.snapshot,options.visual_public,options.output)):
            raise ValueError("EXPLICIT_DEFAULT_PARITY_INPUTS_REQUIRED")
        default_parity(options.snapshot,options.visual_public,options.output)
    else:
        unittest.main(argv=[sys.argv[0]]+remaining)
