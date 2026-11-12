"""Assemble the completed experiment's public, aggregate-only delivery."""
import argparse
import hashlib
import json
from pathlib import Path
import re


TASK = Path(__file__).resolve().parents[1]
ALLOWED = {".py", ".ps1", ".json", ".csv", ".md", ".svg", ".png", ".pdf"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build(output):
    require(not output.exists(), "FRESH_PUBLIC_REVIEW_DIRECTORY_REQUIRED")
    visual = TASK / "comparison/final_validated"
    summary = read(visual / "PUBLIC_SUMMARY.json")
    replay = read(visual / "ARRAY_REPLAY_AUTHENTICATION.json")
    plot_qa = read(visual / "FINAL_VISUALIZATION_QA.json")
    report_qa = read(TASK / "comparison/FINAL_COMPARISON_REPORT_QA.json")
    cost = read(TASK / "reports/FORMAL_EXECUTION_SUMMARY.json")
    run_public_qa = read(TASK / "publication/FINAL_PUBLICATION_QA.json")
    require(summary["status"] == "FINAL_COMPLETE_CANDIDATE_POOL" and summary["cohort_cells"] == 576
            and replay["units"] == 390 and len(summary["ranking"]) == 12
            and max(row["maximum_native_metric_difference"] for row in replay["arrays"]) == 0,
            "COMPLETE_390_NATIVE_ARRAY_REPLAY_REQUIRED")
    require(plot_qa["status"] == "PASS" and all(plot_qa["checks"].values())
            and report_qa["status"] == "PASS_FINAL_COMPARISON_REPORT"
            and all(report_qa["checks"].values())
            and report_qa["report_sha256"] == sha(TASK / "comparison/FINAL_COMPARISON_REPORT_ZH.md"),
            "COMPLETE_FIGURE_AND_REPORT_QA_REQUIRED")
    require(cost["new_formal_trainings_completed"] == cost["source_replays_completed"]
            == cost["target_units_completed"] == 30
            and cost["formal_trainings_failed"] == cost["formal_trainings_not_started"]
            == cost["debug_optimizer_updates"] == 0
            and cost["totals"]["successful_updates"] == 99800
            and run_public_qa["status"] == "PASS" and not run_public_qa["privacy_violations"],
            "COMPLETE_THIRTY_UNIT_EXECUTION_REQUIRED")
    initial_qa = read(TASK / "publication/INITIAL_PUBLICATION_QA.json")
    require(initial_qa["status"] == "PASS" and initial_qa["files"] == 95,
            "FROZEN_REGISTRATION_SOURCE_PACKAGE_REQUIRED")
    sources = {}

    def add(source, relative):
        source = source.resolve(strict=True)
        require(source.is_relative_to(TASK.resolve()) and not source.is_symlink(), "PUBLIC_SOURCE_SCOPE_CHANGED")
        require(relative not in sources and ".." not in Path(relative).parts
                and not Path(relative).is_absolute(), "DUPLICATE_OR_UNSAFE_PUBLIC_DESTINATION")
        require(source.suffix.lower() in ALLOWED, "UNREGISTERED_PUBLIC_FILE_TYPE")
        sources[relative] = (source, sha(source))

    initial = TASK / "publication/public_initial"
    for relative, expected in initial_qa["file_sha256"].items():
        require(sha(initial / relative) == expected, "REGISTRATION_SOURCE_BYTES_CHANGED")
        if relative != "README_ZH.md":
            add(initial / relative, relative)
    add(initial / "README_ZH.md", "report/REGISTRATION_README_ZH.md")
    add(TASK / "publication/INITIAL_PUBLICATION_QA.json", "PUBLICATION_INITIAL_QA.json")
    for source in sorted((TASK / "publication/public_final").iterdir()):
        if source.is_file():
            add(source, "results/direct_execution/" + source.name)
    add(TASK / "publication/FINAL_PUBLICATION_QA.json", "results/direct_execution/PUBLICATION_QA.json")
    for source in sorted((TASK / "comparison").iterdir()):
        if source.is_file() and source.suffix.lower() in {".py", ".ps1", ".json", ".csv", ".md"}:
            if source.name != "FINAL_COMPARISON_REPORT_PREPARATION_QA.json":
                add(source, "comparison/" + source.name)
    for source in sorted((TASK / "comparison/shared_scoring").iterdir()):
        if source.is_file():
            add(source, "comparison/shared_scoring/" + source.name)
    for source in sorted(visual.iterdir()):
        if source.is_file():
            require(source.suffix.lower() in {".json", ".csv", ".md"}
                    and "PRIVATE" not in source.name, "PUBLIC_AGGREGATE_SCOPE_CHANGED")
            add(source, "comparison/final_validated/" + source.name)
    figure_sources = sorted((visual / "figures").iterdir())
    require(len(figure_sources) == 51, "FIFTY_ONE_PUBLIC_FIGURE_EXPORTS_REQUIRED")
    for source in figure_sources:
        require(source.suffix.lower() in {".png", ".svg", ".pdf"}, "PUBLIC_FIGURE_TYPE_CHANGED")
        add(source, "comparison/final_validated/figures/" + source.name)
    for source in sorted((visual / "metadata_strata").iterdir()):
        if source.is_file():
            add(source, "comparison/final_validated/metadata_strata/" + source.name)
    for stem in ("INDEPENDENT_DIRECT_IMPLEMENTATION_REVIEW", "SAMPLING_INITIALIZATION_MATCHING_REVIEW",
                 "SAMPLING_INITIALIZATION_ALL30_REVIEW"):
        for suffix in (".json", "_ZH.md"):
            source = TASK / "reports" / (stem + suffix)
            add(source, "report/" + source.name)
    for source in (Path(__file__), TASK / "publication/prepare_shared_scoring.py"):
        add(source, "tools/" + source.name)

    private_path = re.compile(r"\b[A-Za-z]:[\\/]|/(?:data1|home)/[A-Za-z0-9_-]+/")
    ipv4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
    credential_literal = re.compile(r"\b(?:password|passwd|api_key|client_secret)\s*(?:=|:)\s*['\"][^'\"\n]+['\"]", re.I)
    files = {}
    output.mkdir(parents=True)
    for relative, (source, expected) in sources.items():
        data = source.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, "SOURCE_CHANGED_DURING_PUBLICATION")
        if source.suffix.lower() not in {".png", ".pdf"}:
            text = data.decode("utf-8-sig")
            require(not private_path.search(text), "PRIVATE_ABSOLUTE_PATH_" + relative)
            require(not ipv4.search(text), "HOST_ADDRESS_" + relative)
            require(not credential_literal.search(text), "CREDENTIAL_LITERAL_" + relative)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        files[relative] = dict(sha256=expected, bytes=len(data), source_scope=str(source.relative_to(TASK)))
    index = (
        "# Mamba3 Direct十域实验与统一比较\n\n"
        "30次正式训练、30份source复算和30份target评价全部完成，99,800次成功更新。"
        "与旧360单元合并后的390份数组已独立复算，最大native指标差为0。\n\n"
        "[最终中文比较报告](comparison/FINAL_COMPARISON_REPORT_ZH.md)给出13个完整模型、实际最强五、"
        "逐域逐种子、六窗口、同电池近尾、anchor与变化量以及权重敏感性结果。"
        "[完整运行成本和归档说明](results/direct_execution/README_FINAL_RUN_ZH.md)记录本轮执行。\n\n"
        "部署输入保持前100条加工记录VIQ及point mask。LODO划分、576电池、合法标签、scaler和"
        "31415/2024/1234三种子沿用原协议。100物理循环身份尚缺逐电池认证。\n\n"
        "Direct全轨迹十域等权MAPE为6.061434%，原Mamba3-Flow为6.267302%，SR-111为5.547768%。"
        "Direct相对Flow改善五域、恶化五域；五个固定分窗的域等权MAPE均更高。"
        "全部576电池等权下TimeMixer++为5.801982%，SR-111为7.221329%。\n\n"
        "原登记README保存在report/REGISTRATION_README_ZH.md。PUBLICATION_INITIAL_QA描述注册提交"
        "4f3d2a8的历史文件集合，当前文件身份以本目录PUBLISH_MANIFEST为准。"
        "原科学代码、SPEC、执行锁及回执保持各自认证版本。\n\n"
        "比较评分的完整共享源码和固定合同已保存于comparison/shared_scoring，保持原字节。"
        "使用run_combined_scoring.ps1时可将其作为ScoringRoot。"
        "网络与数据恢复步骤见DEPENDENCIES_ZH.md，运行仍需本地私有数据和认证初始化。\n\n"
        "完整checkpoint、逐电池标签、预测、mask、标识和日志均留私有E盘归档。"
        "十域电池材料、温控、工况与缺失来源见同仓库dataset_metadata_baseline_closure_v1交付。\n"
    ).encode("utf-8")
    generated = {"README_ZH.md": index, ".gitattributes": b"* -text\n"}
    for relative, data in generated.items():
        (output / relative).write_bytes(data)
        files[relative] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), source_scope="generated_final_index")
    for relative, (source, expected) in sources.items():
        require(sha(source) == expected and sha(output / relative) == expected, "PUBLIC_SOURCE_STABILITY_FAILED")
    manifest = dict(status="COMPLETE_30_DIRECT_390_UNIT_PUBLIC_DELIVERY", files=files,
        complete_models=13, target_units_independently_replayed=390,
        direct_execution_lock_sha256="f5bb9922d098a999552d8de6bbf631c8cbd936235df526782a75090d6cb790b3",
        report_sha256=report_qa["report_sha256"], original_receipts_modified=False,
        historical_initial_qa_scope="registration commit4f3d2a8; original README archived separately",
        privacy_issues=[], raw_data_published=False, checkpoints_published=False,
        individual_predictions_or_labels_published=False)
    (output / "PUBLISH_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=manifest["status"], files=len(files) + 1, privacy_issues=[])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
