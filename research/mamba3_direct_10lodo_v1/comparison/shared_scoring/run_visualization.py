"""Authenticate, independently score, select five baselines, and render figures."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

import plots
from scoring import (
    DOMAINS,
    SEEDS,
    METRICS,
    WINDOWS,
    authenticated_path,
    average_seeds,
    example_selection,
    file_sha,
    global_battery_equal,
    load_native,
    overall,
    paired_near_far,
    public_aggregate,
    read_json,
    require,
    score_unit,
    select_baselines,
    verify_manifest,
    write_csv,
    write_json,
)


def verify_receipt_risks(unit, rows, data):
    receipt = read_json(unit["receipt_path"])
    output = (
        receipt
        if unit.get("samba_fp64_chain") is not None
        else receipt["outputs"][unit.get("output_role", "target")]
    )
    if output.get("scaler_sha256"):
        require(
            output["scaler_sha256"] == data["scaler_sha256"],
            "RECEIPT_SCALER_IDENTITY_CHANGED",
        )
    score = output.get("scoring", {})
    require("full" in score, "CERTIFIED_NATIVE_RISK_MISSING")
    differences = []
    for window in WINDOWS:
        supported = [r for r in rows if r["window"] == window]
        certified = score.get(window, {})
        require(
            int(certified.get("cells", -1)) == len(supported),
            "CERTIFIED_WINDOW_CELL_SUPPORT_CHANGED",
        )
        require(
            int(certified.get("points", -1)) == sum(r["points"] for r in supported),
            "CERTIFIED_WINDOW_POINT_SUPPORT_CHANGED",
        )
        if not supported:
            continue
        for metric in METRICS:
            calculated = float(np.mean([r[metric] for r in supported]))
            require(
                certified.get(metric) is not None, "CERTIFIED_WINDOW_METRIC_MISSING"
            )
            differences.append(abs(calculated - float(certified[metric])))
    maximum = max(differences, default=0.0)
    require(maximum <= 1e-8, "INDEPENDENT_NATIVE_RISK_REPLAY_FAILED")
    return maximum


def collect_trajectories(models, selected, expected_ids):
    collection = {}
    for domain in DOMAINS:
        for identity in expected_ids[domain]:
            collection[(domain, identity)] = {}
    for model in models:
        if model["name"] not in selected:
            continue
        per_domain = defaultdict(dict)
        for unit in model["units"]:
            data = load_native(unit, expected_ids[unit["fold"]])
            per_domain[unit["fold"]][int(unit["seed"])] = data
        for domain, by_seed in per_domain.items():
            reference = by_seed[SEEDS[0]]
            for index, identity in enumerate(reference["ids"]):
                collection[(domain, identity)][model["name"]] = dict(
                    target=reference["target"][index],
                    mask=reference["mask"][index],
                    prediction_by_seed=np.stack(
                        [by_seed[seed]["prediction"][index] for seed in SEEDS]
                    ),
                )
    require(
        len(collection) == 576
        and all(set(rows) == set(selected) for rows in collection.values()),
        "COMPLETE_SELECTED_MODEL_TRAJECTORIES_REQUIRED",
    )
    return collection


def run(
    manifest_path,
    public_root,
    private_root,
    render_private=True,
    all_png=True,
    metadata_summary=None,
    cell_metadata=None,
):
    manifest, models, excluded, expected_ids, source_max = verify_manifest(
        manifest_path
    )
    private_root, public_root = Path(private_root), Path(public_root)
    private_root.mkdir(parents=True, exist_ok=True)
    public_root.mkdir(parents=True, exist_ok=True)
    contract_path = Path(__file__).with_name("FIGURE_AND_SCORING_CONTRACT.json")
    contract = read_json(contract_path)
    all_rows, all_components, replays = [], [], []
    support_signatures = {}
    scaler_by_fold = {}
    for model in models:
        for unit in sorted(
            model["units"],
            key=lambda u: (DOMAINS.index(u["fold"]), SEEDS.index(int(u["seed"]))),
        ):
            fold, seed = unit["fold"], int(unit["seed"])
            data = load_native(unit, expected_ids[fold])
            if fold in support_signatures:
                require(
                    support_signatures[fold] == data["support_signature"],
                    "LABEL_MASK_ANCHOR_SUPPORT_DIFFERS_ACROSS_MODELS_OR_SEEDS",
                )
                require(
                    scaler_by_fold[fold] == data["scaler_sha256"],
                    "SCALER_DIFFERS_ACROSS_MODELS_OR_SEEDS",
                )
            else:
                support_signatures[fold] = data["support_signature"]
                scaler_by_fold[fold] = data["scaler_sha256"]
            rows, components = score_unit(
                data, model["name"], fold, seed, source_max[fold]
            )
            maximum = verify_receipt_risks(unit, rows, data)
            all_rows.extend(rows)
            all_components.extend(components)
            replays.append(
                dict(
                    model=model["name"],
                    fold=fold,
                    seed=seed,
                    archive_sha256=unit["archive"]["sha256"],
                    receipt_sha256=unit["receipt"]["sha256"],
                    support_signature=data["support_signature"],
                    maximum_native_metric_difference=maximum,
                    anchor_fields_available="anchor_prediction" in data,
                    algorithm_identity=model["algorithm_identity"],
                )
            )
    average = average_seeds(all_rows)
    components = average_seeds(all_components)
    domains = public_aggregate(average)
    all_risks = overall(domains)
    battery_equal = global_battery_equal(average)
    selected, ranking = select_baselines(all_risks, models)
    figure_models = ["SR-111"] + selected
    paired_private, paired_public = paired_near_far(average, figure_models)
    examples = example_selection(expected_ids)
    summary = dict(
        status="DRAFT_VALIDATED_EXISTING_CANDIDATES"
        if manifest.get("final_candidate_pool_sealed") is not True
        else "FINAL_COMPLETE_CANDIDATE_POOL",
        candidates_finalized=manifest.get("final_candidate_pool_sealed") is True,
        cohort_cells=576,
        domains=list(DOMAINS),
        seeds=list(SEEDS),
        figure_models=figure_models,
        ranking=ranking,
        excluded_candidates=excluded,
        overall=all_risks,
        global_battery_equal=battery_equal,
        domain_metrics=domains,
        domain_seed_metrics=public_aggregate(all_rows, with_seed=True),
        anchor_components=public_aggregate(components),
        same_cell_near_far=paired_public,
        source_train_max_supported_query=source_max,
        contract_sha256=file_sha(contract_path),
        selection_protocol=contract["selection"],
        statistical_boundaries=contract["scientific_boundaries"],
        trajectories_private=True,
    )
    write_csv(private_root / "CELL_SEED_METRICS_PRIVATE.csv", all_rows)
    write_csv(private_root / "CELL_SEED_ANCHOR_COMPONENTS_PRIVATE.csv", all_components)
    write_csv(private_root / "CELL_MEAN_SEED_METRICS_PRIVATE.csv", average)
    write_csv(private_root / "SAME_CELL_NEAR_FAR_PRIVATE.csv", paired_private)
    write_json(
        private_root / "EXAMPLE29_SELECTION_PRIVATE.json",
        dict(salt="20261111", selected_by_labels_or_errors=False, cells=examples),
    )
    write_csv(public_root / "ALL_VALID_CANDIDATE_RANKING.csv", ranking)
    write_csv(public_root / "ALL_VALID_OVERALL_WINDOW_METRICS.csv", all_risks)
    write_csv(public_root / "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.csv", battery_equal)
    write_json(public_root / "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.json", dict(
        aggregation="mean_three_seed_risks_per_cell_then_equal_weight_supported_cells",
        primary_ranking_remains="ten_domain_equal_weight_full_MAPE",
        RMSE_definitions=dict(mean_cell_RMSE="mean of each cell's mean seed RMSE risk",
                              sqrt_mean_cell_MSE="square root of mean cell and seed MSE risks"),
        rows=battery_equal))
    write_csv(public_root / "DOMAIN_WINDOW_METRICS.csv", domains)
    write_csv(
        public_root / "DOMAIN_SEED_WINDOW_METRICS.csv", summary["domain_seed_metrics"]
    )
    write_csv(
        public_root / "ANCHOR_CHANGE_COMPONENTS.csv", summary["anchor_components"]
    )
    write_csv(public_root / "SAME_CELL_NEAR_FAR.csv", paired_public)
    write_json(
        public_root / "ARRAY_REPLAY_AUTHENTICATION.json",
        dict(
            status="PASS",
            units=len(replays),
            per_battery_values_published=False,
            metric_tolerance=1e-8,
            arrays=replays,
            label_mask_scaler_support_by_fold=support_signatures,
            input_manifest_sha256=file_sha(manifest_path),
            source_query_support_sha256=manifest["source_query_support"]["sha256"],
        ),
    )
    write_json(public_root / "PUBLIC_SUMMARY.json", summary)
    from add_global_battery_equal import write_comparison

    write_comparison(summary, battery_equal, public_root)
    if cell_metadata is not None:
        from metadata_strata import run as metadata_strata_run

        metadata_strata_run(private_root / "CELL_SEED_METRICS_PRIVATE.csv", cell_metadata,
                            public_root / "PUBLIC_SUMMARY.json", public_root / "metadata_strata",
                            private_root / "metadata_strata")
        from qa_metadata_strata import run as metadata_strata_qa

        metadata_strata_qa(public_root / "metadata_strata", public_root / "PUBLIC_SUMMARY.json",
                          public_root / "GLOBAL_BATTERY_EQUAL_WINDOW_METRICS.json")
    plots.public_figures(summary, public_root / "figures")
    if render_private:
        trajectories = collect_trajectories(models, figure_models, expected_ids)
        plots.private_trajectory_atlas(
            trajectories,
            figure_models,
            examples,
            private_root / "trajectories",
            all_png,
        )
    if metadata_summary is None:
        metadata_summary = (
            Path(__file__).resolve().parent.parent
            / "metadata/DOMAIN_METADATA_SUMMARY.json"
        )
    if Path(metadata_summary).is_file():
        from public_trajectory_and_metadata import (
            aggregate_trajectories,
            draw_domain_trajectories,
            metadata_risk_table,
        )

        trajectory_data, trajectory_rows = aggregate_trajectories(
            Path(manifest_path),
            public_root / "ARRAY_REPLAY_AUTHENTICATION.json",
            public_root / "PUBLIC_SUMMARY.json",
        )
        write_json(public_root / "DOMAIN_MEAN_TRAJECTORY_DATA.json", trajectory_data)
        write_csv(
            public_root / "DOMAIN_MEAN_TRAJECTORY_SOURCE_DATA.csv", trajectory_rows
        )
        draw_domain_trajectories(trajectory_data, public_root / "figures")
        metadata_risk_table(
            Path(metadata_summary), public_root / "PUBLIC_SUMMARY.json", public_root
        )
    report = (
        "# 统一评分与轨迹图说明\n\n"
        f"状态为 `{summary['status']}`。本轮独立复算{len(replays)}个正式评价单元，固定576块电池、10个LODO域及三个种子。\n\n"
        f"公开图展示SR-111与按预定目标域MAPE排序选出的五个完整baseline，分别为{'、'.join(selected)}。全候选排序表同时保留。该展示选择使用已有曝光目标结果。\n\n"
        "主要风险先对同电池三个种子风险取均值，再对域内电池取均值，最后十域等权。MAE及RMSE保持真实SOH单位。六窗口可能相互重叠，远端窗口的可评分电池数同时报告。\n\n"
        "次要范围诊断使用预先封存的source-train K100最大有监督query边界。范围内与范围外保持各自原合法目标标签支持。此边界只描述训练监督覆盖。\n\n"
        "anchor与变化量分解使用独立保存的learned_anchor、anchor_label_encoded及anchor_capacity_state，合法anchor状态为1。query101不会代替anchor100。MSE交叉项用于记录两类误差的补偿。\n\n"
        "私有轨迹固定按电池标识哈希选取每域前三块、UL_PUR两块，共29块，并附全576块图册。曲线为三种子预测均值，阴影为三种子最小至最大范围。真值缺口保持断开，坐标为provided-record。\n\n"
        "公开域级轨迹逐坐标使用全部比较模型共同的合法标签支持。n(h)随标签支持变化，曲线均值发布条件为n(h)≥2；完整n(h)仍覆盖单电池尾段。阴影为三个种子的域均值预测范围。元信息与域风险并列表采用描述性解释。\n\n"
        "公开文件只含域级聚合和身份哈希。逐电池标签、预测、误差及真实标识均留私有归档。\n"
    )
    (public_root / "VISUALIZATION_REPORT_ZH.md").write_text(report, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--public-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--skip-private-atlas", action="store_true")
    parser.add_argument("--skip-all-png", action="store_true")
    parser.add_argument("--metadata-summary", type=Path)
    parser.add_argument("--cell-metadata", type=Path)
    args = parser.parse_args()
    summary = run(
        args.manifest,
        args.public_root,
        args.private_root,
        not args.skip_private_atlas,
        not args.skip_all_png,
        args.metadata_summary,
        args.cell_metadata,
    )
    print(summary["status"], summary["figure_models"])


if __name__ == "__main__":
    main()
