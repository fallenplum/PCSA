"""Export all ten fitted Flow seeds from authenticated historical predictions."""
from collections import defaultdict
from pathlib import Path
import json
import time

import numpy as np
import torch

from scripts.viq10lodo import common as base
from scripts.viq10lodo.data import DOMAIN_COUNTS
from scripts.viq10lodo_seed_extension import common as extension
from scripts.common_flow_state_encoder_factorial.evaluate import load_archive, score_archive
from scripts.mamba_flow_fair_confirmation.replay import Checks


ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "results" / extension.STAGE
REPORT = ROOT / "report" / extension.STAGE
PRIVATE = ROOT / ".cache" / extension.STAGE
SEEDS = (42, 111, 555, 777, 1234, 2024, 2025, 2026, 3407, 31415)
ARMS = ("SR-111", "Vanilla-Mamba2-Flow")
WINDOWS = ("full", "near", "mid", "far800", "far1000", "tail")
RISKS = ("MAPE", "MAE", "RMSE")


def close(actual, expected, label):
    if actual is None or expected is None:
        assert actual is expected, label
    else:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, err_msg=label)


def collect_units():
    units = [(base, unit) for unit in base.units() if unit["arm"] in ARMS]
    units.extend((extension, unit) for unit in extension.units())
    identities = {(unit["arm"], unit["fold"], unit["seed"]) for _, unit in units}
    expected = {(arm, fold, seed) for arm in ARMS for fold in base.FOLDS for seed in SEEDS}
    assert identities == expected and len(units) == 200
    return sorted(units, key=lambda item: (item[1]["seed"], item[1]["arm"], item[1]["fold"]))


def generate():
    torch.set_num_threads(2)
    started = time.time()
    unit_rows = []
    authentication = []
    paired_cells = defaultdict(dict)
    checks = Checks()

    for index, (context, unit) in enumerate(collect_units(), start=1):
        receipt_path = context.PUBLIC / "evaluation_receipts" / (unit["name"] + ".json")
        receipt = context.read(receipt_path)
        assert receipt["status"] == "COMPLETE" and receipt["unit"] == unit
        assert receipt["target_used_for_selection"] is False
        archive_path = context.PRIVATE / "evaluations" / unit["name"] / "target.npz"
        digest = context.sha(archive_path)
        assert digest == receipt["outputs"]["target"]["archive_sha256"]
        archive = load_archive(archive_path)
        assert len(archive["ids"]) == DOMAIN_COUNTS[unit["fold"]]
        assert len(set(archive["ids"].astype(str))) == len(archive["ids"])
        assert set(archive["domains"].astype(str)) == {unit["fold"]}
        scoring, cells = score_archive(archive, checks, unit["name"] + "/historical_seed_export")
        checks.compare(scoring, receipt["outputs"]["target"]["scoring"], unit["name"] + "/receipt")
        for cell in cells:
            if cell["window"] == "full":
                key = (unit["seed"], unit["fold"], cell["battery_id"])
                paired_cells[key][unit["arm"]] = cell
        for window in WINDOWS:
            scores = scoring[window]
            unit_rows.append({
                "arm": unit["arm"], "seed": unit["seed"], "fold": unit["fold"],
                "window": window, "cells": scores["cells"], "points": scores["points"],
                **{risk: scores[risk] for risk in RISKS},
                "point_MAPE": scores["point_MAPE"],
                "selected_update": receipt["selected_update"],
                "selected_source_point_MAPE": receipt["outputs"]["source"]["scoring"]["full"]["point_MAPE"],
            })
        authentication.append({
            "arm": unit["arm"], "fold": unit["fold"], "seed": unit["seed"],
            "evaluation_receipt_sha256": context.sha(receipt_path),
            "target_prediction_archive_sha256": digest,
            "selected_checkpoint_sha256": receipt["selected_checkpoint_sha256"],
            "historical_source_selection_seal_sha256": receipt["source_selection_seal_sha256"],
            "historical_independent_checks": receipt["independent_checks"],
        })
        if index % 10 == 0:
            print("HISTORICAL_ARRAYS_REPLAYED", index, "/200", flush=True)
        del archive, cells

    seed_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            windows = {}
            for window in WINDOWS:
                rows = [row for row in unit_rows if row["seed"] == seed and row["arm"] == arm and row["window"] == window]
                assert len(rows) == 10 and {row["fold"] for row in rows} == set(base.FOLDS)
                supported = [row for row in rows if row["cells"] > 0]
                if window == "full":
                    assert len(supported) == 10 and sum(row["cells"] for row in rows) == 576
                windows[window] = {
                    "supported_domains": len(supported),
                    "cells": sum(row["cells"] for row in rows),
                    "points": sum(row["points"] for row in rows),
                    "domain_equal": {risk: float(np.mean([row[risk] for row in supported])) if supported else None for risk in RISKS},
                    "battery_equal": {risk: float(sum(row[risk] * row["cells"] for row in supported) / sum(row["cells"] for row in supported)) if supported else None for risk in RISKS},
                }
            seed_rows.append({"arm": arm, "seed": seed, "folds": 10, "windows": windows})

    previous = base.read(PUBLIC / "FINAL_SUMMARY.json")
    aggregate = {}
    for arm in ARMS:
        aggregate[arm] = {}
        for window in WINDOWS:
            rows = [row["windows"][window]["domain_equal"] for row in seed_rows if row["arm"] == arm]
            aggregate[arm][window] = {}
            for risk in RISKS:
                values = np.asarray([row[risk] for row in rows], dtype=np.float64)
                mean = float(values.mean())
                close(mean, previous["main"][arm][window]["domain_equal"][risk], arm + "/" + window + "/mean")
                aggregate[arm][window][risk] = {"mean": mean, "sample_std_ddof1": float(values.std(ddof=1))}

    comparisons = []
    for seed in SEEDS:
        candidate = next(row for row in seed_rows if row["arm"] == ARMS[0] and row["seed"] == seed)
        control = next(row for row in seed_rows if row["arm"] == ARMS[1] and row["seed"] == seed)
        paired = [value for key, value in paired_cells.items() if key[0] == seed]
        assert len(paired) == 576 and all(set(value) == set(ARMS) for value in paired)
        assert all(value[ARMS[0]]["points"] == value[ARMS[1]]["points"] for value in paired)
        windows = {
            window: {risk: control["windows"][window]["domain_equal"][risk] - candidate["windows"][window]["domain_equal"][risk] for risk in RISKS}
            for window in WINDOWS
        }
        differences = np.asarray([value[ARMS[1]]["MAPE"] - value[ARMS[0]]["MAPE"] for value in paired])
        comparisons.append({
            "seed": seed, "Vanilla_minus_SR111": windows,
            "paired_cells": 576, "improved_MAPE_cells": int((differences > 0).sum()),
            "worsened_MAPE_cells": int((differences < 0).sum()), "equal_MAPE_cells": int((differences == 0).sum()),
        })

    base.write(PUBLIC / "PER_SEED_METRICS.json", {
        "status": "ALL_200_HISTORICAL_PREDICTION_ARCHIVES_REPLAYED",
        "seeds": list(SEEDS), "arms": list(ARMS), "evaluation_units": 200,
        "aggregation": "battery_equal_within_domain_then_equal_weight_across_supported_domains",
        "seed_rows": seed_rows, "ten_seed_aggregate": aggregate, "paired_comparisons": comparisons,
        "sample_std_scope": "descriptive_variation_across_ten_fitted_seeds;ddof1",
        "input_coordinate": "first100_provided_records;physical_cycle_mapping_unresolved",
        "historical_target_development_exposure": True,
        "new_neural_training_updates": 0, "new_model_forwards": 0,
    })
    base.write(PUBLIC / "PER_SEED_DOMAIN_WINDOW_METRICS.json", {
        "status": "COMPLETE", "rows": unit_rows, "row_count": len(unit_rows),
        "MAPE_unit": "percent", "MAE_RMSE_unit": "native_SOH",
        "window_record_offsets": {"full": [101, 5000], "near": [101, 200], "mid": [201, 500], "far800": [501, 800], "far1000": [501, 1000], "tail": [1001, 5000]},
    })
    script_path = Path(__file__).resolve()
    base.write(PUBLIC / "PER_SEED_EXPORT_AUTHENTICATION.json", {
        "status": "PASS", "evaluation_units": 200, "domain_window_rows": len(unit_rows),
        "arrays_replayed": 200, "independent_checks": checks.count,
        "maximum_scoring_difference": checks.maximum_absolute_difference,
        "previous_ten_seed_means_recovered": True, "identifiers_exported": False,
        "new_optimizer_updates": 0, "new_model_forwards": 0,
        "export_script_sha256": base.sha(script_path), "units": authentication,
        "seconds": time.time() - started,
    })

    lines = [
        "# 十种子逐种子结果补充", "",
        "补充范围为SR-111与Vanilla-Mamba2-Flow的10个种子、10个LODO目标域，共200个既有评价单元。每份预测数组经SHA认证并用独立评分实现复算。新增训练更新与模型前向均为0。", "",
        "每个种子先对域内电池等权计算风险，再对十个目标域等权。输入沿用前100条提供记录的VIQ与point mask。物理循环映射仍有待认证。", "",
        "## 逐种子全轨迹MAPE", "",
        "| 种子 | SR-111 MAPE % | Vanilla MAPE % | Vanilla减SR，百分点 | SR改善电池数 /576 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        candidate = next(row for row in seed_rows if row["arm"] == ARMS[0] and row["seed"] == seed)
        control = next(row for row in seed_rows if row["arm"] == ARMS[1] and row["seed"] == seed)
        comparison = next(row for row in comparisons if row["seed"] == seed)
        lines.append(f"| {seed} | {candidate['windows']['full']['domain_equal']['MAPE']:.6f} | {control['windows']['full']['domain_equal']['MAPE']:.6f} | {comparison['Vanilla_minus_SR111']['full']['MAPE']:+.6f} | {comparison['improved_MAPE_cells']} |")
    lines += ["", "## 逐种子native MAE与RMSE", "", "| 种子 | SR MAE | Vanilla MAE | SR RMSE | Vanilla RMSE |", "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        candidate = next(row for row in seed_rows if row["arm"] == ARMS[0] and row["seed"] == seed)["windows"]["full"]["domain_equal"]
        control = next(row for row in seed_rows if row["arm"] == ARMS[1] and row["seed"] == seed)["windows"]["full"]["domain_equal"]
        lines.append(f"| {seed} | {candidate['MAE']:.8f} | {control['MAE']:.8f} | {candidate['RMSE']:.8f} | {control['RMSE']:.8f} |")
    lines += ["", "## 十种子均值与训练随机性描述", "", "| 模型 | MAPE均值 % | 种子间样本标准差 | native MAE均值 | native RMSE均值 |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        risks = aggregate[arm]["full"]
        lines.append(f"| {arm} | {risks['MAPE']['mean']:.6f} | {risks['MAPE']['sample_std_ddof1']:.6f} | {risks['MAE']['mean']:.8f} | {risks['RMSE']['mean']:.8f} |")
    lines += [
        "", "JSON补表保留每个种子的逐域、六窗口、MAPE、MAE、RMSE、电池数、点支持数和source选模指标。未支持窗口的风险记录为null。逐电池编号、预测、标签、mask与权重保存在私有工件中。", "",
        "种子间标准差使用ddof=1。它描述十次拟合的离散程度。四域与其余历史目标域均已有研发曝光。当前三种子扩展使用31415、2024、1234，这三个种子依据历史SR-111目标结果后选，须以条件比较解释。", "",
        "原FINAL_SUMMARY.json及其十种子均值保留。该补充提供完整逐种子记录。", "",
    ]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "PER_SEED_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    final_path = REPORT / "FINAL_REPORT.md"
    marker = "\n## 逐种子结果补充\n"
    existing = final_path.read_text(encoding="utf-8").split(marker)[0].rstrip()
    appendix = "\n\n逐种子对照表见同目录PER_SEED_REPORT.md。20条模型×种子汇总见PER_SEED_METRICS.json，1200条模型×种子×目标域×窗口记录见PER_SEED_DOMAIN_WINDOW_METRICS.json。200份预测数组独立复算均通过，原十种子均值一致。\n"
    final_path.write_text(existing + marker + appendix, encoding="utf-8")
    print("ALL_TEN_SEED_EXPORTS_COMPLETE", flush=True)


if __name__ == "__main__":
    generate()
