"""One sealed inner-development readout of the registered ten methods.

This module consumes frozen prediction archives. It never imports a predictor,
Torch, an optimizer, or a source selector. Battery-level risks stay private;
only anonymous aggregates are written into the public results directory.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.target_observation_validity import scoring as old


TASKS = ("outer_HUST__inner_ISU_ILCC", "outer_ISU_ILCC__inner_MATR",
         "outer_RWTH__inner_Stanford_2", "outer_MATR__inner_Tongji")
SEEDS = (42, 3407)
MODELS = ("N", "A", "D", "Ridge-S", "Ridge-A", "Ridge-D", "C_N", "C_D", "G", "H")
SEEDED = frozenset(MODELS) - {"Ridge-S", "Ridge-A", "Ridge-D"}
REFERENCES = ("N", "D", "G", "C_N", "C_D")
COMPARISONS = tuple((model, reference) for model in MODELS for reference in REFERENCES if model != reference)
WINDOWS = ("full", "near", "mid", "far")
POPULATIONS = ("all", "B_joint")
SENSITIVITIES = ("four_domains", "exclude_Tongji")
METRICS = ("mae", "rmse", "mape", "bias", "mse", "level_mse", "shape_mse", "cross_term")
COUNTS = ("registered_batteries", "population_batteries", "batteries", "unsupported_batteries",
          "points", "mape_batteries", "mape_points", "nonpositive_points", "positive_small_points")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def mean(values):
    values = [float(value) for value in values if value is not None]
    return math.fsum(values) / len(values) if values else None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def _csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    require("battery_id" not in keys, "BATTERY_LEVEL_ROWS_MUST_STAY_PRIVATE")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def score_archive(archive, capacity_state=None, *, task, model, seed, phase="inner",
                  target_support=None):
    """Reuse the independently replayed V metric arithmetic, not its old seeds.

    Omitted state arrays are permitted only for archives explicitly certified as
    carrying a V1.1 target_mask. In that case the certified mask is authoritative.
    The same full-trajectory bias defines level/shape/cross in every window.
    """
    require(task in TASKS and model in MODELS and phase in ("inner", "source_validation"),
            "ONLY_REGISTERED_CONTEXT_METHOD_AND_DEVELOPMENT_PHASE_ALLOWED")
    require(seed in SEEDS if model in SEEDED else seed is None, "REGISTERED_TWO_SEEDS_OR_UNSEEDED_RIDGE_REQUIRED")
    _, target, legacy = old.validate_archive(archive)
    if capacity_state is None:
        require(target_support == "V1.1", "EXPLICIT_V1_1_SUPPORT_CERTIFICATION_REQUIRED")
        capacity_state = np.ones_like(legacy, dtype=np.uint8)
    valid = old.make_masks(legacy, target, capacity_state)["V"]
    domains = set(map(str, archive["domains"]))
    outer, inner = task.removeprefix("outer_").split("__inner_")
    if phase == "inner":
        require(domains == {inner}, "ONLY_REGISTERED_INNER_DOMAIN_MAY_BE_SCORED")
    else:
        require(not domains.intersection((outer, inner)), "INNER_OR_OUTER_FOUND_IN_SOURCE_VALIDATION")
    metadata = dict(task=task, model=model, seed=seed, phase=phase)
    rows = []
    for population in POPULATIONS:
        members = old.joint_population(valid) if population == "B_joint" else None
        rows.extend(row for row in old.score_archive(archive, capacity_state, "V", population=population,
                    members=members, metadata=metadata) if row["window"] in WINDOWS)
    return rows


def _domain_risk(rows):
    population = [row for row in rows if row["in_population"]]
    supported = [row for row in population if row["points"]]
    percentage = [row for row in supported if row["mape"] is not None]
    return dict(registered_batteries=len(rows), population_batteries=len(population),
        batteries=len(supported), unsupported_batteries=len(population) - len(supported),
        points=sum(row["points"] for row in supported), mape_batteries=len(percentage),
        mape_points=sum(row["mape_points"] for row in supported),
        nonpositive_points=sum(row["nonpositive_points"] for row in supported),
        positive_small_points=sum(row["positive_small_points"] for row in supported),
        **{metric: mean(row[metric] for row in (percentage if metric == "mape" else supported))
           for metric in METRICS})


def aggregate_rows(rows):
    """Battery -> source/inner domain -> context; no query/seed pooling."""
    keys = ("phase", "population", "task", "model", "seed", "window")
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    domain_rows, context_rows = [], []
    for key, group in groups.items():
        meta = dict(zip(keys, key))
        risks = []
        for domain in sorted({row["domain"] for row in group}):
            risk = _domain_risk([row for row in group if row["domain"] == domain])
            domain_rows.append(dict(meta, domain=domain, **risk))
            risks.append(risk)
        context_rows.append(dict(meta, supported_domains=sum(risk["batteries"] > 0 for risk in risks),
            **{name: sum(risk[name] for risk in risks) for name in COUNTS},
            **{metric: mean(risk[metric] for risk in risks) for metric in METRICS}))
    return domain_rows, context_rows


def overall_rows(context_rows):
    """Context/domain means per seed, then seed-risk mean; counts only once."""
    groups = defaultdict(list)
    for row in context_rows:
        for sensitivity in SENSITIVITIES:
            if sensitivity == "exclude_Tongji" and row["task"].endswith("__inner_Tongji"):
                continue
            key = tuple(row[name] for name in ("phase", "population", "model", "window", "seed")) + (sensitivity,)
            groups[key].append(row)
    by_seed = []
    for key, group in groups.items():
        meta = dict(zip(("phase", "population", "model", "window", "seed", "sensitivity"), key))
        by_seed.append(dict(meta, scope="one_seed", supported_contexts=sum(row["batteries"] > 0 for row in group),
            **{name: sum(row[name] for row in group) for name in COUNTS},
            **{metric: mean(row[metric] for row in group) for metric in METRICS}))
    final_groups = defaultdict(list)
    for row in by_seed:
        final_groups[tuple(row[name] for name in ("phase", "population", "model", "window", "sensitivity"))].append(row)
    final = []
    for key, group in final_groups.items():
        expected = set(SEEDS) if key[2] in SEEDED else {None}
        require({row["seed"] for row in group} == expected and len(group) == len(expected), "COMPLETE_NEW_PROTOCOL_SEEDS_REQUIRED")
        require(all(len({row[name] for row in group}) == 1 for name in (*COUNTS, "supported_contexts")),
                "MODEL_SEED_SUPPORT_CHANGED")
        final.append(dict(zip(("phase", "population", "model", "window", "sensitivity"), key),
            scope="equal_seed_mean", seed="mean", seed_count=len(group),
            **{name: group[0][name] for name in (*COUNTS, "supported_contexts")},
            **{metric: mean(row[metric] for row in group) for metric in METRICS}))
    return by_seed + final


def seed_mean_pairs(rows):
    """All fixed references; average risks of a battery across the two seeds."""
    groups = defaultdict(list)
    keys = ("phase", "population", "task", "domain", "window", "battery_id", "model")
    for row in rows:
        if row["in_population"]:
            groups[tuple(row[name] for name in keys)].append(row)
    averaged = {}
    for key, group in groups.items():
        expected = set(SEEDS) if key[-1] in SEEDED else {None}
        require({row["seed"] for row in group} == expected and len(group) == len(expected), "PAIRS_REQUIRE_ALL_REGISTERED_SEEDS")
        require(len({row["points"] for row in group}) == 1, "PAIRED_SEED_SUPPORT_CHANGED")
        averaged[key] = dict(points=group[0]["points"], **{metric: mean(row[metric] for row in group) for metric in METRICS})
    paired = []
    for key, reference in averaged.items():
        for candidate, control in COMPARISONS:
            if key[-1] != control:
                continue
            candidate_key = (*key[:-1], candidate)
            require(candidate_key in averaged, "FIXED_COMPARISON_METHOD_MISSING")
            value = averaged[candidate_key]
            require(reference["points"] == value["points"], "PAIRED_METHOD_SUPPORT_CHANGED")
            paired.append(dict(zip(keys[:-1], key[:-1]), candidate=candidate, reference=control,
                points=value["points"], **{metric + "_candidate": value[metric] for metric in METRICS},
                **{metric + "_reference": reference[metric] for metric in METRICS},
                **{metric + "_delta": value[metric] - reference[metric]
                   if value[metric] is not None and reference[metric] is not None else None for metric in METRICS}))
    return paired


def paired_summaries(paired):
    keys = ("phase", "population", "task", "domain", "window", "candidate", "reference")
    groups = defaultdict(list)
    for row in paired:
        groups[tuple(row[name] for name in keys)].append(row)
    results = []
    for key, group in groups.items():
        row = dict(zip(keys, key), paired_batteries=sum(value["points"] > 0 for value in group),
                   points=sum(value["points"] for value in group))
        for metric in METRICS:
            deltas = [value[metric + "_delta"] for value in group if value[metric + "_delta"] is not None]
            row.update({metric + "_pairs": len(deltas), metric + "_delta": mean(deltas),
                metric + "_improved": sum(value < 0 for value in deltas),
                metric + "_worsened": sum(value > 0 for value in deltas),
                metric + "_ties": sum(value == 0 for value in deltas),
                metric + "_improvement_fraction": mean(value < 0 for value in deltas)})
        results.append(row)
    return results


def bootstrap_pairs(paired, *, resamples=2000, seed=3407):
    """Paired clusters, equal domains, same battery draw across methods/seeds.

    Seeds have already been averaged inside each battery; no seed is treated as
    an additional patient/battery. Identical battery sets share draws across all
    windows, populations and the prespecified Tongji exclusion sensitivity.
    """
    require(resamples == 2000 and seed == 3407, "FIXED_BOOTSTRAP_REGISTRATION_REQUIRED")
    groups = defaultdict(list)
    for row in paired:
        if row["phase"] != "inner" or row["mae_delta"] is None:
            continue
        for sensitivity in SENSITIVITIES:
            if sensitivity == "exclude_Tongji" and row["domain"] == "Tongji":
                continue
            key = tuple(row[name] for name in ("population", "window", "candidate", "reference")) + (sensitivity,)
            groups[key].append(row)
    rng, draws, results = np.random.default_rng(seed), {}, []
    for key in sorted(groups):
        group = groups[key]
        distributions, domains, count = [], [], 0
        for domain in sorted({row["domain"] for row in group}):
            values = sorted((row for row in group if row["domain"] == domain), key=lambda row: row["battery_id"])
            ids = tuple(row["battery_id"] for row in values)
            require(len(set(ids)) == len(ids), "UNIQUE_WITHIN_DOMAIN_BATTERY_CLUSTERS_REQUIRED")
            require(len({row["task"] for row in values}) == 1, "ONE_INNER_CONTEXT_PER_DOMAIN_REQUIRED")
            draw_key = domain, ids
            if draw_key not in draws:
                draws[draw_key] = rng.integers(0, len(values), size=(resamples, len(values)))
            deltas = np.asarray([row["mae_delta"] for row in values], dtype=np.float64)
            distributions.append(deltas[draws[draw_key]].mean(axis=1))
            domains.append(domain)
            count += len(values)
        sampled = np.mean(np.stack(distributions), axis=0)
        low, high = np.quantile(sampled, [.025, .975])
        results.append(dict(zip(("population", "window", "candidate", "reference", "sensitivity"), key),
            metric="native_MAE_candidate_minus_reference", mean_delta=mean(
                mean(row["mae_delta"] for row in group if row["domain"] == domain) for domain in domains),
            conditional_percentile_95_low=float(low), conditional_percentile_95_high=float(high),
            domains=domains, paired_unique_batteries=count, resamples=resamples, seed=seed,
            unit="within_domain_unique_battery_all_seeds_queries_and_methods_together",
            development_selection_corrected=False, arbitrary_new_domain_guarantee=False))
    return results


def contribution_summary(paired):
    """Exact concentration diagnostics; deliberately no invented pass threshold."""
    results = []
    for candidate, reference in (("D", "N"), ("H", "G"), ("H", "C_N"), ("H", "C_D")):
        for population in POPULATIONS:
            group = [row for row in paired if row["phase"] == "inner" and row["population"] == population
                     and row["window"] == "full" and row["candidate"] == candidate
                     and row["reference"] == reference and row["mae_delta"] is not None]
            if not group:
                continue
            domains = sorted({row["domain"] for row in group})
            contributions = []
            domain_values = {}
            for domain in domains:
                values = [row for row in group if row["domain"] == domain]
                domain_values[domain] = mean(row["mae_delta"] for row in values) / len(domains)
                contributions.extend(-row["mae_delta"] / len(values) / len(domains) for row in values)
            positive = sorted((value for value in contributions if value > 0), reverse=True)
            total_positive = math.fsum(positive)
            results.append(dict(candidate=candidate, reference=reference, population=population,
                window="full", equal_domain_delta_contributions=domain_values,
                contributing_batteries=len(contributions), improved_batteries=len(positive),
                worsened_batteries=sum(value < 0 for value in contributions),
                top_1_share_of_positive_battery_improvement=positive[0] / total_positive if positive else None,
                top_5_share_of_positive_battery_improvement=math.fsum(positive[:5]) / total_positive if positive else None,
                threshold="not_registered_descriptive_only"))
    return results


def validate_source_barrier(path, expected_sha256):
    """A byte-bound source seal is mandatory before any inner archive is opened."""
    require(sha(path) == expected_sha256, "SOURCE_SELECTION_BARRIER_BYTES_CHANGED")
    barrier = read_json(path)
    require(barrier.get("status") == "COMPLETE" and barrier.get("source_selection_complete") is True,
            "ALL_SOURCE_SELECTIONS_MUST_BE_SEALED_BEFORE_INNER")
    barrier = dict(barrier)
    barrier.setdefault("ridge_reselected_groups", barrier.get("ridge_reselected"))
    barrier.setdefault("ridge_refit_groups", barrier.get("ridge_refit"))
    expected = {"neural_fits": 24, "ridge_reselected_groups": 6, "ridge_refit_groups": 6, "control_contexts": 4}
    require(all(barrier.get(key) == value for key, value in expected.items()), "COMPLETE_REGISTERED_SOURCE_MATRIX_REQUIRED")
    return barrier


def _archive_specs(specs):
    """Validate exact full method matrix and authenticate archives, before read."""
    indexed = {}
    for spec in specs:
        phase = spec.get("phase", "inner")
        key = phase, spec["task"], spec["model"], spec["seed"]
        expected_seed = spec["seed"] in SEEDS if spec["model"] in SEEDED else spec["seed"] is None
        require(spec["task"] in TASKS and spec["model"] in MODELS and expected_seed,
                "UNREGISTERED_READOUT_IDENTITY")
        require(phase in ("inner", "source_validation"), "ONLY_REGISTERED_DEVELOPMENT_PHASES_ALLOWED")
        require(key not in indexed, "DUPLICATE_READOUT_UNIT")
        require(sha(spec["path"]) == spec["sha256"], "FROZEN_READOUT_ARCHIVE_BYTES_CHANGED")
        indexed[key] = spec
    phases = {key[0] for key in indexed}
    require("inner" in phases, "UNIFIED_INNER_READOUT_REQUIRES_INNER_ARCHIVES")
    expected = {(phase, task, model, seed) for phase in phases for task in TASKS for model in MODELS
                for seed in (SEEDS if model in SEEDED else (None,))}
    require(set(indexed) == expected, "EXACT_68_FROZEN_METHOD_ARCHIVES_PER_PHASE_REQUIRED")
    return indexed


def _markdown(summary, decision):
    lines = ["# V1.1 支持下的匹配基线与跨度利用实验", "",
        "所有 source 选择封存后统一读取 inner 开发结果。主指标为 native MAE；先电池内平均，再域等权，再 seed 风险等权。Ridge 无 seed。",
        "", "## 完整轨迹与同电池队列", "", "|队列|聚合|方法|MAE|RMSE|bias|电池|点数|", "|---|---|---|---:|---:|---:|---:|---:|"]
    def number(value):
        return "NA" if value is None else f"{value:.10g}"
    for row in summary["overall"]:
        if row["phase"] == "inner" and row["scope"] == "equal_seed_mean" and row["window"] == "full":
            lines.append(f"|{row['population']}|{row['sensitivity']}|{row['model']}|{number(row['mae'])}|{number(row['rmse'])}|{number(row['bias'])}|{row['batteries']}|{row['points']}|")
    lines += ["", "## 固定跨度", "", "|队列|跨度|方法|MAE|电池|点数|", "|---|---|---|---:|---:|---:|"]
    for row in summary["overall"]:
        if row["phase"] == "inner" and row["scope"] == "equal_seed_mean" and row["window"] != "full" and row["sensitivity"] == "four_domains":
            lines.append(f"|{row['population']}|{row['window']}|{row['model']}|{number(row['mae'])}|{row['batteries']}|{row['points']}|")
    lines += ["", "## 预算与 source 选择", "",
        "逐单元 epoch、best_epoch、预算受限标记见 TRAINING_LEDGER.csv；偏移、融合权重、Gram 与退化原因见 SOURCE_CONTROLS.json。",
        "", "|context|arm|seed|epochs|best epoch|budget limited|", "|---|---|---:|---:|---:|---|"]
    for row in decision["training_ledger"]:
        lines.append(f"|{row['task']}|{row['arm']}|{row['seed']}|{row['epochs_ran']}|{row['best_epoch']}|{row['budget_limited']}|")
    lines += ["", "## 对称校准效应", "", "|比较量|值|", "|---|---:|"]
    for key, value in decision["calibration_effects"].items():
        lines.append(f"|{key}|{number(value)}|")
    lines += [
        "", "## 研究判断", "", f"主出口：**{decision['primary_exit']}**。", "", decision["Q1"], "", decision["Q2"],
        "", "## 解释边界", "",
        "优势：本轮共享初始化配对、目标支持与选模预算；对称偏移校准和常数融合提供低复杂度控制。",
        "", "风险：inner 是已暴露开发域；source-validation 同时用于 epoch 选择和低维校准。Bootstrap 是开发数据条件效应量，不校正模型选择，也不保证未知域效果。",
        "", "容量支持按已有 V1.1 分类；保留提供的 cycle 坐标语义。结果不证明完整 80% EOL、物理因果、新颖性或 SOTA。新旧协议同时改变支持、MAE 选模和 epoch 上限，不能将变化仅归因于 mask。旧 P1 NO-GO 维持原记录。",
        "", "B_joint 与完整队列分别解释；Tongji 的稀少支持另以预固定三域等权敏感性报告。所有跨度、域、seed、支持计数和固定比较完整保留。",
        "", "置信度：对已完成计算和本轮受控比较为高；对未知域、机制和新颖性结论不作外推。", ""]
    return "\n".join(lines)


def run_readout(specs, *, source_barrier_path, source_barrier_sha256, output_dir,
                report_dir, private_dir, neural_receipts, control_selections):
    """Read 68 inner archives (optional 68 source archives), after the seal.

    spec fields: task/model/seed/path/sha256 and optional capacity_state. If the
    state is omitted, target_support='V1.1' explicitly certifies the archived mask.
    The caller owns prediction generation and the final source selection seal.
    """
    from .decision import decide, training_ledger

    output_dir, report_dir, private_dir = map(Path, (output_dir, report_dir, private_dir))
    validate_source_barrier(source_barrier_path, source_barrier_sha256)
    require(all(row["complete"] for row in training_ledger(neural_receipts)),
            "COMPLETE_SOURCE_NEURAL_RECEIPTS_REQUIRED_BEFORE_INNER_OPEN")
    identity_rows = sorted(((spec.get("phase", "inner"), spec["task"], spec["model"],
                             str(spec["seed"]), spec["sha256"]) for spec in specs))
    specs_sha256 = hashlib.sha256(json.dumps(identity_rows, separators=(",", ":")).encode()).hexdigest()
    completed = output_dir / "READOUT_COMPLETE.json"
    if completed.exists():
        receipt = read_json(completed)
        require(receipt.get("source_barrier_sha256") == source_barrier_sha256, "EXISTING_READOUT_USES_DIFFERENT_SOURCE_SEAL")
        require(receipt.get("prediction_specs_sha256") == specs_sha256, "COMPLETED_READOUT_PREDICTION_IDENTITIES_CHANGED")
        for name, digest in receipt["public_sha256"].items():
            require(sha(output_dir / name) == digest, "COMPLETED_READOUT_ARTIFACT_CHANGED")
        return receipt
    indexed = _archive_specs(specs)
    rows, support_fingerprints = [], {}
    for key, spec in indexed.items():
        with np.load(spec["path"], allow_pickle=False) as saved:
            archive = {name: saved[name].copy() for name in saved.files}
        old.validate_archive(archive, exact_grid=True)
        state = spec.get("capacity_state")
        if state is not None and isinstance(state, (str, Path)):
            require("capacity_state_sha256" in spec and sha(state) == spec["capacity_state_sha256"],
                    "CAPACITY_STATE_ARCHIVE_MUST_BE_HASH_BOUND")
            with np.load(state, allow_pickle=False) as saved:
                state = saved["capacity_state"].copy()
        effective = archive["target_mask"] if state is None else old.make_masks(
            archive["target_mask"], archive["target_encoded"], state)["V"]
        identity = hashlib.sha256()
        for name, value in (("ids", archive["ids"]), ("domains", archive["domains"]),
                            ("target", archive["target_encoded"]), ("V", effective)):
            value = np.ascontiguousarray(value)
            identity.update(name.encode()); identity.update(str(value.dtype).encode())
            identity.update(str(value.shape).encode()); identity.update(value.tobytes())
        fingerprint = identity.hexdigest()
        support_key = key[:2]
        require(support_key not in support_fingerprints or support_fingerprints[support_key] == fingerprint,
                "ALL_METHODS_AND_SEEDS_MUST_SHARE_LABELS_ORDER_AND_V_SUPPORT")
        support_fingerprints[support_key] = fingerprint
        rows.extend(score_archive(archive, state, phase=key[0], task=key[1], model=key[2], seed=key[3],
                    target_support=spec.get("target_support")))
    domain_rows, context_rows = aggregate_rows(rows)
    overall = overall_rows(context_rows)
    paired = seed_mean_pairs(rows)
    summaries = paired_summaries(paired)
    bootstrap = bootstrap_pairs(paired)
    decision = decide(overall, domain_rows, neural_receipts=neural_receipts,
                      control_selections=control_selections, common_support_valid=True)
    concentration = contribution_summary(paired)
    summary = dict(status="COMPLETE", source_barrier_sha256=source_barrier_sha256,
        archive_count=len(indexed), overall=overall, paired=summaries, bootstrap=bootstrap,
        concentration=concentration, decision=decision,
        aggregation="battery_risk_then_equal_domain_context_then_equal_seed_risk;Ridge_unseeded",
        previous_P1_NO_GO_preserved=True, outer_scored=False, private_arrays_published=False)
    _jsonl(private_dir / "INNER_BATTERY_RISKS.jsonl", [row for row in rows if row["phase"] == "inner"])
    _jsonl(private_dir / "INNER_PAIRED_BATTERY_RISKS.jsonl", [row for row in paired if row["phase"] == "inner"])
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {"INNER_BY_DOMAIN_SEED.csv": [row for row in domain_rows if row["phase"] == "inner"],
              "INNER_BY_CONTEXT_SEED.csv": [row for row in context_rows if row["phase"] == "inner"],
              "INNER_OVERALL.csv": [row for row in overall if row["phase"] == "inner"],
              "INNER_FIXED_PAIRED.csv": [row for row in summaries if row["phase"] == "inner"],
              "TRAINING_LEDGER.csv": decision["training_ledger"]}
    if any(key[0] == "source_validation" for key in indexed):
        tables.update({"SOURCE_BY_DOMAIN_SEED.csv": [row for row in domain_rows if row["phase"] == "source_validation"],
                       "SOURCE_BY_CONTEXT_SEED.csv": [row for row in context_rows if row["phase"] == "source_validation"],
                       "SOURCE_OVERALL.csv": [row for row in overall if row["phase"] == "source_validation"]})
    for name, table in tables.items():
        _csv(output_dir / name, table)
    write_json(output_dir / "SOURCE_CONTROLS.json", control_selections)
    write_json(output_dir / "INNER_BOOTSTRAP.json", bootstrap)
    write_json(output_dir / "RESEARCH_DECISION.json", decision)
    write_json(output_dir / "UNIFIED_READOUT.json", summary)
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "MAIN_RESEARCH_REPORT.md"
    report_path.write_text(_markdown(summary, decision), encoding="utf-8", newline="\n")
    receipt = dict(status="COMPLETE", source_barrier_sha256=source_barrier_sha256,
        archive_count=len(indexed), prediction_specs_sha256=specs_sha256, inner_development_readouts=1,
        public_sha256={path.name: sha(path) for path in output_dir.iterdir() if path.is_file()},
        report_sha256=sha(report_path), private_risk_sha256=sha(private_dir / "INNER_BATTERY_RISKS.jsonl"),
        private_pair_sha256=sha(private_dir / "INNER_PAIRED_BATTERY_RISKS.jsonl"))
    write_json(completed, receipt)
    return receipt
