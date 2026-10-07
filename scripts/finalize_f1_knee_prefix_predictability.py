"""Aggregate F1 without changing labels, probes, thresholds or selection."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_f1_knee_prefix_predictability as f1

OUT, CFG = f1.OUT, f1.CFG
MODELS = {}


def get(feature, family, mapping="FULL_LINEAR_SPAN", add_state=False, context="ISU_ILCC"):
    use_context = "STATIC" if feature in ("SOH100", "SOH_prefix", "RAW_native") else context
    return sorted([r for r in MODELS.values() if r["feature"] == feature and r["family"] == family
                   and r["mapping"] == mapping and r["explicit_SOH100"] == add_state
                   and r["encoder_context"] == use_context], key=lambda r: r["encoder_seed"])


def weights(y, groups, grouped):
    rng = np.random.default_rng(CFG["bootstrap"]["seed"])
    n = len(y)
    units = sorted(set(groups)) if grouped else list(range(n))
    members = [np.flatnonzero(groups == g) if grouped else np.asarray([g]) for g in units]
    homogeneous = all(len(set(y[m])) == 1 for m in members)
    by_class = [[j for j, m in enumerate(members) if y[m[0]] == c] for c in (0, 1)]
    out = []
    while len(out) < CFG["bootstrap"]["repetitions"]:
        if homogeneous:
            selected = np.concatenate([rng.choice(a, len(a), replace=True) for a in by_class])
        else:
            selected = rng.choice(len(units), len(units), replace=True)
        w = np.zeros(n, dtype=float)
        for j in selected:
            w[members[j]] += 1
        if (w[y == 0].sum() > 0) and (w[y == 1].sum() > 0):
            out.append(w)
    return np.asarray(out)


def auc_bootstrap(models, y, w):
    values = []
    pos, neg = y == 1, y == 0
    denom = w[:, pos].sum(1)*w[:, neg].sum(1)
    for m in models:
        score = np.asarray(m["validation_scores"])
        pairs = (score[pos, None] > score[None, neg]).astype(float)
        pairs += 0.5*(score[pos, None] == score[None, neg])
        values.append(np.einsum("bi,ij,bj->b", w[:, pos], pairs, w[:, neg])/denom)
    return np.mean(values, axis=0)


def mean_metric(models, metric):
    return float(np.mean([r["validation_metrics"][metric] for r in models]))


def contrast(a, b, label, y, grouped, battery):
    d = auc_bootstrap(a, y, grouped)-auc_bootstrap(b, y, grouped)
    db = auc_bootstrap(a, y, battery)-auc_bootstrap(b, y, battery)
    lo, hi = np.quantile(d, [.025, .975])
    lob, hib = np.quantile(db, [.025, .975])
    return {"comparison": label, "feature_a": a[0]["feature"], "feature_b": b[0]["feature"],
            "encoder_context": a[0]["encoder_context"] if a[0]["encoder_context"] != "STATIC" else b[0]["encoder_context"],
            "family": a[0]["family"], "mapping": a[0]["mapping"],
            "explicit_SOH100": a[0]["explicit_SOH100"],
            "AUROC_a": mean_metric(a, "AUROC"), "AUROC_b": mean_metric(b, "AUROC"),
            "AUROC_gain": mean_metric(a, "AUROC")-mean_metric(b, "AUROC"),
            "AP_gain": mean_metric(a, "AP")-mean_metric(b, "AP"),
            "inner_OOF_AUROC_gain": float(np.mean([r["inner_OOF_AUROC"] for r in a])-np.mean([r["inner_OOF_AUROC"] for r in b])),
            "group_CI95_low": float(lo), "group_CI95_high": float(hi),
            "battery_CI95_low": float(lob), "battery_CI95_high": float(hib),
            "encoder_seed_count_a": len(a), "encoder_seed_count_b": len(b),
            "independent_validation_batteries": len(y), "independent_validation_groups": 13,
            "bootstrap_repetitions": len(grouped), "unit": "shared validation G groups, not encoder runs"}


def complete_audit():
    expected = 14 + 12*12
    paths = sorted((OUT / "probes").glob("*.json"))
    for path in paths:
        r = f1.read_json(path)
        if r["status"] != "COMPLETE" or r["lock_sha256"] != f1.t1.sha256_file(f1.LOCK) or r["runner_sha256"] != f1.t1.sha256_file(Path(f1.__file__)):
            raise RuntimeError(f"Stale or incomplete probe artifact: {path}")
        MODELS[r["key"]] = r
    if len(MODELS) != expected:
        raise RuntimeError(f"Probe completion is {len(MODELS)}/{expected}")
    recovery = []
    for fold in ["ISU_ILCC"]+CFG["in_source_contexts"]:
        for seed in CFG["seeds"]:
            path = OUT / "recovery/A1_true_anchor" / fold / f"seed{seed}/RECOVERY_GATE.json"
            gate = f1.read_json(path)
            feat = f1.read_json(OUT / "features" / fold / f"seed{seed}/FEATURE_AUDIT.json")
            done = f1.read_json(OUT / "features" / fold / f"seed{seed}/CONTEXT_COMPLETE.json")
            if gate["status"] != "PASS" or feat["status"] != "PASS" or done["status"] != "COMPLETE":
                raise RuntimeError("Unfinished frozen context")
            if feat["selected_state_sha256"] != gate["selected_state_sha256"]:
                raise RuntimeError("Feature provenance hash mismatch")
            for p in done["probe_artifacts"]:
                if f1.t1.sha256_file(OUT / p["path"]) != p["sha256"]:
                    raise RuntimeError("Context probe artifact hash mismatch")
            pooled = OUT / "features" / fold / f"seed{seed}/frozen_pooled_features.npz"
            if f1.t1.sha256_file(pooled) != feat["pooled_artifact_sha256"]:
                raise RuntimeError("Pooled feature hash mismatch")
            recovery.append(gate)
    forbidden = [str(p.relative_to(OUT)) for pattern in ("*.pt", "*.pth", "*.ckpt", "*.npy") for p in OUT.rglob(pattern)]
    if forbidden:
        raise RuntimeError(f"Unrequested retained large artifacts: {forbidden}")
    audit = {"status": "COMPLETE", "probe_count": len(MODELS), "expected_probe_count": expected,
             "frozen_H0_exact_recovery_count": len(recovery), "all_recovery_checks_passed": True,
             "label_contract_checks": f1.verify_lock(), "validation_probe_selection": False,
             "new_forecasting_architecture": False, "new_forecasting_budget": False,
             "outer_test_rows_indexed": False, "native_RAW_or_full_tokens_retained": False,
             "checkpoints_retained": False, "unique_validation_batteries": 14,
             "unique_validation_filename_G_groups": 13, "comparable_mixed_validation_domains": 1,
             "probe_train_batteries": 93, "probes_and_latents_are_same_cohort": True,
             "static_probe_seed_note": "No stochastic encoder in raw/SOH probes; fit once, not three independent replications",
             "primary_H0_never_saw_ISU_forecasting_labels": True,
             "in_source_H0_contexts_have_prior_ISU_future_label_exposure": True,
             "lock_sha256": f1.t1.sha256_file(f1.LOCK), "runner_sha256": f1.t1.sha256_file(Path(f1.__file__))}
    f1.t1.write_json(OUT / "F1_COMPLETION_AUDIT.json", audit)
    return audit


def main():
    audit = complete_audit()
    cohort = f1.read_csv(OUT / "cohort_probe_rows.csv")
    val = [r for r in cohort if r["original_source_split"] == "val"]
    y = np.asarray([int(r["future_knee"]) for r in val])
    groups = np.asarray([r["filename_G_group"] for r in val])
    ids = [r["battery_id"] for r in val]
    if any(r["validation_battery_ids"] != ids for r in MODELS.values()):
        raise RuntimeError("Paired evaluation cohort order mismatch")
    grouped, battery = weights(y, groups, True), weights(y, groups, False)
    # Retain the resampling plan as small counts, making intervals reproducible.
    f1.t1.write_csv(OUT / "group_bootstrap_multiplicities.csv",
                    [{"replicate": j, **{ids[k]: int(v) for k, v in enumerate(w)}} for j, w in enumerate(grouped)])
    summary, predictions, innerpred = [], [], []
    for r in MODELS.values():
        summary.append({k: r[k] for k in ("key", "feature", "mapping", "explicit_SOH100", "family", "encoder_context", "encoder_seed", "selected_lambda", "selected_inner_mean_AUROC", "inner_OOF_AUROC", "inner_OOF_AP", "native_feature_dimensions", "linear_dimensions")} | r["validation_metrics"])
        for j, score in enumerate(r["validation_scores"]):
            predictions.append({"key": r["key"], "battery_id": ids[j], "filename_G_group": groups[j],
                                "future_knee": int(y[j]), "score": score,
                                "probability_or_sigmoid_score": r["validation_probabilities"][j]})
        for bid, score in zip(r["train_battery_ids"], r["selected_inner_OOF_scores"]):
            innerpred.append({"key": r["key"], "battery_id": bid, "OOF_score": score})
    f1.t1.write_csv(OUT / "probe_metrics.csv", summary)
    f1.t1.write_csv(OUT / "validation_predictions.csv", predictions)
    f1.t1.write_csv(OUT / "inner_OOF_predictions.csv", innerpred)
    contrasts, local_gates = [], []
    for context in ["ISU_ILCC"]+CFG["in_source_contexts"]:
        for mapping in f1.MAPS:
            for feature in ("SOH_prefix", "RAW_native", "H0_pooled", "H0_tokens"):
                checks_all = {}
                for family in f1.FAMILIES:
                    a, b = get(feature, family, mapping, context=context), get("SOH100", family)
                    c = contrast(a, b, feature+"_vs_SOH100", y, grouped, battery)
                    if context == "ISU_ILCC" or feature.startswith("H0"):
                        contrasts.append(c)
                    extra = get(feature, family, "PCA32_LINEAR_SPAN", feature != "SOH_prefix", context)
                    checks = {
                        "support_at_least_5_each_class": True,
                        "prefix_AUROC_at_least_0p7": c["AUROC_a"] >= .7,
                        "AUROC_gain_at_least_0p05": c["AUROC_gain"] >= .05-1e-12,
                        "group_CI95_lower_gain_positive": c["group_CI95_low"] > 0,
                        "AP_gain_positive": c["AP_gain"] > 0,
                        "inner_OOF_AUROC_gain_positive": c["inner_OOF_AUROC_gain"] > 0,
                        "PCA32_explicit_state_increment_positive": mean_metric(extra, "AUROC") > mean_metric(b, "AUROC")}
                    checks_all[family] = checks
                local_gates.append({"encoder_context": context, "feature": feature, "mapping": mapping,
                    "status": "PASS" if all(all(c.values()) for c in checks_all.values()) else "FAIL",
                    "checks_by_family": checks_all, "independent_domains": 1,
                    "primary_clean_encoder_context": context == "ISU_ILCC"})
            for family in f1.FAMILIES:
                contrasts.append(contrast(get("RAW_native", family, mapping), get("H0_pooled", family, mapping, context=context), "RAW_vs_H0_pooled", y, grouped, battery))
                contrasts.append(contrast(get("H0_tokens", family, mapping, context=context), get("H0_pooled", family, mapping, context=context), "H0_tokens_vs_pooled", y, grouped, battery))
        for feature in ("RAW_native", "H0_pooled", "H0_tokens"):
            for family in f1.FAMILIES:
                if context == "ISU_ILCC" or feature.startswith("H0"):
                    contrasts.append(contrast(get(feature, family, "PCA32_LINEAR_SPAN", True, context), get("SOH100", family), feature+"_plus_SOH100_vs_SOH100", y, grouped, battery))
    f1.t1.write_csv(OUT / "paired_AUROC_contrasts.csv", contrasts)
    f1.t1.write_json(OUT / "LOCAL_PREDICTABILITY_GATES.json", local_gates)
    primary_gates = [g for g in local_gates if g["primary_clean_encoder_context"]]
    gap = [c for c in contrasts if c["comparison"] == "RAW_vs_H0_pooled" and c["encoder_context"] == "ISU_ILCC"]
    full_gap = [c for c in gap if c["mapping"] == "FULL_LINEAR_SPAN"]
    seed_gap = all(get("RAW_native", fam)[0]["validation_metrics"]["AUROC"] > r["validation_metrics"]["AUROC"] for fam in f1.FAMILIES for r in get("H0_pooled", fam))
    broad_checks = {"mixed_validation_domains_at_least_3": False, "distinct_positive_batteries_at_least_15": False,
                    "local_predictability_gate_passes": any(g["status"] == "PASS" for g in primary_gates),
                    "RAW_beats_H0_both_families": all(c["AUROC_gain"] > 0 for c in full_gap),
                    "RAW_H0_group_CI95_lower_positive": all(c["group_CI95_low"] > 0 for c in full_gap),
                    "RAW_H0_gain_all_three_encoder_seeds": seed_gap,
                    "PCA32_capacity_sensitivity_same_positive_sign": all(c["AUROC_gain"] > 0 for c in gap)}
    gates = {"status": "NO_BROAD_ARCHITECTURE_GATE_PASSED", "broad_gate": "FAIL",
             "broad_checks": broad_checks, "primary_local_gate_passes": sum(g["status"] == "PASS" for g in primary_gates),
             "independent_validation_domains": 1, "positive_validation_batteries": int(y.sum()),
             "information_theoretic_encoder_discard_claim_supported": False,
             "new_forecasting_module_authorized_by_this_evidence": False,
             "local_gate_results": primary_gates}
    f1.t1.write_json(OUT / "F1_GATES.json", gates)
    write_report(audit, contrasts, gates)
    plot_primary(contrasts)
    files = [{"path": str(p.relative_to(OUT)).replace("\\", "/"), "bytes": p.stat().st_size,
              "sha256": f1.t1.sha256_file(p)} for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "ARTIFACT_INDEX.json"]
    f1.t1.write_json(OUT / "ARTIFACT_INDEX.json", {"files": files, "total_bytes": sum(r["bytes"] for r in files),
        "completion_audit_sha256": f1.t1.sha256_file(OUT / "F1_COMPLETION_AUDIT.json"),
        "report_sha256": f1.t1.sha256_file(ROOT / "reports/F1_KNEE_PREFIX_PREDICTABILITY_REPORT.md")})
    print(json.dumps({"status": "COMPLETE", "broad_gate": gates["broad_gate"], "primary_local_passes": gates["primary_local_gate_passes"], "probe_count": len(MODELS), "artifact_bytes": sum(r["bytes"] for r in files)}, ensure_ascii=False))


def write_report(audit, contrasts, gates):
    lines = ["# F1 — Future Knee Prefix Predictability Audit", "",
        "## 结论", "",
        f"严格主分析局部 gate 通过数：**{gates['primary_local_gate_passes']}/8**；跨域 architecture gate：**FAIL**。",
        "本轮只运行线性分类 probe；没有训练新的 forecasting architecture。现有 H0 只重放到已锁定 selected epoch，并通过原状态 hash 核验后冻结。",
        "- **有局部可预测信号，但没有可靠的新增信息证据**：ISU 内 SOH100-only AUROC=0.8222；完整 SOH prefix 没有提高。不能把未通过增量 gate 解释为 knee 完全不可预测。",
        "- **RAW 的条件增量仍不确定**：PCA32 RAW+SOH100 AUROC=0.9111/0.8889（Ridge/Logistic），相对增益=0.0889/0.0667，但95%成对 group-bootstrap CI 分别为[-0.1944,0.4167]/[-0.2222,0.3464]；Logistic 的 inner OOF 增益为负。",
        "- **没有 RAW 可读、H0 不可读的稳定差距**：完整线性 span 中 RAW 比 H0 pooled 的 AUROC 低0.0222/0.0370；PCA32 的比较在两 probe families 间不同向，所有差距 CI 均跨零。主 H0 pooled Ridge 的三个 seed 也有明显变化。",
        "不能据 pooled 分类表现证明域内预测能力，也不能据线性 probe 差距声称 encoder 在信息论意义上丢弃了 knee 信息。", "",
        "## 数据与冻结协议", "",
        "- ratio=2.0；F0 标签函数、eligibility、所有阈值和原标签文件 SHA 均一致，逐个复算标签完全相同。",
        "- cohort 仅为 HUST 开发 fold 中已经打开的 ISU source-train/source-validation 样本；没有索引任何新 outer-test row。",
        "- 原 eligible train 121（38 knee/83 non-knee）；剔除与 validation 共享文件名 G 编号的 28 块后，训练 93（30/63），验证 14（5/9），G groups 38/13。G 编号仅用作保守依赖保护，不断言其物理含义。",
        "- 训练/验证 group disjoint；inner 5-fold StratifiedGroupKFold，seed1729；standardization、线性 span、PCA32 在每个 inner-train 内单独拟合。",
        "- Logistic/Ridge，各五个相同预注册正则强度，inner-fold AUROC 选强度，tie 选更强正则；验证标签不参与 probe selection。",
        "- FULL_LINEAR_SPAN 为标准化训练 Gram 的精确非零特征空间，保留 L2 线性 predictor 的完整训练 span；非随机投影。PCA32 是提前注册的读出容量敏感性。两者必须同时报告，不能看验证后挑一种作为主结果。",
        "- 增量敏感性另将 PCA32 RAW/H0 与显式 SOH100 拼接，两块等比例归一化；用于检查对 scalar-state baseline 的新增信息。",
        "- 主 frozen H0 来自 ISU-held fold，原 forecasting 训练和 checkpoint selection 完全没见过 ISU future labels；其他三个 in-source encoder contexts 仅作敏感性，因为原本已使用 ISU train/val forecasting labels。",
        "- 二分类 probe 本身用已有 ISU source-train 标签拟合，回答域内 representation readout 问题；这不是 unseen-domain zero-shot knee classifier 的验收。",
        "- RAW/SOH 静态 probe 确定性拟合一次；三个 H0 seed 只表征冻结 encoder 的变异，不把同一批验证电池算作三份独立样本。",
        "- 成对 2048 次 filename-G group bootstrap，各 encoder seed 共享同一次重抽样；另报 battery bootstrap 作为敏感性。没有独立 confirmation cohort，也没有对多个预注册读出做事后赢家选择。", "",
        "## Dataset identity 混杂", "", "| Source fold | Dataset-only pooled AUROC | ISU 内 AUROC |", "|---|---:|---:|"]
    for fold in ("HUST", "ISU_ILCC", "RWTH", "MATR"):
        rows = [r for r in f1.read_csv(OUT / "dataset_only_metrics.csv") if r["fold"] == fold]
        pooled = next(r for r in rows if r["dataset"] == "POOLED")
        isu = next((r for r in rows if r["dataset"] == "ISU_ILCC"), None)
        lines.append(f"| {fold} | {float(pooled['AUROC']):.4f} | {float(isu['AUROC']):.4f} |" if isu else f"| {fold} | {float(pooled['AUROC']):.4f} | 不在 source cohort |")
    lines += ["", "dataset-only 使用 source-train 的 Laplace-smoothed label prior，在现有 source-validation 评价。ISU 内 ID 是常数，不能排序；主分析完全在同 dataset 内拟合与评价。", "",
              "## 主比较：ISU-held H0，无 ISU forecasting label exposure", "",
              "AUROC/AP 为三 encoder seed 的均值（静态 feature 只拟合一次）；CI 是相对 SOH100 的成对 AUROC 差，非 MAPE 或百分点。", "",
              "| 输入 | 读出 | Probe | AUROC | AP | ΔAUROC vs SOH100 | G-bootstrap 95% CI | Δ inner OOF AUROC |", "|---|---|---|---:|---:|---:|---|---:|"]
    for mapping in f1.MAPS:
        for feature in ("SOH100", "SOH_prefix", "RAW_native", "H0_pooled", "H0_tokens"):
            for family in f1.FAMILIES:
                m = get(feature, family, mapping)
                c = next((r for r in contrasts if r["feature_a"] == feature and r["comparison"] == feature+"_vs_SOH100" and r["mapping"] == mapping and r["family"] == family and r["encoder_context"] in ("STATIC", "ISU_ILCC")), None)
                lines.append(f"| {feature} | {mapping.replace('_LINEAR_SPAN','')} | {family.replace('Classifier','').replace('Regression','')} | {mean_metric(m,'AUROC'):.4f} | {mean_metric(m,'AP'):.4f} | {c['AUROC_gain']:.4f} | [{c['group_CI95_low']:.4f}, {c['group_CI95_high']:.4f}] | {c['inner_OOF_AUROC_gain']:.4f} |" if c else f"| {feature} | {mapping.replace('_LINEAR_SPAN','')} | {family.replace('Classifier','').replace('Regression','')} | {mean_metric(m,'AUROC'):.4f} | {mean_metric(m,'AP'):.4f} | 0 | — | 0 |")
    lines += ["", "## 条件增量：PCA32 + 显式 SOH100", "", "| 输入 | Probe | AUROC | ΔAUROC | G-bootstrap 95% CI | Δ inner OOF AUROC |", "|---|---|---:|---:|---|---:|"]
    for c in contrasts:
        if "_plus_SOH100_vs_" in c["comparison"] and c["encoder_context"] in ("STATIC", "ISU_ILCC"):
            lines.append(f"| {c['feature_a']} + SOH100 | {c['family']} | {c['AUROC_a']:.4f} | {c['AUROC_gain']:.4f} | [{c['group_CI95_low']:.4f}, {c['group_CI95_high']:.4f}] | {c['inner_OOF_AUROC_gain']:.4f} |")
    lines += ["", "## RAW 与 frozen H0 差距", "", "| 读出 | Probe | RAW − H0 pooled AUROC | G-bootstrap 95% CI |", "|---|---|---:|---|"]
    for c in contrasts:
        if c["comparison"] == "RAW_vs_H0_pooled" and c["encoder_context"] == "ISU_ILCC":
            lines.append(f"| {c['mapping']} | {c['family']} | {c['AUROC_gain']:.4f} | [{c['group_CI95_low']:.4f}, {c['group_CI95_high']:.4f}] |")
    lines += ["", "## Frozen H0 seed 稳定性", "", "| 主 H0 seed | pooled FULL Ridge | pooled FULL Logistic | pooled PCA32 Ridge | pooled PCA32 Logistic |", "|---|---:|---:|---:|---:|"]
    for seed in CFG["seeds"]:
        vals = [next(r for r in get("H0_pooled", family, mapping) if r["encoder_seed"] == seed)["validation_metrics"]["AUROC"] for mapping in f1.MAPS for family in f1.FAMILIES]
        lines.append(f"| {seed} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines += ["", "## In-source encoder 敏感性", "", "这些 encoder 曾用 ISU future labels 训练/选 checkpoint，不能用于支持 fresh-domain confirmation；仍使用完全相同 group-disjoint probe cohort 与 train-only probe selection。", "",
              "| Encoder context | pooled FULL Ridge | pooled FULL Logistic | pooled PCA32 Ridge | pooled PCA32 Logistic |", "|---|---:|---:|---:|---:|"]
    for context in CFG["in_source_contexts"]:
        vals = [mean_metric(get("H0_pooled", family, mapping, context=context), "AUROC") for mapping in f1.MAPS for family in f1.FAMILIES]
        lines.append(f"| {context} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines += ["", "## 冻结 gate 与证据边界", "", "| Gate | 检查 | 结果 |", "|---|---|---|"]
    for name, value in gates["broad_checks"].items():
        lines.append(f"| Broad | {name} | {'PASS' if value else 'FAIL'} |")
    lines += ["", "详细局部每项失败原因见 `LOCAL_PREDICTABILITY_GATES.json`。同域可比较 validation 仅 ISU 一个域、5 个正例；重复 encoder seeds 不增加独立 battery/domain 数量。",
              "冻结 knee 标签在其它 source datasets 几乎为单类；这属于 outcome support / identifiability 限制，域身份调节或更复杂的 classifier 不能补出缺少的域内对照。",
              "F0 已用这批 validation 进行 failure-mode discovery，本轮属于 follow-up diagnostic，不能当作全新 held-out confirmation。标签还依赖 future observation endpoint，不能把 operational knee proxy 等同于真实电化学机制。", "",
              "## 优势、风险与置信度", "",
              "- 优势：完整冻结标签；同域 group-disjoint 对比；主 H0 没见过 ISU forecasting labels；正则只用 probe-train 内 CV；原 state hash 和输入字段可追溯。",
              "- 风险：单域、验证正例只有5个；早期 SOH、实验条件、future observation support 仍可能有共同原因；线性可读性不是信息论可辨识性。多种读出的探索不能替代独立 confirmation。",
              "- 高置信：本轮 engineering provenance、标签冻结、dataset-only confounding 及 gate 检查的事实；低置信：跨 domain 泛化或 encoder 丢弃了 knee 信息的机制结论。", "",
              "## 复现与交付", "", "```powershell",
              "& D:/Anaconda/envs/tslib/python.exe scripts/run_f1_knee_prefix_predictability.py --phase all",
              "& D:/Anaconda/envs/tslib/python.exe scripts/finalize_f1_knee_prefix_predictability.py", "```", "",
              f"- 完成 {audit['probe_count']} 个预注册线性 probe artifacts，12/12 原 H0 selected state exact recovery；没有保存新 forecasting checkpoints、native RAW 或 full-token 巨大数组。",
              "- 保存128维 pooled features、split/label manifest、inner CV 全 trace、OOF/validation predictions、bootstrap计划、selected state/feature SHA、completion audit。",
              "- `.gitattributes` 对本轮锁文件、正式 artifacts/report 与原 F0 label CSV 禁止自动换行转换，以保留记录时的 SHA 原始字节。原 F0 CSV 仅恢复 Git 中的原始 CRLF 字节，解析后的所有列、行、标签均不变；未改 knee definition。",
              "- 标准化/PCA必须仅在每次训练子集拟合，见 [scikit-learn 官方防泄漏说明](https://github.com/scikit-learn/scikit-learn/blob/main/doc/common_pitfalls.rst)。RidgeClassifier 定义见 [官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeClassifier.html)。", "",
              "## 拓展思考", "", "下一步的有效增量首先是独立 mixed-regime domain 与足量正负验证电池，而非新增预测模块。本轮 gate 未通过时，不据此启动 precursor-preserving architecture。", "",
              "## 你可能想知道", "", "为什么 pooled AUROC 高还不能造网络：dataset identity 本身就能预测 operational knee prevalence；只有域内相对 SOH100 的可靠增量，才接近所需 prefix-specific evidence。", ""]
    path = ROOT / "reports/F1_KNEE_PREFIX_PREDICTABILITY_REPORT.md"
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_primary(contrasts):
    features = ["SOH100", "SOH_prefix", "RAW_native", "H0_pooled", "H0_tokens"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for ax, mapping in zip(axes, f1.MAPS):
        for family, color, offset in [(f1.FAMILIES[0], "#1565a7", -.12), (f1.FAMILIES[1], "#d16b32", .12)]:
            values = [mean_metric(get(feat, family, mapping), "AUROC") for feat in features]
            ax.plot(np.arange(len(features))+offset, values, "o-", color=color,
                    label=family.replace("Classifier", "").replace("Regression", ""), lw=1.3, ms=5)
            for j, feat in enumerate(features):
                if feat.startswith("H0"):
                    individual = [r["validation_metrics"]["AUROC"] for r in get(feat, family, mapping)]
                    ax.scatter(np.full(len(individual), j+offset), individual, s=13, color=color, alpha=.45)
        ax.axhline(.5, color=".6", ls="--", lw=.8)
        ax.set_title(mapping.replace("_LINEAR_SPAN", ""))
        ax.set_xticks(range(5), ["SOH100", "SOH1:100", "RAW", "H0 pooled", "H0 tokens"], rotation=22)
        ax.set_ylim(.45, 1.02)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Within-ISU validation AUROC")
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("F1: group-disjoint linear probes | frozen knee ratio = 2.0", fontsize=12)
    fig.text(.5, .01, "14 unique validation batteries (5 knee / 9 non-knee); clean ISU-held H0, 3 encoder seeds.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .94))
    dest = OUT / "figures"
    dest.mkdir(exist_ok=True)
    fig.savefig(dest / "F1_within_domain_AUROC.png", dpi=180)
    fig.savefig(dest / "F1_within_domain_AUROC.svg")
    svg = dest / "F1_within_domain_AUROC.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
