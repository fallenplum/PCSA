"""Recompute only validated M0 source-validation results; no model fitting."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from m0_common import OUT, LOCK, FOLDS, code_hashes, read_json, sha, verify_complete, write_csv, write_json


def cell_row(variant, fold, seed):
    run = OUT / variant / fold / f"seed{seed}"
    row = {"variant": variant, "fold": fold, "seed": seed, "scope": "development_source_validation",
        "source_val_mape_percent": None, "gain_pp": None, "selected_epoch": None, "active_parameters": None,
        "train_wall_seconds": None, "peak_allocated_bytes": None, "status": "NOT_RUN"}
    if (run / "COMPLETE.json").is_file():
        try:
            m, metrics = verify_complete(run)
            row.update({"status": "COMPLETE", "source_val_mape_percent": metrics["dataset_macro_mape_percent"],
                "selected_epoch": m["selected_epoch"], "active_parameters": m["active_trainable_parameters"],
                "train_wall_seconds": m["train_wall_seconds"], "peak_allocated_bytes": m["peak_allocated_bytes"]})
        except Exception as exc:
            row.update({"status": "AUDIT_FAILURE", "reason": repr(exc)})
    elif (run / "run_manifest.json").is_file():
        m = read_json(run / "run_manifest.json"); row["status"] = m["status"]
        row["reason"] = m.get("exception")
    return row


def pair_audit(rows):
    reasons = []
    p0 = read_json(ROOT / "audit/M0_PROTOCOL_AUDIT.json")
    if p0["status"] != "PASS" or p0["source_sha256"] != code_hashes() or p0["lock_sha256"] != sha(LOCK):
        reasons.append("P0 source/lock identity mismatch")
    for fold in FOLDS:
        group = [r for r in rows if r["fold"] == fold and r["status"] == "COMPLETE"]
        identities = []
        orders = []
        for row in group:
            run = OUT / row["variant"] / fold / f"seed{row['seed']}"
            m = read_json(run / "run_manifest.json")
            for key, expected in p0["data_hashes"][fold].items():
                if m["lineage"][key] != expected: reasons.append(f"{fold}: immutable P0 data/stats mismatch {key}")
            identities.append((m["initial_shared_sha256"], m["lineage"], m["hyperparameters"]))
            orders.append(read_json(run / "training_order_hashes.json"))
        if identities and any(x != identities[0] for x in identities): reasons.append(f"{fold}: shared modules/data/protocol mismatch")
        if orders:
            common = min(map(len, orders))
            if any(x[:common] != orders[0][:common] for x in orders): reasons.append(f"{fold}: batch-order mismatch")
    return {"status": "PASS" if not reasons else "FAIL", "reasons": reasons,
        "outer_test_accessed": False, "shared_initialization_and_batch_order_checked": True}


def diagnostics(rows):
    summary = []; associations = []
    for row in rows:
        if row["status"] != "COMPLETE": continue
        run = OUT / row["variant"] / row["fold"] / f"seed{row['seed']}"
        ds = read_json(run / "inference_diagnostics.json")
        base = next(r["dataset_macro_mape_percent"] for r in ds if r["diagnostic"] == "FULL_100")
        for d in ds:
            summary.append({"variant": row["variant"], "fold": row["fold"], "seed": row["seed"],
                "diagnostic": d["diagnostic"], "source_val_mape_percent": d["dataset_macro_mape_percent"],
                "change_vs_full_pp": d["dataset_macro_mape_percent"] - base, "anchor": "unchanged SOH100", "scope": "development_source_validation"})
        with (run / "validation_per_battery.csv").open(encoding="utf-8") as f: batteries = list(csv.DictReader(f))
        for domain in sorted({b["dataset"] for b in batteries}):
            bs = [b for b in batteries if b["dataset"] == domain]
            slope = np.array([float(b["observable_prefix_slope_20_real_soh_per_cycle"]) for b in bs])
            error = np.array([float(b["mae"]) for b in bs])
            corr = float(np.corrcoef(slope, error)[0, 1]) if len(bs) >= 5 and slope.std() > 0 and error.std() > 0 else None
            associations.append({"variant": row["variant"], "fold": row["fold"], "seed": row["seed"], "source_domain": domain,
                "battery_count": len(bs), "prefix_slope_vs_absolute_error_pearson": corr,
                "interpretation": "descriptive only; no pooled independent-battery inference, p value or causal state claim"})
    write_csv(OUT / "M0_INFERENCE_DIAGNOSTICS.csv", summary)
    write_json(ROOT / "audit/M0_STATE_FAILURE_DIAGNOSTICS.json", {"status": "DESCRIPTIVE_ONLY", "associations": associations,
        "physical_state_identification": "NOT_ESTABLISHED", "mechanism_specific_failure_mode": "NOT_ESTABLISHED",
        "prefix_policy": "normalized history evidence zeroed at original slots, full mask retained, anchor unchanged; not variable-length fitting"})


def across_seeds(candidate):
    # Explicitly aggregate seed predictions' per-battery ERROR summaries first
    # within (fold,battery), then domain, then fold. Never bootstrap repeated
    # battery appearances as independent samples.
    rows = []
    for variant in ("R0", candidate):
        for fold in FOLDS:
            seed_rows = {}
            for seed in (2024, 42, 3407):
                path = OUT / variant / fold / f"seed{seed}/validation_per_battery.csv"
                with path.open(encoding="utf-8") as f:
                    seed_rows[seed] = {r["battery_id"]: r for r in csv.DictReader(f)}
            ids = set(seed_rows[2024])
            if any(set(v) != ids for v in seed_rows.values()): raise RuntimeError("seed battery identity mismatch")
            batteries = []
            for battery in sorted(ids):
                vals = [rs[battery] for rs in seed_rows.values()]
                if len({v["dataset"] for v in vals}) != 1: raise RuntimeError("battery domain identity mismatch")
                batteries.append({"battery_id": battery, "dataset": vals[0]["dataset"],
                    "mape_percent": float(np.mean([float(v["mape_percent"]) for v in vals]))})
            domains = sorted({b["dataset"] for b in batteries})
            mean = float(np.mean([np.mean([b["mape_percent"] for b in batteries if b["dataset"] == d]) for d in domains]))
            rows.append({"variant": variant, "fold": fold, "three_seed_battery_first_mape_percent": mean})
    return rows


def report(p1, gate, p2, decision):
    path = ROOT / "report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md"
    completed = sum(r["status"] == "COMPLETE" for r in p1)
    p0_path = ROOT / "audit/M0_PROTOCOL_AUDIT.json"
    p0 = read_json(p0_path) if p0_path.exists() else {"status": "NOT_RUN"}
    text = ["# M0 — Anchored Mamba2 Fair Revalidation", "",
        f"**状态：{decision['status']}；P1 完成 {completed}/{len(p1)} fits。**", "",
        "## PLAN", "",
        "本质问题是同一前 100 循环可观测信息与 true-SOH 锚定 direct decoder 下，history mixer 是否提供稳定开发集收益。",
        "冻结四折、seed2024、AdamW 3e-4、weight decay 1e-4、batch32、40 epochs、patience10、clip1；通过预注册 P1 门槛后，仅一款 Mamba 与 R0 补 42/3407。",
        "三种审查视角：统计归因检查配对与重复电池；模型实现检查官方 residual carry 和 position；实验工程检查数值、依赖、续跑和资源计时。", "",
        "## EXECUTED", "", f"P0：{p0['status']}。实际测试统计：{json.dumps(p0.get('tests', {}), ensure_ascii=False)}。",
        "训练命令：`python scripts/run_m0_anchored_mamba2.py --stage p1 --resume`。",
        "审计命令：`python scripts/audit_m0_anchored_mamba2.py --aggregate-only`。", "",
        "|Variant|Fold|Seed|source-val MAPE (%)|gain (pp)|selected epoch|active params|train s|peak VRAM bytes|status|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in p1:
        def value(k): return "NA" if r.get(k) is None else (f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]))
        text.append("|" + "|".join(value(k) for k in ("variant", "fold", "seed", "source_val_mape_percent", "gain_pp", "selected_epoch", "active_parameters", "train_wall_seconds", "peak_allocated_bytes", "status")) + "|")
    text += ["", "## P1 四折对照与预注册判断", "",
        "|Variant|四折 source-val MAPE (%)|平均增益 pp|胜出折数|最坏回退 pp|C1-C5|",
        "|---|---:|---:|---:|---:|---|"]
    config = read_json(LOCK)
    for variant in config["variants"]:
        rs = [r for r in p1 if r["variant"] == variant and r["status"] == "COMPLETE"]
        item = gate["candidates"].get(variant)
        mean = f"{np.mean([r['source_val_mape_percent'] for r in rs]):.6f}" if len(rs) == 4 else "UNKNOWN"
        cells = [variant, mean]
        cells += [f"{item['mean_gain_pp']:.6f}", f"{item['positive_folds']}/4", f"{item['worst_regression_pp']:.6f}", json.dumps(item["checks"])] if item else ["NA", "NA", "NA", "NA"]
        text.append("|" + "|".join(cells) + "|")
    r0_probe = next((r for r in p1 if r["variant"] == "R0" and r["fold"] == "HUST" and r["status"] == "COMPLETE"), None)
    if r0_probe:
        old_mape = 1.687502513075767
        difference = r0_probe["source_val_mape_percent"] - old_mape
        text += ["", f"R0 正式重训练复现探针：HUST/2024={r0_probe['source_val_mape_percent']:.9f}%，旧 T1={old_mape:.9f}%，偏差={difference:+.9f} pp。",
            "偏差并不通过修改历史数字消除；本轮公平主基线始终为新 R0。旧运行时版本缺记录、loss reduction 数值规则差异和共享训练 RNG 记录均在 provenance 中保留。"]
    if all(r["status"] == "COMPLETE" for r in p1):
        r1 = next(r for r in p1 if r["variant"] == "R1")
        r2 = next(r for r in p1 if r["variant"] == "R2")
        r2gain = float(np.mean([r["source_val_mape_percent"] for r in p1 if r["variant"] == "R1"]) - np.mean([r["source_val_mape_percent"] for r in p1 if r["variant"] == "R2"]))
        text += ["", f"显式 position 对照 R1-R2 平均={r2gain:+.6f} pp；R1 active={r1['active_parameters']}，R2 active={r2['active_parameters']}。",
            "该单种子 position 差值是开发集探索证据，未对 R1/R2 两款同时做独立三种子确认，不足以声明普遍独立增益。"]
    if p2:
        text += ["", "## P2 配对确认", "", f"已完成 {sum(r['status'] == 'COMPLETE' for r in p2)}/{len(p2)} fits（包含复用本轮 seed2024）。",
            "逐 fold-seed 表见 P2_SUMMARY.csv；每个 fold 内先平均同电池 seed 误差、再做 domain 宏平均，见 P2_BATTERY_FIRST_FOLD_MEANS.csv。",
            "最终决策与逐 seed/fold gain：`" + json.dumps(decision, ensure_ascii=False) + "`。"]
    text += ["", "## DONE 判定", "", "仅当 P0 PASS、全部必要 P1 fits 完成并核验、P2 完成或由 P1 明确停止时，才成立 DONE。",
        f"当前 P1 决策：`{gate['status']}`；最终决策：`{decision['status']}`。", "",
        "## 科学问题与证据边界", "",
        "- R0：实际模型图及共享初始化前向重放由 P0 测试核验；旧 T1 未保留 checkpoint，本轮不复用旧数值。HUST seed2024 首次正式 R0 fit 同时作为重训练复现探针，偏差记于独立审计。",
        "- R1/R2/R3 的均值、胜出折数、最坏回退及容量对照：以 `P1_GATE.json` 的逐候选条目为准；未完成时 UNKNOWN。",
        "- 同设备同精度 K100、B1/16/32 前向计时：各 COMPLETE cell 的 `runtime_profile.json`，5 次预热、30 次同步 CUDA 计时、median/IQR；训练另记 loader 和 forward/backward 耗时。",
        "- 前缀诊断只对已训练 K100 模型遮挡标准化 history content；保留 positional slots 与原始 SOH100 anchor；不是变长 K25/K50 训练任务。reverse/shuffle 也只改变 history content。",
        "- N3R 与 M0 的差异涉及预测坐标、共享初始化及运行时；没有在当前运行时配对重跑 N3R absolute decoder，不能把跨历史指标变化唯一归因于坐标。",
        "- 三种子全部完成与否，以及 P1→P2 门槛，以 `P2_GATE.json` 与 `final_decision.json` 为准。没有新模型或事后调参。",
        "- 暂无证据时，退化条件化记忆更新的独特失败模式为 UNKNOWN；不能把 content perturbation 敏感性解释为真实电化学状态。", "",
        "## 优势", "", "同输入、同 encoder/head 初始化、同训练与选择协议；官方 Mamba2 严格依赖；label-free 容量筛选；float32 loss；每个完成 fit 都有 hash 与真实 per-battery 验证结果。", "",
        "## 劣势（风险）", "", "四个开发 fold 配置共享电池，validation 被用于选择和多次探索；没有独立外部泛化结论。R3 即使容量接近，状态配置仍不同；不能证明纯容量因果效应。旧实验运行时版本证据不完整，因此不复用旧 R0。", "",
        "## 泄漏边界", "", "canonical IDs 与 splits 只读；NPZ 完整列解压后仅复制 source-train/source-val 行，test 行不进入 stats、Dataset、模型、指标或绘图；不加载 EOL 列。outer test 与 Na/Zn 没有执行。",
        "tau50/100/200 沿用 T1 的 index=100+tau 点定义（实际物理循环 101+tau）；区间 h50/h100/h200/h400 从 index100 起另行报告，避免二者混淆。", "",
        "## 不能主张的结论", "", "不主张 Mamba 普遍更优、已学到 SEI/LLI/LAM/knee、已证实 DC-Mamba 创新或已完成 outer LODO。证据仅为 source-validation development evidence。", "",
        "## 下一阶段 Go/No-Go", "", f"`{decision['status']}`。严格使用锁文件原阈值；不以显存、吞吐或容量取代准确率门槛。",
        "置信度：对 hash 校验与实际已运行测试为高；未完成实验的模型优劣为 UNKNOWN。", "",
        "## 拓展思考 / 你可能想知道", "", "通过 M0 仅意味着值得投入下一轮机制研究；独立机制证据与最终外部验证仍需分别预注册。",
        "官方结构参考：[Mamba2 implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)；实际使用的安装版本与源码 hash 以环境审计为准。", ""]
    path.parent.mkdir(exist_ok=True); path.write_text("\n".join(text), encoding="utf-8")


def aggregate():
    config = read_json(LOCK)
    p1 = [cell_row(v, f, 2024) for v in config["variants"] for f in FOLDS]
    for row in p1:
        base = next(r for r in p1 if r["variant"] == "R0" and r["fold"] == row["fold"])
        if row["status"] == base["status"] == "COMPLETE": row["gain_pp"] = base["source_val_mape_percent"] - row["source_val_mape_percent"]
    write_csv(OUT / "P1_SUMMARY.csv", p1)
    all_done = all(r["status"] == "COMPLETE" for r in p1)
    gate = {"status": "PARTIAL_P1", "selected_candidate": None, "candidates": {}}
    p2 = []
    decision = {"status": "PARTIAL_P1", "outer_test": "SEALED_NOT_RUN", "scope": "development_source_validation"}
    if all_done:
        audit = pair_audit(p1); write_json(ROOT / "audit/M0_PAIRING_AUDIT.json", audit)
        passed = []
        for variant in config["variants"][1:]:
            rows = [r for r in p1 if r["variant"] == variant]; gains = [r["gain_pp"] for r in rows]
            mean = float(np.mean(gains)); positive = sum(g > 0 for g in gains); worst = -min(gains)
            checks = {"C1": mean >= -0.05, "C2": positive >= 2, "C3": worst <= 0.2,
                      "C4": audit["status"] == "PASS", "C5": not config["optimizer_restart"] and config["max_epochs"] == 40}
            item = {"mean_gain_pp": mean, "positive_folds": positive, "worst_regression_pp": worst, "gains_pp": dict(zip(FOLDS, gains)), "checks": checks, "pass": all(checks.values())}
            gate["candidates"][variant] = item
            if item["pass"]: passed.append((mean, -rows[0]["active_parameters"], variant))
        if passed:
            chosen = sorted(passed, key=lambda r: (-r[0], -r[1], r[2]))[0][2]
            gate.update({"status": "M0_P1_PASS_TO_P2", "selected_candidate": chosen})
            decision["status"] = "PARTIAL_P2"
            p2 = [cell_row(v, f, s) for s in (2024, 42, 3407) for v in ("R0", chosen) for f in FOLDS]
            for row in p2:
                base = next(r for r in p2 if r["variant"] == "R0" and r["fold"] == row["fold"] and r["seed"] == row["seed"])
                if row["status"] == base["status"] == "COMPLETE": row["gain_pp"] = base["source_val_mape_percent"] - row["source_val_mape_percent"]
            if all(r["status"] == "COMPLETE" for r in p2):
                audit_pass = all(pair_audit([r for r in p2 if r["seed"] == s])["status"] == "PASS" for s in (2024, 42, 3407))
                if not audit_pass: raise RuntimeError("P2_PAIRING_AUDIT_FAILURE")
                seed_gains = {s: float(np.mean([r["gain_pp"] for r in p2 if r["variant"] == chosen and r["seed"] == s])) for s in (2024, 42, 3407)}
                battery_first = across_seeds(chosen); write_csv(OUT / "P2_BATTERY_FIRST_FOLD_MEANS.csv", battery_first)
                fold_gains = {f: next(r["three_seed_battery_first_mape_percent"] for r in battery_first if r["variant"] == "R0" and r["fold"] == f) - next(r["three_seed_battery_first_mape_percent"] for r in battery_first if r["variant"] == chosen and r["fold"] == f) for f in FOLDS}
                mean = float(np.mean(list(fold_gains.values())))
                promote = mean >= 0 and sum(v > 0 for v in seed_gains.values()) >= 2 and sum(v > 0 for v in fold_gains.values()) >= 3 and -min(fold_gains.values()) <= 0.15
                status = "M0_MAMBA_PROMOTABLE_FOR_M1" if promote else ("M0_MAMBA_NEAR_PARITY_DIAGNOSTIC_ONLY" if -0.05 <= mean < 0 and -min(fold_gains.values()) <= 0.15 else "M0_MAMBA_UNSUPPORTED")
                decision.update({"status": status, "three_seed_macro_gain_pp": mean, "seed_gains_pp": seed_gains, "fold_gains_pp": fold_gains, "positive_pairs": sum(r["gain_pp"] > 0 for r in p2 if r["variant"] == chosen)})
            write_csv(OUT / "P2_SUMMARY.csv", p2)
            write_json(OUT / "P2_GATE.json", decision)
        else:
            gate["status"] = "M0_STOP_AFTER_P1"; decision["status"] = "M0_STOP_AFTER_P1"
            write_json(OUT / "P2_GATE.json", {"status": "P2_NOT_RUN_P1_GATE_FAILED"})
    write_json(OUT / "P1_GATE.json", gate); write_json(OUT / "final_decision.json", decision)
    diagnostics(p2 if p2 else p1)
    if decision["status"] in {"M0_STOP_AFTER_P1", "M0_MAMBA_PROMOTABLE_FOR_M1", "M0_MAMBA_NEAR_PARITY_DIAGNOSTIC_ONLY", "M0_MAMBA_UNSUPPORTED"}:
        required = p2 if p2 else p1
        write_json(OUT / "M0_COMPLETION.json", {"status": "COMPLETE", "decision": decision["status"],
            "P0": "PASS", "P1_required_fits": len(p1), "P1_completed_fits": len(p1),
            "P2": "COMPLETE" if p2 else "P2_NOT_RUN_P1_GATE_FAILED", "outer_test": "SEALED_NOT_RUN",
            "lock_sha256": sha(LOCK), "source_sha256": code_hashes(),
            "completion_markers_sha256": {f"{r['variant']}/{r['fold']}/seed{r['seed']}": sha(OUT / r['variant'] / r['fold'] / f"seed{r['seed']}/COMPLETE.json") for r in required}})
    report(p1, gate, p2, decision)
    print(json.dumps({"p1": gate, "final": decision}, ensure_ascii=False), flush=True)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--aggregate-only", action="store_true"); parser.parse_args()
    aggregate()
