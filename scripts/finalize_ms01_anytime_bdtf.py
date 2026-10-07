"""Audit all 24 MS01 fits, aggregate pre-registered gates, plot dense stage risk."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mast1_prediction_consistency import _corr
from run_ms01_anytime_bdtf import schedule

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT/"configs/MS01_ANYTIME_BDTF_LOCK.json"
OUT = ROOT/"results/ms01_anytime_bdtf"
CFG = json.loads(LOCK.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path,payload: dict) -> None:
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main() -> int:
    errors, runs, stage_rows, consistency_rows, association_rows, target_rows = [],[],[],[],[],[]
    manifests, schedules = {},{}
    for cell,fold,seed in itertools.product(CFG["cells"],CFG["folds"],CFG["seeds"]):
        root = OUT/cell/fold/f"seed{seed}"
        if not (root/"COMPLETION.json").is_file():
            errors.append(f"missing completion {cell}/{fold}/{seed}")
            continue
        m = json.loads((root/"COMPLETION.json").read_text(encoding="utf-8"))
        manifests[(cell,fold,seed)] = m
        if m["status"]!="COMPLETE" or m["lock_sha256"]!=sha(LOCK):
            errors.append(f"completion/lock mismatch {cell}/{fold}/{seed}")
        if m["parameter_count"]!=807652 or m["outer_test_accessed"] or m["target_domain_labels_used"] or m["data"]["outer_test_rows_gathered"]!=0:
            errors.append(f"matching/leakage contract violation {cell}/{fold}/{seed}")
        if m.get("checkpoint_retained") is not False:
            errors.append(f"checkpoint retention contract violation {cell}/{fold}/{seed}")
        if m["runtime_audit"]["masked_suffix_prediction_max_difference"]!=0 or not m["runtime_audit"]["prefix_target_restored"]:
            errors.append(f"runtime prefix contract failed {cell}/{fold}/{seed}")
        history = read_csv(root/"training_history.csv")
        sampling = read_csv(root/"sampling_by_epoch.csv")
        schedules[(cell,fold,seed)] = sampling
        if cell.startswith("D3") and not all(float(r["train_pair_consistency"])>0 for r in history):
            errors.append(f"consistency not executed {cell}/{fold}/{seed}")
        for r in sampling:
            order,ks,bins = schedule(seed,int(r["epoch"]),int(r["battery_count"]))
            expected = hashlib.sha256(order.tobytes()+ks.tobytes()+bins.tobytes()).hexdigest()
            if r["schedule_sha256"]!=expected:
                errors.append(f"schedule cannot be reproduced {cell}/{fold}/{seed}/{r['epoch']}")
        if len(sampling)!=len(history) or len(history)!=m["epochs_ran"]:
            errors.append(f"epoch/history coverage mismatch {cell}/{fold}/{seed}")
        history_best = min(float(r["validation_anytime_mape_percent"]) for r in history)
        stages = read_csv(root/"validation_dense16.csv")
        if [int(r["K"]) for r in stages]!=CFG["eval_stages"]:
            errors.append(f"dense stage coverage invalid {cell}/{fold}/{seed}")
        score = float(np.mean([float(r["dataset_macro_mape_percent"]) for r in stages]))
        if abs(score-m["anytime_mape_percent"])>1e-8:
            errors.append(f"stage risk aggregate mismatch {cell}/{fold}/{seed}")
        if abs(history_best-score)>1e-5:
            errors.append(f"selected score differs from validation-best epoch {cell}/{fold}/{seed}")
        # Per-battery rows independently establish that the newly restored
        # post-cutoff prefix (K+1..100) is included in the anytime metric.
        per_bat = read_csv(root/"validation_per_battery_stage.csv")
        for row in per_bat:
            if int(row["Kplus1_to100_valid_points"])!=100-int(row["K"]):
                errors.append(f"early future interval coverage failed {cell}/{fold}/{seed}")
                break
        for r in stages:
            stage_rows.append({"cell":cell,"fold":fold,"seed":seed,**r})
        crows = read_csv(root/"consistency_summary.csv")
        for r in crows:
            consistency_rows.append({"cell":cell,"fold":fold,"seed":seed,**r})
        battery_c = read_csv(root/"consistency_per_battery.csv")
        b = [r for r in battery_c if r["diagnostic"]=="integer76" and r["gap_bin"]=="ALL"]
        c = np.asarray([float(r["C_pp"]) for r in b])
        e = np.asarray([float(r["full_future_error_percent"]) for r in b])
        pearson,spearman = _corr(c,e)
        # Center within domain before correlation to separate domain differences
        # from within-domain C/error association. This remains descriptive.
        domains = np.asarray([r["dataset"] for r in b])
        centered_c,centered_e = c.copy(),e.copy()
        for d in set(domains):
            take = domains==d
            centered_c[take] -= c[take].mean()
            centered_e[take] -= e[take].mean()
        pc,sc = _corr(centered_c,centered_e)
        association_rows.append({"cell":cell,"fold":fold,"seed":seed,"battery_count":len(b),
            "pearson":pearson,"spearman":spearman,"within_domain_centered_pearson":pc,
            "within_domain_centered_spearman":sc})
        gap_uniform_c = np.mean([float(r["mean_C_pp"]) for r in crows if r["diagnostic"]=="integer76" and r["gap_bin"].startswith("gap") and r["gap_bin"]!="gap1_4"])
        runs.append({"cell":cell,"fold":fold,"seed":seed,"anytime_mape_percent":score,
            "C_integer76_pp":m["C_integer76_pp"],"C_dense16_pp":m["C_dense16_pp"],
            "C_gap_bin_equal_pp":float(gap_uniform_c),"epochs_ran":m["epochs_ran"],"best_epoch":m["best_epoch"],
            "parameter_count":m["parameter_count"],"initial_model_hash":m["initial_model_hash"],
            "selected_model_hash":m["selected_model_hash"],"outer_test_accessed":False})
        diag = root/"selected_diagnostics.npz"
        if sha(diag)!=m["diagnostics_sha256"]:
            errors.append(f"diagnostic array hash mismatch {cell}/{fold}/{seed}")
        with np.load(diag,allow_pickle=False) as z:
            k,p,y,mask = z["cutoffs"],z["point_prediction_real"],z["target_real"],z["target_mask"]
            full_e = z["full_future_mape"]
            if not np.array_equal(k,np.arange(25,101)) or not np.isfinite(p).all() or not np.isfinite(full_e).all():
                errors.append(f"integer coverage/finite array check failed {cell}/{fold}/{seed}")
            if z["query_encoded"].shape[-1]!=128:
                errors.append(f"head width invalid {cell}/{fold}/{seed}")
            # Independently rebuild stage/domain macro aggregation from the
            # per-battery array and verify point interpolation from raw queries.
            all_rows = read_csv(root/"validation_all_integer_K.csv")
            d = z["dataset"]
            for j,cutoff in enumerate(k):
                macro = float(np.mean([full_e[d==domain,j].mean() for domain in sorted(set(d))]))
                stored = next(float(r["dataset_macro_mape_percent"]) for r in all_rows if int(r["K"])==int(cutoff))
                if abs(macro-stored)>1e-8:
                    errors.append(f"array/CSV stage aggregation mismatch {cell}/{fold}/{seed}/{cutoff}")
                    break
                grid = np.rint(np.linspace(cutoff,4999,128))
                independently_decoded = np.stack([np.interp(z["target_cycles"]-1,grid,row) for row in z["query_encoded"][:,j]])*.2+.8
                if not np.allclose(independently_decoded,p[:,j],atol=1e-7,rtol=0):
                    errors.append(f"query-to-real-SOH point decode failed {cell}/{fold}/{seed}/{cutoff}")
                    break
            pairs = np.asarray(list(itertools.combinations(range(76),2)))
            gaps = k[pairs[:,1]]-k[pairs[:,0]]
            abs_c = np.abs(p[:,pairs[:,0],:]-p[:,pairs[:,1],:]).astype(np.float64)*100
            denom = mask.sum(1)*len(pairs)
            numer = (abs_c*mask[:,None,:]).sum(axis=(1,2))
            reconstructed_c = (numer[denom>0]/denom[denom>0]).mean()
            if abs(reconstructed_c-m["C_integer76_pp"])>2e-5:
                errors.append(f"raw array consistency recomputation mismatch {cell}/{fold}/{seed}")
            for j,t in enumerate(z["target_cycles"]):
                for label,lo,hi in [("ALL",1,75),("gap5_15",5,15),("gap16_30",16,30),("gap31_50",31,50),("gap51_75",51,75)]:
                    take = (gaps>=lo)&(gaps<=hi)
                    ci = np.abs(p[:,pairs[take,0],j]-p[:,pairs[take,1],j]).mean(1)*100
                    ei = (full_e[:,pairs[take,0]]+full_e[:,pairs[take,1]]).mean(1)/2
                    valid = mask[:,j]
                    pr,sr = _corr(ci[valid],ei[valid])
                    target_rows.append({"cell":cell,"fold":fold,"seed":seed,"target_cycle":int(t),
                        "gap_bin":label,"battery_count":int(valid.sum()),"mean_C_pp":float(ci[valid].mean()) if valid.any() else None,
                        "pearson_C_vs_full_error":pr,"spearman_C_vs_full_error":sr})
    for fold,seed in itertools.product(CFG["folds"],CFG["seeds"]):
        keys = [(cell,fold,seed) for cell in CFG["cells"]]
        if not all(k in manifests for k in keys):
            continue
        if manifests[keys[0]]["initial_model_hash"]!=manifests[keys[1]]["initial_model_hash"]:
            errors.append(f"D0/D3 initial state mismatch {fold}/{seed}")
        if manifests[keys[0]]["data"]!=manifests[keys[1]]["data"]:
            errors.append(f"D0/D3 corpus mismatch {fold}/{seed}")
        for a,b in zip(schedules[keys[0]],schedules[keys[1]]):
            if a["schedule_sha256"]!=b["schedule_sha256"]:
                errors.append(f"D0/D3 schedule mismatch {fold}/{seed}/{a['epoch']}")
    audit = {"protocol":CFG["protocol"],"status":"PASS" if not errors and len(runs)==24 else "FAIL",
        "expected_runs":24,"complete_runs":len(runs),"errors":errors,
        "scope":"source-validation development only; outer test not evaluated",
        "lock_sha256":sha(LOCK),"max_parameter_difference":0,"checkpoint_files":len(list(OUT.rglob("*.pt")))}
    if audit["checkpoint_files"]:
        audit["status"]="FAIL"
        audit["errors"].append("unwanted checkpoint artifacts present")
    write_json(OUT/"MS01_ARTIFACT_AUDIT.json",audit)
    if audit["status"]!="PASS":
        print(json.dumps(audit,ensure_ascii=False,indent=2))
        return 1
    write_csv(OUT/"summary_runs.csv",runs)
    write_csv(OUT/"stage_metrics_all_runs.csv",stage_rows)
    write_csv(OUT/"consistency_all_runs.csv",consistency_rows)
    write_csv(OUT/"C_error_association_by_run.csv",association_rows)
    write_csv(OUT/"consistency_by_target_gap.csv",target_rows)
    contrasts = []
    for fold,seed in itertools.product(CFG["folds"],CFG["seeds"]):
        a = next(r for r in runs if r["cell"].startswith("D0") and r["fold"]==fold and r["seed"]==seed)
        b = next(r for r in runs if r["cell"].startswith("D3") and r["fold"]==fold and r["seed"]==seed)
        contrasts.append({"fold":fold,"seed":seed,"D0_anytime_mape":a["anytime_mape_percent"],
            "D3_anytime_mape":b["anytime_mape_percent"],"gain_mape_pp":a["anytime_mape_percent"]-b["anytime_mape_percent"],
            "gain_C_integer_pp":a["C_integer76_pp"]-b["C_integer76_pp"],
            "gain_C_gap_equal_pp":a["C_gap_bin_equal_pp"]-b["C_gap_bin_equal_pp"]})
    write_csv(OUT/"paired_contrasts.csv",contrasts)
    folds,seeds = [],[]
    for name,values in (("fold",CFG["folds"]),("seed",CFG["seeds"])):
        dest = folds if name=="fold" else seeds
        for value in values:
            rows = [r for r in contrasts if r[name]==value]
            dest.append({name:value,**{key:float(np.mean([r[key] for r in rows])) for key in ("D0_anytime_mape","D3_anytime_mape","gain_mape_pp","gain_C_integer_pp","gain_C_gap_equal_pp")}})
    write_csv(OUT/"summary_by_fold.csv",folds)
    write_csv(OUT/"summary_by_seed.csv",seeds)
    means = {}
    for cell in CFG["cells"]:
        cells = [r for r in runs if r["cell"]==cell]
        means[cell] = {k:float(np.mean([r[k] for r in cells])) for k in ("anytime_mape_percent","C_integer76_pp","C_dense16_pp","C_gap_bin_equal_pp")}
    a,b = [means[c] for c in CFG["cells"]]
    d0_ass = [r for r in association_rows if r["cell"].startswith("D0")]
    ms0 = {"median_run_battery_spearman":float(np.median([r["spearman"] for r in d0_ass])),
        "mean_run_battery_spearman":float(np.mean([r["spearman"] for r in d0_ass])),
        "positive_spearman_runs":sum(r["spearman"]>0 for r in d0_ass),
        "mean_within_domain_centered_spearman":float(np.mean([r["within_domain_centered_spearman"] for r in d0_ass])),
        "mean_D0_integer_C_pp":a["C_integer76_pp"]}
    ms0["directional_pass"] = ms0["mean_run_battery_spearman"]>0 and a["C_integer76_pp"]>1e-5
    ms1 = {"overall_mape_improved":b["anytime_mape_percent"]<a["anytime_mape_percent"],
        "positive_seed_means":sum(r["gain_mape_pp"]>0 for r in seeds),
        "positive_fold_means":sum(r["gain_mape_pp"]>0 for r in folds),
        "overall_integer_C_improved":b["C_integer76_pp"]<a["C_integer76_pp"],
        "overall_gap_equal_C_improved":b["C_gap_bin_equal_pp"]<a["C_gap_bin_equal_pp"],
        "positive_fit_pairs":sum(r["gain_mape_pp"]>0 for r in contrasts),
        "mean_gain_mape_pp":a["anytime_mape_percent"]-b["anytime_mape_percent"]}
    ms1["pass"] = ms1["overall_mape_improved"] and ms1["positive_seed_means"]>=2 and ms1["positive_fold_means"]>=3 and ms1["overall_integer_C_improved"]
    gate = {"protocol":CFG["protocol"],"status":"COMPLETE","means":means,"MS0":ms0,"MS1":ms1,
        "next_action":"Eligible for separately locked MS2; MS3 remains unauthorized until innovation evidence" if ms0["directional_pass"] and ms1["pass"] else "STOP_TASK_TRANSITION: do not implement PRST or rerun baselines",
        "outer_test_accessed":False,"confidence":"development multi-seed evidence only",
        "confounds":"C-error correlation can partly arise from shared predictions and triangle inequality; no causal proof; validation is also used for checkpoint selection"}
    write_json(OUT/"MS01_DECISION.json",gate)
    import platform
    import torch
    write_json(OUT/"execution_environment.json",{
        "python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
        "cuda_runtime":torch.version.cuda,"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "train_threads":4,"source_data_cache":"source train/validation normalized tensors only, resident on device",
        "inference_precision":"float32; training float16 autocast with float32 risk reductions",
        "code_sha256":{str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in [
            ROOT/"scripts/run_ms01_anytime_bdtf.py",ROOT/"scripts/finalize_ms01_anytime_bdtf.py",
            ROOT/"scripts/run_mast1_multi_anchor_transition.py",ROOT/"src/models/n1_history_query/model.py"]}})
    # Plot fixed 16-stage risk, equal weighting over folds and seeds.
    curve = []
    for cell,k in itertools.product(CFG["cells"],CFG["eval_stages"]):
        values = [float(r["dataset_macro_mape_percent"]) for r in stage_rows if r["cell"]==cell and int(r["K"])==k]
        curve.append({"cell":cell,"K":k,"mean_mape_percent":float(np.mean(values)),"std_over_12_runs":float(np.std(values))})
    write_csv(OUT/"anytime_curve.csv",curve)
    fig,ax = plt.subplots(figsize=(7,4.2))
    for cell,color,label in zip(CFG["cells"],["#355C9A","#D15B40"],["D0: random-K direct","D3: + consistency"]):
        vals = [r for r in curve if r["cell"]==cell]
        ax.plot([r["K"] for r in vals],[r["mean_mape_percent"] for r in vals],"o-",color=color,label=label,markersize=3)
    ax.set(xlabel="Observation cutoff K (cycles)",ylabel="Source-validation MAPE (%)",xticks=CFG["eval_stages"])
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT/"anytime_curve.png",dpi=180)
    fig.savefig(OUT/"anytime_curve.svg")
    plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(9,6.3),sharex=True,sharey=True)
    for ax,fold in zip(axes.flat,CFG["folds"]):
        for cell,color,label in zip(CFG["cells"],["#355C9A","#D15B40"],["D0","D3"]):
            vals = [np.mean([float(r["dataset_macro_mape_percent"]) for r in stage_rows if r["cell"]==cell and r["fold"]==fold and int(r["K"])==k]) for k in CFG["eval_stages"]]
            ax.plot(CFG["eval_stages"],vals,"o-",color=color,label=label,markersize=2.5)
        ax.set_title(fold)
        ax.set_xticks([25,40,55,70,85,100])
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].legend(frameon=False)
    fig.supxlabel("Observation cutoff K (cycles)")
    fig.supylabel("Source-validation MAPE (%)")
    fig.tight_layout()
    fig.savefig(OUT/"anytime_curve_by_fold.png",dpi=180)
    fig.savefig(OUT/"anytime_curve_by_fold.svg")
    plt.close(fig)
    for svg in OUT.glob("anytime_curve*.svg"):
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
    report = ["# MS0 + MS1 Random-Stage / Anytime BDTF", "", "## Protocol", "",
        "一个 shared RAW+SOH GlobalConv + Transformer + direct anchored 128-output 模型。K=25..100 均匀采样；独立 gap 分层 pair 用于 consistency。16-stage 固定评估，76 个整数 cutoff 的 selected-state audit。",
        "", "prediction loss 只使用 uniform-K 视图；D0/D3 均计算相同三视图，初始 hash 与 schedule hash 相同。optimizer/budget/selection 完全匹配，lambda_c=0.1，不搜索权重。",
        "", "前 100 cycles 的 canonical target mask 原本关闭；新协议将已存在真实 SOH 按 cycle mask 恢复，再仅评分 K+1..EOL。128 个输出的物理 query 网格随 K 移动，首点严格为 cycle K+1，未使用 EOL 缩放。K 本身通过 prefix mask 和 query 网格表达，没有新增参数。",
        "", "该协议与固定四阶段 MAST1/固定 K100 的数值不可跨协议排名。source-validation 同时用于 selected checkpoint 与开发审计，outer target/test 未评价。",
        "", "## Results", "", "| Cell | Anytime MAPE (%) | C integer76 (pp) | C dense16 (pp) | C equal gap-bin (pp) |", "|---|---:|---:|---:|---:|"]
    for cell,m in means.items():
        report.append(f"| {cell} | {m['anytime_mape_percent']:.6f} | {m['C_integer76_pp']:.6f} | {m['C_dense16_pp']:.6f} | {m['C_gap_bin_equal_pp']:.6f} |")
    report += ["", "### Fold averages over 3 seeds", "", "| Fold | D0 (%) | D3 (%) | D0-D3 gain (pp) |", "|---|---:|---:|---:|"]
    for r in folds:
        report.append(f"| {r['fold']} | {r['D0_anytime_mape']:.6f} | {r['D3_anytime_mape']:.6f} | {r['gain_mape_pp']:.6f} |")
    report += ["", "### Seed averages over 4 folds", "", "| Seed | D0 (%) | D3 (%) | D0-D3 gain (pp) |", "|---|---:|---:|---:|"]
    for r in seeds:
        report.append(f"| {r['seed']} | {r['D0_anytime_mape']:.6f} | {r['D3_anytime_mape']:.6f} | {r['gain_mape_pp']:.6f} |")
    report += ["", "## Gates", "", f"MS0 descriptive audit: {json.dumps(ms0,ensure_ascii=False)}", "",
        f"MS0 的 directional_pass 仅代表预注册的描述性均值符号为正。mean battery-level Spearman={ms0['mean_run_battery_spearman']:.4f}，median={ms0['median_run_battery_spearman']:.4f}，只有 {ms0['positive_spearman_runs']}/12 runs 为正；这不足以把 C 宣称为稳定、强预测缺陷。去除 domain 均值差异后的平均 Spearman={ms0['mean_within_domain_centered_spearman']:.4f}，仍只是描述性诊断。",
        "", f"MS1 preregistered gate: {json.dumps(ms1,ensure_ascii=False)}", "", f"**Decision: {gate['next_action']}**", "", "## Advantages and limitations", "",
        "优势：random-K prediction risk 与 gap-stratified consistency risk 分开估计；三 seed、四 fold、固定 16-stage 与 all-integer audit 可复核；没有新网络模块或权重搜索。",
        "", "风险：strict agreement 可能抑制新增观测的合法 revision；C 与 error 共用预测值，并存在三角不等式关联，所以相关性不是因果机制证据。selected-state point-C 诊断只覆盖有至少一个 200/300/500/1000/2000 真实 target 的电池，coverage 已记录；完整 anytime MAPE 则覆盖所有 source-val 电池。固定 target-cycle 跨电池 EOL 可用性不同。",
        "", "严格地，C=|forecast_a(t)-forecast_b(t)|；transport 中真实的 anchor 增量会抵消。因此严格 consistency 强迫不同信息量下的绝对预测一致，并不是所有合法 forecast revision 都应为零。MS2 的 new-evidence gate 未在本轮执行。",
        "", "新任务同时恢复了 early future target mask、移动输出 grid 并采用 uniform-K prediction risk；它与旧四-stage 协议不是只改变 K 的 matched 对照。因此本轮可以否定该指定 random-stage 协议下的 D3 gain，不能归因成“随机 K 单独导致旧机制失败”，也不能否定所有 anytime forecasting 或其他 regularizer。",
        "", "置信度：当前数值/匹配审计高；能否泛化到 outer unseen domains 低，尚未测试。没有运行 baseline 大表、innovation 网络或 PRST。",
        "", "## Artifacts", "", "`results/ms01_anytime_bdtf/MS01_ARTIFACT_AUDIT.json`, `MS01_DECISION.json`, `paired_contrasts.csv`, `summary_by_fold.csv`, `summary_by_seed.csv`, `C_error_association_by_run.csv`, `consistency_by_target_gap.csv`, `anytime_curve.csv/png/svg`。各 run 保留 compressed selected query diagnostics、hash、训练及采样日志；没有保存 .pt 或临时探索 checkpoint。", ""]
    (ROOT/"reports/MS01_ANYTIME_BDTF_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    # Current-epoch breadcrumbs are redundant once completed histories and
    # schedule hashes have been audited. Each path is inside this result root.
    for breadcrumb in OUT.glob("*/*/seed*/sampling_current.json"):
        if (breadcrumb.parent/"COMPLETION.json").is_file():
            breadcrumb.unlink()
    print(json.dumps(gate,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
