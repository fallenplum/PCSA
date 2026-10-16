"""Post-screen independent numerical review. CSV/JSON only; no model or GPU calls.

Not a training-time locked script and not used to select a model or a threshold.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'report/n46'
RUNS = ROOT / 'results/n46/S'
INPUTS = set()


def load(path):
    INPUTS.add(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csvread(path):
    INPUTS.add(path)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csvwrite(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def macro(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get('segment', 'full') != 'full':
            continue
        if int(row['valid_points']) > 0:
            groups[row['dataset']].append(float(row['mape_percent']))
    return mean(mean(v) for v in groups.values())


def rankdata(values):
    order = np.argsort(values, kind='mergesort'); ranks = np.empty(len(values), float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def main():
    INPUTS.add(Path(__file__).resolve())
    design = load(ROOT / 'experiment_packages/n46_v0_1/N46_DESIGN_v0.1.json')
    summary = load(REPORT / 'SCREEN_SUMMARY.json')
    assert summary['core_completed'] == 32 and summary['neural_reference_completed'] == 20
    assert summary['ridge_completed_tasks'] == 4 and summary['missing_runs'] == []
    task_list = design['screen']['tasks']
    tasks = [f"outer_{t['outer_fold']}__inner_{t['inner_holdout']}" for t in task_list]
    domains = {name: task['inner_holdout'] for name, task in zip(tasks, task_list)}
    variants = list(design['variants'])
    all_rows, full, manifests, histories = {}, {}, {}, {}
    for variant in variants:
        for task in tasks:
            base = RUNS / variant / task / 'seed2024'
            manifest, done = load(base / 'run_manifest.json'), load(base / 'DONE.json')
            assert manifest['status'] == done['status'] == 'COMPLETE'
            rows = csvread(base / 'inner_per_battery.csv')
            selected = {(r['dataset'], r['battery_id']): r for r in rows
                        if r['segment'] == 'full' and int(r['valid_points']) > 0}
            assert len(selected) == sum(r['segment'] == 'full' and int(r['valid_points']) > 0 for r in rows)
            all_rows[variant, task], full[variant, task] = rows, selected
            manifests[variant, task] = manifest
            histories[variant, task] = csvread(base / 'training_history.csv')
            if variant != 'B0_SADT':
                assert selected.keys() == full['B0_SADT', task].keys()
    gates, decomposition, battery_rows, horizons, support, shifts, correlations, hash_paths = [], [], [], [], [], [], [], []
    saved_gates = {r['control']: r for r in csvread(REPORT / 'SCREEN_GATE_COMPARISONS.csv')}
    csvread(REPORT / 'SCREEN_PAIRED_BOOTSTRAP.csv')
    for kind, controls, threshold in (
        ('primary', design['screen']['go_primary_controls'], design['screen']['primary_per_control_gate']),
        ('specificity', design['screen']['mechanism_controls'], design['screen']['mechanism_per_control_gate'])):
        for control in controls:
            gains = [mean(float(full[control, task][k]['mape_percent']) - float(full['P_FULL', task][k]['mape_percent'])
                          for k in full[control, task]) for task in tasks]
            gain, positive, worst = mean(gains), sum(g > 0 for g in gains), max(0., -min(gains))
            passed = gain >= threshold['mean_gain_pp_min'] and positive >= threshold['positive_domain_count_min'] and worst <= threshold['worst_domain_harm_pp_max']
            row = dict(kind=kind, control=control, mean_gain_pp=gain, positive_domains=positive,
                       worst_harm_pp=worst, gate='PASS' if passed else 'FAIL')
            saved = saved_gates[control]
            assert abs(gain - float(saved['mean_gain_pp'])) < 1e-12
            assert positive == int(saved['positive_domain_count']) and abs(worst - float(saved['worst_domain_harm_pp'])) < 1e-12
            assert row['gate'] == saved['decision']
            gates.append(row)
    assert summary['decision'] == 'STOP_PRIMARY' and any(r['gate'] == 'FAIL' for r in gates if r['kind'] == 'primary')
    saved_domain = {(r['variant'], r['task']): r for r in csvread(REPORT / 'SCREEN_PER_DOMAIN.csv')}
    saved_macro = {r['variant']: r for r in csvread(REPORT / 'SCREEN_AGGREGATE.csv')}
    for variant in variants:
        means = []
        for task in tasks:
            value = macro(full[variant, task].values()); means.append(value)
            assert abs(value - float(saved_domain[variant, task]['dataset_macro_mape_percent'])) < 1e-12
        assert abs(mean(means) - float(saved_macro[variant]['domain_macro_mape_percent'])) < 1e-12
    for task in tasks:
        selected_base = {(r['dataset'], r['battery_id']): r for r in csvread(
            RUNS / 'P_FULL' / task / 'seed2024/selected_base_per_battery.csv') if r['segment'] == 'full'}
        base_vs_b1 = max(abs(float(selected_base[k]['mape_percent']) - float(full['B1_AUX_SADT', task][k]['mape_percent']))
                         for k in full['B1_AUX_SADT', task])
        assert base_vs_b1 == 0.
        b0, b1, p = (macro(full[v, task].values()) for v in ('B0_SADT', 'B1_AUX_SADT', 'P_FULL'))
        decomposition.append(dict(dataset=domains[task], B0_MAPE=b0, B1_MAPE=b1, P_FULL_MAPE=p,
                                  B0_minus_B1_pp=b0-b1, B1_minus_P_FULL_pp=b1-p,
                                  B0_minus_P_FULL_pp=b0-p, selected_base_vs_B1_max_abs_pp=base_vs_b1))
        auxiliary = [v for v in variants if v != 'B0_SADT']
        epochs = min(len(histories[v, task]) for v in auxiliary)
        assert all(len({histories[v, task][i]['base_state_sha'] for v in auxiliary}) == 1 for i in range(epochs))
        assert len({manifests[v, task]['base_initial_state_sha'] for v in variants}) == 1
        hash_paths.append(dict(task=task, auxiliary_arms=len(auxiliary), common_epochs=epochs,
                               base_hashes_equal=True, initial_core_base_hashes_equal=True,
                               selected_epochs={v:manifests[v,task]['summary_row']['best_epoch'] for v in variants}))
        diag = csvread(RUNS / 'P_FULL' / task / 'seed2024/inner_response_diagnostics.csv')
        by_id = {(r['dataset'], r['battery_id']): r for r in diag}
        support.append(dict(dataset=domains[task], batteries=len(diag), gamma=float(diag[0]['gamma']),
                            support_mse_before=mean(float(r['support_response_whitened_mse_before']) for r in diag),
                            support_mse_after_fit=mean(float(r['support_response_whitened_mse_after_fit']) for r in diag),
                            support_mse_after_deployed_gamma=mean(float(r['support_response_whitened_mse_after_deployed_gamma']) for r in diag),
                            effective_df_mean=mean(float(r['effective_df']) for r in diag),
                            regularized_condition_min=min(float(r['regularized_gram_condition']) for r in diag),
                            regularized_condition_max=max(float(r['regularized_gram_condition']) for r in diag),
                            correction_RMS_real_SOH=mean(float(r['correction_rms_encoded'])*.2 for r in diag),
                            future_gain_vs_B1_pp=b1-p))
        for role in ('train','val','inner'):
            d = csvread(RUNS / 'P_FULL' / task / f'seed2024/{role}_response_diagnostics.csv')
            rms = [float(r['response_rms']) for r in d]
            shifts.append(dict(dataset=domains[task], role=role, batteries=len(d),
                               response_RMS_encoded_mean=mean(rms), response_RMS_encoded_median=float(np.median(rms)),
                               response_RMS_encoded_q90=float(np.quantile(rms,.9)),
                               response_mean_encoded=mean(float(r['response_mean']) for r in d)))
        for control in ('B0_SADT','B1_AUX_SADT'):
            for key, prediction in full['P_FULL', task].items():
                reference, d = full[control, task][key], by_id[key]
                assert reference['valid_points'] == prediction['valid_points']
                battery_rows.append(dict(control=control,dataset=key[0],battery_id=key[1],
                                         gain_pp=float(reference['mape_percent'])-float(prediction['mape_percent']),
                                         candidate_MAPE=float(prediction['mape_percent']),
                                         observed_future_valid_points=int(prediction['valid_points']),
                                         regularized_gram_condition=float(d['regularized_gram_condition']),
                                         effective_df=float(d['effective_df']),response_RMS_encoded=float(d['response_rms'])))
            for segment in ('101_200','201_500','501_1000','1001_plus'):
                left = {(r['dataset'],r['battery_id']):r for r in all_rows[control,task]
                        if r['segment']==segment and int(r['valid_points'])>0}
                right = {(r['dataset'],r['battery_id']):r for r in all_rows['P_FULL',task]
                         if r['segment']==segment and int(r['valid_points'])>0}
                assert left.keys()==right.keys()
                g=[float(left[k]['mape_percent'])-float(right[k]['mape_percent']) for k in left]
                horizons.append(dict(control=control,dataset=domains[task],segment=segment,batteries=len(g),
                                     valid_points=sum(int(r['valid_points']) for r in left.values()),
                                     mean_gain_pp=mean(g),harmed_batteries=sum(x<0 for x in g)))
        keys=list(full['P_FULL',task]); gains=[float(full['B1_AUX_SADT',task][k]['mape_percent'])-float(full['P_FULL',task][k]['mape_percent']) for k in keys]
        harm=[-g for g in gains]
        for covariate in ('regularized_gram_condition','effective_df','response_rms'):
            correlations.append(dict(dataset=domains[task],metric=covariate,outcome='future_harm_vs_B1',
                                     spearman_r=spearman([float(by_id[k][covariate]) for k in keys],harm),
                                     role='post_hoc_descriptive_no_causal_or_confirmatory_claim'))
        correlations.append(dict(dataset=domains[task],metric='observed_future_valid_points',outcome='future_harm_vs_B1',
                                 spearman_r=spearman([int(full['P_FULL',task][k]['valid_points']) for k in keys],harm),
                                 role='label_support_length_proxy_not_actual_EoL_or_maximum_extrapolation_distance'))
        correlations.append(dict(dataset=domains[task],metric='support_fit_MSE_reduction',outcome='future_gain_vs_B1',
                                 spearman_r=spearman([float(by_id[k]['support_response_whitened_mse_before'])-float(by_id[k]['support_response_whitened_mse_after_fit']) for k in keys],gains),
                                 role='post_hoc_descriptive_no_causal_or_confirmatory_claim'))
    fe_choices=[]
    saved_fe={r['task']:r for r in csvread(REPORT/'SCREEN_FE_CONFIG_SELECTION.csv')}
    for task in tasks:
        options=[]
        for variant in ('FE_R4_L0.001','FE_R4_L0.1','FE_R16_L0.001','FE_R16_L0.1'):
            val=macro(csvread(RUNS/variant/task/'seed2024/source_validation_per_battery.csv'))
            options.append((val,variant))
        best=min(options,key=lambda x:x[0]); assert saved_fe[task]['selected_variant']==best[1]
        assert abs(best[0]-float(saved_fe[task]['source_val_mape_percent']))<1e-12
        fe_choices.append(dict(dataset=domains[task],selected_variant=best[1],source_validation_MAPE=best[0],
                               inner_MAPE=float(saved_fe[task]['inner_mape_percent'])))
    strong=csvread(REPORT/'SCREEN_STRONG_REFERENCES.csv'); strong_summary=[]
    for variant in ('SOH_MLP','FE_ANCHOR_SELECTED','RIDGE','BatteryMFormer_N44_M0'):
        rows=[r for r in strong if r['variant']==variant]; assert len(rows)==4
        values={r['dataset']:float(r['mape_percent']) for r in rows}
        differences=[values[d['dataset']]-d['P_FULL_MAPE'] for d in decomposition]
        strong_summary.append(dict(variant=variant,domain_macro_MAPE=mean(values.values()),
                                   gain_of_P_FULL_pp=mean(differences),domains_P_FULL_better=sum(v>0 for v in differences),
                                   role='historical non optimizer/loss matched' if variant=='BatteryMFormer_N44_M0' else 'current screen reference'))
    intervention=csvread(REPORT/'SCREEN_FIXED_WEIGHT_INTERVENTIONS.csv')
    interventions=[]
    for mode in sorted({r['intervention'] for r in intervention}):
        rows=[r for r in intervention if r['variant']=='P_FULL' and r['segment']=='full' and r['intervention']==mode]
        if rows:
            value=mean(float(r['dataset_macro_mape_percent']) for r in rows)
            interventions.append(dict(intervention=mode,macro_MAPE=value,change_vs_actual_P_FULL_pp=value-float(saved_macro['P_FULL']['domain_macro_mape_percent'])))
    inference=csvread(REPORT/'SCREEN_INFERENCE_COST.csv')
    actual_calls=sorted({int(r['prefix_forward_calls']) for r in inference if r['variant']=='P_FULL'})
    assert actual_calls==[3]
    matched_cost=[dict(dataset=domains[r['task']],batch_size=int(r['batch_size']),
                       latency_ms=float(r['seconds_mean'])*1000,
                       batteries_per_second=float(r['batteries_per_second']),
                       prefix_forward_calls=int(r['prefix_forward_calls']))
                  for r in inference if r['variant']=='P_FULL']
    review=dict(status='INDEPENDENT_NUMERICAL_REVIEW_PASS',research_decision='STOP_PRIMARY',
                scope='four historical source-internal tasks, seed2024 only; no new model training or inference',
                core_fits=32,neural_reference_fits=20,ridge_task_alpha_fits=16,physical_inner_batteries=sum(len(full['P_FULL',t]) for t in tasks),
                gates=gates,domain_decomposition=decomposition,support_future=support,response_shift=shifts,
                common_base_paths=hash_paths,FE_source_validation_selection=fe_choices,strong_references=strong_summary,
                fixed_weight_interventions=interventions,P_FULL_measured_prefix_calls=actual_calls,
                P_FULL_matched_inference_cost=matched_cost,
                mean_auxiliary_gain_pp=mean(r['B0_minus_B1_pp'] for r in decomposition),
                mean_independent_adapter_gain_pp=mean(r['B1_minus_P_FULL_pp'] for r in decomposition),
                mean_total_gain_vs_B0_pp=mean(r['B0_minus_P_FULL_pp'] for r in decomposition),
                source_artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(INPUTS)})
    dump(REPORT/'N46_INDEPENDENT_REVIEW.json',review)
    for name,rows in [('N46_DOMAIN_DECOMPOSITION.csv',decomposition),('N46_SUPPORT_FUTURE_REVIEW.csv',support),
                      ('N46_RESPONSE_SHIFT_REVIEW.csv',shifts),('N46_BATTERY_HARM_REVIEW.csv',battery_rows),
                      ('N46_HORIZON_HARM_REVIEW.csv',horizons),('N46_EXPLORATORY_ASSOCIATIONS.csv',correlations)]:
        csvwrite(REPORT/name,rows)
    write_report(review,battery_rows,horizons,correlations)
    print(json.dumps({k:review[k] for k in ('status','research_decision','core_fits','neural_reference_fits','ridge_task_alpha_fits','mean_total_gain_vs_B0_pp','mean_independent_adapter_gain_pp')},ensure_ascii=False))


def table(rows,fields):
    def cell(v):
        if v is None:return 'NA'
        if isinstance(v,float):return f'{v:.6f}'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(fields)+' |','| '+' | '.join('---' for _ in fields)+' |']+
                      ['| '+' | '.join(cell(r.get(k)) for k in fields)+' |' for r in rows])


def write_report(d,batteries,horizons,correlations):
    harmful=[]
    for control in ('B0_SADT','B1_AUX_SADT'):
        for domain in d['domain_decomposition']:
            rows=[r for r in batteries if r['control']==control and r['dataset']==domain['dataset']]
            harmful.append(dict(control=control,dataset=domain['dataset'],batteries=len(rows),
                                harmed=sum(r['gain_pp']<0 for r in rows),worst_battery_harm_pp=max(0.,-min(r['gain_pp'] for r in rows))))
    worst=sorted([r for r in batteries if r['control']=='B1_AUX_SADT'],key=lambda r:r['gain_pp'])[:8]
    changes=[]
    for domain in d['domain_decomposition']:
        rr={r['role']:r for r in d['response_shift'] if r['dataset']==domain['dataset']}
        changes.append(dict(dataset=domain['dataset'],train_RMS=rr['train']['response_RMS_encoded_mean'],
                            source_val_RMS=rr['val']['response_RMS_encoded_mean'],inner_RMS=rr['inner']['response_RMS_encoded_mean'],
                            inner_train_ratio=rr['inner']['response_RMS_encoded_mean']/rr['train']['response_RMS_encoded_mean']))
    text=f'''# N46 独立结果解释与停止决定

**结论：STOP_PRIMARY。主候选 P_FULL 未通过额外辅助训练控制，也未通过三个特异性控制。停止自动扩展，不进入六域三种子或 outer/Na/Zn。**

本报告是 S 完成后的独立 CSV/JSON 复算；不改冻结训练源码、旧结果、阈值或主候选。范围仅四个既有 source-internal task、seed2024；共 {d['core_fits']} 个核心神经 fit、{d['neural_reference_fits']} 个神经强参考 fit、{d['ridge_task_alpha_fits']} 个 Ridge task/alpha 解析拟合，inner 合计 {d['physical_inner_batteries']} 块物理电池。不是三种子结果或完整 outer LODO。

## 复算与证据身份

本脚本独立读取原始每电池 CSV 重算域均值、七组配对 gate、FE source-validation 配置选择与共同 epoch 主干哈希；与生成的 [SCREEN_SUMMARY.json](SCREEN_SUMMARY.json)、[SCREEN_GATE_COMPARISONS.csv](SCREEN_GATE_COMPARISONS.csv) 逐项一致。每个输入 SHA 绑定于 [N46_INDEPENDENT_REVIEW.json](N46_INDEPENDENT_REVIEW.json)。主表由脚本生成，没有人工填写分数。

{table(d['gates'],['kind','control','mean_gain_pp','positive_domains','worst_harm_pp','gate'])}

配对 bootstrap 的来源为 [SCREEN_PAIRED_BOOTSTRAP.csv](SCREEN_PAIRED_BOOTSTRAP.csv)：当前仅一个 seed，区间是条件于现有训练结果的 domain/battery 重采样，不能代表优化稳定性或普适未知域保证。gate 是研究预算规则，不能与显著性混淆。

## 1. 增益是否超出额外前缀辅助训练？

**没有达到预定的独立增益门槛。** P_FULL 对 B0 的四域平均改善为 {d['mean_total_gain_vs_B0_pp']:.6f}pp；B1 的辅助训练相对 B0 已改善 {d['mean_auxiliary_gain_pp']:.6f}pp；P_FULL 相对 B1 仅改善 {d['mean_independent_adapter_gain_pp']:.6f}pp，低于冻结的 0.03pp 门槛。这是差值分解，不能把总体增益都归功于新适配器。

{table(d['domain_decomposition'],['dataset','B0_MAPE','B1_MAPE','P_FULL_MAPE','B0_minus_B1_pp','B1_minus_P_FULL_pp'])}

四个 task 中 P_FULL 同一 selected checkpoint 的 base 预测与 B1 每电池 MAPE 完全一致；七个 AUX 组的公共 epoch base hash 也逐项一致，见独立 JSON 的 common_base_paths。B0 没有辅助损失，不要求与它们训练后相同。**因此主干被额外训练目标改变，是本次主要可观察差异；新增修正只有很小的净效果。** 这不证明辅助训练跨 seed 稳定，也不授权把 B1 改名为新主候选。

## 2. 解析上下文是否优于同容量普通响应 MLP？

P_FULL 对 C_RESP 四域方向为正，但均值没有达到主 gate 的 0.03pp；C_POOL 同样未通过。可以报告这个单 seed 下的小幅配对差异，不能说矩阵解析推断已构成独立、实用且稳定的算法收益。具体值及最坏域损害见上表与 [SCREEN_PAIRED_BATTERIES.csv](SCREEN_PAIRED_BATTERIES.csv)。

## 3. 固定锚点相关结构是否超出 IID FE？

**当前不支持。** P_FULL 对 P_IID 的均值未达到 0.01pp 特异性门槛。P_FULL 对 P_ISO 在四域都未胜出；完整各向异性 Gram 解没有表现出比同参数各向同性控制更好的预测价值。不能将工作 R 写成已验证的真实测量协方差，也不能将 GLS 工具本身包装成新算法。

## 4. 正确响应对应是否有独立收益？

**没有达到预定证据标准。** P_FULL 对每个 cutoff 内 roll1 响应的 P_SHUFFLE 差异未达特异性门槛。此控制破坏响应与支持位置对应，不是新的独立电池或随机种子；其结果不能推出电化学因果。

固定权重干预仅供行为解释，不替代上述重新训练消融：

{table(d['fixed_weight_interventions'],['intervention','macro_MAPE','change_vs_actual_P_FULL_pp'])}

系数交换在同 dataset、0.01 real-SOH100 分箱、当前 batch 内进行；单例不能交换，可移动率见 [SCREEN_EXCHANGE_SUPPORT.csv](SCREEN_EXCHANGE_SUPPORT.csv)。

## 5. 早期支持误差与未来主指标是否一致？

**不一致，不能用支持拟合代替未来预测。** 下表使用原始 P_FULL inner diagnostics 的白化 encoded-SOH MSE：after_fit 是未乘 γ 的解析系数重建，after_deployed_gamma 才是实际幅度。两者必须区分。

{table(d['support_future'],['dataset','support_mse_before','support_mse_after_fit','support_mse_after_deployed_gamma','gamma','future_gain_vs_B1_pp'])}

未缩放解析拟合在四域平均都降低支持误差，但并未对应实用未来增益。Stanford_2 的负 γ 使部署后的支持 MSE 略高于 before，未来 MAPE 却略有改善；Tongji 的部署支持误差与未来 MAPE 均变差。这说明“支持回合最小二乘能拟合”不能推出“同一方向在长未来有用”。本结论只针对当前回合、函数族和单 seed。

## 6. 哪些域、时段、电池受损，是否集中于病态支持或外推？

四域均值中 Tongji 是 P_FULL 相对 B0 和 B1 的受损域。逐电池仍须完整保留，不能只展示平均正向域：

{table(harmful,['control','dataset','batteries','harmed','worst_battery_harm_pp'])}

相对 B1 最受损的八块电池（按同一主指标差值排序，属于事后诊断）：

{table(worst,['dataset','battery_id','gain_pp','candidate_MAPE','observed_future_valid_points','regularized_gram_condition','effective_df'])}

逐域四时段的完整结果见 [N46_HORIZON_HARM_REVIEW.csv](N46_HORIZON_HARM_REVIEW.csv)；逐电池见 [N46_BATTERY_HARM_REVIEW.csv](N46_BATTERY_HARM_REVIEW.csv)。不同段有不同标签支持集，空段不是零误差。

{table([r for r in horizons if r['control']=='B1_AUX_SADT'],['dataset','segment','batteries','valid_points','mean_gain_pp','harmed_batteries'])}

正则化 Gram 条件数与有效自由度来自实际 diagnostics，而不是把 rank=4 当成四维信息已充分辨识：

{table(d['support_future'],['dataset','effective_df_mean','regularized_condition_min','regularized_condition_max','correction_RMS_real_SOH'])}

本次没有证据将失败归因为数值求解崩溃。条件数、自由度、响应 RMS、未来合法标签点数与受损的域内 Spearman 关系仅列作 [事后描述性关联](N46_EXPLORATORY_ASSOCIATIONS.csv)，没有进行阈值搜索或形成确认性因果检验。未来合法点数只是支持长度代理，不等于真正 EOL 或最大外推距离；工况没有新增可识别观测，不能据 dataset 差异断言温度、倍率或化学机理造成受损。原 128-query 网格短段信息维度有限的结构风险仍在，但不能由此事后重定义成功条件。

## 7. 相对强 SOH-only、FE 和完整 BMF 是否仍有价值？

{table(d['strong_references'],['variant','domain_macro_MAPE','gain_of_P_FULL_pp','domains_P_FULL_better','role'])}

P_FULL 没有在这轮四域均值上超过这些强参考；不能因对 B0 较好便宣布新论文模型成功。SOH-only MLP 和 FE 只需 SOH，说明本轮复杂 RAW 响应适配没有展示稳定的必要性；这不等于 RAW 在所有任务无信息。Ridge 的域间差异同样保留。

FE 四配置逐 task 仅用 source-validation 选择，本脚本已从源验证每电池 CSV 重新计算确认，未按 inner 最低分挑选：

{table(d['FE_source_validation_selection'],['dataset','selected_variant','source_validation_MAPE','inner_MAPE'])}

FE-ANCHOR 是公开披露的任务适配，不是原论文完整 benchmark 重现。历史 N44 M0 是完整原生 BatteryMFormer，但 optimizer、dense loss 和辅助监督与本轮不同，只作描述性强参考，不能据此作模块因果归因。六个历史 Baseline 没有在本轮全部按新预算重训。

## 8. 实际成本是否包含全部三次前缀 forward？

**包含。** P_FULL 的全部 [SCREEN_INFERENCE_COST.csv](SCREEN_INFERENCE_COST.csv) 行均记录 prefix_forward_calls=3；训练成本也保留同样的 100/50/75 顺序。新增 7,653 参数不是整体推理成本。

实际完成的 P_FULL 匹配路径成本（FP32、warmup=3、repeat=10；只代表本机测量条件）：

{table(d['P_FULL_matched_inference_cost'],['dataset','batch_size','prefix_forward_calls','latency_ms','batteries_per_second'])}

原表中 B0/B1/C_POOL 也执行匹配的三回合路径，不能拿这张表掩盖部署时它们只需 K100 的事实。必要部署路径与匹配路径的区别见 [资源口径附件](INFERENCE_COST_SCOPE.md)。额外“必要部署一次编码 vs 匹配三次编码”的测量被 Windows WDDM 进程守卫阻止，**必要部署延迟没有测得，不能宣称完成 64 行测量**；失败回执保留。这里只使用正式 Runner 实际完成的匹配路径成本，不虚构部署加速比；P_FULL 确实还需要额外两个支持 prefix 编码。

## 9. 是否存在训练内与未知域响应分布差异？

**有明显的描述性差异，程度随 held-out 域变化。** 下表为每电池 response RMS 的角色内均值，单位 encoded SOH，使用各角色自身所有电池；source-train/validation 的 dataset 组成与 inner 不同，不能把均值差异直接解释为因果性噪声或纯泛化误差。

{table(changes,['dataset','train_RMS','source_val_RMS','inner_RMS','inner_train_ratio'])}

中位数与 90% 分位数见 [N46_RESPONSE_SHIFT_REVIEW.csv](N46_RESPONSE_SHIFT_REVIEW.csv)。它们提示响应适配面临分布迁移，不能从该事后观察直接选择新正则或宣称已找到下一模块。

## 10. 当前证据支持什么？

**支持的事实：** 工程接口/精度合同已落实、零启动与分离优化路径可复核；前缀辅助训练在本轮对部分域有明显影响；函数修正总体很小，且对当前强参考没有形成稳定必要性。

**不支持的 Claim：** 锚点 GLS 有独立实用收益、正确响应时间对应是必要机制、各向异性解析 Gram 优于同参数控制、N46 已形成跨种子/全 LODO 的新 SOTA 或 CCF B/A 算法创新。原理来源及限制见 [文献复核](N46_LITERATURE_VERIFICATION.md)：FE/ALPaCA 的函数空间与在线线性推断、LANP 的个体化电池预测均为明确先例。

**科研决定：STOP。** 不改名推广 P_ISO，不调 β/ridge/cutoff 补救，不自动扩展六域三种子/outer。保留全部负结果，向用户交付后再讨论后续研究。

## 优势、局限与置信度

**优势：** 相同信息、主干、参数控制与跨版本哈希证据能把 B0 的总体提升与新增适配净收益拆开；负控制直接否证了强机制叙事。

**局限：** 只有四个有历史开发暴露的内部域和一个 seed；小差值不能说明跨 seed 稳定性；响应统计与受损关联是事后描述，非机制因果。没有电化学辨识或未经验证的概率后验结论。

**置信度：高（工件计数、配对数值、冻结 gate 的停止决定）；对未知域、其他 seed 或全部函数适配方法的普适结论不作保证。**

## 拓展思考

这轮最有信息量的是“额外前缀任务改变主干，但解析修正及其特异性几乎不增加价值”的区分；不能把这两件事合并为适配机制成功。

## 你可能想知道

不同 selected epoch 原本可能混入模型选择差异；本轮 P_FULL selected-base 与 B1 的逐电池预测指标恰好完全相同，增强了净修正很小的判断，但仍不能替代多种子证据。
'''
    (REPORT/'N46_FINDINGS_AND_DECISION.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    main()
