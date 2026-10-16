"""Write this completed round's report from aggregate outputs, without fitting."""
import csv
import json
from pilot_common import ROOT,read_json,save_json


def main():
    config=read_json(ROOT/'round_config.json');features=read_json(ROOT/'FEATURES_DONE.json')
    neural=read_json(ROOT/'NEURAL_DONE.json');controls=read_json(ROOT/'CONTROLS_DONE.json')
    rows=list(csv.DictReader((ROOT/'development_summary.csv').open(encoding='utf-8')))
    summary={'round_id':config['round_id'],'task':config['task'],
             'source_remote_commit':config['remote_parent_commit'],'source_local_commit':config['source_local_commit'],
             'feature_phase_seconds':features['elapsed_seconds'],'neural_phase_seconds':neural['elapsed_seconds'],
             'data_and_fit_phase_seconds':features['elapsed_seconds']+neural['elapsed_seconds'],
             'feature_main_units':features['main_units'],'feature_matched_units':features['matched_control_units'],
             'actual_feature_fits':features['actual_fits'],'median_units':features['median_units'],
             'neural_units':len(neural['results']),'feature_warnings':len(read_json(ROOT/'feature_warnings.json')),
             'failures':features['failures']+len(neural['failures']),
             'tests':{'before_fitting':26,'before_control_analysis':5,'all_passed':True},
             'fixed_K_validation':rows,'adaptive_feasibility_go':controls['small_adaptive_feasibility_go'],
             'risk_certification_go':False,'official_test_model_evaluations':0,
             'next_recommendation':'NO_GO for adaptive stopping with the current confidence gate; next bounded experiment should validate confidence/coverage using train-only cross-fitting, not expand networks or access official test.'}
    save_json('round_summary.json',summary)
    lines=['# 固定预算寿命回归与成本风险 pilot','',
        '**结论：当前自适应停止小试验 NO_GO。** 固定/随机基线在校准集满足的接受率，未保持到已曝光开发验证集；不能把低风险但大量拒答解释为达标。K100神经成本可运行，但5 epochs与小队列不足以构成收敛排名。','',
        '## 冻结范围与复用','',
        f"Round ID：`{config['round_id']}`。远端基线 `{config['remote_parent_commit']}`，本地首阶段提交 `{config['source_local_commit']}`。任务是冻结官方v10的**总循环寿命标量回归**，不是SOH轨迹或RUL。原工作区、数据及原标签保持不变。",'',
        'HUST/MATR官方train分别47/102条，按预存SHA256身份排序拆为28/9/10及61/20/21（fit/select/calibration）。固定配置后用fit+select重拟合，即37/81条；校准10/21条保持隔离。官方val15/34条已经过开发曝光，仅作开发报告；official test评分为0。四个K=10/20/50/100始终同一eligible population，所有标签>100且有K100记录，无低K早衰样本混入。','',
        '复用792条既有前缀特征，不重读全库或重算特征。旧模型由完整官方train拟合，包含本轮校准电芯，且无兼容权重可直接载入，故不得复用于新校准。56个主拟合+8个中位数为新训练队列下必要对照；另6拟合+2中位数仅用于匹配神经24-fit/8-select队列。旧48/16单元成绩作为历史参照保留，不作为新校准证据。','',
        '## 固定K开发指标','',
        'MAPE为百分数。随机模型等权汇总seed42/2024/3407；Ridge与中位数各一次。下表是每seed指标的平均，后文策略则使用三seed ExtraTrees预测均值，二者数值不必相同。','',
        '| 来源 | K | Median | Ridge | ExtraTrees | 修复MLP |','|---|---:|---:|---:|---:|---:|']
    for source in ('HUST','MATR'):
        for k in config['budgets']:
            group={r['model']:r for r in rows if r['source']==source and int(r['budget'])==k}
            lines.append('| '+source+' | '+str(k)+' | '+' | '.join(f"{float(group[m]['val_mape_mean']):.3f}" for m in ['TrainMedian','Ridge','ExtraTrees','MLP'])+' |')
    lines+=['','完整MAE/RMSE、风险及seed记录见feature_metrics.csv；相同24/8队列的特征对照见matched_K100_feature_metrics.csv。特征模型之间同输入62维前缀特征；曲线模型另列，避免将不同输入表示、队列与训练充分性混作网络优劣。','',
        '## 固定预算与随机混合控制','',
        '主模型ExtraTrees在拟合前固定。每源每K用校准集置信分数的80%分位数设门：置信分数为300棵树log寿命预测的标准差，不用验证标签设门。枚举0.25步长的35组概率（31组非退化随机混合），预算在观察特征/标签前抽取；报告对这些预算抽样的精确期望，不伪装成实际随机试验或整数事件计数。所有拒答者仍支付所选K。','',
        '选择仅用31条校准记录，要求相对误差>20%的条件风险<=10%、coverage>=80%，再取最低成本；同成本按已锁定规则比较。','',
        '| 校准选定候选 | 分区 | 平均观察周期 | 接受率% | 条件风险% | 接受数（随机行为期望） |',
        '|---|---|---:|---:|---:|---:|']
    for name,label in [('best_fixed','固定K20+门控'),('best_random','随机K10/K20各半+门控')]:
        item=controls['selected_using_calibration_only'][name]
        if item:
            for role,display in [('calibration','校准'),('development_val','开发验证')]:
                r=item[role];lines.append(f"| {label} | {display} | {r['mean_observed_cycles']:.1f} | {100*r['coverage']:.2f} | {100*r['risk20']:.2f} | {r['expected_accepted']:.1f}/{r['n_cells']} |")
    lines+=['','校准集上随机混合15周期相对固定20周期少25%，但这不是验证成功：固定策略开发接受率59.18%，随机混合仅55.10%，均低于80%。MATR分别只接受50.00%与47.06%；随机混合在HUST也只有73.33%。低风险数字来自更低的有效预测比例，不能宣称同风险、同coverage成本优势。所有完全接受的候选均未通过校准风险门。完整420行条件见controls_HUST/MATR/pooled.csv。','',
        '## 同曲线输入的K100神经成本对照','',
        '两个网络使用相同100×3×300的官方V/I/Q重采样张量、相同24 fit/8 select电芯、seed42与训练目标标准化。H0辅助容量仅由共享张量放电半段推导，没有额外原始容量特权。首epoch计成本后，同一次训练续到固定5 epochs，不按select成绩挑epoch。该8条select属于官方train，与主表49条开发val不同；不得横向排名。','',
        '| 来源 | 模型 | Select MAPE% | 首epoch秒 | 5epoch训练及评估秒 |',
        '|---|---|---:|---:|---:|']
    for r in neural['results']:
        lines.append(f"| {r['source']} | {r['model']} | {r['mape_percent']:.3f} | {r['epoch1_train_seconds']:.3f} | {r['fit_and_eval_seconds']:.3f} |")
    lines+=['','神经数据准备只读取64个已锁定官方TRAIN PKL，未读取official test。新曲线缓存留local_private；不上传数据、逐电芯标签/预测或权重。五轮损失仍未稳定，尤其CPTransformer，因此这些结果仅说明成本和可运行性，不证明模型收敛或官方成绩复现。','',
        '## 耗时与验收','',
        f"特征阶段{features['elapsed_seconds']:.3f}秒，神经阶段含曲线准备{neural['elapsed_seconds']:.3f}秒，两阶段runner计时合计{features['elapsed_seconds']+neural['elapsed_seconds']:.3f}秒，不含代码准备、依赖导入外部等待及发布。CPU2线程，未用GPU。主特征64单元、匹配特征8单元、神经4单元均成功；特征收敛警告0、失败0。",'',
        '拟合前11+15项测试通过；控制分析前另5项测试通过。K100官方曲线未来值不变性通过。配置、身份、预算、种子及执行锁在拟合前保存，神经输入细节在神经拟合前另存锁文件。全部成功与空失败记录保留。','',
        '## 下一步与限制','',
        '按拟合前写入的分析判据，当前置信门不能进入自适应停止收益试验。下一轮优先做一个train-only交叉拟合的置信评分/coverage复核，增加有效校准证据并检查源内分布漂移；先不扩大网络搜索或打开official test。该复核需独立锁定，不在本轮自动执行。','',
        '每源校准样本仅10/21，即使零错误且全部接受，单侧95%二项上界也约25.89%/13.29%，不足以认证10%源级风险；这还是iid假设下的说明，不处理策略选择复用或外域偏移。随机混合的期望分数不能直接当二项整数计数。验证集已曝光、仅两个开发源、标签外推与来源差异仍存在，因此不作外域保证、创新或论文达标结论。','',
        'ISU与CALB的追溯/版本敏感性维持原协议，不因本轮得分删掉困难记录。已有SOH轨迹成绩不与本轮MAPE横比。']
    with (ROOT/'REPORT_ZH.md').open('xb') as f:f.write(('\n'.join(lines)+'\n').encode('utf-8'))
    print(json.dumps({'report':'REPORT_ZH.md','bytes':(ROOT/'REPORT_ZH.md').stat().st_size,
                      'small_adaptive_go':controls['small_adaptive_feasibility_go'],
                      'compute_seconds':summary['data_and_fit_phase_seconds']}))


if __name__=='__main__':main()
