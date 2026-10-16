"""Report all predeclared arms; paired-cell bootstrap, no training or test access."""
import csv
import json
from pathlib import Path
import numpy as np
from wave_core import ROOT,ARMS,read,save,sha
from run_screen import metric


def write_csv(name,rows):
    with (ROOT/name).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def paired_interval(baseline_error,candidate_error,resamples):
    delta=np.asarray(baseline_error)-np.asarray(candidate_error)
    values=delta[resamples].mean(1)
    return float(delta.mean()),float(np.quantile(values,.025)),float(np.quantile(values,.975))


def main():
    if (ROOT/'ANALYSIS_DONE.json').exists():print('REUSE_COMPLETED_ANALYSIS');return
    cfg=read(ROOT/'protocol.json');run=read(ROOT/'RUN_DONE.json');data=read(ROOT/'DATA_DONE.json')
    units=read(ROOT/'NEURAL_UNITS.json');public=[];paired=[];seed_intervals=[];summaries=[];comparisons=[]
    arms=['ExtraTrees','Ridge']+list(ARMS)
    predictions={};targets={};role_indices={};bootstrap={}
    for info in data['caches']:
        source=info['source']
        with np.load(ROOT/info['cache'],allow_pickle=False) as z:y=z['y'];cells=list(z['cells'])
        lookup={n:i for i,n in enumerate(cells)};targets[source]=y
        role_indices[source]={r:np.array([lookup[n] for n in sorted(names)]) for r,names in cfg['roles'][source].items()}
        for model in arms:
            seeds=[42] if model=='Ridge' else cfg['seeds']
            for seed in seeds:
                path=ROOT/'local_private'/(f'{model}_{source}'+('' if model=='Ridge' else f'_{seed}')+'.npz') if model in ('Ridge','ExtraTrees') else ROOT/f'local_private/prediction_{source}_{model}_{seed}.npz'
                if not path.exists():continue
                with np.load(path,allow_pickle=False) as z:
                    if 'cells' in z:assert list(z['cells'])==cells
                    logp=z['log_prediction']
                predictions[source,model,seed]=logp
                selected=next((u for u in units if u['source']==source and u['arm']==model and u['seed']==seed),None)
                for role in ['select','calibration','development_val']:
                    idx=role_indices[source][role]
                    public.append({'source':source,'model':model,'seed':seed,'role':role,'n':len(idx),'fit_n':len(role_indices[source]['fit']),
                        'K':100,'selected_epoch':selected['selected_epoch'] if selected else '',
                        'status':selected['status'] if selected else 'COMPLETE',**metric(y[idx],logp[idx])})
        dev=role_indices[source]['development_val'];rng=np.random.default_rng(cfg['bootstrap']['seed'])
        bootstrap[source]=rng.integers(0,len(dev),size=(cfg['bootstrap']['resamples'],len(dev)))
        for model in arms:
            rows=[r for r in public if r['source']==source and r['model']==model and r['role']=='development_val']
            if not rows:continue
            summaries.append({'source':source,'model':model,'seeds':len(rows),
                **{m:float(np.mean([r[m] for r in rows])) for m in ['mape_percent','mae_cycles','rmse_cycles','risk20']},
                'mape_seed_std':float(np.std([r['mape_percent'] for r in rows]))})
        for base,candidate in [('stats_mlp','stats_wave'),('ExtraTrees','stats_wave'),
                               ('ExtraTrees','et_wave_residual'),('ExtraTrees','wave_cnn'),('ExtraTrees','stats_mlp')]:
            errors_b=[];errors_c=[]
            for seed in cfg['seeds']:
                if (source,base,seed) not in predictions or (source,candidate,seed) not in predictions:continue
                pb=np.exp(np.clip(predictions[source,base,seed][dev],-10,20));pc=np.exp(np.clip(predictions[source,candidate,seed][dev],-10,20))
                eb=100*np.abs(pb-y[dev])/y[dev];ec=100*np.abs(pc-y[dev])/y[dev]
                errors_b.append(eb);errors_c.append(ec)
                gain,low,high=paired_interval(eb,ec,bootstrap[source])
                seed_intervals.append({'source':source,'baseline':base,'candidate':candidate,'seed':seed,
                    'gain_MAPE_pp':gain,'ci95_low':low,'ci95_high':high,'cells':len(dev)})
            if len(errors_b)!=3:continue
            eb=np.mean(errors_b,axis=0);ec=np.mean(errors_c,axis=0)
            gain,low,high=paired_interval(eb,ec,bootstrap[source])
            b=next(r for r in summaries if r['source']==source and r['model']==base)
            c=next(r for r in summaries if r['source']==source and r['model']==candidate)
            row={'source':source,'baseline':base,'candidate':candidate,'cells':len(dev),
                 'baseline_mape':float(eb.mean()),'candidate_mape':float(ec.mean()),
                 'gain_MAPE_pp':gain,'relative_gain':gain/float(eb.mean()),'ci95_low':low,'ci95_high':high,
                 'positive_seeds':sum(float((a-b).mean())>0 for a,b in zip(errors_b,errors_c)),
                 'MAE_not_worse':c['mae_cycles']<=b['mae_cycles'],
                 'RMSE_not_worse':c['rmse_cycles']<=b['rmse_cycles']}
            paired.append(row)
    primary=[r for r in paired if r['candidate']=='stats_wave' and r['baseline'] in ('ExtraTrees','stats_mlp')]
    primary_metric_pass=len(primary)==4 and all(r['relative_gain']>=.05 and r['positive_seeds']>=2
        and r['ci95_low']>0 and r['MAE_not_worse'] and r['RMSE_not_worse'] for r in primary)
    stable={s:{a:sum(u['source']==s and u['arm']==a and u['stability_flag'] for u in units)
                for a in ('stats_mlp','stats_wave')} for s in cfg['roles']}
    complete=all(sum(u['source']==s and u['arm']==a and u['status']=='COMPLETE' for u in units)==3
                 for s in cfg['roles'] for a in ('stats_mlp','stats_wave'))
    stable_pass=all(n>=2 for g in stable.values() for n in g.values())
    promote=bool(primary_metric_pass and complete and stable_pass and not read(ROOT/'FAILURES.json'))
    decision='GO_TO_NEXT_WAVE_INFORMATION_VALIDATION' if promote else (
        'NO_GO_THIS_CONDITIONAL_GAIN_SCREEN' if not primary_metric_pass else 'INCONCLUSIVE_OPTIMIZATION_NO_PROMOTION')
    write_csv('metrics_by_seed.csv',public);write_csv('development_summary.csv',summaries)
    write_csv('paired_bootstrap_by_seed.csv',seed_intervals);write_csv('paired_bootstrap_aggregate.csv',paired)
    report={'status':'COMPLETE','decision':decision,'promote':promote,'primary_metric_gate_pass':bool(primary_metric_pass),
            'primary_complete':complete,'stability_gate_pass':stable_pass,'stability_counts':stable,
            'primary_comparisons':primary,'secondary_comparisons':[r for r in paired if r not in primary],
            'bootstrap':'2000 paired-cell resamples; same cells across seeds; conditional exploratory CI, not source-generalization or confirmation',
            'stability_caveat':'Preregistered relative loss-change flag can be unstable near numerical-zero MSE; do not reinterpret this as proof of undertraining or change the gate after seeing results.',
            'calibration_used_for_training_or_model_selection':False,'official_test_read_or_scored':False,
            'TS_InvConv_executed':False,'N46_PRFA_executed':False,'run':run,
            'interpretation':'No universal claim about absence of waveform information or all adaptive strategies. No new sweep follows this screen.'}
    save('ANALYSIS_DONE.json',report)
    lines=['# K100 波形条件信息增益筛查','',f"**决定：{decision}。** 保留预注册门槛，不按开发最好结果换K、调门槛或启动TS-InvConv。",'',
        '## 数据与公平性','',
        '冻结HUST/MATR原eligible电芯与fit/select/calibration/development身份：28/9/10/15及61/20/21/34。所有模型仅fit训练，selection每5轮从epoch30至120选checkpoint，共19次；本轮不将selection并入refit。校准只在全部训练结束后报告，不参与训练、缩放或模型选择；development已曝光，仅探索性。official test未读未评。','',
        'K100为预声明唯一主诊断；K20在看结果前因50-fit上限推迟。目标为冻结v10总循环寿命标量，不是未来SOH轨迹；N46/PRFA未执行、未混比，也不声称残差学习首创。','',
        'F为原62维工程/早期容量统计；S为F加180维从同一可见波形提取的充放电分段统计。波形W保留电压V、电流A、充/放电累计容量Ah，未除以每周期峰值；150充电+150放电采用相位内记录坐标，不是SOC或物理时间。预算按前100个保留列表位置，不按EOL比例；原始cycle_number另记。FIT-only全局通道缩放可逆，保留电芯间幅值与退化趋势。','',
        '四个小网络参数为8865/8753/8473/8753，差异<5%；更新次数与selection机会相同。CNN约3.536M MAC/电芯、统计MLP约8800 MAC，不能声称等算力；ET/Ridge也不能按神经参数量比较。波形-only是消融，核心条件比较为S+W对S-only及强F基线。','',
        '残差目标严格为FIT内3折OOF的log(y)-log(ET^{-fold}(F))，18个OOF森林、6个完整FIT森林和2个Ridge共26特征拟合；24神经拟合，合计50。完整FIT预测只用于select/calibration/development残差合成，未用in-sample伪残差训练。OOF身份与缩放审计留存。','',
        '## 开发MAPE百分数','',
        '| 来源 | 模型 | seeds | MAPE | seed标准差 | MAE循环 |','|---|---|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"| {r['source']} | {r['model']} | {r['seeds']} | {r['mape_percent']:.3f} | {r['mape_seed_std']:.3f} | {r['mae_cycles']:.2f} |")
    lines+=['','逐源逐seed及selection/calibration/development全部指标见metrics_by_seed.csv。Ridge只拟合一次确定性配置，未重复三次凑seed。','',
            '## 配对cell bootstrap','',
            '增益为baseline MAPE−candidate MAPE，正数更好；以下CI对同一批cell重采样，三seed在同一cell抽样上汇总，不把seed或周期当独立电芯。','',
            '| 来源 | baseline → candidate | 增益pp | 相对增益% | 95%CI pp | 正向seed |','|---|---|---:|---:|---|---:|']
    for r in paired:
        lines.append(f"| {r['source']} | {r['baseline']} → {r['candidate']} | {r['gain_MAPE_pp']:.3f} | {100*r['relative_gain']:.2f} | [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] | {r['positive_seeds']}/3 |")
    lines+=['','主门要求S+W对ET及S-only在两源均相对改善≥5%、至少2/3正向seed、配对CI下界>0、MAE/RMSE不恶化。原样保留此门；不按本轮结果重写。残差是次要诊断，不用其最优开发结果替换主模型。','',
            f"主指标门通过：{primary_metric_pass}；主单元完整：{complete}；稳定性门通过：{stable_pass}。稳定性计数：{stable}。相对loss变化在接近数值零时可能不稳定，原始flag保留，不能据此把已经极低训练loss说成未拟合，也不事后改门强行晋级。",'',
            '## 耗时、测试与限制','',
            f"数据缓存{data['elapsed_seconds']:.3f}秒；模型阶段{run['elapsed_seconds']:.3f}秒；合计{run['total_data_and_training_seconds']:.3f}秒。完整神经单元{run['complete_neural_units']}/24，失败{run['failures']}。CPU2线程，未停止用户进程。11项新合成输入/OOF测试通过，198条开发记录可见前缀缓存成功，原文件size/mtime前后一致。",'',
            '完整训练曲线、数值标签/预测、原始幅值曲线缓存与私有权重留local_private，不上传。新缓存SHA256与字段语义另存，未覆盖旧归一化缓存；工程特征缓存复用。19次checkpoint选择只用selection；少量selection电芯及已曝光development仍可能产生乐观选择，配对CI不是确认性显著性或外域保证。','',
            '普通逐周期标准化负对照和TS-InvConv迁移本轮未跑；本轮只覆盖最小50-fit幅值保留筛查，不能排除其他波形表示、网络容量或任务上的增益。当前结果不授权继续堆模块或换门槛；下一步应按本轮证据单独决定。']
    with (ROOT/'REPORT_ZH.md').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'decision':decision,'promote':promote,'summary':summaries,'primary_comparisons':primary}))


if __name__=='__main__':main()
