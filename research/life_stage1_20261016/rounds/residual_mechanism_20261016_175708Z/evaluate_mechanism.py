"""One frozen, exploratory mechanism evaluation after all model selection."""
from datetime import datetime,timezone
import csv
import json
import time
import numpy as np
from mechanism_core import ROOT,PREVIOUS,ARMS,read,save,sha,metric,assemble_oof

def csv_save(name,rows):
    with (ROOT/name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prior_prediction(source,model,seed):
    if model=='Ridge':name=f'Ridge_{source}.npz'
    elif model=='ExtraTrees':name=f'ExtraTrees_{source}_{seed}.npz'
    else:name=f'prediction_{source}_stats_mlp_{seed}.npz'
    with np.load(PREVIOUS/'local_private'/name,allow_pickle=False) as z:return z['log_prediction']

def main():
    t=time.monotonic();cfg=read(ROOT/'protocol.json');run=read(ROOT/'RUN_DONE.json');units=read(ROOT/'NEURAL_UNITS.json')
    lock=read(ROOT/'EXECUTION_LOCK.json')
    amendment=read(ROOT/'IMPLEMENTATION_AMENDMENT.json') if (ROOT/'IMPLEMENTATION_AMENDMENT.json').exists() else {'hashes':{}}
    for name,h in lock['hashes'].items():assert sha(ROOT/name)==amendment['hashes'].get(name,h),name
    if (ROOT/'ANALYSIS_DONE.json').exists():raise RuntimeError('Already evaluated; one-shot result')
    if run['status']!='COMPLETE':
        save('ANALYSIS_DONE.json',{'decision':'INCONCLUSIVE_NO_GO_STOP_SCALAR_WAVE','reason':'incomplete execution; no rescue fits','run':run})
        with (ROOT/'REPORT_ZH.md').open('x',encoding='utf-8') as f:f.write('# 残差机制判别\n\nINCONCLUSIVE_NO_GO_STOP_SCALAR_WAVE；运行未完整，保留失败，不追加拟合。详见RUN_DONE.json与FAILURES.json。\n')
        return
    baseline_lock=read(ROOT/'BASELINE_SELECTION_LOCK.json');assert baseline_lock['B_C_fits_started']==0 and not baseline_lock['dev_or_calibration_metrics_used']
    metrics=[];summary=[];paired=[];by_seed=[];seeds=cfg['seeds'];models=['Ridge','ExtraTrees','previous_stats_mlp']+list(ARMS)
    matched=True
    for source in ('HUST','MATR'):
        with np.load(PREVIOUS/f'local_private/physical_{source}_K100.npz',allow_pickle=False) as z:y=z['y'];cells=list(z['cells'])
        lookup={n:i for i,n in enumerate(cells)};indices={r:np.array([lookup[n] for n in sorted(names)]) for r,names in cfg['roles'][source].items()}
        preds={};residuals={}
        for model in models:
            for seed in ([42] if model=='Ridge' else seeds):
                if model in ARMS:
                    with np.load(ROOT/f'local_private/prediction_{source}_{model}_{seed}.npz',allow_pickle=False) as z:
                        assert list(z['cells'])==cells;preds[(model,seed)]=z['log_prediction'];residuals[(model,seed)]=z['residual_prediction']
                else:preds[(model,seed)]=prior_prediction(source,model,seed)
                u=next((r for r in units if r['source']==source and r['arm']==model and r['seed']==seed),None)
                for role in ('select','calibration','development_val'):
                    ix=indices[role];m=metric(y[ix],preds[(model,seed)][ix])
                    metrics.append({'source':source,'model':model,'seed':seed,'role':role,'n':len(ix),'selected_epoch':u['selected_epoch'] if u else '',**m})
                if model in ARMS:
                    train_cells=[cells[i] for i in indices['fit']];fd=read(PREVIOUS/f'OOF_FOLDS_{source}.json');pp=[]
                    for j in range(3):
                        with np.load(PREVIOUS/f'local_private/OOF_{source}_{seed}_{j}.npz',allow_pickle=False) as z:pp.append(z['log_prediction'])
                    oof=assemble_oof(train_cells,fd,pp);fitpred=oof+residuals[(model,seed)][indices['fit']]
                    metrics.append({'source':source,'model':model,'seed':seed,'role':'fit_OOF_base','n':len(indices['fit']),'selected_epoch':u['selected_epoch'],**metric(y[indices['fit']],fitpred)})
            rows=[r for r in metrics if r['source']==source and r['model']==model and r['role']=='development_val']
            summary.append({'source':source,'model':model,'seed_count':len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in ('mape_percent','mae_cycles','rmse_cycles','risk20')},'seed_MAPE_sd':float(np.std([r['mape_percent'] for r in rows],ddof=1)) if len(rows)>1 else 0.})
        for seed in seeds:
            rows=[r for r in units if r['source']==source and r['seed']==seed]
            matched &= len({r['updates'] for r in rows})==1 and len({r['train_order_sha256'] for r in rows})==1
        ix=indices['development_val'];yy=y[ix]
        rng=np.random.default_rng(cfg['bootstrap']['seed']);boot=rng.integers(0,len(ix),size=(cfg['bootstrap']['resamples'],len(ix)))
        comparisons=[('B_vs_A',ARMS[0]),('B_vs_C',ARMS[2]),('B_vs_selection_locked_nonwave',baseline_lock['selected'][source])]
        for name,baseline in comparisons:
            delta=[];bm=[];cm=[]
            for seed in seeds:
                bs=42 if baseline=='Ridge' else seed
                pb=np.exp(np.clip(preds[(baseline,bs)][ix],-10,20));pc=np.exp(np.clip(preds[(ARMS[1],seed)][ix],-10,20))
                eb=100*np.abs(pb-yy)/yy;ec=100*np.abs(pc-yy)/yy;d=eb-ec;delta.append(d)
                dist=d[boot].mean(1);mb=metric(yy,np.log(pb));mc=metric(yy,np.log(pc));bm.append(mb);cm.append(mc)
                by_seed.append({'source':source,'comparison':name,'baseline':baseline,'candidate':ARMS[1],'seed':seed,
                                'baseline_MAPE':mb['mape_percent'],'candidate_MAPE':mc['mape_percent'],'gain_MAPE_pp':float(d.mean()),
                                'relative_gain':float(d.mean()/eb.mean()),'ci95_low':float(np.quantile(dist,.025)),'ci95_high':float(np.quantile(dist,.975)),
                                'CI_scope':'exploratory per-seed, unadjusted'})
            d=np.mean(delta,axis=0);dist=d[boot].mean(1);tail=.05/(2*cfg['bootstrap']['family_size'])
            base=float(np.mean([m['mape_percent'] for m in bm]));cand=float(np.mean([m['mape_percent'] for m in cm]));gain=float(d.mean());rel=gain/base
            pos=sum(float(x.mean())>0 for x in delta);mae_ok=np.mean([m['mae_cycles'] for m in cm])<=np.mean([m['mae_cycles'] for m in bm]);rmse_ok=np.mean([m['rmse_cycles'] for m in cm])<=np.mean([m['rmse_cycles'] for m in bm])
            lo=float(np.quantile(dist,tail));hi=float(np.quantile(dist,1-tail))
            paired.append({'source':source,'comparison':name,'baseline':baseline,'candidate':ARMS[1],
                           'baseline_MAPE':base,'candidate_MAPE':cand,'gain_MAPE_pp':gain,'relative_gain':rel,
                           'ci95_low':float(np.quantile(dist,.025)),'ci95_high':float(np.quantile(dist,.975)),
                           'family95_low':lo,'family95_high':hi,'positive_seeds':pos,'MAE_not_worse':bool(mae_ok),'RMSE_not_worse':bool(rmse_ok),
                           'pass':bool(rel>=.05 and pos>=2 and lo>0 and mae_ok and rmse_ok)})
    complete=len(units)==18 and all(r['status']=='COMPLETE' and r['epochs']==120 and r['selection_checks']==19 for r in units)
    gate=bool(complete and matched and all(r['pass'] for r in paired))
    decision='ELIGIBLE_FOR_NEW_LOCKED_CONFIRMATION_ONLY' if gate else 'INCONCLUSIVE_NO_GO_STOP_SCALAR_WAVE'
    csv_save('metrics_by_seed.csv',metrics);csv_save('development_summary.csv',summary);csv_save('paired_bootstrap_by_seed.csv',by_seed);csv_save('paired_bootstrap_aggregate.csv',paired)
    analysis_seconds=time.monotonic()-t
    resource=read(ROOT/'RESOURCE_PREFLIGHT.json');prep=(datetime.fromisoformat(run['started_utc'])-datetime.fromisoformat(resource['observed_utc'].replace('Z','+00:00'))).total_seconds()
    total=run['elapsed_seconds']+analysis_seconds+read(ROOT/'TESTS_DONE.json')['seconds']
    result={'decision':decision,'promote_to_confirmation_only':gate,'stop_current_scalar_wave_route':not gate,
            'predeclared_6_comparisons':paired,'complete_18_units':complete,'matched_updates_and_order':bool(matched),
            'baseline_selection':baseline_lock['selected'],'bootstrap_family_size':6,'intervals_exploratory':True,
            'run_seconds':run['elapsed_seconds'],'analysis_seconds':analysis_seconds,'tests_seconds':read(ROOT/'TESTS_DONE.json')['seconds'],
            'actual_compute_seconds':total,'compute_cap_seconds':900,'programming_and_preparation_wall_seconds':prep,
            'publication_wall_seconds':'recorded separately in publication/REMOTE_VERIFIED.json after upload',
            'new_feature_fits':0,'new_neural_fits':18,'new_cache_extractions':0,'official_test_read_or_scores':0,
            'no_rescue_or_architecture_expansion':True}
    assert total<900
    save('ANALYSIS_DONE.json',result)
    lines=['# 一次性残差机制判别：S、S+真实W、S+置换W','',f'**判定：{decision}。** '+('仅获新锁定确认验证资格，不是论文证据。' if gate else '停止当前scalar-wave路线；不增加seed、改K、换置换或叠加架构抢救。'),'',
           '## 冻结设计与数据边界','',
           '沿用上一轮K100、v10总寿命标签、HUST 28/9/10/15与MATR 61/20/21/34的fit/select/calibration/development划分，3 seed为42/2024/3407。只读复用物理幅值缓存、FIT-only缩放、6个全FIT ET及18个FIT-cell OOF森林预测；新增18个神经拟合、0森林拟合、0原始曲线提取。旧直接loglife目标的S/S+W模型以及W-only残差模型均不等价于本轮，故不冒称复用。',
           'A为S242统计量残差MLP，B为S242+同电芯真实W残差，C与B架构相同但W按源及split内固定无自身配对置换，S仍为本电芯。映射只用身份、不用标签；同一映射用于三个优化seed。无跨源或跨split借用，原始无约束置换的自身配对风险及拒绝次数见PERMUTATION_AUDIT.json。本轮不是重复随机置换显著性检验，C也不是可部署预测器。',
           '全部残差目标严格为FIT内log(y)-log(ET_OOF)；只在selection/calibration/development合成时使用全FIT ET。所有fold身份、输入哈希及不含in-sample伪残差的证据见REUSE_AND_TARGET_AUDIT.json。fit误差诊断也用OOF基值合成。',
           'A先完成6次拟合，之后仅按selection平均MAPE在Ridge、ET、旧S-only直接预测MLP和A残差之间锁定最强非波形基线，再启动B/C。calibration未用于训练、缩放、checkpoint或基线选择；officialtest未读未评分。development已曝光，本轮结论仅探索性。','',
           '## selection锁定的非波形基线','', '| 来源 | 最强非波形基线（限定候选池） | selection平均MAPE % |','|---|---|---:|']
    for source in ('HUST','MATR'):
        r=baseline_lock['rankings'][source][0];lines.append(f"| {source} | {r['model']} | {r['mean_selection_MAPE']:.3f} |")
    lines += ['', '完整排名及锁定时间见BASELINE_SELECTION_LOCK.json，不按development选择模型。','', '## development三seed MAPE（%）','', '| 来源 | 模型 | seed42 | seed2024 | seed3407 | 平均 |','|---|---|---:|---:|---:|---:|']
    for s in ('HUST','MATR'):
        for model in models:
            vals=[next(r['mape_percent'] for r in metrics if r['source']==s and r['model']==model and r['role']=='development_val' and r['seed']==(42 if model=='Ridge' else seed)) for seed in seeds]
            lines.append(f"| {s} | {model} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {np.mean(vals):.3f} |")
    lines += ['', 'Ridge是同一个确定性拟合，表中为便于配对重复列值，未重复训练。全部selection/calibration/development与fit诊断的MAE、RMSE、risk20见metrics_by_seed.csv。','',
              '## 配对cell bootstrap与一次性门','',
              '正增益=baseline MAPE−B MAPE，单位pp。同cell在所有seed上配对重采样2000次，不把seed或周期当独立样本。预先将两源×三对照计为6个比较，用Bonferroni的单项99.1667%区间形成族95%门，同时报告未调整95%区间；重复的基线比较仍保守计数。近尾bootstrap分位数分辨率有限，且开发已曝光，不能当确认性推断。','',
              '| 来源 | 比较 | 相对增益% | 增益pp | 未调整95%CI pp | 族95%门区间 pp | 正向seed | 通过 |','|---|---|---:|---:|---|---|---:|---|']
    for r in paired:lines.append(f"| {r['source']} | {r['comparison']} ({r['baseline']}) | {100*r['relative_gain']:.2f} | {r['gain_MAPE_pp']:.3f} | [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] | [{r['family95_low']:.3f}, {r['family95_high']:.3f}] | {r['positive_seeds']}/3 | {r['pass']} |")
    lines += ['', '六项均须相对改善≥5%、至少2/3seed正向、族区间下界>0、MAE/RMSE不恶化，且18单元全部120epochs/19次selection。跨零或控制可解释收益即INCONCLUSIVE/NO_GO，停止分支。此门在任何新拟合前保存。','',
              '逐seed的改善与未调整配对95%CI：','', '| 来源 | 比较 | seed | 改善pp | 95%CI pp |','|---|---|---:|---:|---|']
    for r in by_seed:lines.append(f"| {r['source']} | {r['comparison']} | {r['seed']} | {r['gain_MAPE_pp']:.3f} | [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}] |")
    lines += ['', '## 执行、算力与限制','',
              f"18单元完整={complete}，更新次数/训练顺序匹配={matched}，失败{run['failures']}。A/B/C参数量为8865/8473/8473；A约8800 MAC/电芯，B/C约3.536M，参数和selection机会匹配不代表等算力。全部实际单元耗时、训练loss和稳定性诊断保留在NEURAL_UNITS.json。训练loss相对变化仅诊断，不事后加轮或改门。",
              f"测试{read(ROOT/'TESTS_DONE.json')['passed']}项通过。模型及输入核查阶段{run['elapsed_seconds']:.3f}秒，分析{analysis_seconds:.3f}秒，含测试实际compute约{total:.3f}秒（上限900秒）。编程及准备墙钟约{prep:.1f}秒；发布耗时另存最终publication核验回执，不混入compute。",
              '资源预检为32逻辑CPU、约10%使用、10.4GiB可用内存；启动前复查为16%/12.59GiB。使用CPU1线程、BELOW_NORMAL、单任务，GPU未使用。用户run_n46.py只观察，不终止、不修改；本轮没有运行N46、InvConv、TimeDART，不改标签。第一次启动在任何拟合前因Windows优先级64位句柄绑定失败而退出；修订哈希与失败日志保留，未改协议、门槛或训练设置，也未重复任何拟合。',
              '缓存、原始/逐电池数值标签与预测、权重、详细训练曲线保持local_private。本轮不补做其他控制或新seed；若未过门，可停止当前scalar-wave路线并单独规划PCSA轨迹任务，不能把本轮负结论推广成所有波形或所有任务均无效。']
    with (ROOT/'REPORT_ZH.md').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'decision':decision,'baseline':baseline_lock['selected'],'actual_compute_seconds':total,'summary':summary,'comparisons':paired}))

if __name__=='__main__':main()
