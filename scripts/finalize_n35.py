"""Report frozen N35 observations; never select or fit a new forecaster."""
from n35_common import *
from summarize_n35_evidence import rows
from run_n35_p0 import savefig
import matplotlib.pyplot as plt


def numrows(path):
    rr=rows(path)
    for r in rr:
        for k in ['seed','inner_holdout_mape_percent','source_val_mape_percent','active_params','total_params',
                  'epochs_ran','best_epoch','wall_time_seconds','peak_vram_bytes','latency_ms_per_battery',
                  'profile_supported_flops_per_batch']:
            if k in r:r[k]=float(r[k])
    return rr


def table(headers, rr):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rr])


def run():
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif']})
    lock=json.loads(LOCKPATH.read_text());p1=numrows(OUT/'P1/all_cell_task_seed_metrics.csv')
    p2=numrows(OUT/'P2/all_cell_task_seed_metrics.csv');status=json.loads((OUT/'STATUS.json').read_text())
    assert len(p1)==128 and len(p2)==96 and status['status']=='COMPLETE'
    assert {r['status'] for r in p1}=={'COMPLETE'} and {r['status'] for r in p2}=={'COMPLETE','REUSED'}
    cells=['B0_EXACT_SADT','L5_PATCH_TEMP_ATTN','L3_PATCH_DILATED_TCN','L4_PATCH_TEMP_MLP']
    means={c:float(np.mean([r['inner_holdout_mape_percent'] for r in p2 if r['cell']==c])) for c in cells}
    lookup={(r['cell'],r['task'],r['seed']):r for r in p2};tasks=[taskname(t) for t in lock['tasks']+lock['extra_p2_tasks']]
    taskrows=[];seedrows=[]
    for t in tasks:
        for c in cells:
            vv=[lookup[c,t,s]['inner_holdout_mape_percent'] for s in [2024,42,3407]]
            base=[lookup['B0_EXACT_SADT',t,s]['inner_holdout_mape_percent'] for s in [2024,42,3407]]
            taskrows.append({'task':t,'cell':c,'seed_count':3,'mean_mape_percent':float(np.mean(vv)),
                'gain_vs_sadt_pp':float(np.mean(np.array(base)-vv)),
                'seed_std_mape_percent':float(np.std(vv,ddof=1)),'scope':'paired source-internal development'})
    for s in [2024,42,3407]:
        for c in cells:
            vv=[lookup[c,t,s]['inner_holdout_mape_percent'] for t in tasks]
            seedrows.append({'seed':s,'cell':c,'tasks':8,'mean_mape_percent':float(np.mean(vv)),
                'gain_vs_sadt_pp':float(np.mean([lookup['B0_EXACT_SADT',t,s]['inner_holdout_mape_percent']-v for t,v in zip(tasks,vv)]))})
    cwrite(OUT/'P2/TASK_AGGREGATES.csv',taskrows);cwrite(OUT/'P2/SEED_AGGREGATES.csv',seedrows)
    gates=json.loads((OUT/'P2/gate_status.json').read_text());l5=next(d for d in gates['decisions'] if d['candidate']==cells[1])
    reasons=[]
    b=l5['baseline']
    if b['mean_gain_pp']<.05:reasons.append(f"vs SADT mean {b['mean_gain_pp']:.6f} pp < 0.05")
    if b['positive_seed_means']<3:reasons.append(f"vs SADT positive seed means {b['positive_seed_means']}/3 < 3/3")
    if b['worst_gain_pp']<-.15:reasons.append(f"worst task-seed gain {b['worst_gain_pp']:.6f} pp < -0.15")
    for x in l5['controls']:
        if x['positive_seed_means']<3:reasons.append(f"vs {x['control']}: positive seed means {x['positive_seed_means']}/3")
        if x['worst_gain_pp']<-.15:reasons.append(f"vs {x['control']}: worst gain {x['worst_gain_pp']:.6f} pp")
    jwrite(OUT/'P2/CONFIRMATION_FAILURE_REASONS.json',{'candidate':cells[1],'status':'FAIL',
        'mean_mape_percent':means,'baseline_and_controls':l5,'failure_reasons':reasons,
        'important':'P1 and P2 differ in tasks AND seeds; their raw averages cannot quantify seed-only deterioration',
        'independent_inner_domains':len({t['inner_holdout'] for t in lock['tasks']+lock['extra_p2_tasks']})})
    # Support-aware horizon results, retaining zeros/NaNs rather than treating
    # unsupported bins as zero-error observations.
    horizons=[]
    for stage,records in [('P1',p1),('P2',p2)]:
        for r in records:
            mp=OUT/stage/r['cell']/r['task']/f"seed{int(r['seed'])}/inner_metrics.json"
            m=json.loads(mp.read_text())
            for key in ['tau50','tau100','tau200','tau400','window_100_150','window_100_200','window_100_300','window_100_500','window_500_5000']:
                n=int(m[key+'_valid_battery_count']);horizons.append({'stage':stage,'cell':r['cell'],'task':r['task'],
                    'seed':int(r['seed']),'horizon':key,'mape_percent':m[key+'_mape_percent'],
                    'valid_batteries':n,'valid_datasets':int(n>0),'valid_points':m.get(key+'_valid_points'),
                    'warning':'UNSUPPORTED' if not n else 'TINY_SUPPORT' if n<10 else 'development'})
    cwrite(OUT/'ALL_STAGE_HORIZON_SUPPORT.csv',horizons)
    resource=[]
    for c in cells:
        rr=[r for r in p2 if r['cell']==c]
        resource.append({'cell':c,'mean_mape_percent':means[c],'active_params':int(rr[0]['active_params']),
            'total_params':int(rr[0]['total_params']),'mean_fit_wall_seconds':float(np.mean([r['wall_time_seconds'] for r in rr])),
            'mean_latency_ms_per_battery':float(np.mean([r['latency_ms_per_battery'] for r in rr])),
            'max_peak_allocated_vram_mib':float(max(r['peak_vram_bytes'] for r in rr)/1024**2),
            'flops_scope':'torch.profiler supported ops; Conv1d/fused Transformer may be omitted; not full FLOPs',
            'global_tokens':0 if c.startswith('L') else 100,'local_patch_tokens':15 if c.startswith('L') else 0,
            'local_temporal_sequences':15 if c.startswith('L') else 0,'local_cycle_length':100 if c.startswith('L') else 0,
            'history_tokens':100,'batch_size':32})
    cwrite(OUT/'P2/RESOURCE_SUMMARY.csv',resource)
    # Post-fit figures show both positive and negative tasks and complete CIs.
    fig,ax=plt.subplots(figsize=(10,5));matrix=np.array([[next(r['gain_vs_sadt_pp'] for r in taskrows if r['cell']==c and r['task']==t) for t in tasks] for c in cells[1:]])
    lim=max(abs(matrix.min()),abs(matrix.max()));im=ax.imshow(matrix,aspect='auto',cmap='coolwarm',vmin=-lim,vmax=lim)
    ax.set_yticks(range(3),['Local Attention','Local TCN','Local temporal MLP'])
    ax.set_xticks(range(8),[t.replace('outer_','').replace('__inner_',' → ') for t in tasks],rotation=28,ha='right',fontsize=8)
    for i in range(3):
        for j in range(8):ax.text(j,i,f'{matrix[i,j]:+.3f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax,label='SADT − candidate MAPE (pp), mean over 3 seeds');savefig('p2_three_seed_task_gain')
    fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3);w=.23
    for j,c in enumerate(cells[1:]):ax.bar(x+(j-1)*w,[next(r['gain_vs_sadt_pp'] for r in seedrows if r['cell']==c and r['seed']==s) for s in [2024,42,3407]],w,label=c)
    ax.axhline(0,color='black',lw=.7);ax.axhline(.05,color='gray',ls='--',lw=.8);ax.set_xticks(x,[2024,42,3407]);ax.set_xlabel('Seed');ax.set_ylabel('SADT − candidate MAPE (pp)');ax.legend(fontsize=7);savefig('p2_seed_gain')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,['tau','window']):
        keys=['tau50','tau100','tau200','tau400'] if key=='tau' else ['window_100_150','window_100_200','window_100_300','window_100_500','window_500_5000']
        for c in cells:
            vals=[float(np.mean([r['mape_percent'] for r in horizons if r['stage']=='P2' and r['cell']==c and r['horizon']==h and r['valid_batteries']>0 and np.isfinite(r['mape_percent'])])) for h in keys]
            ax.plot(range(len(keys)),vals,marker='o',label=c)
        ax.set_xticks(range(len(keys)),[51,101,201,401] if key=='tau' else ['1–50','1–100','1–200','1–400','401–4900'],rotation=15)
        ax.set_xlabel('Actual cycle gap' if key=='tau' else 'Actual relative cycle bin');ax.set_ylabel('Task/seed macro MAPE (%)')
    axes[-1].legend(fontsize=6);savefig('p2_horizon_bins')
    fig,ax=plt.subplots(figsize=(12,8));cs=lock['primary_cells'];yy=np.arange(len(cs))
    values=[[r['inner_holdout_mape_percent'] for r in p1 if r['cell']==c] for c in cs];mm=np.array([np.mean(v) for v in values])
    ax.errorbar(mm,yy,xerr=[mm-np.array([min(v) for v in values]),np.array([max(v) for v in values])-mm],fmt='o',capsize=2)
    ax.set_yticks(yy,cs,fontsize=7);ax.invert_yaxis();ax.set_xlabel('P1 MAPE (%), mean and min–max across 4 tasks; all 104 primary fits complete');savefig('p1_matrix_task_ranges')
    p3=rows(OUT/'P3_COMPLETION/FROZEN_PROBES_WITH_CI.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,view in zip(axes,['global_cycle','local_patch','fused']):
        rr=[r for r in p3 if r['cell']=='F1_DUAL_TCN_LATE' and r['view']==view and r['control']=='trained' and r['target']=='delta_tau200']
        y=np.array([float(r['r2']) for r in rr]);lo=np.array([float(r['r2_ci_low']) for r in rr]);hi=np.array([float(r['r2_ci_high']) for r in rr]);x=np.arange(len(rr))
        ax.vlines(x,lo,hi,color='#4777a9');ax.scatter(x,y,color='#4777a9',s=18)
        ax.set_xticks(x,[r['task'].replace('outer_','').replace('__inner_',' → ') for r in rr],rotation=25,ha='right',fontsize=7)
        ax.set_ylabel(f'{view}: Ridge R²');ax.axhline(0,color='gray',lw=.5)
    savefig('frozen_three_view_r2_ci')
    # Joint drift/performance is descriptive; no outcome-conditioned split.
    drift=rows(OUT/'P3/DOMAIN_INPUT_DRIFT.csv');joint=[]
    for task in lock['tasks']:
        t=taskname(task);d=next(r for r in drift if r['task']==t and r['split']=='train_to_inner')
        for c in cells[1:]:
            pbase=next(r for r in p1 if r['cell']==cells[0] and r['task']==t);pc=next(r for r in p1 if r['cell']==c and r['task']==t)
            joint.append({'task':t,'cell':c,'source_to_inner_mean_drift_l2':float(d['standardized_mean_drift_l2']),
                          'gain_vs_sadt_pp':pbase['inner_holdout_mape_percent']-pc['inner_holdout_mape_percent'],
                          'interpretation':'descriptive N=4, not a threshold or causal relation'})
    cwrite(OUT/'P3/DRIFT_AND_PAIRED_GAIN.csv',joint)
    # Quantitative reports replace only N35 reports, not historical evidence.
    report=ROOT/'report';main=['# N35：输入编码器与双轴机制审计','',
        '## 完成状态与科研决策','', '**NO_NEW_MECHANISM_PROMOTED。保留 SADT，不替换输入编码器。**',
        '', '完成 P0–P4；32 cells ×4任务的128次P1拟合，P2为4 cells ×8任务 ×3 seeds，共96条记录，其中16条复用P1、80次新增拟合。合计208次真实新拟合、224条登记记录；0失败、0训练阻塞。',
        '', f"训练段累计 wall time {status['gpu_hours']:.3f} h（GPU参与的run wall time，含评分/保存，非GPU busy time；不含P0/P3）；48 GPUh预算未超限。P3原始1794条probe，补充诊断仅Ridge和输入敏感性，不新增forecasting fit。",
        '', '实现复核置信度高；稳定编码器增益证据不足；全新域泛化未测。',
        '', '## 固定协议','', 'K=100；V/I/Q + normalized sampling coordinate、SOH history；相同4层Transformer、masked mean、direct128、encoded SOH100 anchor。128查询按物理cycle坐标，real SOH=0.8+0.2×encoded。AdamW 3e-4、wd1e-4、batch32、40epoch、patience10、AMP前向/FP32损失。source-train scaler，source-val选best；outer/inner域从训练与选择中剔除。',
        '', '四个历史SADT baseline逐任务MAPE、best epoch、共有初始化SHA完全复现。P1 L5=2.829821%，SADT=3.195019%，改善0.365198pp、3/4正向、最差−0.053895pp，满足P1结构门槛；这不构成严格RAW信息/局部对应机制确认。',
        '', '## P2：扩展任务与三种子结果','',
        table(['Cell','8-task ×3-seed MAPE (%)','vs SADT gain (pp)'],[[c,f'{means[c]:.6f}',f'{means[cells[0]]-means[c]:+.6f}'] for c in cells]),
        '', f"L5 vs SADT：{b['positive_tasks']}/8任务均值正向、{b['positive_pairs']}/24任务种子对正向、{b['positive_seed_means']}/3种子均值正向；task bootstrap探索区间[{b['ci_low_pp']:.6f}, {b['ci_high_pp']:.6f}]pp。最差单任务种子={b['worst_gain_pp']:.6f}pp。",
        '', table(['Seed','SADT MAPE (%)','L5 MAPE (%)','gain (pp)'],[[s,f"{next(r['mean_mape_percent'] for r in seedrows if r['cell']==cells[0] and r['seed']==s):.6f}",f"{next(r['mean_mape_percent'] for r in seedrows if r['cell']==cells[1] and r['seed']==s):.6f}",f"{next(r['gain_vs_sadt_pp'] for r in seedrows if r['cell']==cells[1] and r['seed']==s):+.6f}"] for s in [2024,42,3407]]),
        '', table(['Task','SADT mean (%)','L5 mean (%)','gain (pp)'],[[t,f"{next(r['mean_mape_percent'] for r in taskrows if r['cell']==cells[0] and r['task']==t):.6f}",f"{next(r['mean_mape_percent'] for r in taskrows if r['cell']==cells[1] and r['task']==t):.6f}",f"{next(r['gain_vs_sadt_pp'] for r in taskrows if r['cell']==cells[1] and r['task']==t):+.6f}"] for t in tasks]),
        '', '失败条件：'+ '；'.join(reasons)+'。不能只强调6/8正向而忽略平均门槛、种子不稳定及最坏结果。P2原始三种子与P1单种子任务集合不同，不能把两者均值之差归因于种子单一变量。',
        '', '## 八个问题的结论','',
        table(['问题','本轮实证回答'],[
            ['1. RAW是否在SOH外有可信增量','B0全输入3.195019%，同结构SOH-only2.939426%；不足以确认。树probe存在部分增量，而Ridge/MLP外推明显失败；不可推出RAW物理上无信息。'],
            ['2. GlobalConv压缩是瓶颈吗','B4 CyclePatch较SADT退步0.048222pp、2/4正向且无完备同结构输入控制；不能证明早压缩是主瓶颈。'],
            ['3. 真跨循环mixing有效吗','L3 vs kernel1仅+0.014159pp；vs时间乱序−0.012955pp；vs patch错位−0.081379pp。L5单种子较TCN/MLP好，但P2对SADT门禁失败。'],
            ['4. Patch位置必要吗','L3保留identity vs移除仅+0.000799pp；错位控制反而更好。未证明必要；该结论不自动外推到Attention，因为没有其同结构乱序/位置控制。'],
            ['5. 双视角互补吗','F1绝对改善+0.295024pp；vs等容量local-only L3C为+0.073747pp、3/4正向；但vs同结构null branch仅2/4正向，未满足必要对照3/4门槛，不能确认互补。'],
            ['6. 只是容量/优化吗','共有history/head/位置初始tensor与DataLoader顺序均hash匹配；active参数对照在门禁核验。跨mixer新增readout/physical层不保证逐tensor同init，仍有参数化及优化因素。不能声称纯operator因果。'],
            ['7. 哪些域和horizon稳定','详见8任务/3seed表与逐batteryCSV。任务目标只有6个不同域，有重复目标，并非8个独立域。Tongji原任务tau400仅1块电池；单点实际gap为tau+1。长horizon不作普适稳定断言。'],
            ['8. 下一步择一','暂停追加encoder架构；先恢复/审计物理phase与采样轴可比性。只在输入可观测合同明确且新对照预注册后恢复结构研究。']]),
        '', '## 机制诊断与工程修复','',
        'P3提取真实source-val-selected global/local/fused权重；同形随机权重是真的未训练初始化，feature-permuted仅域内错配。Ridge与StandardScaler只在source-train拟合，future系数只作标签。补充图给定内域battery bootstrap区间，不能当新域CI。saliency/central finite difference在固定source/inner历史样本比较trained/random/每圈patch错位，不以响应证明物理机制。',
        '', '原rate_tau标签继承点索引100+tau后除以tau，是nominal单点率，不能混同真实区间平均退化率。P3_INTERVAL_RATE补充真正前50/100/200/400个未来cycle区间的平均signed loss rate：(anchor_encoded−target[99+tau])×0.2/tau；源训练拟合、同形随机/特征错配对照，future只作probe标签。不改原指标或门禁。',
        '', '原runner P1完成后遇NumPy整数JSON序列化错误；continue_n35_reporting.py只把NumPy标量转等值Python类型。冻结核心源码、lock、loss、gate、初始化均未改，128已完结果复用。远端N34曾上传Base64文本：本分支按已存在有效本地证据恢复20文件原字节，逐hash相等，不改数值、不改父分支引用。',
        '', '## 优势','', '固定预测任务与共有主模型；保存真实selected checkpoint/hash、训练顺序、逐battery风险；所有负结果留存；允许门禁失败。6项pytest通过，包含真实source未来标签/EOL打乱不改变预测。',
        '', '## 劣势与风险','', '规范曲线含float16量化；第四通道不是可信实测SOC。物理对齐组为BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE；BatteryMFormer PDF为PAPER_ARTIFACT_NOT_LOCAL，只审计代码，不假称阅读全文。双视角已有先行工作，不能宣称原创。开发域反复暴露、任务依赖、probe跨域外推失败；参数匹配不等于算力匹配。Profiler只计支持的算子，Conv1d/fused Transformer可能漏计。active/nonzero统计是触达参数tensor的numel，不是有效自由度；零输入仍可激活bias与位置项。',
        '', '## 工件索引','', 'configs/N35_DUAL_AXIS_LOCK.json；results/n35/STATUS.json、DELIVERY_AUDIT.json、BASELINE_REPRODUCTION.csv；P1/P2/all_cell_task_seed_metrics.csv、paired_necessary_controls.csv；每run metrics_by_battery.csv/manifest.json/training_history.csv；P3与P3_COMPLETION冻结probe、错配与输入扰动；report/figures/n35 PNG/SVG和可编辑drawio。',
        '', '结构图drawio XML验证0错误0警告；本机无native draw.io CLI，其native导出未验证。PNG/SVG由Matplotlib独立绘制，不冒充draw.io渲染。所有outer数值仅作历史背景；本轮未重新打开正式outer进行选择。']
    (report/'N35_MAIN_REPORT.md').write_text('\n'.join(main)+'\n',encoding='utf-8')
    decision=['# N35 科研决策','', '**NO_NEW_MECHANISM_PROMOTED**。完整筛选与多种子确认后，无编码器可晋级；保留SADT。','',
        f"L5 vs SADT {b['mean_gain_pp']:+.6f}pp，{b['positive_tasks']}/8任务正向，{b['positive_seed_means']}/3种子正向，最差{b['worst_gain_pp']:.6f}pp。",'',
        '次标签：RAW_INFORMATION_NOT_SUPPORTED_UNDER_THIS_PIPELINE；LOCAL_TEMPORAL_EFFECT_NOT_ATTRIBUTABLE。这不等价于真实V/I/Q无退化信息。', '',
        '下一轮只建议先做物理输入轴/phase可比性审计，不继续堆叠编码器。优势：先解决当前明确缺失的可观测条件、成本低于整轮架构搜索；风险：元信息可能不存在，届时只能报告不可测；成本：先CPU元信息核验，未授权改变正式任务。', '',
        '本轮数据不支持以双视角编码本身写原创论文，更不支持宣称已形成CCF-B级新模型。实现审计置信度高；跨新域模型收益未成立。']
    (report/'N35_DECISION.md').write_text('\n'.join(decision)+'\n',encoding='utf-8')
    negative=['# N35 负结果及不可归因','',*['- '+r for r in reasons],'',
        'P1 F2/F8/F7/B4缺完整同结构容量/输入/static控制，冻结门禁强制不可归因，不能把这类门禁失败混同实测效应为零。F1的null branch正向仅2/4；L3和delta/multiscale对照数值见NECESSARY_GATE_FAILURE_REASONS.json。', '',
        'P2未训练P1不晋级候选是合法门禁；gate_status.json中pairs=0不是实验崩溃。A组物理坐标不可测，PDF缺失；F9实际四任务都有合法donor、0阻塞，不能在报告中误写其已经阻塞。', '',
        'R²极端负值和constant-label undefined correlations原样保存NaN，未填0或删除失败。物理轴与新域科学结论保留条件性。']
    (report/'N35_NEGATIVE_RESULTS.md').write_text('\n'.join(negative)+'\n',encoding='utf-8')
    matrix=[['H-I','B0/B1，F1/F11/F9','未确认RAW增量；不等于物理无信息'],['H-C','B4 vs B0','分数退步且严格控制不完整'],
        ['H-T','L3/L1/L6/L7，L5三seed','没有满足完整必要性与确认门槛'],['H-P','L3/L8/L7/L9','identity差值极小，错位更好'],
        ['H-F','F1/F0/F3/F9/F10/L3C','null branch必要控制正向任务不足'],['H-R','F5/F1/F5C/F5N','未确认delta优势'],
        ['H-M','F6/F1/F6C','未确认多尺度必要'],['H-A','可信phase/SOC轴','BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE'],
        ['H-X','L5/B0/L3/L4，8task3seed','P2 FAIL，6不同inner域，不独立外测']]
    (report/'N35_MECHANISM_EVIDENCE_MATRIX.md').write_text('# N35 机制证据矩阵\n\n'+table(['假设','实际对照','结论'],matrix)+'\n',encoding='utf-8')
    repro='''# N35 复现与恢复

在本分支仓库根目录执行。Python记录环境为D:/Anaconda/envs/tslib/python.exe。原始canonical corpus是外部只读数据，Git不包含GB级数据；cache/fold_corpora按固定outer划分生成，SHA见lock/manifest。

```powershell
D:/Anaconda/envs/tslib/python.exe scripts/continue_n35_reporting.py --stage all --resume --max-gpu-hours 48
D:/Anaconda/envs/tslib/python.exe scripts/summarize_n35_evidence.py --final
D:/Anaconda/envs/tslib/python.exe scripts/complete_n35_diagnostics.py
D:/Anaconda/envs/tslib/python.exe scripts/n35_interval_rate_probe.py
D:/Anaconda/envs/tslib/python.exe scripts/audit_n35_delivery.py
D:/Anaconda/envs/tslib/python.exe scripts/finalize_n35.py
D:/Anaconda/envs/tslib/python.exe scripts/render_n35_final_figures.py
```

必须使用序列化修复wrapper；直接原run_n35_batch.py会再次遇NumPy scalar JSON错误。恢复路径先检查完整工件SHA；208个已完成拟合和16条复用不重训、不再次inner forecasting评估。核心P3已有COMPLETE则不重做；额外诊断验证自己输出SHA后幂等返回。原runner会生成简版报告，最后finalize_n35.py恢复完整P2报告，render脚本修复排版。

pytest已经执行6项，记录在P0/TEST_EXECUTION.json；按需重新验证：pytest -q tests/test_n35_*.py。不得将本轮208次新训练说成224次新训练。

只有P3所需selected states保留在ignored .cache/n35_states，checkpoint SHA见manifest。Git克隆缺这些本地权重时应明示BLOCKED_NO_CHECKPOINT；需要真正重新训练并生成独立复现目录，不能用随机权重替代selected表示。缓存清理见LOCAL_CACHE_RETENTION.json。

代码与lock hash检查CODE_HASH_AUDIT.json；逐metric/初始化/DataLoader/scaler/macro重算见DELIVERY_AUDIT.json。正式指标、负例、训练历史、selected state hash和diagnostic probe保留。P3内域的probe评分是固定辅助诊断，不是重复选择forecaster或泄漏输入。
'''
    (report/'N35_REPRODUCTION.md').write_text(repro,encoding='utf-8')
    (report/'N35_PROGRESS.md').write_text('# N35 完成状态\n\nP0–P4完成，128 P1新拟合 +80 P2新拟合 +16 P2复用。NO_NEW_MECHANISM_PROMOTED。完整结果以N35_MAIN_REPORT.md为准。\n',encoding='utf-8')
    print(json.dumps({'decision':status['decision'],'p2_mean_mape':means,'failure_reasons':reasons}),flush=True)

if __name__=='__main__':run()
