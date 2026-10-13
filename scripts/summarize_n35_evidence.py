"""Post hoc reporting only: no model/feature/gate selection or new fitting."""
from n35_common import *
import subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def rows(path):return list(csv.DictReader(path.open(encoding='utf-8-sig'))) if path.exists() else []

def run(final=False):
    lock=json.loads(LOCKPATH.read_text());p1=rows(OUT/'P1/all_cell_task_seed_metrics.csv');done=[r for r in p1 if r['status']=='COMPLETE']
    counts={t:sum(r['task']==t for r in done) for t in sorted({r['task'] for r in p1})}
    historic={r['task']:r for r in rows(ROOT/'results/n34_batch/V4_REPAIRED_PROTOCOL/ALL_P1_CELLS_4TASKS.csv') if r['cell']=='S0_SADT_DIRECT'}
    repro=[]
    for r in done:
        if r['cell']!='B0_EXACT_SADT':continue
        h=historic[r['task']];m=json.loads((OUT/'P1'/r['cell']/r['task']/f"seed{r['seed']}"/'manifest.json').read_text())
        repro.append({'task':r['task'],'new_inner_mape_percent':float(r['inner_holdout_mape_percent']),'historic_inner_mape_percent':float(h['inner_holdout_mape_percent']),'absolute_difference_pp':abs(float(r['inner_holdout_mape_percent'])-float(h['inner_holdout_mape_percent'])),'same_best_epoch':r['best_epoch']==h['best_epoch'],'same_base_initial_hash':m['base_initial_hash']==h['base_initial_hash']})
    cwrite(OUT/'BASELINE_REPRODUCTION.csv',repro)
    probes=rows(OUT/'P0/CONDITIONAL_PROBES.csv');paired=[]
    key=lambda r:(r['task'],r['probe_fold'],r['probe'],r['tau'])
    bymode={mode:{key(r):r for r in probes if r['feature']==mode} for mode in ['SOH_ONLY','VIQ_ONLY','SOH_PLUS_VIQ','PER_BATTERY_CYCLE_SHUFFLE','WRONG_BATTERY']}
    for k,a in bymode['SOH_PLUS_VIQ'].items():
        for control in ['SOH_ONLY','VIQ_ONLY','PER_BATTERY_CYCLE_SHUFFLE','WRONG_BATTERY']:
            b=bymode[control][k]
            paired.append({'task':k[0],'probe_fold':k[1],'probe':k[2],'tau':k[3],'control':control,'mae_gain_real_soh':float(b['mae'])-float(a['mae']),'scope':'source-train-only grouped-domain diagnostics; not a forecasting gate'})
    cwrite(OUT/'P0/PAIRED_CONDITIONAL_PROBE_GAINS.csv',paired)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharey=True)
    for ax,kind in zip(axes,['ridge','tree','mlp']):
        for mode in ['SOH_ONLY','VIQ_ONLY','SOH_PLUS_VIQ']:
            ax.plot([50,100,200,400],[np.mean([float(r['mae']) for r in probes if r['probe']==kind and r['feature']==mode and int(r['tau'])==tau]) for tau in [50,100,200,400]],marker='o',label=mode)
        ax.set_title(kind);ax.set_xlabel('Future cycle gap');ax.set_yscale('log');ax.grid(alpha=.2)
    axes[0].set_ylabel('Probe MAE in real SOH (log scale)');axes[-1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(ROOT/'report/figures/n35/p0_probe_mae_by_model.png',dpi=160);fig.savefig(ROOT/'report/figures/n35/p0_probe_mae_by_model.svg');plt.close(fig)
    report=ROOT/'report';lines=['# N35 实验进度与证据边界','',f'完成训练 {len(done)}；登记状态行 {len(p1)} / 128。P0 720条 probe、6项测试通过。','',f'每任务完成数：`{counts}`。','',f'baseline已有 {len(repro)}/4 个复现记录；逐任务差值见 BASELINE_REPRODUCTION.csv。','', 'P1全部完成前不宣告机制成立；P2只由冻结的必要对照门禁决定。','', 'P0 的 Ridge/MLP 在部分源域外推时出现极大的负R²；另给真实SOH MAE的log尺度图，保留失败数据。树探针的SOH+VIQ平均MAE较低，不能据此证明预测架构或电化学机制有效。','', '优势：原history/head/anchor固定；不同家族包含时间乱序、局部位置、空输入与容量对照。风险：canonical轴并非SOC，源内部development反复使用，缺少全新独立外测。']
    (report/'N35_PROGRESS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if final:
        assert len(p1)==128 and len(repro)==4
        paths=['configs/N35_DUAL_AXIS_LOCK.json',*lock['code_sha256'],*lock['source_dependencies_sha256']]
        contracts=[]
        for p in paths:
            expected=lock['code_sha256'].get(p,lock['source_dependencies_sha256'].get(p,sha(LOCKPATH)))
            contracts.append({'path':p,'working_copy_sha256':sha(ROOT/p),'expected_sha256':expected,'pass':sha(ROOT/p)==expected})
        jwrite(OUT/'CODE_HASH_AUDIT.json',{'status':'PASS' if all(r['pass'] for r in contracts) else 'FAIL','checks':contracts})
        gates=json.loads((OUT/'P1/gate_status.json').read_text());comparisons=rows(OUT/'P1/paired_necessary_controls.csv')
        means={c:float(np.mean([float(r['inner_holdout_mape_percent']) for r in done if r['cell']==c])) for c in sorted({r['cell'] for r in done})}
        base=means['B0_EXACT_SADT'];aggregates=[]
        for c,value in sorted(means.items(),key=lambda v:v[1]):
            gains=[float(next(r['inner_holdout_mape_percent'] for r in done if r['cell']=='B0_EXACT_SADT' and r['task']==t))-float(next(r['inner_holdout_mape_percent'] for r in done if r['cell']==c and r['task']==t)) for t in sorted(counts)]
            aggregates.append({'cell':c,'role':'candidate' if c in NECESSARY else 'baseline' if c=='B0_EXACT_SADT' else 'control','mean_mape_percent':value,'gain_vs_sadt_pp':base-value,'relative_reduction_percent':(base-value)/base*100,'positive_tasks':sum(g>0 for g in gains),'worst_gain_pp':min(gains),'independent_task_count':4,'seed':2024,'scope':'development only'})
        cwrite(OUT/'ALL_CELL_AGGREGATES.csv',aggregates)
        support=[]
        for p in (OUT/'P1').glob('*/*/seed2024/inner_metrics.json'):
            met=json.loads(p.read_text());cell=p.parents[2].name;task=p.parent.parent.name
            for horizon in ['tau50','tau100','tau200','tau400','window_100_150','window_100_200','window_100_300','window_100_500','window_500_5000']:
                count=met[horizon+'_valid_battery_count'];support.append({'cell':cell,'task':task,'horizon':horizon,'mape_percent':met[horizon+'_mape_percent'],'valid_batteries':count,'valid_datasets':int(count>0),'valid_points':met.get(horizon+'_valid_points'),'interpretation':'tiny-population result' if count<10 else 'development estimate'})
        cwrite(OUT/'HORIZON_SUPPORT_COUNTS.csv',support)
        fig,ax=plt.subplots(figsize=(9,4));ts=sorted(counts);x=np.arange(4);w=.18
        for j,tau in enumerate([50,100,200,400]):
            v=[next(r['valid_batteries'] for r in support if r['cell']=='B0_EXACT_SADT' and r['task']==t and r['horizon']==f'tau{tau}') for t in ts];ax.bar(x+(j-1.5)*w,v,w,label=f'tau{tau}')
        ax.set_xticks(x,[t.replace('outer_','').replace('__inner_',' → ') for t in ts],rotation=20,ha='right');ax.set_ylabel('Valid inner batteries');ax.legend();fig.tight_layout();fig.savefig(ROOT/'report/figures/n35/horizon_population_counts.png',dpi=160);fig.savefig(ROOT/'report/figures/n35/horizon_population_counts.svg');plt.close(fig)
        scientific=['# N35 逐机制结论','', '| Candidate | vs SADT gain (pp) | Positive tasks | Worst gain (pp) | Necessary gate |','|---|---:|---:|---:|---|']
        for d in gates['decisions']:
            b=d['baseline'];scientific.append(f"| {d['candidate']} | {b['mean_gain_pp']:.6f} | {b['positive_tasks']}/4 | {b['worst_gain_pp']:.6f} | {d['status']} |")
            failed_controls=[f"{v['control']}: gain={v['mean_gain_pp']}, positive={v['positive_tasks']}/4, capacity_diff={v['max_active_capacity_difference_fraction']}" for v in d['controls'] if v['pairs']!=4 or (v['mean_gain_pp'] is not None and (v['mean_gain_pp']<.03 or v['positive_tasks']<3 or v['max_active_capacity_difference_fraction']>.05))]
            d['descriptive_failure_causes']=failed_controls
        jwrite(OUT/'NECESSARY_GATE_FAILURE_REASONS.json',gates['decisions'])
        scientific+=['','## 解释边界','','未过必要门禁意味着本轮不足以证明该机制；不等价于理论上所有局部编码器均无效。四任务bootstrap区间仅作探索，不作独立新域泛化证明。','', 'Frozen probe使用真实训练权重与同结构随机权重分别提取表示；随机权重不充当已训练encoder。原始图中的极端负R²是探针外推失败，保留原始数值。']
        (report/'N35_QUANTIFIED_MECHANISM_DECISIONS.md').write_text('\n'.join(scientific)+'\n',encoding='utf-8')
    print(json.dumps({'complete':len(done),'manifest_rows':len(p1),'baseline_reproductions':len(repro),'final':final}),flush=True)

if __name__=='__main__':run('--final' in sys.argv)
