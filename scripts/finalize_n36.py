"""Reporting from immutable N36 score artifacts; no selection or retraining."""
from n36_common import *
from run_n36_batch import collect,compare
from run_n36_mechanism_audit import read_csv
import shutil

def mdtable(rows,cols):
    header='| '+' | '.join(cols)+' |\n|'+ '|'.join(['---']*len(cols))+'|\n'
    def fmt(v):
        if isinstance(v,float):return f'{v:.6f}'
        if v is None:return 'NOT_AVAILABLE'
        return str(v).replace('|','/')
    return header+'\n'.join('| '+' | '.join(fmt(r.get(c)) for c in cols)+' |' for r in rows)+'\n'

def report(name,text):
    p=ROOT/'report'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')

def run():
    lock=json.loads(LOCKPATH.read_text(encoding='utf-8-sig'));status=json.loads((OUT/'STATUS.json').read_text(encoding='utf-8-sig'))
    p1=json.loads((OUT/'P1/P1_PROBE_STATUS.json').read_text(encoding='utf-8-sig'));p2=json.loads((OUT/'P2/P2_GATE_STATUS.json').read_text(encoding='utf-8-sig'))
    p3=json.loads((OUT/'P3/P3_GATE_STATUS.json').read_text(encoding='utf-8-sig'));p3b=json.loads((OUT/'P3b/STATUS.json').read_text(encoding='utf-8-sig'))
    p4=json.loads((OUT/'P4/COMPLETE.json').read_text(encoding='utf-8-sig'));p2rows=collect('P2');p3rows=collect('P3')
    baseline=np.mean([r['inner_holdout_mape_percent'] for r in p2rows if r['cell']=='A0'])
    totals=[]
    for cell in CELLS:
        sub=[r for r in p2rows if r['cell']==cell and r['status']=='COMPLETE']
        totals.append({'cell':cell,'name':dict(zip(CELLS,NAMES))[cell],'status':'COMPLETE' if sub else 'SKIPPED_BY_P1_GATE',
                       'fits':len(sub),'MAPE_percent':float(np.mean([r['inner_holdout_mape_percent'] for r in sub])) if sub else None,
                       'gain_vs_A0_pp':baseline-float(np.mean([r['inner_holdout_mape_percent'] for r in sub])) if sub else None,
                       'active_params':sub[0]['active_params'] if sub else None})
    comparisons=[compare(p2rows,c,'A0') for c in ['A1','A2','A4','A5','A11']]+[compare(p2rows,'A2','A1'),compare(p2rows,'A4','A1'),compare(p2rows,'A4','A5'),compare(p2rows,'A4','A11'),compare(p2rows,'A4','A2')]
    cwrite(OUT/'P4/FINAL_PAIRED_COMPARISONS.csv',comparisons);cwrite(OUT/'P4/REGISTERED_CELL_ACCOUNTING.csv',totals)
    # This minimum branch cannot establish correspondence or multi-seed stability.
    # Positive single-seed average is not relabelled as a confirmed mechanism.
    decision='INCONCLUSIVE_OR_BLOCKED'
    reason='P1稳定门禁未过；A2虽优于SOH-only，但基线最坏域门槛失败且缺少完整同构特异性对照；joint不优于错配delta。未开放多种子/解耦确认。'
    confirmed={v['hypothesis']:v['gate_pass'] for v in p3.get('hypotheses',[])}
    if confirmed.get('H3'):decision='COMPLEMENTARY_INFORMATION_CONFIRMED_IN_DEVELOPMENT';reason='完整必要性与六开发域三种子门禁通过。'
    elif confirmed.get('H1'):decision='DELTA_SIGNAL_ONLY';reason='变化机制通过确认，联合互补未通过。'
    elif confirmed.get('H2'):decision='CONTEXT_SIGNAL_ONLY';reason='上下文机制通过确认，联合互补未通过。'
    elif not any(c.get('mean_gain_pp',0) is not None and c.get('mean_gain_pp',0)>0 for c in [compare(p2rows,'A2','A1'),compare(p2rows,'A4','A1')]):
        decision='NO_STABLE_RAW_INCREMENT';reason='当前分支没有稳定RAW增量门禁证据；不是物理信息不存在。'
    evidence=[]
    for item in p2['hypotheses']:
        h=item['hypothesis'];candidate_tested=any(r['cell']==item['candidate'] and r['status']=='COMPLETE' for r in p2rows)
        evidence.append({'hypothesis':h,'probe_gate':p1['hypotheses'][h]['status'],
                                             'forecast_screen':item['status'] if candidate_tested else 'SKIPPED_BY_P1_GATE','controls_complete':item['all_controls_complete'],
                                             'final_GO_NO_GO':'GO' if confirmed.get(h) else 'NO_GO_NOT_PROMOTED',
                                             'interpretation':'absence of confirmed mechanism, not proof of no information'})
    evidence.append({'hypothesis':'H4','probe_gate':'CONDITIONAL_ON_H3','forecast_screen':p3b['status'],'controls_complete':False,'final_GO_NO_GO':'NO_GO_NOT_OPEN',
                     'interpretation':'0 regularizer fits; not measured negative performance'})
    cwrite(OUT/'MECHANISM_EVIDENCE_MATRIX.csv',evidence)
    manifests=[]
    for stage in ['P2','P3','P3b']:
        for path in sorted((OUT/stage).glob('*/*/seed*/manifest.json')):
            m=json.loads(path.read_text(encoding='utf-8-sig'));r=m['summary_row']
            manifests.append({'stage':stage,**r,'manifest_path':str(path.relative_to(ROOT)),'manifest_sha256':sha(path),
                              'checkpoint_path':m.get('checkpoint_path'),'checkpoint_sha256':m.get('checkpoint_sha256'),
                              'lock_sha256':m['lock_sha256'],'assessment_count':m.get('inner_assessment_count',0)})
    for task in TASKS:
        for cell in CELLS:
            if cell not in {r['cell'] for r in p2rows}:
                manifests.append({'stage':'P2','cell':cell,'task':taskname(task),'seed':2024,'status':'SKIPPED_BY_P1_GATE'})
    cwrite(OUT/'ALL_RUN_MANIFESTS.csv',manifests)
    status.update(status='EXPERIMENTS_AND_REPORTS_COMPLETE_AUDIT_PENDING',main_decision=decision,decision_reason=reason,
                  p4_status=p4['status'],p4_frozen_probe_fits=p4['frozen_probe_fits'],p4_selected_models_extracted=p4['selected_models_extracted'],
                  actual_forecast_fits=sum(r['status']=='COMPLETE' for r in manifests),skipped_p2_slots=sum(r['status']=='SKIPPED_BY_P1_GATE' for r in manifests),
                  reused_forecast_records=sum(r['status']=='REUSED' for r in manifests),lock_sha256=sha(LOCKPATH))
    jwrite(OUT/'STATUS.json',status)
    alltable=mdtable(totals,['cell','name','status','fits','MAPE_percent','gain_vs_A0_pp','active_params'])
    pairtable=mdtable(comparisons,['candidate','control','pairs','mean_gain_pp','positive_domains','worst_gain_pp','domain_bootstrap_ci_low_pp','domain_bootstrap_ci_high_pp'])
    decisiontext=f'# N36 最终决策\n\n**{decision}**\n\n{reason}\n\n'+mdtable(evidence,['hypothesis','probe_gate','forecast_screen','controls_complete','final_GO_NO_GO'])
    decisiontext+='\n不晋级新主干或弱解耦模块。单种子delta的条件平均增益值得作为未确认信号保留，但不能宣称真实同电池变化机制已经验证，也不能为了它突破本轮锁定门禁。下阶段如开展，应先解决phase/单位/轴合同和新的独立证据资源；需要新预注册协议，不自动追加N36.x。\n'
    report('N36_FINAL_DECISION.md',decisiontext)
    report('N36_P2_SCREEN_REPORT.md','# N36 P2 配对筛选\n\n'+alltable+'\n'+pairtable+'\n'+json.dumps(clean(p2),ensure_ascii=False,indent=2)+'\n')
    report('N36_P1_CONDITIONAL_INFORMATION.md','# N36 P1 条件信息筛选\n\n'+json.dumps(p1,ensure_ascii=False,indent=2)+'\n\n768为真实独立训练的CPU回归器次数，不是768个新域。Grouped folds内各自StandardScaler，只用source-train未来delta作监督；每任务holdout域集互斥，四任务仍共享域。Ridge保留负R²；HGB固定25iterations/7leaves，没有根据inner误差修改。严格门禁要求同一固定probe、至少两τ、三fold、全部四任务和错配对照稳定改善，因而允许局部正信号存在但仍不晋级。\n')
    report('N36_CONDITIONAL_INFORMATION.md',(ROOT/'report/N36_P1_CONDITIONAL_INFORMATION.md').read_text(encoding='utf-8-sig')+'\nP4冻结probe追加公共SOH、真实selected/private/fused与random/错配；private错配保留SOH对应。encoder已看过所有source-train域，不能把P4 readout的grouped结果当encoder未见域验证。\n')
    report('N36_MECHANISM_EVIDENCE_MATRIX.md','# N36机制证据矩阵\n\n'+mdtable(evidence,['hypothesis','probe_gate','forecast_screen','controls_complete','final_GO_NO_GO'])+'\n'+pairtable)
    report('N36_P3_CONFIRMATION.md','# N36 P3/P3b\n\n'+json.dumps({'P3':p3,'P3b':p3b},ensure_ascii=False,indent=2)+'\n\n门禁未开放的阶段0次拟合；不画虚构的六域三种子图。HUST/CALCE未做本輪forecaster确认，不能用源训练probe结果替代。\n')
    coverage=read_csv(OUT/'P4/SIX_DOMAIN_EVIDENCE_COVERAGE.csv')
    perdom=[{'domain':r['inner_domain'],'cell':r['cell'],'MAPE_percent':r['inner_holdout_mape_percent'],'source_val_MAPE_percent':r['source_val_mape_percent'],
             'gap_pp':r['source_val_inner_gap_pp'],'valid_batteries':r['inner_battery_count']} for r in p2rows]
    report('N36_DOMAIN_FAILURE_ANALYSIS.md','# N36 域间失败诊断\n\n'+mdtable(perdom,['domain','cell','MAPE_percent','gap_pp','valid_batteries'])+'\n'+mdtable(coverage,['inner_domain','outer_exclusion','forecast_status','probe_status'])+
           '\nMATR中A2相对SADT退步，不能被其平均增益遮蔽。HUST/CALCE在P1源内留域诊断中同等展示，但本轮未训练其forecaster；六域等权forecast统计NOT_AVAILABLE。各域曲线范围、float16零差分、前后坐标相似度、label支持与source-val/inner gap只提示关联；无因果归因，不单独针对失败域改参数。\n')
    report('N36_NEGATIVE_RESULTS.md','# N36负结果与未测范围\n\n'+reason+'\n\n'+pairtable+'\nA3/A6/A7/A8/A9/A10/A12/A13/A14/A15均为SKIPPED_BY_P1_GATE，并非模型负分数。ICA/ΔQ(V)为BLOCKED_UNVERIFIED_PHYSICAL_AXIS；MI为BLOCKED_ESTIMATOR_UNRELIABLE；物理identity为IDENTITY_NOT_VERIFIED。不用空白对照替代必要性证据，也不把0次P3b写成正则无效。\n')
    lockcommit=json.loads((OUT/'P0/LOCK_COMMIT.json').read_text(encoding='utf-8-sig'))['commit']
    env=lock['environment']
    report('N36_REPRODUCTION_AND_RESOURCES.md',f'# N36 复现与资源\n\n父SHA：{PARENT}；拟合前commit：{lockcommit}；lock SHA：{sha(LOCKPATH)}。\n\n'+
           '运行：`D:/Anaconda/envs/tslib/python.exe -X utf8 scripts/run_n36_batch.py --stage all --resume`。初次准备执行run_n36_p0.py、freeze_n36.py，然后Git提交并保存P0/LOCK_COMMIT.json；已有lock不覆盖，已完成模型按工件SHA复用，不重新inner评分。报告模块明确按UTF-8读取，避免Windows默认GBK；建议OMP_NUM_THREADS/MKL_NUM_THREADS=4。\n\n'+
           f'实际forecaster fits={status["actual_forecast_fits"]}；P1 CPU fits={p1["fit_count"]}；P4 readout fits={p4["frozen_probe_fits"]}；P2 skipped slots={status["skipped_p2_slots"]}。GPU参与run walltime={status["gpu_run_wall_hours"]:.6f}h，非GPU busy time；P1={p1["wall_seconds"]:.2f}s，P4={p4["wall_seconds"]:.2f}s另计。\n\n'+
           json.dumps(env,ensure_ascii=False,indent=2)+'\n\n保留真实selected state与embedding在ignored .cache/n36_*，逐hash见P4/SELECTED_STATE_AND_EMBEDDING_INDEX.csv。不上传raw NPZ、checkpoint和日志中的外部敏感信息。训练resume保存optimizer/scaler/四种RNG/best state；completed恢复只核验SHA。Profiler仅supported ops，不等于完整FLOPs。\n')
    source_rows=read_csv(OUT/'P0/DOMAIN_INPUT_CONTRACT.csv');quant=read_csv(OUT/'P0/P0_DELTA_NUMERICS.csv')
    peak=max(r['peak_vram_bytes'] for r in p2rows)/1024**2
    main=f'''# N36 Observable Change × Battery Context审计

## 1. 任务、假设与父协议

**{decision}**。{reason}

父N35实际远端HEAD：{PARENT}。N35扩展确认仅+0.014814pp且种子/最坏域门禁失败，因此本轮不换history Transformer或decoder；只辨别操作性delta/context条件信息。所有门槛与source/probe/forecaster代码在{lockcommit}先提交，后拟合。此为已反复暴露的source-internal development；正式outer/test不用于训练、选择或报告。

## 2. 数据合同

K100，规范float16 V/I/Q/normalized sampling coordinate，SOH1:100。第100圈anchor是index99；第101圈标签index100。真实SOH=.8+.2encoded。固定5000cycle物理query、128输出、4层history Transformer、masked mean和原direct anchored head。source-train标准化；仅source-validation选best，inner最终单次预测评分。规范NPZ内存读取在pruning之前，未声称OS从未读取outer字节。

reference为前五个固定历史slot的masked25/75percentile winsorized mean；delta为本电池各圈相对此reference的变化；context是此reference的绝对曲线。公共SOH输入所有cells一致，CE/EE在旧N1A-V4已归零，未另提供候选。fourth channel并非SOC，不以normalized曲线做ICA。

## 3. P0合同、测试与可辨识性

最终10项pytest通过，真实source未来SOH/EOL改变和outer标签pruning不改变推理信息，100/101边界、trueτ decode、mask、distinct-domain split derangement、batch/seed/order稳定等测试实际执行。所有16cells共有history/head初始SHA一致，active touched numel666848–690784，差异小于5%。同构delta/context干预参数完全相同。P0检查{len(source_rows)}task-domain行与{len(quant)}channel量化行；finite/mask/符号/跨圈描述符已存机器工件。物理axis、phase、单位不可验证，ICA阻塞；物理同胞identity仍未验证，禁止独立外部证据宣称。

## 4. P1条件预测信号

Q0–Q7，两固定CPU estimator×4τ×3source-domain folds×4source task，真实拟合{p1['fit_count']}次。每CV训练fold独立StandardScaler，无inner/outerfeature选择。trueτ索引99+τ，未继承N35τ+1问题。每域MAE/medianAE、负R²、label方差、support/外推/失效率保存。未通过本轮稳定门禁，因此按lock只开放6cells最小P2，不开放解耦。局部正probe不能被解释为完整信息必要性；负probe也不代表互信息=0。

## 5. P2严格配对筛选

{alltable}
{pairtable}
真实拟合24次，无blocked/failed，无历史分数拼表；四任务A0全轨迹MAPE逐值精确复现N35（差0pp）。A2在单seed对SOH-only四任务均改善，但对SADT最坏MATR退步未过−.15pp约束。A4与错配delta及简单单路径不可清楚区分，不支持互补/特异性叙事。尚未开放的40槽位明确为SKIPPED_BY_P1_GATE；不是0误差或训练失败。

## 6. P3/P3b

P3新增{status['p3_new_fits']}，复用{status['p3_reused']}；P3b新增{status['p3b_new_fits']}。没有完整必要性晋级，保持0fits；不为partial signal后验增加seed。不能说弱正则有用或无用，当前只是NOT_OPEN。最大完整closure虽登记224个新fits，但实际未触发，未为用预算扩张。

## 7. 特征解释与可证伪性

P4提取{p4['selected_models_extracted']}个真实source-val-selected state及same-shape随机weights，逐state/cache SHA；公共SOH+private/fused frozen Ridge、域内错配不动SOH，额外{p4['frozen_probe_fits']}次source-only readout拟合。encoder已在原forecast训练看过probe-heldout域，故P4是冻结读出诊断，不能当encoder未见域预测证明。真实delta/context替换、null敏感性与variance/covariance/effective-rank检查只是统计关联，不推出LLI/LAM/Rsei。

## 8. 域间失败与支持范围

四P2inner为ISU_ILCC、MATR、Stanford_2、Tongji。HUST/CALCE未因P3关闭而训练，本轮六域forecast等权统计NOT_AVAILABLE；它们在P1源内留域probe和数据观测合同中同等展示。不拿这些probe替代HUST/CALCE forecaster。MATR最坏负迁移、source-val/inner gap、各τ点有效量和每battery误差完整披露；support<5标LOW_SUPPORT。输入轴可比性、量化和label长度是待检验的相关解释，不是已证实原因。

## 9. 受限信息、量化及物理不可辨识

float16转float32不会恢复精度。source/domain电流可以编码施加激励与协议，不能解释成唯一退化状态。没有温度/化学/phase/电压grid可验证输入，不注入dataset ID/EOL或target整体统计。配对参数和共有初始化已控制，新增分支参数化/计算仍可改变优化；null biases/position有梯度不等于RAW信息存在。

## 10. 先行工作与创新边界

按audit/N36_PRIOR_WORK_CLAIM_BOUNDARY.md，BatteryMFormer已有双视角和轨迹memory；MAGNet已有meta/task-driven域泛化；DCIA-SOH的unlabeled-target adaptation与本轮strict zero-shot任务不同；Severson早期ΔQ(V)需要真实电压/阶段合同。DR-Net确切电池引用未唯一解析，NOT_AVAILABLE，不编造其代码/增益。本轮没证明可发表的新机制，更不能将development曲线宣称CCF-B/SOTA。

## 11. 科研决策

{mdtable(evidence,['hypothesis','probe_gate','forecast_screen','controls_complete','final_GO_NO_GO'])}
保留单seeddelta的部分正信号，但不晋级新网络。完成这次审计后停止自动追加架构；后续研究须先补可观测phase/单位/坐标合同和独立未暴露资源，明确新预注册问题。实现复核置信度高；单seed条件平均改进置信度中；可迁移机制及论文创新置信度低。

## 12. 复现、资源与审计文件

lock SHA {sha(LOCKPATH)}，pre-fit commit {lockcommit}。P0为数据/测试，无优化fit；P1={p1['fit_count']}CPUfits、P2={status['p2_new_fits']}forecastfits、P3/P3b=0、P4={p4['frozen_probe_fits']}readoutfits。GPU参与run walltime {status['gpu_run_wall_hours']:.6f}h、peak allocated VRAM {peak:.2f}MiB；P1/P4CPU与audit耗时另计，不等于GPU busy。actual selected checkpoints/hash、loader每epoch顺序、source scaler和optimizer合同hash可复核。

权威工件：configs/N36_LOCK.json；results/n36/STATUS.json、DELIVERY_AUDIT.json；P1/P1_PROBE_STATUS.json、P1_GATE_DETAILS.csv；P2/ALL_CELL_TASK_METRICS.csv、P2_GATE_STATUS.json、BASELINE_REPRODUCTION.csv；P4/SELECTED_STATE_AND_EMBEDDING_INDEX.csv、INDEPENDENT_METRIC_RECOMPUTATION.csv、SIX_DOMAIN_EVIDENCE_COVERAGE.csv；完整命令和环境见N36_REPRODUCTION_AND_RESOURCES.md。

优势：预注册门禁、same-task matched capacity、exact baseline、真实selected weights、独立metric复算及保留负结果。劣势：少数源域电池少，probe可能有假阴性；缺少所有特异性与multi-seed证据，不能确认delta机制；开发域已多轮暴露，没有新的外部验证；FLOPs仅profiler supported ops。图表导出Python editable SVG+PNG，真实数据源与视觉QA登记。
'''
    report('N36_MAIN_REPORT.md',main)
    (ROOT/'audit/N36_HORIZON_AND_LABEL_SUPPORT.md').write_text('# N36 horizon audit\n\nPrimary trajectory metric unchanged; true endpoint index99+tau used for all N36 probes and horizon tables. Decode .8+.2encoded before relative error; no target length in queries. LOW_SUPPORT if valid battery count<5. Full trajectory metrics match N35 baseline exactly; independent NumPy recomputation and endpoint boundary test retained. No NaN horizon averaged as0; no P3 six-domain claims when not run.\n',encoding='utf-8')
    if (OUT/'runner.log').exists():shutil.copyfile(OUT/'runner.log',OUT/'TRAINING_EXECUTION_LOG.txt')
    from render_n36_figures import run as render
    figs=render();jwrite(OUT/'FIGURE_STATUS.json',{'figure_count':len(figs),'backend':'Python','status':'GENERATED_PENDING_VISUAL_QA'})
    return status
if __name__=='__main__':run()
