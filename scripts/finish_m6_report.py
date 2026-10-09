"""Generate M6 evidence report and Python figure from verified observed results."""
import csv, json, hashlib, statistics, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/m6_gate_information'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def main():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pymupdf
    cfg=read(ROOT/'configs/M6_GATE_INFORMATION_AUDIT_LOCK.json'); ver=read(ROOT/'audit/M6_DELIVERY_VERIFICATION.json'); gates=read(OUT/'MECHANISM_GATES.json')
    replay=read(ROOT/'audit/M6_SELECTED_WEIGHT_REPLAY.json'); assert replay['status']=='PASS' and replay['replayed_cells']==36
    summary=rows(OUT/'MODEL_SUMMARY.csv');pairs=rows(OUT/'PAIRED_EFFECTS.csv'); battery=rows(OUT/'PHYSICAL_BATTERY_EFFECTS.csv')
    figdir=ROOT/'report/figures/m6_gate_information';figdir.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(10.7,3.6),layout='constrained'); labels=['Dynamic SiLU','Static SiLU + MLP','Dynamic sigmoid','No gate + MLP'];names=cfg['variants']
    colors=['#6c8dac','#aaaaaa','#a2babb','#d2bca5'];means=[float(next(r for r in summary if r['variant']==v)['dataset_macro_mape_percent']) for v in names]
    axes[0].barh(np.arange(4),means,color=colors);axes[0].invert_yaxis();axes[0].set_yticks(np.arange(4),labels);axes[0].set_xlim(0,2.05);axes[0].set_xlabel('MAPE (%) — mean of 9 CV × seed cells');axes[0].set_title('a   OOF prediction error',loc='left',weight='bold')
    for i,m in enumerate(means):axes[0].text(m+.035,i,f'{m:.4f}',va='center',fontsize=8)
    contrasts=list(cfg['primary_contrasts']);clabels=['Dynamic vs static','Dynamic vs no gate','SiLU vs sigmoid','Static vs no gate']
    for j,c in enumerate(contrasts):
        v=[float(r['gain_pp']) for r in pairs if r['contrast']==c];axes[1].scatter(v,np.arange(len(v))*.035+j-.14,s=14,color='#9099a1',alpha=.8);axes[1].scatter([statistics.mean(v)],[j],s=45,marker='D',color='#325b7e',zorder=3)
    axes[1].axvline(0,color='black',lw=.8);axes[1].axvline(.03,color='#b49258',ls='--',lw=.8);axes[1].set_yticks(range(4),clabels);axes[1].invert_yaxis();axes[1].set_xlabel('MAPE reduction (percentage points)');axes[1].set_title('b   Paired effects (9 per contrast)',loc='left',weight='bold')
    vals=[gates[c]['unique_battery_improved_fraction']*100 for c in contrasts];axes[2].barh(range(4),vals,color='#9fb1bf');axes[2].axvline(50,color='black',ls='--',lw=.8);axes[2].set_yticks(range(4),clabels);axes[2].invert_yaxis();axes[2].set_xlim(0,100);axes[2].set_xlabel('Physical batteries improved (%)');axes[2].set_title('c   Coverage (480 batteries)',loc='left',weight='bold')
    for j,v in enumerate(vals):axes[2].text(v+2,j,f'{v:.1f}',va='center',fontsize=8)
    for ext in ['svg','pdf','png']:fig.savefig(figdir/f'M6_GATE_INFORMATION.{ext}',dpi=300)
    plt.close(fig)
    doc=pymupdf.open(figdir/'M6_GATE_INFORMATION.pdf');doc[0].get_pixmap(matrix=pymupdf.Matrix(1.6,1.6)).save(figdir/'M6_GATE_INFORMATION_PDF_QA.png')
    assert len(doc)==1 and all(name in doc[0].get_text() for name in ['OOF prediction error','Paired effects','Coverage'])
    write(ROOT/'audit/M6_FIGURE_QA.json',{'status':'PASS','pages':len(doc),'backend':'Python matplotlib','svg_editable_text':True,'pdf_embedded_truetype':True,'source_files':['MODEL_SUMMARY.csv','PAIRED_EFFECTS.csv','PHYSICAL_BATTERY_EFFECTS.csv'],'figure_contract':'All four comparisons fail the allocation gate; plot cell-level paired variation and physical battery coverage. Dots are dependent CV-seed cells, not independent samples or confidence intervals.'})
    completion=read(OUT/'M6_COMPLETION.json');completion['delivery_verification']='audit/M6_DELIVERY_VERIFICATION.json';completion['selected_weight_replay']='audit/M6_SELECTED_WEIGHT_REPLAY.json'
    # Add delivery references, retaining all original completion fields.
    write(OUT/'M6_COMPLETION.json',completion)
    wall=0.;overflow=0
    for p in (OUT/'fits').rglob('run_manifest.json'):
        m=read(p);wall+=m['train_wall_s'];overflow+=m['amp_overflow_count']
    lines=['# M6.0 — Gate Information Necessity Audit','',
    '**结论：四项预设比较均为 NO_GO。当前证据不支持把逐 token 动态 z 门控作为电池预测的独立必要机制。**','',
    '## 设计与适用范围','',
    '在原 HUST source-train 的 480 个物理电池上做 3 折 OOF，每折另分内部选择集，3 个种子（2024、42、3407）、4 个变体，共 36 次从头训练。折内训练/选择/assessment 数量为 284/33/163、286/33/161、290/34/156。9 个 source domains：CALCE、ISU_ILCC、MATR、MICH、RWTH、SNL、Stanford_2、Tongji、UL_PUR。',
    '','所有变体 k4、B/C、Δ、每周期 reset scan、SOH100 Anchor、Direct Head、输入、损失及预算相同，均有 631424 个可训练参数。每折统计量只从内层训练集拟合。每次训练依据内部选择集 MAPE 挑 epoch；assessment 在选择后评价一次。交付复算只核验既有选中权重，不用于更换 epoch 或结构。',
    '', '此轮是同来源内部交叉验证，不能视为新的外部泛化检验。M5 使用旧开发集与更多训练电池，本轮结果不能与 M5 的绝对 MAPE 直接配对。',
    '', '## 模型结果','', '| 模型 | 9 个 CV×seed cell 的平均 domain-macro MAPE (%) |', '| --- | ---: |']
    lines += [f"| {r['variant']} | {float(r['dataset_macro_mape_percent']):.6f} |" for r in summary]
    lines += ['', '主统计按原冻结规则对 9 个 cell 等权平均。额外 POOLED_OOF_MODEL_SUMMARY.csv 先对同电池的三个种子平均，再对完整 OOF 的 domain 等权，二者有不同加权方式，不互相替换。', '', '## 预设门槛与匹配比较','',
    '门槛：均值收益 ≥0.03 pp；3/3 折均值为正；≥2/3 种子均值为正；≥7/9 配对为正；≥50% 物理电池改善；无负向折均值；最大 source-domain 回退 ≤0.15 pp。门槛用于研究资源分配，不代表显著性或等价检验。','',
    '| 比较（正值表示后者更好） | 平均收益 pp | 正向配对 | 改善电池 | 状态 |','| --- | ---: | ---: | ---: | --- |']
    for c,g in gates.items():lines.append(f"| {g['first']} → {g['second']} | {g['mean_gain_pp']:+.6f} | {g['positive_pairs']}/9 | {round(g['unique_battery_improved_fraction']*480)}/480 | {g['status']} |")
    lines += ['', '## 机制解释及风险','',
    '- 动态 SiLU 相对静态 SiLU+MLP 平均改善 0.040696 pp，3/3 折和 3/3 种子均值为正，313/480 电池改善；6/9 正向配对未过门槛。只能记录为有方向性但不稳定的结果。',
    '- 动态 SiLU 相对无门控+MLP 平均收益 −0.002839 pp，5/9 正向配对，262/480 电池改善。当前配置没有支持动态门控的独立收益；这不是数学等价性结论。',
    '- Sigmoid 的均值较 SiLU 低 0.014250 pp，但反向比较没有预设 PASS。不能据此宣布 Sigmoid 是新模型。',
    '- 静态 z 初始值为全零，因此首次前向 SiLU(z)=0，主分支输出为零；该初始化与动态门控不同，训练仍有静态 z 梯度，但主分支第一步梯度受到影响。静态比较不能纯粹归因为输入依赖性。保留原实验，禁止按结果改初始化后替换原记录。',
    '- 移除 z 投影后补偿的是普通 token MLP；等参数不等于相同函数空间。动态路径优势缺失可能反映归纳偏置或优化差异。',
    '- 常规 RMSNorm、门控位置及前缀均值门控未被本轮独立检验。起初讨论过前缀均值门控，但最终冻结锁仅含上述四组，不能宣称运行了该组。',
    '- metric_rows/summarize 沿用 M0，CSV/metrics 的 scope 文本仍是 development_source_validation；真实用途以 run_manifest 的 source_train_internal_3fold_oof、assessment ID 哈希与路径为准。这是继承的元数据命名问题，未改写完成文件。',
    '- load_fold 会在内存中保留旧 source-validation 的数组，未把这些电池传入任何训练、选择或 assessment Dataset；因此 old_source_validation_accessed=False 应理解为未被使用或评分，不能解释成磁盘加载器从未读取这些列。NPZ 列解压同样不证明使用了 outer-test；HUST outer-test 没有进入 Dataset 或评估。',
    '- 冻结依据是 preflight 的源码与协议 SHA。执行前未建立 Git 冻结提交；交付提交晚于实验，不能声称有远端预注册。M6 的 source_sha256 未覆盖所有继承依赖；补充交付清单记录实际依赖与 M5 基线一致性。',
    '', '从结构角度：z 影响归一化前的通道方向与符号。统计角度：各 seed/CV cell 共享来源且训练集重叠，不能当 9 个独立外部样本。电池角度：source-domain 与时距收益分化，不支持统一物理退化机制。三者共识是继续审计局部混合的独立收益。',
    '', '## 验证与交付','',
    f"36/36 COMPLETE；{ver['verified_epochs']} epochs；训练累计 {wall:.3f} s；AMP 溢出 {overflow} 次。4 项实现测试通过。独立标准库复算 5760 条 assessment 记录、4 项比较、480 个唯一电池。选中权重全部 FP32 复算，逐电池/总体浮点指标绝对容差 1e-8。pipeline 日志记录 EXIT=0。",
    '', '优势：assessment 未参与早停，物理电池去重且统计量折内拟合。风险：单一 source-train pool、静态门控初始化与补偿函数空间差异、执行前无 Git 冻结提交。数值及门槛结果置信度高；门控必要性或物理机制归因置信度低。',
    '', '## 下一阶段','', 'M7.0 — Local Mixing OOF Necessity Audit：在同一固定 source-train CV 上检验 k4 对 k1+参数补偿的收益，并分别保持动态 SiLU 门控和无门控+MLP条件。必须从头训练、提前冻结门槛并保留负结果。',
    '', '![M6 OOF evidence](figures/m6_gate_information/M6_GATE_INFORMATION.png)','']
    (ROOT/'report/M6_GATE_INFORMATION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('M6_REPORT_AND_FIGURE_DONE',flush=True)
if __name__=='__main__':main()
