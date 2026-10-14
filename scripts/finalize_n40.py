"""N40 report and decision are computed from all actual fits."""
from n40_common import *
from summarize_n40 import collect, pair, gate, main as summarize
import csv,shutil,time


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+''.join(
        '| '+' | '.join(map(str,row))+' |\n' for row in rows)


def main():
    summarize()
    rows=collect();assert len(rows)==32
    screen=[r for r in rows if r['stage']=='screen']
    revision=[r for r in rows if r['stage']=='revision']
    assert len(screen)==24 and len(revision)==8
    decision=gate(rows,'E4R',['E0','E1','E2','E3','E3R','E5'])
    jwrite(OUT/'REVISION_DECISION.json',decision)
    first=json.loads((OUT/'SCREEN_DECISION.json').read_text())
    assert not first['pass'] and not decision['pass'],'This final report applies to actual N40 failed promotion'
    comparisons=[pair(rows,a,b) for a,b in [('E3','E0'),('E3','E1'),('E4','E0'),('E4','E1'),('E4','E2'),
        ('E4','E3'),('E4','E5'),('E4R','E0'),('E4R','E1'),('E4R','E2'),('E4R','E3'),('E4R','E3R'),('E4R','E5')]]
    cwrite(OUT/'PAIRED_COMPARISONS.csv',[{k:v for k,v in r.items() if k!='domain_gains'} for r in comparisons])
    domains=['ISU_ILCC','MATR','Stanford_2','Tongji']
    cells=['E0','E1','E2','E3','E4','E5','E3R','E4R']
    lookup={(r['cell'],r['inner_domain']):r for r in rows}
    values={c:[lookup[c,d]['inner_holdout_mape_percent'] for d in domains] for c in cells}
    means={c:float(np.mean(v)) for c,v in values.items()}
    resource={c:next(r for r in rows if r['cell']==c) for c in cells}
    # N39 D3 is a same-protocol archived reference, not a newly trained N40 cell.
    reference=[]
    for task in TASKS:
        path=ROOT/'results/n39/screen/D3'/taskname(task)/'seed2024/manifest.json'
        row=json.loads(path.read_text())['summary_row']
        reference.append({**row,'source_manifest':str(path.relative_to(ROOT)),
                          'source_manifest_sha256':sha(path),'new_N40_fit':False})
    cwrite(OUT/'N39_D3_ARCHIVED_REFERENCE.csv',reference)
    d3mean=float(np.mean([r['inner_holdout_mape_percent'] for r in reference]))
    mainrows=[]
    for c in cells:
        mainrows.append([c,*[f'{v:.6f}' for v in values[c]],f'{means[c]:.6f}',
            f"{means['E0']-means[c]:+.6f}",str(resource[c]['decoder_params']),str(resource[c]['active_params'])])
    comparisonrows=[[r['candidate']+' vs '+r['control'],f"{r['mean_gain_pp']:+.6f}",
        str(r['positive_domains'])+'/4',f"{r['worst_domain_gain_pp']:+.6f}"] for r in comparisons]
    resources=[]
    for c in cells:
        cr=[r for r in rows if r['cell']==c]
        resources.append([c,f"{np.mean([r['wall_time_seconds'] for r in cr]):.3f}",
            f"{np.mean([r['epochs_ran'] for r in cr]):.2f}",
            f"{np.mean([r['wall_time_seconds']/r['epochs_ran'] for r in cr]):.4f}",
            f"{max(r['peak_vram_bytes'] for r in cr)/2**20:.1f}"])
    with (OUT/'ROUTING_SUMMARY.csv').open(newline='') as f:routing=list(csv.DictReader(f))
    routerows=[[r['cell'],r['task'].split('__inner_')[-1],f"{float(r['joint_gate_mean']):.6f}",
        f"{float(r['mean_horizon_std']):.6f}",f"{float(r['mean_between_battery_std']):.6f}",
        f"{float(r['mean_entropy']):.6f}"] for r in routing]
    best='E3'
    final={'status':'COMPLETE_NO_PROMOTION','actual_training_fits':32,'screen_fits':24,'revision_fits':8,
        'best_observed_cell':best,'mean_mape_percent':means,'screen_decision':first,'revision_decision':decision,
        'three_seed_expansion_run':False,'additional_domain_assessments_run':False,
        'outer_LODO_assessments_run':False,'six_baseline_comparison_run':False,
        'reason':'Both dynamic candidates fail the preregistered comparisons against static and N39 strong controls.',
        'baseline_selected_checkpoint_exact_reproductions':12,'gate_diagnostics_selected_source_validation_inferences':16,
        'confidence':'high for this four-task seed2024 screen; stability beyond this seed unestablished',
        'archived_N39_D3_mean_mape_percent':d3mean,
        'E4_gain_vs_archived_D3_pp':d3mean-means['E4'],
        'all_epochs':sum(r['epochs_ran'] for r in rows),'sum_measured_fit_seconds':sum(r['wall_time_seconds'] for r in rows),
        'paper_SOTA_claim_supported':False,'written_at':time.time()}
    jwrite(OUT/'FINAL_DECISION.json',final)
    for phase in ('screen','revision'):
        for stream in ('stdout','stderr'):
            source=OUT/f'{phase}_{stream}.log'
            shutil.copy2(source,OUT/f'{phase}_{stream}_ARCHIVED.txt')
    report=f'''# N40：Prefix-Conditioned Adaptive Trajectory Refinement

## 结论

**首轮24 fits及唯一修正8 fits全部完成；动态路由没有通过晋级条件。** 四个原 source-internal tasks、seed2024下，静态双分支E3平均MAPE为 **{means['E3']:.6f}%**，动态E4为 **{means['E4']:.6f}%**，E0为 **{means['E0']:.6f}%**。E4相对E0改善 {means['E0']-means['E4']:.6f} pp，但比静态E3恶化 {means['E4']-means['E3']:.6f} pp。

唯一修正将两种路由的softmax温度统一从1改成固定0.1。E4R为 {means['E4R']:.6f}%，仍差于相同温度静态E3R的 {means['E3R']:.6f}%。修正后gate变化更大，预测收益没有随之增强。

**本轮证据支持“双分支静态修正值得关注”，没有支持“prefix动态路由提供独立增益”。** 按预注册规则停止三种子、额外域和完整LODO扩展；六个Baseline及所有旧结果保留。没有新的正式六Baseline比较，也不据此宣称最终论文模型。

## 固定协议与执行

父提交 `28aa19822b3979e244eb6243edcd6ac1f21d13c8`，独立分支 `codex/n40-prefix-adaptive-trajectory-refinement`。任务、数据、K100、RAW+SOH、GlobalConv、四层Transformer、SOH100 Anchor、loss及评价都保持原样。见[结构与公式](ARCHITECTURE.md)、[预注册](PREREGISTRATION.md)。

四个source-internal任务为 outer_HUST/inner_ISU_ILCC、outer_ISU_ILCC/inner_MATR、outer_RWTH/inner_Stanford_2、outer_MATR/inner_Tongji。inner battery数分别142、103、101、69。四域均值为等域平均，不能混用这些source-internal数字与原正式10折结果或其他协议排名。

AdamW LR3e-4、wd1e-4、batch32、最多40epoch、patience10、clip1、原masked query MSE、AMP和shuffle顺序均继承。只以source-validation dataset macro decoded full-future MAPE选checkpoint，inner在选中后评价一次。没有outer测试模型评价。

E0/E1/E2的12个真实训练分别与N39 D0/D1R/D3R精确复现：MAPE差0、selected state hash逐位一致。所有cells的encoder/history初始hash相同；新增读出零初始化，eval初始预测与E0逐位相同。不同模型的dropout消耗不同，后续优化轨迹不被声称相同。

## 逐域主结果

单位为MAPE百分数。改善=E0−当前cell，正数更好。R代表唯一温度修正，不是新种子。

{table(['Cell',*domains,'四域均值','改善pp','Decoder参数','Active参数'],mainrows)}

E3/E4 Decoder参数差0.28%，E4/E5差0.016%。原模型有116,868个兼容性inactive参数，仍保留；表中active排除了这部分。没有用未参与forward的新增参数凑匹配。完整total/active/梯度统计见 `../../results/n40/RESOURCE_SUMMARY.csv` 和各run manifest。

N39原D3增强MLP已有同协议seed2024均值 **{d3mean:.6f}%**。这是旧结果参照，本轮没有重新训练D3。E4相对它仅改善 **{d3mean-means['E4']:+.6f} pp**，不足以证明新路由稳定优于N39最强Decoder。E3相对旧D3改善 {d3mean-means['E3']:+.6f} pp，同样只有一个种子。完整参照来源/hash见 `N39_D3_ARCHIVED_REFERENCE.csv`。

## 严格强对照与负迁移

改善=control−candidate。最差域的负数代表相对该control的负迁移，不是相对E0。

{table(['比较','平均改善pp','正向域','最差域改善pp'],comparisonrows)}

首轮E4仅1/4域优于E1；它相对E3的劣势主要在Tongji（−0.157751 pp）。E3对E0是4/4域正向，但对E1只有2/4，因此不能说它稳定击败最强单分支。

修正E4R在4/4域优于E0，却在0/4域优于原E3，且对E1平均为负。增强门控使Tongji相对E4改善0.105301 pp，同时Stanford_2从4.322184%恶化到4.788535%。温度固定为0.1，没有扫描或挑选更有利域。

预注册晋级要求：对E0平均≥0.05 pp、至少3/4域正向、最差域≥−0.25 pp；对E1/E2/E3/E5每个强对照平均≥0.03 pp且至少3/4域正向。唯一修正还比较了相同温度E3R。两次dynamic候选都失败，原阈值没有改动。详见 `SCREEN_DECISION.json`、`REVISION_DECISION.json`。

## Selected gate行为

统计来自每个selected checkpoint的整个source-validation集，没有用inner或outer标签选择路由。保存每块battery的h50/h100/h200/h500/h1000 gate、corr(g,h)、128个query平均gate、分支实际修正量及entropy。路由forward只接收history pooled representation和固定未来坐标；dataset名称仅用于输出表格。

{table(['Cell','source-internal task','Joint gate均值','平均horizon std','平均跨battery std','Entropy'],routerows)}

首轮E4确实随prefix和horizon变化，但mean gate约0.504–0.507，entropy接近ln2。温度修正后的mean gate约0.537–0.581，跨battery变化明显增大，仍没有击败静态对照。**门控函数存在变化与预测增益是两件不同的证据。** 这些数字不支持“短期信任某专家、长期信任另一专家”的电化学解释，也不证明物理机制。

原诊断使用float32汇总，恒定E3 gate可能出现浮点伪std，相关系数还可能是NaN。原文件/manifest/hash保留；另用固定selected权重在source-validation重算16次诊断，float64汇总且恒定gate的相关系数为null。没有训练、重选checkpoint或增加inner评价。报告采用corrected文件与 `ROUTING_PRECISION_RECEIPT.json`。

## 长期预测

完整未来MAPE仍是唯一主指标。`HORIZON_RESULTS.csv`提供h1–100、h101–500、h501+及h1001+的所有cell/task窗口，窗口都调用原metric_rows的decoded SOH与real SOH>0.01规则。长窗口只有寿命足够的电池可评价，不用局部窗口替代主表，也不根据它筛掉不利域。

## 参数和训练成本

{table(['Cell','平均fit秒','平均epochs','fit秒/epoch','峰值allocated MiB'],resources)}

累计真实训练 {final['all_epochs']} epochs，fit计时总和 {final['sum_measured_fit_seconds']:.3f} 秒。这不是整个工作会话耗时；单fit计时也不包含此前数据装载/初始化。未控制GPU时钟或后台资源，跨阶段墙钟差不直接归因于温度修改；同阶段static/dynamic比较更有意义。softmax温度不增加参数或专家数量。两个专家都执行，不宣称稀疏计算加速。

## 失败原因与创新判断

**实际证据：** 异质双分支与等容量MLP有性能差异；动态路由没有超越静态融合；提升gate变化没有改善主结果；E4对E1仅一个域获益。以上均由真实fits和保存的selected诊断支持。

**理论推测，置信度中/低：** 同时训练的两个修正分支可能互相补偿，早期门控难以辨别“应该由谁修正”；共享pooled summary可能限制精细的专家选择；不同mask和长期目标稀疏性可能导致路由梯度较弱。本轮没有分别验证这些原因，不能把它们写成机制结论。温度修正只排除了“提高当前门控响应即可解决问题”的简单解释。

结构上新增了prefix/time条件化的异质专家、前非线性/前交互FiLM与baseline-preserving粗预测，但这些组成部分都与已有conditional MoE/FiLM思想相关。没有独立、稳定实证收益时，不能将组合命名当作论文创新。文献核对与实际借鉴见[ARCHITECTURE](ARCHITECTURE.md)、`PRIMARY_SOURCE_NOTES.json` 和双引擎原始检索记录。

## 优势、风险与下一阶段

- **优势：** 32 fits完成，12个N39复现精确，原始预测路径及任务固定；static/dynamic/single Decoder参数匹配；负结果和训练后的gate完整保留。
- **风险：** 只有seed2024与四个source-internal tasks，不能声称跨种子稳定或完整LODO泛化；同一组任务用于首轮与唯一修正，修正不算独立确认；时延受资源状态影响；专家分工与物理含义没有被证明。
- **置信度：高**——本轮动态方案没有通过固定晋级条件。**置信度：低**——静态E3是否在正式六Baseline、多种子和完整LODO下有收益，当前没有相应数据。
- **具体模块建议：** 本轮停止继续调gate温度或堆专家。若后续继续架构研究，优先改两个修正生成器的特征/读出分工，并以静态E3作强对照；先复验静态E3的单种子收益，再谈动态路由。此为建议，本轮没有执行新的分工训练或多种子。
- **正式六Baseline比较：** 当前dynamic候选不值得直接扩大主表；用户设定的晋级条件未满足。保留已有六Baseline文件，不编造新协议下的比较。

## 交付和复现

[复现说明](REPRODUCIBILITY.md)给出新输出目录的重新训练入口、缓存依赖和本地selected权重路径。预检确认源码及五个corpus SHA，执行了0个额外fits；不能把预检当成独立重现实验。正式source code、锁配置、32个run记录、逐电池指标、training order、selected state hash、两阶段完整stdout/stderr均交付。

selected权重保留本地 `.cache/n40_states`，raw/cache/权重不上传Git。完成后删除的只有本次resume临时文件；已有实验结果未变更。最终分支推送与remote提交核验在交付检查后完成。

## 拓展思考

静态融合优于同容量单分支，说明“如何组合两类修正特征”仍有研究价值；本轮尚未证明这种价值需要动态选择。

## 你可能想知道

没有三种子或六Baseline新增结果是预注册停止决定，不是实验中断。单种子best cell为E3，正式SADT仍是既有对照；N40没有产生可宣布为最终论文模型的新赢家。
'''
    (ROOT/'report/n40/MAIN_REPORT.md').write_text(report,encoding='utf-8')
    jwrite(OUT/'EXECUTION_RECORD.json',{'status':'ALL_AUTHORIZED_SCREENING_AND_ONE_REVISION_COMPLETE',
        'stages':{'screen':{'fits':24,'lock_sha256':sha(LOCK)},
                  'revision':{'fits':8,'lock_sha256':sha(ROOT/'configs/N40_REVISION_LOCK.json')}},
        'base_n39_commit':'28aa19822b3979e244eb6243edcd6ac1f21d13c8',
        'screen_preregistration_commit':'5575bd44935eac2f21ed3994938826891ed4f6b9',
        'revision_preregistration_commit':'b465379b218182ec807395861178f3e1f0945a5d',
        'decision':'STOP_AFTER_FAILED_DYNAMIC_GATE','all_negative_results_retained':True})
    print(json.dumps({'completed_fits':32,'mean_mape':means,'promotion':False,'epochs':final['all_epochs']}))


if __name__=='__main__':main()
