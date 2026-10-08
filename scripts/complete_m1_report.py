"""Finalize readable M1 report; numerical evidence and original gates unchanged."""
import numpy as np
from verify_m1_delivery import ROOT,OUT,AUDIT,read,rows,audit

def main():
    proof=audit(False); config=read(ROOT/'configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json')
    assert read(AUDIT/'M1_FINAL_SCOPE_AND_DATA_AUDIT.json')['status']=='PASS'
    assert read(AUDIT/'M1_RESUME_REPLAY_AUDIT.json')['status']=='PASS'
    assert read(ROOT/'report/figures/m1_selective_state_audit/QA.json')['status']=='VERIFIED_AFTER_VISUAL_REVIEW'
    gates={s:read(OUT/f'{s}_GATE.json') for s in ('P0','P1')}; mm=rows(OUT/'M1_METRIC_SUPPLEMENT.csv')
    resources=rows(OUT/'M1_RESOURCE_DECOMPOSITION.csv'); ds=rows(OUT/'M1_FEATURE_PERTURBATION_SUMMARY.csv')
    capacity=read(AUDIT/'M1_ARCHITECTURE_AUDIT.json')['architectures']; proc=read(AUDIT/'M1_PROCESS_STATUS.json')
    def metric(v,key): return float(next(r for r in mm if r['variant']==v and r['metric']==key)['four_fold_battery_first_seed_mean'])
    def macro(v): return metric(v,'mape_percent')
    lines=['# M1.0 — Selective State Necessity and Degradation Information Audit','',
        '**DONE：P0 48/48、P1 48/48；96 次真实训练和完整审计完成。P0=NO_GO，P1=NO_GO，P2=NOT_RUN_UPSTREAM_GATE_FAILED。**','',
        f"**当前证据不支持跨周期 SSM 递推的独立收益：R2_SPLIT={macro('R2_SPLIT'):.6f}%，R2_NO_SSM={macro('R2_NO_SSM'):.6f}%，R2 相对 reset 对照 gain={gates['P0']['comparisons'][2]['mean_gain_pp']:+.6f} pp，仅 6/12 正配对。**",
        'R2 对逐 token MLP 和局部卷积均有收益，但这一事实不能定位到长程状态递推；保留 Mamba 非递推结构的 reset 对照足以推翻本轮的递推增益研发门槛。没有做等效性检验，不声称两模型统计等效或所有状态模型无效。','',
        '所有数字均为 **source-validation development evidence**；没有新的 outer LODO 或 Na/Zn 结果。','',
        '## PLAN','',
        '第一性原理：性能归因要求先移除被主张的机制而保持其他路径，再比较可观测信息的表示；跨周期 SSM carry、局部卷积、当前 token 的非线性门控和读出交互是不同机制。',
        '模型视角以官方 scan-only reset 隔离 carry；统计视角核验物理电池重用、三种子和开发集选模；工程视角核验官方依赖、数值误差、串行恢复及完成产物。','',
        '训练前冻结：K100 RAW+SOH；原 cycle encoder、SOH100 anchor、learned position、masked mean pooling、128-query 原 direct head、5000 点插值；四 source-validation 配置 HUST/ISU_ILCC/RWTH/MATR，三种子 2024/42/3407。',
        'AdamW lr3e-4、wd1e-4、B32、clip1、AMP FP16 且 loss 先转 FP32；验证/选模 FP32；最多40 epoch、patience10；无 pretraining/restart。P0/P1各48次新拟合，P2至多条件式追加48次。',
        '每项比较均要求平均 gain≥0.03 pp、至少9/12正配对、2/3正seed均值、3/4正配置均值、最坏配置平均回退≤0.15 pp。所有比较必须通过。该门槛借用既有N13研究资源幅度与一致性规则，在M1训练前制定，不是显著性或逻辑必要性定理。',
        'P1在P0全部完成后运行，即使P0失败仍可审计表示；P2仅在P0/P1全部比较通过且完整性通过后才实现。门槛未因任何结果修改。','',
        '## EXECUTED：实际完成与来源','',
        f"正式拟合96次、实际{proof['total_epochs']} epoch；训练循环 wall 总和{proof['training_loop_wall_s']:.2f}s。正式流水线历时{proc['ended_at']-proc['started_at']:.2f}s，单GPU、一次attempt、exit0。前者包含选模/保存，后者还包含数据加载、诊断和profiling；不含此前环境修复。",
        'WSL Ubuntu、Python3.12、torch2.8.0+cu126、mamba-ssm2.3.2.post1、causal-conv1d1.7.0、RTX4060 Laptop8GiB。全部主实验使用官方 CUDA/Triton 算子，无替代 Mamba。',
        '预检23 PASS、0 FAIL、0 ERROR、0 SKIP。最初布局及数值容差检查失败日志均保留；最终修复普通/重置路径共用 contiguous convolution 输入，并量化官方 tensor-core 点积与逐元素 FP32 参考误差。reset 非对角项严格为零、远距离依赖消失而局部依赖保留、AMP反向及同权重融合/分步前向一致性均通过。',
        f"科学执行源码提交为 `{proof['source_commit']}`；后续仅增加审计、图表、报告和交付。所有fit的source/lock hash、原始selected权重SHA和源码commit字节均已核验。",
        '96个COMPLETE、逐epoch历史、per-battery验证结果、所选epoch均已复核。跨P0/P1的12个配置/种子组共享encoder/head初始化、原始data lineage、优化协议和共同epoch批次顺序。',
        '完成后实际执行 pipeline --resume，exit0；768个正式cell轻量证据文件字节未变，未重复训练。小批次真实smoke及resume均保持1epoch、SMOKE_ONLY且无COMPLETE，不计正式预算。','',
        '```bash','python scripts/run_m1_state_audit.py --preflight','python scripts/run_m1_state_audit.py --smoke --resume',
        'python scripts/supervise_m1_pipeline.py','python scripts/run_m1_state_audit.py --stage pipeline --resume',
        'python scripts/verify_m1_delivery.py','python scripts/check_m1_final_safety.py','python scripts/describe_m1_evidence.py',
        'python scripts/plot_m1_state_audit.py','```','',
        '## P0：递推必要性','',
        '|模型|三seed四配置MAPE %|active requires_grad参数|相比R2参数差|跨周期SSM carry|',
        '|---|---:|---:|---:|---|']
    for v in config['P0_variants']:
        p=capacity[v]['active_trainable_parameters']; lines.append(f"|{v}|{macro(v):.6f}|{p}|{(p-631440)/631440*100:+.6f}%|{'有' if capacity[v]['SSM_carry'] else '无'}|")
    lines+=['','MLP/CNN hidden=456，仅按无标签容量网格选择，参数误差分别0.043076%/0.362346%。LOCAL_CONV为四层k4 causal depthwise conv，history receptive field13。等参数不等函数类。',
        'R2_SPLIT与R2_NO_SSM同官方分步计算路径，同初始权重；NO_SSM只给scan传递逐cycle独立seq_idx，conv连续，不重置local history。仍保留输入投影、当前token B/C/dt、D skip、门控norm及输出投影；16个A_log因无carry而不起作用，冻结并单列。',
        '本轮未重训Transformer R0；M0的R0/Mamba数字仅历史背景，主机制比较全部来自本轮新训练，不把跨轮均值作为严格matched结果。','',
        '## P1：退化信息归因与范围','',
        '|模型|三seed四配置MAPE %|adapter参数|', '|---|---:|---:|']
    for v in config['P1_variants']: lines.append(f'|{v}|{macro(v):.6f}|4416|')
    lines+=['','描述符严格复用N13：最近20斜率、最近50斜率、最近20减此前20的斜率变化，encoded SOH slope×1000，全部只用前100周期。它们是已有输入的确定性摘要，没有新增观测。',
        '本轮把条件化控制具体化为对pooling后的state representation进行FiLM读出交互：ADD=h+(a+tanh(b))/sqrt2；FILM=h+(a*h+tanh(b))/sqrt2。相同3→16→256 adapter、zero-start输出层、相同预测头。',
        '**P1是表示/读出条件化，未修改SSM内部状态转移。真正退化条件化selective update的有效性为UNKNOWN/P2_NOT_RUN，不能把FiLM收益写成该机制已成立。**',
        'ZERO/FULL具有相同实例参数和requires_grad计数；ZERO输入为零使首层48个输入权重不影响输出。因此“同容量”在此指同架构/名义训练参数，并不意味着相同函数有效自由度。此限制单列而非隐去。','',
        '## 全部配对门槛与负结果','',
        '|阶段|candidate vs baseline|平均gain pp|正pair|正seed均值|正配置均值|最坏平均回退 pp|结果|',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for stage in ('P0','P1'):
        for c in gates[stage]['comparisons']:
            lines.append(f"|{stage}|{c['candidate']} vs {c['baseline']}|{c['mean_gain_pp']:+.6f}|{c['positive_pairs']}/12|{sum(g>0 for g in c['seed_gains_pp'].values())}/3|{sum(g>0 for g in c['fold_gains_pp'].values())}/4|{c['worst_fold_regression_pp']:.6f}|{'PASS' if c['pass'] else 'NO_GO'}|")
    lines+=['','P0 reset比较未通过幅度、正pair与正配置要求：ISU_ILCC平均−0.011454 pp，RWTH−0.000473 pp；seed2024平均−0.009669 pp。对MLP/CNN的12/12胜出不能覆盖该负结果。',
        'P1三项平均幅度全部不足0.03pp；ADD_FULL还只有7/12正pair。其HUST配置平均回退0.026250pp。FiLM_FULL虽是本轮最低总体MAPE，仍不能绕过预注册的机制门槛。','',
        '|seed|配置|R2 vs MLP pp|R2 vs conv pp|R2 vs reset pp|ADDfull vs zero pp|FiLMfull vs zero pp|FiLMfull vs ADDfull pp|',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    comparisons=gates['P0']['comparisons']+gates['P1']['comparisons']
    for seed in config['seeds']:
        for fold in config['folds']:
            gains=[next(p['gain_pp'] for p in c['pairs'] if p['fold']==fold and p['seed']==seed) for c in comparisons]
            lines.append('|'+str(seed)+'|'+fold+'|'+'|'.join(f'{v:+.6f}' for v in gains)+'|')
    lines+=['','## 推理信息敏感性','',
        '|扰动|ADD_FULL error增加 pp|正pair|FILM_FULL error增加 pp|正pair|', '|---|---:|---:|---:|---:|']
    for perturb in config['P1_diagnostics']:
        a=next(r for r in ds if r['variant']=='ADD_FULL' and r['perturbation']==perturb)
        b=next(r for r in ds if r['variant']=='FILM_FULL' and r['perturbation']==perturb)
        lines.append(f"|{perturb}|{float(a['mean_error_increase_pp']):+.6f}|{a['positive_pairs']}/12|{float(b['mean_error_increase_pp']):+.6f}|{b['positive_pairs']}/12|")
    lines+=['','ZERO模型全部扰动的error变化精确为0。FULL模型最近20周期趋势敏感性最一致，但仍只表明已训练读出使用它；零置可能构成分布扰动，未作逐信号重训，不证明独立必要性或应进入SSM更新。',
        'DOMAIN_PERMUTE按原val顺序、B32、每domain组内roll(1)，不是整个验证域的任意随机排列；单元素组保持不变，逐cell支持数见M1_DOMAIN_PERMUTATION_SUPPORT.csv。','',
        '## Horizon、误差与source-domain风险','',
        f"验证集共有{proof['unique_validation_batteries']}节物理电池，四配置累计{proof['fold_battery_appearances']}次出现（52/42/51/46）；这些出现次数、seed和配置不能当独立随机样本。先电池内平均seed，再source-domain等权、配置等权。",
        '|指标|R2_SPLIT|R2_NO_SSM|TOKEN_MLP|LOCAL_CONV|覆盖次数（去除seed重复）|', '|---|---:|---:|---:|---:|']
    for key in ('mape_percent','mae','rmse','signed_bias','relative_bias_percent','h50_mape_percent','h100_mape_percent','h200_mape_percent','h400_mape_percent','long_mape_percent'):
        vv=[metric(v,key) for v in ('R2_SPLIT','R2_NO_SSM','TOKEN_MLP','LOCAL_CONV')]
        support=next(r['fold_battery_appearances'] for r in mm if r['variant']=='R2_SPLIT' and r['metric']==key)
        lines.append('|'+key+'|'+'|'.join(f'{v:.6f}' for v in vv)+'|'+support+'|')
    lines+=['','h50/100/200/400为未来累计区间；long为未来>400，只有122次可用电池出现，不与191次全体直接解释为等样本寿命效应。所有tau点定义、bias、domain风险和覆盖数保留在METRIC/FOLD_METRIC/DOMAIN_METRIC_SUPPLEMENT CSV。','',
        '|配置|R2 source域间std %|reset source域间std %|R2最大域风险 %|reset最大域风险 %|', '|---|---:|---:|---:|---:|']
    bf=rows(OUT/'P0_BATTERY_FIRST_MEANS.csv')
    for f in config['folds']:
        a=next(r for r in bf if r['variant']=='R2_SPLIT' and r['fold']==f); b=next(r for r in bf if r['variant']=='R2_NO_SSM' and r['fold']==f)
        lines.append(f"|{f}|{float(a['risk_std_percent']):.6f}|{float(b['risk_std_percent']):.6f}|{float(a['risk_max_percent']):.6f}|{float(b['risk_max_percent']):.6f}|")
    lines+=['','std是不同source域风险的描述标准差，不是置信区间。','',
        '## 实测资源','',
        '|模型|稳态epoch中位 s|loader中位 s|forward/backward中位 s|B1/B16/B32完整轨迹 ms|B32 batteries/s|最大allocated/reserved GiB|',
        '|---|---:|---:|---:|---|---:|---|']
    for v in config['P0_variants']+config['P1_variants']:
        rr=[r for r in resources if r['variant']==v]
        med=lambda k:float(np.median([float(r[k]) for r in rr]))
        timing='/'.join(f'{med(f"B{n}_median_ms"):.3f}' for n in (1,16,32))
        lines.append(f"|{v}|{med('steady_epoch_median_s'):.4f}|{med('loader_median_s'):.4f}|{med('forward_backward_median_s'):.4f}|{timing}|{med('B32_batteries_per_s'):.1f}|{max(float(r['peak_allocated_GiB']) for r in rr):.3f}/{max(float(r['peak_reserved_GiB']) for r in rr):.3f}|")
    lines+=['','推理为FP32、K100、完整5000点轨迹；每cell使用新建相同seed CPU generator生成同shape合成输入，5次预热、30次同步计时，表为12个profile中位。没有单独保存合成输入bytehash；相同生成规则已在冻结源码中审计。',
        '这是单设备顺序测量，未随机交叉控制温度/时钟/cache；reset仍调用官方scan，不能把其耗时直接解释为递推的纯算力成本。allocated/reserved峰值含首epoch，reserved还受既有allocator cache影响；稳态epoch排除首epoch。','',
        '## DONE 与 P2 停止边界','',
        'P0/P1全部正式拟合与本轮冻结审计完成。P2状态为 **NOT_RUN_UPSTREAM_GATE_FAILED**，追加训练0次，未实现退化条件化状态转移。符合用户“前两阶段表明递推有独立价值才进入结构修改”的顺序。',
        'P1所做FiLM仅是pooled表示条件化。SSM内部退化信号控制、物理机制真值、outer LODO表现、哪些信号严格必要，均为UNKNOWN/NOT_RUN。',
        '当前适合保留的是“Mamba式非递推局部路径在本开发协议中表现良好”这一有限观察；增益到底来自哪个投影、门控、norm或pooling部件仍未归因，不能包装为长程退化记忆机制。','',
        '## 优势','',
        '同输入、同anchor/head、共享初始化/数据/批次顺序；官方scan-only reset保留local conv；无标签容量搜索；三seed与训前门槛；独立96权重/文件/指标核验、真实resume验证；负结果全部保留。','',
        '## 劣势（风险）','',
        '等名义参数不等函数类或有效自由度；ZERO首层48权重功能不活跃；开发validation复用并选模；56电池在四配置重复；三seed仅检查优化稳定性；reset是干预状态可用性；P1不是transition条件化；无独立outer、物理机制或显著性证据。','',
        '## 泄漏边界与来源修正','',
        'canonical原始corpus/splits只读，最终SHA与预检及M0一致；归一化只用source-train。NPZ临时解压完整列后立即只复制source索引；held-out target不进入Dataset/指标/绘图，不加载EOL，不写持久fold cache。全部图只使用source-validation或合成输入。',
        'M0源码/配置/结果未修改；local main无M1期间reflog更新。来源记录曾把M0的remote-main SHA误标为local main，已通过ref/reflog修正并保留说明；这不涉及科学父提交、数据、训练源码、门槛或结果。',
        '不主张Mamba普遍优于Transformer、SSM普遍无效、统计等效、获得SEI/LLI/LAM/knee物理状态、FiLM已实现选择性更新或N13信号因果必要。','',
        '## 交付与复核','',
        '主要证据：M1_PREFLIGHT/TEST_RESULTS/ARCHITECTURE/CAPACITY_GRID；P0_GATE/P1_GATE/P2_GATE/M1_COMPLETION；M1_FINAL_ARTIFACT_AUDIT、M1_RESUME_REPLAY_AUDIT、M1_FINAL_SCOPE_AND_DATA_AUDIT。',
        '四张独立图已导出editable SVG/PDF/PNG300dpi，源CSV和Python脚本齐备；全部PNG/PDF渲染检查完成。',
        '本机保留每cell selected_model.pt/resume.pt；Git和轻量ZIP不收权重/原始数据/cache。可用stdlib verify_m1_delivery.py --evidence-only独立核验包内指标/文件/门槛；该模式明确不核验未包含的权重，也不等于外部机器已重训。','',
        '## 拓展思考 / 你可能想知道','',
        '下一步若继续研究，应先预注册非递推Mamba局部投影/门控的matched归因，或重新定义确需历史递推的可观测任务；这只是后续研究方向，本轮没有启动额外实验。',
        '置信度：本机完成状态、哈希和开发集描述结果高；“递推研发门槛未满足”的当前协议内判断高；哪个局部部件造成收益仍UNKNOWN；跨域泛化和物理状态解释低。没有统计依据的百分比不提供。','',
        '官方参考：[Mamba2 implementation](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)。实际安装源码身份见preflight及manifest。','']
    (ROOT/'report/M1_SELECTIVE_STATE_AUDIT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Final M1 report written: P0/P1 complete, P2 stopped by frozen gates')
if __name__=='__main__': main()
