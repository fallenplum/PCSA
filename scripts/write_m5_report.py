"""Chinese report from completed, verified M5 evidence; no adaptive design."""
import csv
import json
import statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/m5_local_gating"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def rows(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def table(head, rr):
    return "|"+"|".join(head)+"|\n|"+"|".join("---" for _ in head)+"|\n"+"\n".join("|"+"|".join(map(str,r))+"|" for r in rr)


def main():
    done=read(OUT/"M5_COMPLETION.json")
    assert done["status"]=="DONE" and done["formal_fits"]==48
    assert read(ROOT/"audit/M5_PROCESS_STATUS.json")["status"]=="EXIT_ZERO"
    replay=read(ROOT/"audit/M5_SELECTED_WEIGHT_REPLAY.json")
    assert replay["status"]=="PASS" and replay["selected_cells"]==48
    verification=read(ROOT/"audit/M5_DELIVERY_VERIFICATION.json")
    assert verification["status"]=="PASS" and verification["weights_verified"]
    cfg=read(ROOT/"configs/M5_LOCAL_GATING_LOCK.json")
    gates=read(OUT/"MECHANISM_GATES.json")
    models=rows(OUT/"MODEL_SUMMARY.csv")
    names=["LOCAL_GATE_ON","LOCAL_GATE_OFF","GATE_LOCAL_ON","GATE_LOCAL_OFF","MAIN_LOCAL","MAIN_GATE","INTERACTION_LOCAL_GATE"]
    labels={"LOCAL_GATE_ON":"Local｜Gate on（B−A）","LOCAL_GATE_OFF":"Local｜Gate off（D−C）",
        "GATE_LOCAL_ON":"Gate｜Local on（C−A）","GATE_LOCAL_OFF":"Gate｜Local off（D−B）",
        "MAIN_LOCAL":"Local 主效应","MAIN_GATE":"Gate 主效应","INTERACTION_LOCAL_GATE":"Local × Gate 协同（B+C−A−D）"}
    model_table=table(["组","MAPE %","训练参数","h50 %","h400 %","long %"],[(r["variant"],f"{float(r['dataset_macro_mape_percent']):.6f}",r["active_trainable_parameters"],
        f"{float(r['h50_mape_percent']):.6f}",f"{float(r['h400_mape_percent']):.6f}",f"{float(r['long_mape_percent']):.6f}") for r in models])
    effects_table=table(["检验","gain pp","正配对","正配置","正种子","去重电池改善","门槛"],[(labels[n],f"{gates[n]['mean_gain_pp']:+.6f}",f"{gates[n]['positive_pairs']}/12",f"{gates[n]['positive_fold_means']}/4",f"{gates[n]['positive_seed_means']}/3",f"{100*gates[n]['unique_battery_improved_fraction']:.1f}%",gates[n]["status"]) for n in names])
    folds_table=table(["检验",*cfg["folds"],"最大 source 域回退 pp","未通过条件"],[(labels[n],*(f"{gates[n]['fold_mean_gain_pp'][f]:+.6f}" for f in cfg["folds"]),f"{gates[n]['maximum_source_domain_mean_regression_pp']:.6f}",", ".join(k for k,v in gates[n]["checks"].items() if not v) or "无") for n in names])
    decisions=[]
    for n in ["GATE_LOCAL_ON","GATE_LOCAL_OFF","MAIN_GATE","INTERACTION_LOCAL_GATE"]:
        g=gates[n]
        decision="达到冻结的稳定收益门槛" if g["status"]=="PASS" else "未达到冻结的稳定收益门槛"
        decisions.append(f"- **{labels[n]}：{decision}**；gain={g['mean_gain_pp']:+.6f}pp，{g['positive_pairs']}/12配对正，{g['positive_fold_means']}/4配置均值正，去重电池改善{100*g['unique_battery_improved_fraction']:.1f}%。")
    # Observational trace aggregation: equal seeds, containing folds and physical IDs.
    traces=rows(OUT/"GATE_NORMALIZATION_TRACES.csv")
    trace_summary=[]
    fields=["silu_z_negative_fraction","silu_z_channel_std_mean_over_cycles","silu_z_temporal_std_mean_over_channels","gated_vs_plain_cosine_mean","pre_norm_rms","gated_pre_norm_rms","plain_post_norm_rms","gated_post_norm_rms"]
    for v in cfg["variants"]:
        rr=[r for r in traces if r["variant"]==v]
        for layer in range(4):
            subset=[r for r in rr if int(r["layer"])==layer]
            unique={b:[r for r in subset if r["battery_id"]==b] for b in {r["battery_id"] for r in subset}}
            trace_summary.append({"variant":v,"layer":layer,"unique_batteries":len(unique),**{k:st.mean(st.mean(float(r[k]) for r in br) for br in unique.values()) for k in fields}})
    with (OUT/"GATE_TRACE_SUMMARY.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(trace_summary[0])); w.writeheader(); w.writerows(trace_summary)
    trace_table=table(["组/层","SiLU(z)<0比例","通道std","周期std","门控/普通归一化cos","门控前RMS","门控后RMS"],[(f"{r['variant']}/{r['layer']+1}",f"{100*r['silu_z_negative_fraction']:.1f}%",f"{r['silu_z_channel_std_mean_over_cycles']:.4f}",f"{r['silu_z_temporal_std_mean_over_channels']:.4f}",f"{r['gated_vs_plain_cosine_mean']:.4f}",f"{r['plain_post_norm_rms']:.4f}",f"{r['gated_post_norm_rms']:.4f}") for r in trace_summary if r["variant"] in ("A","B")])
    h=rows(OUT/"HORIZON_EFFECTS.csv")
    horizon_table=table(["检验","时距","gain pp","正配对","正配置"],[(labels[r["contrast"]],r["horizon_metric"],f"{float(r['mean_gain_pp']):+.6f}",f"{r['positive_pairs']}/12",f"{r['positive_fold_means']}/4") for r in h if r["contrast"] in ("GATE_LOCAL_ON","GATE_LOCAL_OFF","INTERACTION_LOCAL_GATE")])
    conflicts=rows(OUT/"SHORT_LONG_BATTERY_EFFECTS.csv")
    conflict_table=table(["检验","短长均有支持电池","短长符号相反","短长都改善"],[(labels[n],len(rr:= [r for r in conflicts if r["contrast"]==n]),sum(r["opposing_signs"]=="True" for r in rr),sum(r["both_improved"]=="True" for r in rr)) for n in names])
    support=rows(OUT/"HORIZON_SUPPORT.csv")
    counts={field:sum(int(r["supported_batteries"]) for r in support if r["horizon_metric"]==field) for field in {r["horizon_metric"] for r in support}}
    inherited=read(ROOT/"results/m4_local_selective_mixing/MECHANISM_GATES.json")
    history_table=table(["组件","当前证据","可主张范围"],[
        ("跨周期 SSM carry","M1源验证已有匹配消融；本轮全部reset","M5不检验完整SSM，不能推及其他任务/长上下文"),
        ("局部 k4",f"M4 MAIN_LOCAL {inherited['MAIN_LOCAL']['mean_gain_pp']:+.6f}pp/PASS；完整条件LOCAL未过",f"M5 MAIN_LOCAL {gates['MAIN_LOCAL']['mean_gain_pp']:+.6f}pp/{gates['MAIN_LOCAL']['status']}；依上下文判断"),
        ("B/C输入乘性路径",f"M4整条路径 {inherited['BC_INPUT_PRODUCT']['status']}，乘积vs加性 {inherited['BC_PRODUCT_VS_ADD']['status']}","不支持稳定独立收益；非普遍无效"),
        ("动态 softplus Δ",f"M4 dynamic {inherited['DELTA_DYNAMIC']['status']}，vs sigmoid {inherited['DELTA_SELECTIVE_VS_SIGMOID']['status']}","reset环境中为正选择系数，非已验证物理退化时钟"),
        ("z门控路径",f"M5 Gate|local on {gates['GATE_LOCAL_ON']['status']}，off {gates['GATE_LOCAL_OFF']['status']}","相对当前容量补偿形式的重训条件收益"),
        ("Local×Gate",gates['INTERACTION_LOCAL_GATE']['status'],"交互必须独立过门槛，不能从两个正主效应推出"),
        ("RMSNorm本身、门控放置位置","UNKNOWN","本轮所有组保留RMSNorm，未做位置控制"),
        ("Encoder/Position/Pooling/Direct Head","本轮全部保持相同","剩余收益不能自动归给未消融组件")])
    exclusion=read(ROOT/"audit/M5_INITIAL_PARTIAL_EXCLUSION.json")
    passed=", ".join(done["passed_contrasts"]) or "无"
    gate_confidence="中（当前匹配开发集证据）" if any(gates[n]["status"]=="PASS" for n in ("GATE_LOCAL_ON","GATE_LOCAL_OFF","MAIN_GATE")) else "低（当前未通过稳定收益门槛）"
    text=f"""# M5.0 — Local Gating Necessity Audit

**完成48/48次从头训练、四source-validation配置、三种子；通过冻结门槛：{passed}。**

## 核心结果

{chr(10).join(decisions)}

以上是相对特定容量匹配对照的开发集结论，不是数学必要性、显著性、等效性或外部泛化证明。平均收益与完整模型条件收益分开报告；负结果照常保留。

## Mamba2结构的实际分解

全路径为：单循环 RAW+SOH 编码 → learned cycle position → 四层 residual mixer → masked mean pooling → Direct Head → SOH100 anchor 一次。跨周期时序交互与单token非线性是不同的可检验贡献。

每层 input projection 分出 z(256)、x(256)、B(64)、C(64)、dt(4)。k4 depthwise causal convolution 同时处理 x/B/C 共384通道并接 SiLU；z、dt 来自当前层当前token，不经过这条卷积。ngroups=1，四个SSM head、每head64通道。

本轮每周期独立 seq_idx 重置 SSM carry，因此官方SSD公式化为：

`g_t = B_t·C_t`；`delta_t,h = softplus(dt_t,h + bias_h)`；

`y_t,h = x_t,h * (D_h + delta_t,h * g_t)`。

此时 A_log 不影响跨周期状态，已冻结；B·C 是当前周期标量，Δ产生四个head选择系数。该结构仍是输入依赖变换，不能称为已验证的跨周期状态记忆。

安装版本的 `norm_before_gate=False`：

`v_t = y_t * SiLU(z_t)`；`n_t = gamma * v_t / sqrt(mean(v_t²)+eps)`；

`mixer_output = W_out n_t + active token compensators`。

eps=1e-5，gamma为256个归一化权重。**先门控再RMSNorm**与先RMSNorm再门控不同。共同的正幅度可被归一化近似抵消，通道相对权重和符号保留；SiLU(z)允许负数，因此不是严格[0,1]门控，也不能直接解释成“保留概率”。这一推导只说明可能的功能，不证明预测收益。[官方实现](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)，实际版本及源SHA见 INITIAL_STATES/PREFLIGHT。

四层k4的最大局部感受野为13周期，k1为1；最终pooling仍汇聚100周期，因而“无跨周期递推/无局部卷积”不意味着模型只看最后一个周期。Cycle encoder内部的曲线卷积沿单循环采样点运行，不能误当作跨循环混合。

## 匹配设计与真实执行

A=k4+原门控；B=k1+token MLP4+原门控；C=k4+普通RMSNorm+token MLP128；D=k1+两种补偿+普通RMSNorm。普通RMSNorm使用同一个官方kernel的z=None，归一化gamma/eps保持相同。C/D删除每层256×128的z投影，以每层128→128→128无bias SiLU MLP恰好补偿32768权重。B/D的局部补偿继承M4，最大容量误差0.0811%。所有补偿逐token，无额外跨循环信息。

其他B/C、Δ、D、输出投影、block LayerNorm/residual、dropout、输入、position、pooling、anchor、head、query grid完全保持协议。48次全部从scratch，未以M4所选权重初始化。16项预检PASS且0fail/error/skip；A/B与M4对应模型初始完整base state及FP32前向逐位一致，C/D实际训练参数均有有限非零梯度；初始化不改变CUDA dropout RNG。各组同一fold/seed共享encoder/head初始哈希及共同epoch批次顺序。

原始canonical源数据只读，统计仅source-train拟合，train/validation ID与M1/M4谱系一致；outer test索引不进入统计、Dataset、训练或评估。AdamW lr3e-4/wd1e-4，B32，40epochs/patience10，clip1；AMP FP16训练前向，FP32 loss与source-validation评估；同domain-macro未来MAPE选epoch。不同早停epoch不等于预算不匹配。

有效训练{done['epochs']}epochs，训练循环wall总和{done['training_wall_total_s']:.2f}s，AMP同batch降scale重试{done['amp_overflow_count']}次，正式流水线最终exit0。选定权重全部48次重新构建并FP32评估，完整初始state身份一致、逐电池MAPE误差<1e-8；独立stdlib核验复算7项对照与所有门槛。

初次汇总脚本有一处遗留旧组名，仅涉及最终完成字段；模型、优化器、容量、损失、门槛未变。修复前首个部分fit的{exclusion['completed_epochs']}epochs归档排除、无COMPLETE；重新冻结源码并从头执行全部48正式fit。归档不删除且不计入收益/有效训练预算，smoke仅SMOKE_ONLY。

源码执行冻结提交 `{read(ROOT/'audit/M5_EXECUTION_SOURCE_COMMIT.json')['head']}`；协议见[M5训前协议](M5_LOCAL_GATING_PROTOCOL.md)。模型、统计和工程三个审计视角均要求“运行正确”“稳定收益”“物理解释”分别成立，互不替代。

## 四组误差与容量

{model_table}

MAPE按source域、配置、seed等权。h50/h100/h200/h400是预测起点后累计区间；long是>400。短区间配置出现数{counts['h50_mape_percent']}，long出现数{counts['long_mape_percent']}，后者只含长度足够的电池；不能把短长期总体值当作同覆盖。

## 条件、主效应与协同

{effects_table}

gain>0表示组件启用降低MAPE；协同=B+C−A−D，正表示在局部存在时门控的收益更大。七项检验各自过门槛。平均gain≥0.03pp、4/4配置均值正、≥9/12配对正、≥2/3种子均值正、≥50%去重电池改善、配置均值最大回退≤0、source域均值最大回退≤0.15pp；均沿用M4并在本轮训练前固定。

## 配置与source域风险

{folds_table}

每项source域gain详见MECHANISM_GATES.json，模型各source域风险见SOURCE_DOMAIN_METRICS.csv。某项未过不允许用其他配置、更改门槛或重选种子补救。

## 时距与逐电池覆盖

{horizon_table}

{conflict_table}

共{done['unique_validation_batteries']}个去重物理电池、{done['four_fold_battery_appearances_without_seed_repeats']}次配置出现。先平均seed、再平均包含该电池的配置；逐电池收益与短長冲突保留为完整CSV。短長冲突仅在该电池同时有两段支持的配置内配对，不将无长期标签编码为零。逐电池均值不能替代source域等权主指标。

## 门控被如何使用：描述性检查

{trace_table}

每个电池×层先平均seed及重复配置，再对56个物理ID等权。门控/普通归一化cos在同一个已训练 y、gamma 上计算，只用于描述门控改变通道方向的程度；**不是训练后删门控得到的性能消融**。RMS、通道std、周期std或负门控比例不直接证明独立收益，更不能证明门控识别了SEI/LLI/LAM或退化状态。C/D补偿MLP的输出/RMS比记录在GATE_COMPENSATOR_TRACES.csv，使用非零同样不代表必要。

![条件收益和电池覆盖](figures/m5_local_gating/M5_EFFECTS_AND_BATTERY_COVERAGE.png)

![四组误差和时距](figures/m5_local_gating/M5_FACTORIAL_AND_HORIZONS.png)

图中12配对点、4配置圈、总体菱形均为描述性数据，非置信区间。绿色仅表示全部冻结门槛通过。PNG/SVG/PDF、源CSV和Python脚本保留。

## M1—M5机制账本

{history_table}

无法将若干局部对照的收益简单相加，宣称已经解释了 Mamba2 相对Transformer的全部优势：有交互、不同功能类、开发集复用，且M5不同时重新训练Transformer或完整carry模型。

## 优势、劣势（风险）与置信度

优势：重新训练的2×2全因子；精确补偿z投影容量，局部差异小于0.1%；共享输入/anchor/head/选择预算；三种子；source域风险、时距和去重电池覆盖；实际权重重放、独立复算、已完成文件哈希和远端推送验证。

劣势：MLP补偿改变函数类、初始化幅度与表示方式，等参数不等有效自由度；只能判断本对照是否需要z门控路径。所有组保留RMSNorm，未区分归一化本身或门控位置。全部使用reset SSD核，不能外推完整SSM或其他长序列任务。四配置反复用于开发及选epoch，三种子不能消除样本依赖或开发集选择偏差；56电池也不是56个独立域。没有新增外部检验或显著性/等效性设计。

置信度：执行/文件身份/数值复算**高**；Gate独立收益**{gate_confidence}**；物理退化归因和独立外部泛化**低/未检验**。拒绝把门控活动统计当作因果证据。

## 停止边界、复现与推送

本轮不新设计Horizon Correction、退化状态模块或新损失，不调整容量/趋势窗口/训练预算。不访问outer test/Na/Zn，source-train OOF未执行。后续结构只能依已通过的具体条件或交互另行冻结，未通过项保留NO_GO，不转写成“普遍无效”。

运行入口：`scripts/run_m5_local_gating.py --preflight`；小样本 `--smoke --variant C --resume`；正式 `scripts/supervise_m5_pipeline.py`；重放 `scripts/replay_m5_selected_models.py`；审计 `scripts/verify_m5_delivery.py`（完整本机权重）或 `--evidence-only`（不验证权重）。后者可复算轻量证据，但不能证明他人环境重训成功。

分支 `codex/m5-local-gating-necessity-audit`，PCSA仓库。Git保存代码、冻结协议、完整fit轻量证据、负面归档说明、报告和图；不上传原始数据、模型权重或缓存。每批仅推送通过COMPLETE及SHA验证的fit，最终核验remote HEAD等于local HEAD。

## 拓展思考 / 你可能想知道

输入依赖非线性、跨循环局部信息与跨循环状态记忆是三类不同机制。若门控有条件收益而交互未过，只能继续研究相应上下文，不能给协同冠名；若补偿MLP不差于门控，则优先承认普通token容量解释。RMSNorm与门控位置仍是可检验问题，下一轮需要重新训练的独立控制，不能从本轮剩余误差反推答案。
"""
    (ROOT/"report/M5_LOCAL_GATING_REPORT.md").write_text(text,encoding="utf-8")
    print("M5_REPORT_CREATED")


if __name__=="__main__":
    main()
