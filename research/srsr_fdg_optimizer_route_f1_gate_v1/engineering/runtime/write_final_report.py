"""Render the final Chinese report from sealed aggregate results without scoring changes."""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
STAGE = 'srsr_fdg_optimizer_route_f1_gate_v1'
RESULTS = TASK / 'results' / STAGE
REPORT = TASK / 'report' / STAGE
PRIMARY = 'proxy_round_primary'
SECONDARY = 'seen_validation_secondary'
DOMAINS = ('UL_PUR', 'RWTH', 'ISU_ILCC')
MODELS = (
    ('CENT_SGD', 'SR-111', '集中SGD / SR-111'),
    ('CENT_ADAM0', 'SR-111', '集中AdamW，WD=0 / SR-111'),
    ('FEDAVG', 'SR-111', 'FedAvg / SR-111'),
    ('FEDADAM', 'SR-111', 'FedAdam / SR-111'),
    ('CENT_SGD', 'SR-000', '集中SGD / SR-000'),
    ('FEDAVG', 'SR-000', 'FedAvg / SR-000'),
)


def rows(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(headers, data):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in data)
    return '\n'.join(lines)


def render():
    final = json.loads((RESULTS / 'FINAL_RESULTS.json').read_text())
    assert final['status'] == 'COMPLETE_36_FORMAL_MODELS_BOTH_SOURCE_SELECTED_TRACKS'
    macros = rows('TARGET_MACRO_SEED_AVERAGED.csv')
    by_seed = rows('TARGET_MACRO_BY_SEED.csv')
    cells = rows('TARGET_FOLD_SEED_WINDOW_METRICS.csv')
    contrasts = rows('TARGET_PRIMARY.csv')
    cost = json.loads((RESULTS / 'EXECUTION_COST_RECONCILIATION.json').read_text())
    f1 = json.loads((RESULTS / 'F1_FINAL_SOURCE_GATE.json').read_text())
    assert f1['F1_admission'] is False

    def macro(track, arm, arch, window='full'):
        return next(row for row in macros if (row['track'], row['arm'], row['architecture'], row['window'])
                    == (track, arm, arch, window))

    def domain_value(track, arm, arch, domain, window='full', seed=None):
        values = [float(row['MAPE']) for row in cells
                  if (row['track'], row['arm'], row['architecture'], row['fold'], row['window'])
                  == (track, arm, arch, domain, window)
                  and row['MAPE'] and (seed is None or row['seed'] == str(seed))]
        return statistics.mean(values) if values else None

    macro_table = table(['模型', '主轨MAPE，%', 'MAE，SOH小数', 'RMSE，SOH小数', '全电池等权MAPE，%', '有效点加权MAPE，%'], [
        [label] + [f"{float(macro(PRIMARY, arm, arch)[field]):.6f}"
                   for field in ('MAPE', 'MAE', 'RMSE', 'cell_equal_MAPE', 'point_MAPE')]
        for arm, arch, label in MODELS])
    domain_table = table(['模型', 'UL_PUR，2块', 'RWTH，48块', 'ISU_ILCC，142块'], [
        [label] + [f'{domain_value(PRIMARY, arm, arch, domain):.6f}' for domain in DOMAINS]
        for arm, arch, label in MODELS])
    def seed_value(track, arm, arch, seed):
        row = next(row for row in by_seed if
                   (row['track'], row['arm'], row['architecture'], row['seed'], row['window'])
                   == (track, arm, arch, str(seed), 'full'))
        return float(row['MAPE'])

    seed_table = table(['模型', '主轨2024，%', '主轨3407，%', '次轨2024，%', '次轨3407，%'], [
        [label] + [f'{seed_value(track, arm, arch, seed):.6f}'
                   for track in (PRIMARY, SECONDARY) for seed in (2024, 3407)]
        for arm, arch, label in MODELS])
    comparison_labels = {
        'optimizer_gain': '集中SGD111 − 集中AdamW111',
        'federation_cost': 'FedAvg111 − 集中SGD111',
        'adaptive_gain': 'FedAvg111 − FedAdam111',
        'routing_interaction': '(FedAvg000−集中000) − (FedAvg111−集中111)',
    }
    comparison_table = table(['主比较，MAPE百分点', '差值', '95%条件区间', '98.75%条件区间'], [
        [comparison_labels[row['comparison']], f"{float(row['estimate']):+.6f}",
         f"[{float(row['CI95_low']):+.6f}, {float(row['CI95_high']):+.6f}]",
         f"[{float(row['CI98_75_low']):+.6f}, {float(row['CI98_75_high']):+.6f}]"]
        for row in contrasts if row['track'] == PRIMARY and row['window'] == 'full' and row['metric'] == 'MAPE'])
    secondary_table = table(['模型', '次轨三域MAPE，%', 'UL_PUR', 'RWTH', 'ISU_ILCC'], [
        [label, f"{float(macro(SECONDARY, arm, arch)['MAPE']):.6f}"]
        + [f'{domain_value(SECONDARY, arm, arch, domain):.6f}' for domain in DOMAINS]
        for arm, arch, label in MODELS])
    window_table = table(['SR-111主轨模型', '近101–200', '中201–500', '远501–800', '远501–1000', '尾1001–5000'], [
        [label] + [f"{float(macro(PRIMARY, arm, arch, window)['MAPE']):.6f}"
                   for window in ('near', 'mid', 'far800', 'far1000', 'tail')]
        for arm, arch, label in MODELS[:4]])
    support_table = table(['窗口', '电池数', '合法点数', '具有支持的目标域数'], [
        [window] + [macro(PRIMARY, 'CENT_SGD', 'SR-111', window)[field]
                    for field in ('cells', 'points', 'supported_domains')]
        for window in ('full', 'near', 'mid', 'far800', 'far1000', 'tail')])
    formal_cost = table(['正式配置，均6模型', 'fit-loop累计小时', 'worker区间累计小时'], [
        [next(label for arm, arch, label in MODELS if (arm, arch) == (row['arm'], row['architecture'])),
         f"{row['complete_receipt_training_seconds'] / 3600:.3f}",
         f"{row['worker_interval_seconds_sum'] / 3600:.3f}"]
        for row in cost['by_phase_arm_architecture'] if row['phase'] == 'formal'])
    interactions = []
    for seed in (2024, 3407):
        values = {}
        for arm, arch, _ in MODELS:
            values[arm, arch] = float(next(row for row in by_seed if
                (row['track'], row['arm'], row['architecture'], row['seed'], row['window'])
                == (PRIMARY, arm, arch, str(seed), 'full'))['MAPE'])
        interactions.append((values['FEDAVG', 'SR-000'] - values['CENT_SGD', 'SR-000'])
                            - (values['FEDAVG', 'SR-111'] - values['CENT_SGD', 'SR-111']))
    timing = cost['timing']
    report = f'''# SRSR 联邦优化器、路由交互与 F1 准入验证最终报告

## 研究决定

**本轮完整执行后，F1 准入条件未满足。现有证据不足以将 SRSR 路由分组用于新选择性联邦聚合算法。**

在预登记的源内模拟留域轮次转移主轨下，集中 SGD、集中 AdamW 零衰减、FedAvg、FedAdam 的三域等权 MAPE 分别为 5.986098%、7.907745%、6.493369%、9.050521%。FedAvg 相对集中 SGD 的代价为 +0.507271 个百分点。自适应优化方案在模拟未见 source 与外层 target 上出现排序反转，当前有限 source 调参未实现可靠目标域改善。

SR-111 相对 SR-000 的 FedAvg 三域收益仅为 0.000632 个百分点。路由交互为 +0.026458 个百分点，逐种子分别为 {interactions[0]:+.6f}、{interactions[1]:+.6f}，方向没有重复。源梯度分组优势同样缺少双种子超噪声复现，且未通过模拟未见来源风险关联门。

**主要后续决定为结束本轮 F1 立项筛查，保留已完成协议和负证据。后续研究进入条件应先补足 source 选模向完整客户端训练的可迁移性及路由效应复现。** 本轮十域扩展、登记的2024/3407之外追加种子、FedProx、SCAFFOLD及选择性聚合新模型完成数均为零。FedProx/SCAFFOLD 触发条件没有满足，其匹配残差解释仍待检验。

## 1. 实际范围与执行身份

用户给定了研究问题与强比较要求，精确单元数和优化网格由执行者事前固定。本轮使用已有 UL_PUR、RWTH、ISU_ILCC 三个外折，种子2024、3407。36个有限 source 超参代理、18个第二种子代理、36个正式模型，共90次新增完整训练。另有72次 source 重放、72次 target 前向与评分，新增训练数量为零。全部90次训练真实退出码为0，训练失败、续训重放与缺失正式模型均为零。

代码基点为 `211974abf7c97bfab16be35b0018b54ac41e92e5`，分支为 `codex/srsr-fdg-optimizer-routing-gate-v1`。科学锁 SHA256 为 `e6683e1dfd2ff661a999cf93544f6fce5e95dcecf7777fb3b0715134a6c62551`，覆盖204份科学源码与64份数据、初始化、划分及规格工件。三个登记后处理 driver 的身份在 source 诊断前固定。

原576块电池、十来源角色和合法标签支持复用，三折 target 分别为2、48、142块，共192块。各方法同折同 context 使用完全相同的原始和自参考 scaler、输入、监督与 client 抽样顺序。部署只使用前100条 provided records 的 VIQ 和 point mask，qref 使用前20条。物理循环编号尚未完整认证，上游 phase mask 使用静态容量阈值的既有限制保留。包装器前缀隔离验收仅覆盖现有缓存及本轮允许的前向，不能替代原始数据全部上游依赖证明。共享数据风险本身不构成偏差抵消证明。

全部正式模型从两个认证的未训练 PM16 初始化开始，端到端更新100525个参数。SR-000/SR-111共享参数初值，输入路由不同。2024、3407初始化归档 SHA256 分别为 `fa612c573b3453ca088f577b482afe5a9f01b42ee265bf5c5889d2bbc30b9dda`、`1712e2eadcae2bbae80c31fc168313f00a0fa0ed61ef18fc46b8f522a53665e3`。旧 builder 的 `canonical_initializer_restored=false` 是继承元字段，实际归档、初始 state SHA、registry及新 builder 加载路径均已核验与锁一致，原回执保留。

## 2. 客户端统计、目标与选模

每个客户端本地以FP64计算 count、mean、M2、min、max，服务器按固定客户端顺序作 Welford 合并。原始视图和自参考视图分别统计，只使用相应 context 的 source-train。每个 full context 与 proxy context 独立拟合，target 不贡献统计量。新协议为单机联邦模拟，尚未建立安全聚合或差分隐私保证。

固定 MICH、HUST、SNL、Stanford_2 四来源为 source 内联合模拟未见域，支持为30、44、32、101块，共207块。proxy 训练及 scaler 排除这四来源，仅使用其余五来源的原source-train。proxy评价使用四来源全部原train+validation电池，指标为来源等权、域内电池等权 native MAPE。full 重训使用原九来源train/validation及九来源训练统计量。

主轨 `proxy_round_primary` 将各 proxy 选定轮次转移到对应九客户端正式重训。次轨 `seen_validation_secondary` 在同一正式训练轨迹上按原K100 source-validation native point-weighted MAPE选模。两轨在读取 target 前都已固定，36个正式模型的两轨选中轮次均不同。

每个客户端损失为原BOTH目标，主K100与辅助K40/60/80顺序轮换，辅助权重0.25。先按完整有效batch合法标签分母计算各客户端目标，再按 source-train 电池数占比加权。集中式每个全局步在同一参数处计算全部客户端batch梯度后聚合更新。正式full训练单次全局步有9×32次电池样本呈现，本地有效batch为32，microbatch为8。

全部方法运行200轮，每轮20步。SGD学习率候选0.003、0.01，由四格source风险共同选取，各折均选0.01。集中AdamW候选0.0001、0.0003，各折选0.0001，beta为0.9/0.999，epsilon为1e-8，**weight decay固定为0**。FedAdam客户端使用同一SGD，服务器beta为0.9/0.99、tau为0.001、v0=tau²，按登记的不作bias correction公式更新，服务器候选学习率0.01、0.1，UL_PUR/RWTH选择0.1，ISU选择0.01。SGD动量为0，scheduler与梯度裁剪关闭。全部FP32并关闭TF32，运行满200轮，无早停，update0不参与选择。

source选模及机制分析先封存，再完成72次source前向重放，最后统一72次target评价。`SOURCE_SELECTIONS_SEALED.json` 的 SHA256 为 `8c09e31b05f33cdacffb1af38408f6a8680b3a0b0ade5b45124bf45b9d72cb33`，`SOURCE_FORWARD_REPLAYS_SEALED.json` 的 SHA256 为 `6ae82318535a4a65c711317a1159c0fc7108b3cf9ced7d8431186e2200dd5271`。target 模型或轨道选择次数为零。

## 3. 主评价与优化器、联邦化差异

MAPE为百分数，差值为百分点。native MAE/RMSE为SOH小数单位，0.01对应1个SOH百分点。主聚合先对同电池两个已拟合种子的风险平均，再域内电池平均，最后三域等权。RMSE先逐电池开方再平均。

{macro_table}

全电池等权与域等权结论有所差异。ISU占192块中的142块，FedAvg在该来源改善全轨迹，因而全电池等权MAPE可较集中SGD低。UL_PUR仅2块却占域等权指标的三分之一，其代价必须保留，不能以192块平均替换主指标。

{comparison_table}

四项主要比较共同构成登记比较族。统计在固定三个域内做10000次配对电池bootstrap，随机种子20261113，同电池先平均两个已拟合种子的风险。95%和Bonferroni 98.75%均为给定现有权重与域的条件区间，未覆盖完整训练随机性、历史开发搜索或未知来源。

集中AdamW相对SGD、FedAdam相对FedAvg在主target轨均增加风险。该结果只覆盖登记的有限source网格、零衰减AdamW及当前client-ratio目标，无法推广成优化器普遍排序。联邦化、聚合频率和本地参数漂移共同构成FedAvg与集中SGD之差，样本访问匹配本身没有隔离其中每一个原因。

### 3.1 逐域与逐种子

{domain_table}

{seed_table}

主轨FedAvg减集中SGD的逐域代价为UL_PUR约+1.789003、RWTH约+0.385790、ISU约−0.652981个百分点。RWTH逐种子方向相反，2024为−0.648235，3407为+1.419816。描述性删去UL_PUR后，剩余两域的FedAvg减集中SGD为−0.133595个百分点。均值不能解释为所有来源存在同一联邦损失。

### 3.2 双轨选模敏感性

{secondary_table}

次轨FedAvg减集中SGD为+0.098195个百分点，95%条件区间为[−0.033660,+0.232313]。相对主轨，集中AdamW与FedAdam的target变化明显，RWTH尤其敏感。RWTH种子2024的AdamW从proxy选中第28轮移到source-seen选中第168轮，目标MAPE由13.114084%变为4.189234%；FedAdam从第22轮移到第200轮，由12.793132%变为2.669103%。该差异由同一正式训练轨迹的source选中checkpoint不同产生，支持检查代理轮次向九客户端训练的迁移问题。有限四来源source代理与目标排序的反转，尚不能归因于唯一原因。按target改选次轨会改变登记研究问题，因此主次结果并列。

### 3.3 RWTH历史强结果与ISU代价

原seed2024强集中AdamW的RWTH MAPE为2.344839%，ISU为9.841566%。历史协议的weight decay、全局batch、client损失聚合、样本访问和source选模均不同，只作同seed描述性参照。

本轮seed2024的RWTH主轨集中SGD、AdamW、FedAvg、FedAdam分别为7.690014%、13.114084%、7.041779%、12.793132%，没有接近旧强结果。次轨相应为5.647448%、4.189234%、5.103796%、2.669103%。其中FedAdam在2024缩小了RWTH历史差距，但3407为8.125624%，没有形成双种子恢复。

同一2024次轨FedAdam的ISU全轨迹9.650608%略低于历史9.841566%，近端6.663368%与尾段15.069794%均高于历史6.388269%与14.605079%。不能将RWTH恢复统一解释为ISU全轨迹损失，时段代价仍需保留。当前两个种子次轨集中AdamW的ISU均值11.540645%、尾段24.098691%，说明仅改善RWTH无法代表整体预测改进。

## 4. SR-000/SR-111四格机制筛查

主轨集中SGD下SR-000为5.960272%，SR-111为5.986098%，SR-111增加0.025826个百分点。FedAvg下SR-000为6.494001%，SR-111为6.493369%，SR-111仅减少0.000632个百分点。

四格交互定义为原始路由的联邦代价减去SRSR的联邦代价。+0.026458个百分点的条件均值主要伴随集中式SR-111较弱，且两个种子的交互方向相反。即使条件bootstrap区间为正，也缺乏稳定且有实用规模的联邦增益证据。次轨交互+0.113336个百分点在两seed同向，但删去RWTH后为−0.001549个百分点，需和来源集中性与源选模敏感性一起解读，尚不足以说明SRSR减少联邦化损失的机制已成立。

所有比较均保留逐域、逐seed、逐电池改善比例和删除一个域的描述性分析，分别见 `TARGET_PER_DOMAIN.csv`、`TARGET_PER_SEED.csv`、`TARGET_IMPROVEMENTS.csv`、`TARGET_LEAVE_ONE_DOMAIN.csv`。条件交互区间只反映固定已拟合模型的电池重采样，不能把两种子方向反转隐去。

## 5. 近、中、远端与同电池代价

窗口为provided-record闭区间，远端两个窗口有重叠。

{support_table}

{window_table}

尾段只有ISU的46块电池支持，UL_PUR和RWTH没有1001–5000合法目标点。尾段的宏平均只含一个来源。近端与尾段配对使用同一46块电池，不能用全部192块近端和46块尾段直接比较。

在ISU，FedAvg相对集中SGD的两个种子全轨迹均值由8.034309%降至7.381328%，近端由7.003642%降至5.533857%，尾段却由7.486610%增至9.190930%。同46块电池配对的FedAvg减集中SGD近端为−1.070578、尾段为+1.704320个百分点，native MAE差为−0.009629、+0.015618。同46块电池的集中AdamW减SGD近端配对差为−0.142151个百分点，尾段为+5.678638个百分点，24/46块近尾方向相反。这个反例说明更好的近端表现可以伴随明显长期代价。完整native MAE/RMSE、带符号偏差、水平平方项和去均值残余平方项均保留，水平项不等于anchor误差。

## 6. Source机制与F1准入

source四来源等权结果如下。强联邦缺口定义为两种联邦方法最小风险减两种集中方法最小风险。

| 上下文 | seed | 集中SGD | 集中AdamW，WD=0 | FedAvg | FedAdam | 强联邦缺口，百分点 |
| --- | --- | --- | --- | --- | --- | --- |
| UL_PUR | 2024 | 5.791854 | 5.601287 | 5.804158 | 4.425622 | −1.175665 |
| UL_PUR | 3407 | 6.174592 | 5.496836 | 6.163270 | 5.799351 | +0.302515 |
| RWTH | 2024 | 5.691013 | 5.895787 | 5.918052 | 5.269426 | −0.421586 |
| RWTH | 3407 | 6.281497 | 5.867807 | 6.263868 | 5.415541 | −0.452266 |
| ISU_ILCC | 2024 | 6.153153 | 5.161483 | 6.907351 | 5.668014 | +0.506532 |
| ISU_ILCC | 3407 | 6.294993 | 5.530971 | 6.565130 | 5.558901 | +0.027930 |

source内FedAdam六个上下文均低于FedAvg，但target主轨均值高于FedAvg。每个种子仅一个source上下文达到至少0.2个百分点的强联邦缺口，两个种子通过的上下文不同。

12个已选proxy权重点，每点五个训练客户端和四个模拟未见source，每来源四个固定batch。梯度诊断有效batch432个、microbatch backward1728次、前缀forward3456次、样本呈现13824次，优化器更新0，诊断失败0。记录真实梯度L2范数、范数平方能量、加权余弦与抵消比例。

20组随机对照仅重排content与selection联合坐标，分别保持8512/812个参数。其余共享局部、历史、state-condition、anchor与future组不变。组名为登记参数切片，frontend与norm仍共享。该诊断是五客户端proxy选中权重处的局部证据，未测量九客户端全部训练轨迹。

| 上下文 | seed | selection对齐随机超额 | 两倍四batch SD | 登记噪声门 |
| --- | --- | --- | --- | --- |
| UL_PUR | 2024 | +0.185392 | 0.079559 | 通过 |
| UL_PUR | 3407 | −0.024228 | 0.140907 | 未通过 |
| RWTH | 2024 | +0.188967 | 0.032199 | 通过 |
| RWTH | 3407 | +0.116444 | 0.161108 | 未通过 |
| ISU_ILCC | 2024 | +0.169253 | 0.109088 | 通过 |
| ISU_ILCC | 3407 | −0.013762 | 0.138193 | 未通过 |

门槛为同时超过0.05及两倍batch SD。2024三上下文通过，3407全部未通过。FedAvg的selection抵消相对content在三个上下文也均发生种子方向反转。零范数导致的未定义余弦数量为0，336组batch能量恒等式最大相对残差1.313e-14，上述不复现结果保留有效梯度和完整定义的统计支持。

对齐超额与模拟未见source联邦风险代价的关联，先按seed、来源折叠三个重叠外层上下文，得到每seed四来源。Spearman分别为−0.2、+1。2024删SNL后变为+1，3407所有删一来源均+1，未达到预期rho≤−0.5及全部删一方向为负。每seed只有四来源，训练池仍重叠，属于描述性机制筛查。

| F1条件 | 实际证据 | 判定 |
| --- | --- | --- |
| 合理强基线后仍有稳定联邦缺口 | 每seed各1/3通过，双seed同上下文通过0/3 | 未满足 |
| 路由效应跨来源与种子超过噪声 | 2024为3/3，3407为0/3 | 未满足 |
| 关联source模拟未见来源风险 | rho为−0.2与+1，删一方向不稳 | 未满足 |
| 泛用方法仍无法解决 | 条件触发失败，FedProx/SCAFFOLD完成0 | 尚未检验 |

晚期集中AdamW收敛警报为false，仅表示未出现登记的末20轮新增最优模式。上述前置条件失败，所以条件泛用训练没有触发。不能将零次训练解释为FedProx/SCAFFOLD无效。本轮F1决定在target访问前封存，target负结果未反向修改阈值。

## 7. 更新、样本、通信与真实计算成本

每个full模型访问36000个client梯度batch、1152000次电池样本呈现。集中模型4000次全局optimizer更新，联邦模型36000次客户端optimizer更新加200次server聚合。proxy对应20000个client梯度batch。选中checkpoint可能位于更早轮次，以下计算费用包含完整登记训练轨迹，selected轮次另存各模型receipt，逐轮更新和梯度batch计数保留于history，本表费用按完整200轮计。

| 项目 | 实际完成 |
| --- | --- |
| source超参代理 / 第二种子代理 / formal | 36 / 18 / 36 |
| optimizer成功更新 | 1368000 |
| client梯度batch当量 | 2376000 |
| 电池样本呈现 | 76032000 |
| server聚合更新 | 9000 |
| 逻辑模型上行 / 下行字节 | 23884740000 / 23884740000 |
| main query / auxiliary query合法监督访问 | 1215437832 / 1215437832 |
| main anchor / auxiliary anchor合法监督访问 | 75433998 / 75351300 |
| source梯度诊断更新 / source+target评分更新 | 0 / 0 |
| 完整训练真实exit0 / 非零 / 未知 | 90 / 0 / 0 |

训练fit-loop累计 {timing['complete_receipt_logged_training_seconds_sum']:.3f} 秒，约 {timing['complete_receipt_logged_training_seconds_sum']/3600:.3f} worker小时。实际worker启动到观测退出区间累计 {timing['observed_worker_intervals_seconds_sum']:.3f} 秒，约 {timing['observed_worker_intervals_seconds_sum']/3600:.3f} worker小时。第一作业启动到最后记录退出的训练跨度为 {timing['span_between_first_launch_and_last_recorded_exit_seconds']:.3f} 秒，约 {timing['span_between_first_launch_and_last_recorded_exit_seconds']/3600:.3f} 小时。

{formal_cost}

部分作业共享GPU且阶段并行度不同，以上时间含调度/IO边界差异，无法据此比较独占GPU算法效率。fit-loop计时排除每步last checkpoint序列化与写盘，完整worker区间包含载入、IO、轮询及维护，轮询误差没有精确上界。两类时间并列保留。

逻辑FP32模型通信合计47769480000字节，是单机模拟的逻辑payload，包含本轮source代理、正式训练与各自200轮传输，广域网吞吐、网络重试和安全聚合开销的实测仍待补充。客户端统计汇总开销单列于context及scaler记录。训练合法监督访问计数排除反复source-validation评分标签访问，评估支持及诊断标签支持另存回执。

## 8. 工程验收、恢复与独立复算

有限GPU验收完成，涵盖初值、前向、后向、参数分区、前缀/标签隔离、合法loss分母和source统计。首次GPU验收因继承registry缺少3407条目而在optimizer前退出，修复为加载原基础认证registry，再验收通过。新源码在科学锁冻结后保持原字节。

Windows worktree首次受长路径限制，启用仓库长路径兼容后恢复。初版资源控制器因Conda缺少pidfd原生API在signal前拒绝，加入同一Linux系统调用兼容后通过真实环境验收。扩并行期间只接管已存在worker，原worker身份和attempt ledger保持。资源记录中的adopted快照去重，没有重复计入90次训练。

共享盘每次optimizer更新写last checkpoint造成IO等待，已在维护窗口暂停24个实际worker，确认写FD关闭，逐文件SHA与checkpoint计数核对后原子迁移到本地SSD，并由相同PID继续。维护跨度29.432830秒，训练重启和重放均0。全部训练及评价结束后，完整最新fits已从SSD经SHA与计数核验恢复普通持久目录，状态为`RESTORED_PHYSICAL_FITS`。原每步恢复快照语义保留。部分synthetic fixture、代码恢复路径和权限检查的失败均保留原回执，独立计为工程验收尝试。

204份科学代码、64份锁定工件、两个初始化归档及所有selected权重绑定由私有打包逐字节认证。72次source前向均精确恢复source选模分数，两种序列化/独立复算差异为0。最终144次登记前向全部成功，失败0、缺失0，独立数组复算最大绝对差0。训练与选模receipt的target读取次数为0。

私有归档通过完整member SHA与恢复验收后提供独立归档证书。E盘保存权重、optimizer恢复材料、逐电池预测/标签/mask、客户端梯度及输入缓存。公开包只包含科学代码、规格、脱敏聚合及认证摘要。本机私有工程快照上传被自动审批拒绝，该快照改为E盘本地旁档保存，服务器已有材料原地快照后下载归档。最终归档和Git回执为后生成sidecar，按生成时间独立保存。

## 9. 证据强弱、优势与风险

**高置信度的执行结论**包括90次训练及144次评价完整，预算核算一致，独立复算差异为零，F1门未满足。**中等置信度的范围内实证**包括当前三折双seed主轨存在FedAvg宏平均代价，以及source选模向target排序迁移失败。**低置信度的机制解释**包括特定参数组冲突导致预测误差，当前源关联与重复性不支持该解释。

本轮优势在于统一client-ratio目标、逐客户端样本访问、source本地统计汇总、source模拟未见选模和预算计量，并补齐了同协议四格。其风险包括仅三个历史暴露目标域、双种子、UL_PUR仅两块、proxy来源和外层训练池重叠、轮次转移和优化器零衰减选择的影响、数据上游phase支持限制，以及单机模拟的通信成本外推困难。

已排除单纯把中央少更新与联邦多更新混为一谈、目标域用于source调参、未定义梯度余弦填零、评分单位不一致、数组复算偏差及重复计费等解释。尚未排除有限source调参网格、loss client-ratio聚合、weight decay、proxy/full优化速度差异、长期模型偏差与泛用FedProx/SCAFFOLD效果。

可写入研究结论的是当前公平预算下优化器、联邦化和source选模造成的可量化差异，以及路由特有联邦收益尚缺重复证据。现有结果不足以提出SRSR选择性聚合有效性、真实电化学状态识别、未知来源理论保证或完整十域联邦泛化确认。

## 10. 交付索引与停止点

- `FINAL_RESULTS.json` 记录36正式模型、source72、target72与独立数组复算。
- `TARGET_MACRO_SEED_AVERAGED.csv`、`TARGET_MACRO_BY_SEED.csv`和`TARGET_FOLD_SEED_WINDOW_METRICS.csv`保留主次双轨、逐来源、逐seed和六窗口。
- `TARGET_PRIMARY.csv`、`TARGET_PER_DOMAIN.csv`、`TARGET_PER_SEED.csv`、`TARGET_IMPROVEMENTS.csv`、`TARGET_NEAR_TAIL.csv`与`TARGET_LEAVE_ONE_DOMAIN.csv`保留比较、区间、支持与反例。
- `SOURCE_ROUTE_DIAGNOSTICS.json`、`SOURCE_PSEUDO_UNSEEN_ASSOCIATION.json`、`F1_FINAL_SOURCE_GATE.json`保留源机制门与未触发泛用控制的事实。
- `TRAINING_COSTS.csv`与`EXECUTION_COST_RECONCILIATION.json`保留全部90次真实attempt、更新、样本、合法标签、通信及时间边界。
- `EXPERIMENT_LOCK.json`、`POST_TRAINING_DRIVER_SPEC.json`与source封存回执绑定代码、初值、选模和target访问顺序。
- 三份最终只读独审分别覆盖协议、source机制和target研究结论，原文件与最终私有归档、公开认证摘要并列。

本轮研究停止点为完成全部登记训练、source条件判断、统一评价、中文结论、E盘私有归档验收和脱敏包Git推送。下一阶段的科学立项依赖新增可复现source证据。
'''
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / 'FINAL_RESEARCH_REPORT_ZH.md'
    path.write_text(report, encoding='utf-8')
    print(json.dumps({'status': 'FINAL_REPORT_RENDERED_FROM_SEALED_AGGREGATES', 'path': str(path),
                      'bytes': path.stat().st_size, 'training_or_selection_changes': 0}, ensure_ascii=False))


if __name__ == '__main__':
    render()
