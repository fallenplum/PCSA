"""Render the Chinese evidence report from the completed, input-only audit tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
RESULTS = TASK / 'results'


def read(name):
    with (RESULTS / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |']
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def number(value, digits=6):
    return f'{float(value):.{digits}f}' if value not in (None, '') else 'NA'


def percent(value):
    return f'{100 * float(value):.3f}%' if value not in (None, '') else 'NA'


def main():
    completion = json.loads((RESULTS / 'AUDIT_COMPLETION.json').read_bytes())
    replay = json.loads((TASK / 'report/INDEPENDENT_ARRAY_REPLAY.json').read_bytes())
    strict = json.loads((RESULTS / 'STRICT_COVERAGE_COMPLETION.json').read_bytes())
    assert completion['status'] == 'COMPLETE_INPUT_ONLY_Q_COORDINATE_AUDIT'
    assert replay['mismatch_count'] == 0
    phases = read('DOMAIN_PHASE_Q.csv')
    coverage = read('DOMAIN_COORDINATE_COVERAGE.csv')
    common = read('CROSS_DOMAIN_COMMON_COVERAGE.csv')
    strict_common = read('STRICT_CROSS_DOMAIN_COMMON_COVERAGE.csv')
    basic = table(['来源', '电池', '相位', '首个有效Q', '最后有效Q', '观测极差'], [
        [row['domain'], row['batteries'], row['phase']] +
        [number(row[field]) for field in ('Q_start_cell_median_median', 'Q_end_cell_median_median', 'Q_range_cell_median_median')]
        for row in phases])
    masks = table(['来源', '相位', '有效点覆盖', '多段mask记录比例', '混向记录', '递减记录'], [
        [row['domain'], row['phase'], percent(row['point_coverage_fraction_battery_equal_mean']),
         percent(row['fragmented_fraction_battery_equal_mean']), row['direction_mixed_record_slots'],
         row['direction_decreasing_record_slots']] for row in phases])
    paired = table(['来源', '相位', '原Q严格共同覆盖', '起点平移严格共同覆盖', '相对极差严格共同覆盖', '原Q两两Jaccard'], [
        [row['domain'], row['phase']] + [percent(next(x for x in coverage
            if (x['domain'], x['phase'], x['coordinate']) == (row['domain'], row['phase'], coordinate))[
                'intersection_over_mean_battery_equal_mean']) for coordinate in ('raw', 'shifted', 'relative_range')]
        + [percent(next(x for x in coverage if (x['domain'], x['phase'], x['coordinate'])
            == (row['domain'], row['phase'], 'raw'))['pairwise_jaccard_mean_battery_equal_mean'])]
        for row in phases])
    robust = table(['相位', '坐标', '全10域共同区间总长度', '区间'], [
        [row['phase'], row['coordinate'], number(row['all_domain_intersection_length']),
         row['all_domain_intersection_segments']] for row in common
        if row['coordinate'] in ('raw', 'shifted', 'relative_range')])
    strict_table = table(['相位', '坐标', '每电池记录要求', '每域电池要求', '全10域共同长度', '区间'], [
        [row['phase'], row['coordinate'], row['requested_record_slots_per_cell'],
         percent(row['within_domain_cell_fraction']), number(row['interval_length']), row['interval_segments']]
        for row in strict_common if row['coordinate'] in ('raw', 'shifted', 'relative_range')])
    total_points = sum(int(row['valid_points']) for row in phases)
    endpoint_count = sum(int(row['endpoint_valid_record_slots']) for row in phases)
    totals = {direction: sum(int(row['direction_' + direction + '_record_slots']) for row in phases)
              for direction in ('increasing', 'decreasing', 'mixed', 'flat', 'no_adjacent_edges', 'no_valid_points')}
    text = f'''# 现有VIQ的Q坐标、相位与共同观测支持审计

## 主要结论

**现有数据可支持供应相位容量坐标、观测起点、观测跨度、方向和缺失支持的研究。真实SOC及电化学潜状态的物理认证仍缺少校准证据。**

全576块电池、十来源、前100条provided records、两相位共115200条相位曲线已完成统计。全部115200条都有至少一个合法VIQ点，且观测Q极差大于1e-8 Ah。有效点共{total_points}个，占17280000个请求槽位的{100 * total_points / 17280000:.4f}%。这些数字描述现存缓存支持，独立原始测量点数与物理循环完整性仍待认证。

按固定1e-8 Ah判向阈值，{totals['increasing']}条判为递增，{totals['mixed']}条混向，{totals['no_adjacent_edges']}条没有相邻有效边，递减与flat均为0。放电字段相位也以Q递增为主，字段名和变化方向共同支持“供应的阶段容量计数”这一操作性解释。Q起点等于0的观测本身不提供真实SOC起点标定。

关键反例有三类。ISU充电相位19条记录首末Q相同，内部极差仍为0.071749–0.132289 Ah，150个mask均有效。Tongji放电相位1条记录有3个孤立有效点，Q范围达3.336893 Ah，连续相邻边支持为0。CALCE充电相位的原Q两两Jaccard达95.432%，同一电池100条记录的严格共同覆盖比例只有37.411%。有效mask、端点、包络和两两相似度需要分别保留。

**坐标归一化能改变共同几何覆盖，SOC或相同电化学状态的认证仍需独立测量与标定。** 在每电池80%记录、每域80%电池口径下，放电相位全10域共同长度从原Q的0，变为起点平移后的0.060850 Ah，再变为相对极差坐标的0.954857。将要求提升为每电池全部100记录、每域全部冻结电池后，三个主坐标均没有正长度的全10域共同区间。

## 1. 数据身份、相位与Q来源

纯输入导出SHA256为 `6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767`，330182867字节。主审计前后和独立复核前后均实际重算一致。576块均认证为原FP32物理缓存的精确值，FP64用于审计计算。源/目标SOH标签解码、模型前向、优化器更新、scaler重拟合和电池删除数量全部为0。

| 相位 | 当前C生产代码约定 | Q字段 | 本报告称呼 |
| --- | --- | --- | --- |
| phase0 | I > 0.01 × static_nominal_Ah | charge_capacity_in_Ah | 正电流相位，加工约定充电 |
| phase1 | I < −0.01 × static_nominal_Ah | discharge_capacity_in_Ah | 负电流相位，加工约定放电 |

原生产代码将相位容量字段直接插值，Q未在这一层扣除起点或重新积分。静态容量参与上游电流阈值mask的依赖继续保留。上游各来源采用仪器容量字段、积分或mAh转Ah等不同实现，具体差异和源码SHA已列于来源追溯报告。现存上游源码与历史PKL生成版本的逐blob绑定仍不完整，仪器原始极性和容量复位规则的证据强度相应受限。

本报告的Q单位按既有合同标注为Ah。RWTH现存代码中的Programmdauer时间单位及历史实现仍有待核对事项，当前证据不足以判定其Q单位错误。HUST现存源码的阈值分支为实现线索，本轮4400条充电相位记录均判增，缓存统计没有支持将该分支认定为已发生异常的唯一原因。

相位起点和终点均指该记录中首个、最后一个受支持的缓存观测。真实充放电过程边界、完整容量和形成/RPT后的物理循环编号尚缺完整认证。当前只有每相位150个存储槽位，实际时间秒数、原支持括号和独立原测点数量未随该导出保存。

## 2. 十来源Q起点、终点和范围

下表各列均先取同电池100记录的中位数，再取域内电池中位数。中位数不具线性可加性，逐记录Q极差及首末差以私有明细为准。完整q05/q95和记录位置统计分别保存在 `DOMAIN_PHASE_Q.csv` 和 `RECORD_POSITION_SUMMARY.csv`。

{basic}

观测跨度从ISU约0.17 Ah到Tongji约3.15 Ah，相差约18倍。该差异包含所观察片段的范围与来源尺度，额定容量、实际可用容量及健康状态的对应关系尚未由本轮认证。

SNL的首个有效Q明显偏离0，充/放字段的域内电池中位数约0.049/0.108 Ah，放电字段电池中位数的q95约0.299 Ah。HUST充电、MICH及UL_PUR两相位的首点多为0。ISU、MATR和Stanford还存在接近零的小幅起点数值。该现象使跨源Q原点的直接等同需要额外证据。

负Q在原生产mask中已有Q>=0筛选。当前非负结果仅描述筛选后的缓存。mask假槽已被既有适配器清理，其零值与合法Q=0通过mask区分。

## 3. 方向、回退与缺失支持

判向仅计算原存储索引相邻且联合VIQ有效的边，绝不跨mask缺口。数值差大于1e-8 Ah计增，小于−1e-8 Ah计减，其余计平。几何区间保持所有严格非零边，分类阈值与区间计算分别登记。

{masks}

ISU充电14200条中29条混向，其中19条首末净变化为0。其Q总变差为0.143498–0.264578 Ah，每条都有150个有效槽和一个mask连续段。这些记录出现了容量坐标回退，单调排序会改写其路径信息。Stanford充电另有1条混向，观测极差0.249479 Ah，总变差0.577128 Ah。它们的原始电化学原因、仪器复位或加工原因仍待具有身份链的原始记录确认。

Tongji放电那条孤立点记录的min/max包络存在明显宽度，但三个点之间没有合法缓存相邻边，连续支持长度为0。该反例说明Q范围足够大也可能缺少可用曲线连接。

CALCE充电有多个mask段的记录比例为100%，MATR充电为86.204%，MICH充电为75.467%。SNL放电有效点覆盖为83.827%，多段mask记录为26.375%。mask由V、I、Q、时间与相位条件共同产生，缺口原因不能由当前一个布尔位单独归因为Q缺测。

## 4. 三种主坐标及首末跨度敏感性

对每条记录的每个相位，令Q0为首个联合VIQ有效点的Q，W=max(Q)−min(Q)。

| 坐标 | 定义 | 保留的信息 | 被消去的信息或边界 |
| --- | --- | --- | --- |
| 原Q | Q | 原点、Ah幅值与方向 | 各来源计数原点及片段尺度尚不统一 |
| 起点平移 | Q−Q0 | Ah跨度、方向、mask及回退路径 | 本记录相位观测起点偏移 |
| 相对极差 | (Q−Q0)/W | 归一化形状、方向、mask和回退路径 | 本记录相位的Ah跨度与起点 |
| 首末净跨度敏感性 | (Q−Q0)/abs(Qend−Q0) | 保留下降方向的另一种尺度定义 | 净跨度接近0时NA，内部极差可仍很大 |

三个主坐标使用完全相同的115200条range-valid记录，输入点和mask相同。首末净跨度敏感性只有{endpoint_count}条可定义，19条ISU记录记NA，原队列继续保留。

相对极差的包络宽度为1是数学构造。对于非单调曲线，终点可以回到0，轨迹也可以跨越起点两侧。归一化后的共同覆盖数值本身不提供物理状态一致性的独立证据。

本轮相对极差按每条记录、每个相位单独计算，会移除记录间Ah跨度变化。SRSR现有输入视图对全100记录共用早期20条的参考尺度，两种变换具有不同的信息保留方式。本轮几何结果尚未检验其预测收益，也未验证任何SRSR性能归因。

## 5. 同一电池跨100记录的共同覆盖

每条记录的Q支持集合由原mask下相邻有效存储点之间的正长度Q区间并集构成。区间合并仅处理真实重叠，缺口不填补。该定义是缓存分辨率下的线段几何支持，原仪器的连续观测仍受重采样与缺少时间括号限制。Q回折时，区间union只表示投影支持，V(Q)的单值性尚需额外检验。

下表严格共同覆盖为同电池全部100条记录支持交集长度除以该电池单记录支持长度均值，再在域内按电池等权平均。两两Jaccard另行报告。

{paired}

CALCE充电是重要反例。原Q两两平均Jaccard为95.432%，全部100记录共同覆盖只有37.411%，相对极差后为64.739%，缺口限制仍然明显。高两两重合不能替代全记录共同支持。

归一化后的严格覆盖也存在负向例子。MATR充电从原Q的94.140%变为相对极差的93.712%。ISU两相位的起点平移严格覆盖也略低于原Q。坐标变换会改变不同记录缺口的位置，共同覆盖并不具有普遍增加性质。

原记录1–20与81–100的比较同时报告80%与100%可用记录覆盖，以及对固定20个请求槽位的覆盖。成对早晚Jaccard要求各组至少3条range-valid记录。单记录与零支持的比较保留NA，双空集合未填为完美重合。

## 6. 跨电池、跨来源的共同窗口

以下第一种口径先取每块电池至少80%可用记录支持，再要求每域至少80%全部冻结电池，最后取全10域交集。阈值为ceil(0.8×相应分母)，UL_PUR的分母为2，仍如实保留。

{robust}

原Q放电缺少正长度共同区间，可以由SNL与ISU两个域直接解释。其80%域支持分别约[0.216000,1.961000] Ah和[0.00007499,0.108382] Ah。起点平移后，共同区间约[0.047474,0.108323] Ah。相对极差后，全10域共同区间约[0.045143,1]，长度0.954857。

上述区间属于固定的两级80%口径。为完整回答严格共同覆盖，主统计完成后增加了同一几何定义下的全部100请求记录汇总，补表规格明确登记为描述性补充。补表复用主统计已封存的mask和坐标定义。

{strict_table}

全部100记录加全部电池要求下，三个主坐标均没有正长度的全10域共同窗口。在每域80%电池口径下，全部100记录的相对极差共同长度，充电约0.350282，放电约0.907491，均低于两级80%口径。严格交集会对个别空支持记录十分敏感，分域覆盖和鲁棒覆盖提供了同时保留局部信息的描述。

## 7. 对物理电化学状态研究的可用边界

| 研究对象 | 当前可用证据 | 仍需补足的条件 |
| --- | --- | --- |
| 相位内供应容量计数、起点、幅值和跨度 | 576块实际数组及代码依赖，可重复统计 | 仪器计数复位及全部历史生成身份链 |
| 有方向和mask的相位容量进程 | 三种主坐标、连续支持、回退与缺口已量化 | 物理相位边界与受控条件的一致性 |
| 跨记录容量跨度变化 | 原Q与起点平移保留Ah尺度，早晚统计已存 | 完整容量测量及电流、温度和协议条件认证 |
| 真实SOC | 当前仅有容量观测坐标 | 起始SOC、适用容量、时间/积分和校准证据 |
| OCV、极化及具有秒单位的动态参数 | 现有V/I观测可保留输入描述 | 当前相位过滤了rest，实际时间和静置校准尚缺 |
| 电极状态、LLI/LAM等物理退化变量 | 当前审计没有建立其状态标注或反演认证 | 测量模型、可辨识性及独立校准/验证 |

SOC库仑计数需要初始SOC与容量依据，电流、积分近似、容量和计时误差都会影响估计。当前缓存的范围归一化没有提供这些标定量。本轮关于SOC边界的判断据此限定在已有证据范围内。[Movassagh等，2021原始研究](https://www.mdpi.com/1996-1073/14/14/4074)

**主要研究决定为先建立保留原点、Ah跨度、方向和缺失支持的观测状态合同。后续物理状态命名应以测量方程和校准证据作为进入条件。** 当前更充分支持的是带mask的局部相位容量进程及其跨记录变化。完整电化学状态反演的有效性尚未由这次零训练审计建立。

## 8. 优势、风险与置信度

优势包括完整冻结576队列、同一原mask和相同主比较支持，严格交集、两两重合和80%鲁棒覆盖并列，零标签访问以及独立数值复算。全部负向例子、回退记录与孤立支持均保存。

风险包括前100条记录的物理循环映射未认证、相位容量计数来源异质、旧mask中静态容量与非负筛选的依赖、FP32与150点重采样、真实时间和原始测点支持缺失，以及UL_PUR仅2块电池。domain与record的汇总属于现有历史研发队列描述，独立泛化能力尚未检验。

数值和当前缓存加工约定的置信度为高。历史仪器行为及单个异常的电化学原因仍缺更强身份链。当前没有给出真实SOC或物理退化状态识别的认证结论。

## 9. 验收、成本与交付

22项合成测试通过，覆盖方向、mask缺口、孤立点、回折、零分母、共同队列、早晚资格、空域及电池等权。主审计耗时{completion['wall_seconds']:.3f}秒。独立复核耗时{replay['wall_seconds']:.3f}秒，核对全115200条记录、1152个电池相位、逐域聚合和20块固定哈希电池的120个坐标单元，超容差差异为0，最大绝对差约2.22e-16。严格覆盖补表成本及验收见 `STRICT_COVERAGE_COMPLETION.json`。

上述区间度量只保留正长度片段，孤立共同点单独属于零长度支持，当前零值不排除这种共同点。

源代码版本、输入SHA、公式、阈值和支持分母保存在 `PROTOCOL.json` 与 `EXECUTION_LOCK.json`。后续独立验证、严格覆盖汇总及报告生成均有单独源码身份。代码和脱敏聚合结果在独立分支 `codex/viq-q-coordinate-support-audit-v1` 保存，基点为 `ef84bf74f471b4dff6aae1bf103fbc15bfb296ad`。

逐记录与逐电池明细、支持集合及全部私有审阅保存到E盘。公开包保留代码、规格、验收、域级汇总、记录位置汇总及本报告。原输入文件、既有模型、标签、split和scaler的修改数为0。

## 文件索引

- `DOMAIN_PHASE_Q.csv` 保存逐域逐相位Q与mask、方向及早晚描述。
- `DOMAIN_COORDINATE_COVERAGE.csv` 保存同电池跨记录的共同支持及两两Jaccard。
- `DOMAIN_COMMON_INTERVALS.csv` 并列全队列与资格电池分母，区分无资格及没有正长度共同区间。
- `DOMAIN_PAIR_COVERAGE.csv` 和 `CROSS_DOMAIN_COMMON_COVERAGE.csv` 保存两级80%口径的域间几何。
- `STRICT_DOMAIN_COMMON_COVERAGE.csv` 和 `STRICT_CROSS_DOMAIN_COMMON_COVERAGE.csv` 保存全部100请求记录口径。
- `RECORD_POSITION_SUMMARY.csv` 保存100记录位置的域级分布。
- `DIRECTION_EXCEPTION_SUMMARY.json` 汇总已登记方向和首末跨度异常组，私有明细保留原记录身份。
- `INDEPENDENT_ARRAY_REPLAY.json` 记录独立复算与NA保留。
'''
    destination = TASK / 'report' / 'Q_COORDINATE_SUPPORT_AUDIT_ZH.md'
    destination.write_bytes(text.encode('utf-8'))
    print(json.dumps(dict(status='REPORT_RENDERED_FROM_ACTUAL_AUDIT', bytes=destination.stat().st_size,
                          primary_phase_records=completion['phase_records'], strict_status=strict.get('status'))))


if __name__ == '__main__':
    main()
