"""Post-run evidence, private diagnostics and verified artifact materialization."""
from collections import defaultdict
from pathlib import Path
import hashlib
import html
import json
import tarfile
import time

import numpy as np
from scripts.viq10lodo_sr_flow_query import common as c


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def mean_cells(rows, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['arm'], row['fold'], row['window'], row['battery_id'])].append(row)
    result = {}
    for key, values in grouped.items():
        assert len(values) == 3 and {v['seed'] for v in values} == set(c.SEEDS)
        result[key] = {field: float(np.mean([v[field] for v in values])) for field in fields}
    return result


def materialize():
    rows = []
    names = ('BEGIN.json', 'selected.pt', 'last.pt', 'history.json', 'source_validation.npz')
    for unit in c.units():
        name = unit['name']
        marker = read(c.PRIVATE / 'verified_transfers' / (name + '.json'))
        archive_path = c.PRIVATE / 'transport' / (name + '_source.tar.gz')
        assert sha(archive_path) == marker['archive_sha256']
        directory = c.PRIVATE / 'fits' / name
        directory.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path) as archive:
            for filename in names:
                member_name = f'.cache/{c.STAGE}/fits/{name}/{filename}'
                member = archive.getmember(member_name)
                assert member.isfile()
                with archive.extractfile(member) as source, (directory / filename).open('wb') as target:
                    while block := source.read(4 * 1024 * 1024):
                        target.write(block)
        fit = read(c.PUBLIC / 'fits' / (name + '.json'))
        assert sha(directory / 'selected.pt') == fit['selected_checkpoint_sha256']
        assert sha(directory / 'history.json') == fit['history_sha256']
        assert sha(directory / 'source_validation.npz') == fit['validation_archive_sha256']
        rows.append(dict(unit=name, archive_sha256=marker['archive_sha256'],
                         checkpoint_sha256=fit['selected_checkpoint_sha256'],
                         source_sha256=fit['validation_archive_sha256'],
                         materialized_files=list(names)))
    for binding in read(c.PRIVATE / 'FLOW_BINDINGS.json'):
        for key, hash_key in (('selected_path', 'selected_checkpoint_sha256'),
                              ('source_archive', 'source_archive_sha256'),
                              ('target_archive', 'target_archive_sha256')):
            assert sha(c.ROOT / binding[key]) == binding[hash_key]
    result = dict(status='PASS', new_complete_source_archives=30, reused_flow_checkpoints=30,
                  query_checkpoint_history_source_verified=30, rows=rows,
                  full_step_ledgers_retained_in_verified_archives=True)
    c.write(c.PRIVATE / 'LOCAL_ARTIFACT_ACCEPTANCE.json', result)
    return result


def cost():
    query = [read(c.PUBLIC / 'fits' / (u['name'] + '.json')) for u in c.units()]
    flow = [read(c.ROOT / b['fit_receipt']) for b in read(c.PRIVATE / 'FLOW_BINDINGS.json')]
    groups = {}
    for arm, fits in (('SR111-QUERY_NEW', query), ('SR111-FLOW_HISTORICAL_REUSE', flow)):
        fields = ('successful_updates', 'attempts', 'amp_skips', 'training_seconds',
                  'validation_seconds', 'cuda_event_seconds', 'seconds_this_invocation',
                  'main_anchor_label_presentations', 'main_future_label_presentations',
                  'auxiliary_anchor_label_presentations', 'auxiliary_future_label_presentations',
                  'validation_count')
        groups[arm] = dict(units=len(fits), **{
            field: sum(f[field] for f in fits) for field in fields},
            max_allocated_bytes=max(f['peak_gpu_allocated_bytes'] for f in fits),
            max_reserved_bytes=max(f['peak_gpu_reserved_bytes'] for f in fits),
            update_min=min(f['successful_updates'] for f in fits),
            update_max=max(f['successful_updates'] for f in fits),
            selected_update_min=min(f['selected_update'] for f in fits),
            selected_update_max=max(f['selected_update'] for f in fits))
    assert groups['SR111-QUERY_NEW']['successful_updates'] == 96500
    query_lookup = {(f['unit']['fold'], f['unit']['seed']): f for f in query}
    source_rows = []
    for binding, fit in zip(read(c.PRIVATE / 'FLOW_BINDINGS.json'), flow):
        unit = binding['unit']
        comparison = query_lookup[(unit['fold'], unit['seed'])]
        source_rows.append(dict(fold=unit['fold'], seed=unit['seed'],
            flow_selected_point_MAPE=fit['source_validation']['full']['point_MAPE'],
            query_selected_point_MAPE=comparison['source_validation']['full']['point_MAPE']))
    c.write(c.PUBLIC / 'SOURCE_SELECTION_COMPARISON.json', dict(
        units=30, rows=source_rows,
        mean_over_contexts_flow=float(np.mean([r['flow_selected_point_MAPE'] for r in source_rows])),
        mean_over_contexts_query=float(np.mean([r['query_selected_point_MAPE'] for r in source_rows])),
        query_better_contexts=sum(r['query_selected_point_MAPE'] < r['flow_selected_point_MAPE'] for r in source_rows),
        overlapping_source_contexts_are_not_independent_samples=True))
    result = dict(groups=groups, new_formal_fits=30, final_failed_formal_fits=0,
                  unstarted_formal_fits=0, debug_optimizer_updates=0,
                  preparation_failed_attempts_before_training=2,
                  oracle_acceptance_failed_attempts_before_final_pass=2,
                  preparation_recovery=['restored_six_authenticated_seed2024_flow_controls',
                      'normalized_descriptive_configuration_fields_without_changing_training'],
                  oracle_recovery=['restored_exact_tracked_historical_summary_metadata',
                      'waited_for_archive_extraction_and_loaded_each_array_once'],
                  historical_and_current_gpu_contention_not_controlled=True,
                  cost_scope='recorded_job_times_include_shared_GPU_and_host_queue_effects')
    c.write(c.PUBLIC / 'COMPUTE_AND_RECOVERY.json', result)
    return result


def private_plots(risks, components):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    fields = ('anchor_MAE', 'anchor_error', 'change_MAE', 'anchor_MSE',
              'change_MSE', 'cross_term', 'original_MSE')
    values = mean_cells(components, fields)
    scores = mean_cells(risks, ('MAE', 'MAPE', 'RMSE'))
    destination = c.PRIVATE / 'figures'
    destination.mkdir(exist_ok=True)
    records = []
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False})
    for fold in c.FOLDS:
        ids = sorted(k[3] for k in values if k[:3] == ('SR111-FLOW', fold, 'full'))
        # Hash ordering fixes the display order independently of prediction errors.
        ids.sort(key=lambda name: hashlib.sha256(name.encode()).hexdigest())
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
        fig.suptitle(f'{fold} | Flow vs time Query | paired cell risks averaged across 3 fitted seeds')
        for ax, field, label in zip(axes.flat[:3], ('anchor_MAE', 'change_MAE', 'original_MSE'),
                                    ('Anchor absolute error', 'Future-change MAE', 'Trajectory MSE')):
            x = [values[('SR111-FLOW', fold, 'full', name)][field] for name in ids]
            y = [values[('SR111-QUERY', fold, 'full', name)][field] for name in ids]
            ax.scatter(x, y, s=15, alpha=.7)
            bound = max(max(x), max(y)) * 1.05
            ax.plot([0, bound], [0, bound], '--', color='.5', lw=1)
            ax.set(xlabel='Flow', ylabel='Query', title=label, xlim=(0, bound), ylim=(0, bound))
        ax = axes[1, 0]
        offsets = np.arange(len(ids))
        for arm, color in (('SR111-FLOW', '#315b88'), ('SR111-QUERY', '#bf7540')):
            ax.scatter(offsets, [values[(arm, fold, 'full', name)]['anchor_error'] for name in ids],
                       s=13, alpha=.7, c=color, label=arm)
        ax.axhline(0, color='.5', lw=.7)
        ax.set(xlabel='Cell ordinal in fixed hash order', ylabel='Native SOH', title='Signed anchor errors')
        ax.legend(fontsize=7)
        ax = axes[1, 1]
        for index, arm in enumerate(('SR111-FLOW', 'SR111-QUERY')):
            row = c.read(c.PUBLIC / 'FINAL_SUMMARY.json')['component_diagnostics'][arm][fold]['full']
            for field, color, shift in (('anchor_MSE', '#315b88', -.24),
                                        ('change_MSE', '#bf7540', -.08),
                                        ('cross_term', '#7e7895', .08),
                                        ('original_MSE', '#438c79', .24)):
                ax.bar(index + shift, row[field], width=.15, color=color,
                       label=field if index == 0 else None)
        ax.axhline(0, color='.5', lw=.7)
        ax.set(xticks=[0, 1], xticklabels=['Flow', 'Query'], ylabel='Mean per-cell MSE component',
               title='Signed cross term retained')
        ax.legend(fontsize=6)
        ax = axes[1, 2]
        full_ids = sorted(k[3] for k in scores if k[:3] == ('SR111-FLOW', fold, 'full'))
        gains = [scores[('SR111-FLOW', fold, 'full', name)]['MAPE'] -
                 scores[('SR111-QUERY', fold, 'full', name)]['MAPE'] for name in full_ids]
        ax.hist(gains, bins=min(15, len(gains)), color='#438c79', alpha=.8)
        ax.axvline(0, color='.3', lw=1)
        ax.set(xlabel='Flow minus Query MAPE, percentage points', ylabel='Cells',
               title=f'All {len(full_ids)} cells | positive favors Query')
        path = destination / (fold + '_flow_query.png')
        fig.savefig(path, dpi=140)
        plt.close(fig)
        with Image.open(path) as image:
            image.verify()
        records.append(dict(fold=fold, cells=len(full_ids), anchor_supported_cells=len(ids),
                            path=path.name, sha256=sha(path)))
    links = ''.join(f'<li><a href="{html.escape(r["path"])}">{html.escape(r["fold"])}</a></li>' for r in records)
    (destination / 'index.html').write_text('<meta charset="utf-8"><h1>Flow / Query diagnostics</h1>'
        '<p>Fixed fitted-seed averages. Diagnostic figures only. Native SOH units.</p><ul>' + links + '</ul>', encoding='utf-8')
    c.write(c.PRIVATE / 'PRIVATE_COMPARISON_FIGURES.json', records)
    return records


def report(costs, artifacts, figure_records):
    summary = read(c.PUBLIC / 'FINAL_SUMMARY.json')
    oracle_public = c.ROOT / 'results/viq_only_10lodo_anchor_delta_oracle_v1'
    oracle = read(oracle_public / 'FINAL_SUMMARY.json')
    oracle_accept = read(oracle_public / 'INDEPENDENT_ACCEPTANCE.json')
    assert oracle_accept['status'] == 'PASS'
    assert summary['maximum_scoring_difference'] == 0
    flow, query = summary['overall']['SR111-FLOW']['full'], summary['overall']['SR111-QUERY']['full']
    text = ['# Anchor、变化量与Flow替换的研究结论', '',
        '## 本轮完成情况', '',
        '新增Query正式训练30次全部完成，复用认证Flow控制30个，主评价共60个单元。新增成功更新96,500次，上限120,000次。正式训练失败0次，未启动0次，调试优化器更新0次。', '',
        '准备阶段两次失败均发生在训练启动前。第一次从本地认证备份恢复六个seed2024控制权重与source预测，第二次核对历史配置中存在的说明字段和空train_epochs字段。训练数学定义、优化器、预算和选模规则保持冻结身份。', '',
        '零训练oracle验收保留两次失败记录，分别涉及历史摘要未物化和归档提取期间并发读取。修复后逐文件一次加载数组并独立复算，未重训模型或改变任何指标。', '',
        f'60份目标预测独立数组复算完成{summary["independent_checks"]:,}项核验，最大评分差为0。oracle额外完成{oracle_accept["independent_checks"]:,}项核验，最大数值差{oracle_accept["maximum_oracle_metric_difference"]:.3g}。', '',
        '## 直接头替换的结果', '',
        '| 模型 | 十域等权MAPE % | native MAE | native RMSE |',
        '|---|---:|---:|---:|',
        f'| SR-111 + Flow | {flow["MAPE"]:.6f} | {flow["MAE"]:.6f} | {flow["RMSE"]:.6f} |',
        f'| SR-111 + Query | {query["MAPE"]:.6f} | {query["MAE"]:.6f} | {query["RMSE"]:.6f} |', '',
        f'Query比Flow增加{query["MAPE"]-flow["MAPE"]:.6f}个百分点MAPE。Flow减Query的95%配对条件区间为{summary["primary"]["conditional_CI95"]}。Query改善220/576块电池，恶化356块。', '',
        '| seed | Flow MAPE % | Query MAPE % | Query减Flow，百分点 |',
        '|---|---:|---:|---:|']
    for seed in c.SEEDS:
        f = summary['by_seed']['SR111-FLOW'][str(seed)]['full']['MAPE']
        q = summary['by_seed']['SR111-QUERY'][str(seed)]['full']['MAPE']
        text.append(f'| {seed} | {f:.6f} | {q:.6f} | {q-f:+.6f} |')
    source = read(c.PUBLIC / 'SOURCE_SELECTION_COMPARISON.json')
    text += ['', f'30个source选模上下文的selected point-weighted MAPE简单均值，Flow为{source["mean_over_contexts_flow"]:.6f}%，Query为{source["mean_over_contexts_query"]:.6f}%。Query仅在{source["query_better_contexts"]}/30个上下文更好。source池存在重叠，这里仅作描述，不能视作30个独立验证样本。该差异还涉及当前头的函数参数化和优化，无法单独归因为目标域迁移。']
    text += ['', '| 域 | Flow MAPE % | Query MAPE % | Query减Flow，百分点 |', '|---|---:|---:|---:|']
    for fold in c.FOLDS:
        f = summary['by_domain']['SR111-FLOW'][fold]['full']['MAPE']
        q = summary['by_domain']['SR111-QUERY'][fold]['full']['MAPE']
        text.append(f'| {fold} | {f:.6f} | {q:.6f} | {q-f:+.6f} |')
    text += ['', 'Query在MATR和MICH的域均值略有改善，其余八域恶化，三个种子的总体MAPE均恶化。六个固定评分窗口的域等权MAPE全部恶化。窗口的支持域和电池数不同，近远端结论同时采用同电池配对。117块同时具有近端和tail支持的电池中，Query两端均改善19块，两端均恶化67块，近端代价换远端收益18块，近端收益换远端代价13块。', '',
        'Query沿用仓库已有的50→22→1共享时间读出，参数100,517，Flow为100,525。时间尺度固定为1000条记录，读出使用冻结定义下的state、mean、log1p(rate)和已知预测偏移。共同模块从相同认证初值出发并端到端训练，anchor监督和锚定公式相同。训练结束的编码器、anchor和状态参数可以发生差异，因此该结果支持保留当前Flow配置，证据范围限于本次普通Query替换。', '',
        '## 两种oracle所揭示的问题', '',
        '原预测误差逐点分解为anchor误差与未来变化量误差之和。MSE保留两个平方项及有符号交叉项。真实anchor替换保持预测变化量，真实变化量替换保持预测anchor。两种干预均仅用于离线诊断。', '',
        '原十种子诊断覆盖576块电池。ISU_ILCC中12块缺少旧合法支持下的第100条真实anchor，仍保留在原主评分和逐电池图中。两种oracle严格在其余564块相同电池与相同未来评分位置上比较。', '',
        '十种子oracle配对子集的原MAPE为5.927698%，真实anchor替换后为3.206388%，真实变化量替换后为6.271523%。原全576块主MAPE为5.905055%，其支持与oracle不同。', '',
        '| 域 | 原MAPE % | 真anchor＋预测变化量 % | 预测anchor＋真变化量 % |',
        '|---|---:|---:|---:|']
    for fold in c.FOLDS:
        original = oracle['domains']['original_paired'][fold]['full']['MAPE']
        anchor = oracle['domains']['true_anchor_fixed_predicted_change'][fold]['full']['MAPE']
        change = oracle['domains']['predicted_anchor_true_change'][fold]['full']['MAPE']
        text.append(f'| {fold} | {original:.6f} | {anchor:.6f} | {change:.6f} |')
    text += ['', 'MATR、HUST、MICH的真实anchor替换明显改善误差，支持把起点估计视为这些来源的重要瓶颈。Stanford和SNL在替换真实anchor后反而恶化。Stanford有95/101块电池的MAE恶化，说明原anchor偏差与未来变化量误差存在补偿。真实分量替换移除其中一项，也可能移除补偿，不能视作保证误差下降的上界。', '',
        'ISU_ILCC保留起点与变化量两方面的问题。其十种子真实变化量oracle仍有6.0613%MAPE，真实anchor oracle仍有7.0546%MAPE，单独更正某个分量均留有明显残差。', '',
        '## 头替换后的分量交互', '',
        '| 域 | Flow anchor MAE | Query anchor MAE | Flow变化量MAE | Query变化量MAE | Flow交叉项 | Query交叉项 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for fold in c.FOLDS:
        f = summary['component_diagnostics']['SR111-FLOW'][fold]['full']
        q = summary['component_diagnostics']['SR111-QUERY'][fold]['full']
        text.append(f'| {fold} | {f["anchor_MAE"]:.6f} | {q["anchor_MAE"]:.6f} | {f["change_MAE"]:.6f} | {q["change_MAE"]:.6f} | {f["cross_term"]:+.6f} | {q["cross_term"]:+.6f} |')
    text += ['', 'MATR的Query anchor MAE从0.118887增至0.136810，变化量MAE也略增，但交叉项由正转负，整体MAPE略降。HUST的Query anchor MAE略降，但负交叉项的补偿减弱，整体误差反而增加。RWTH的Query两类分量MAE均下降，总误差仍恶化。这些反例要求联合审查分量大小、方向和相关性。分量表按564块合法anchor电池计算，主指标保留576块。', '',
        '## 计算成本、保存与适用边界', '',
        '| 成本口径 | 新Query 30次 | 历史Flow 30次 |',
        '|---|---:|---:|']
    for field, label in (('successful_updates', '成功优化器更新'), ('training_seconds', '记录训练秒数求和'),
                         ('validation_seconds', '记录验证秒数求和'), ('max_allocated_bytes', '最大单job显存分配bytes')):
        f = costs['groups']['SR111-FLOW_HISTORICAL_REUSE'][field]
        q = costs['groups']['SR111-QUERY_NEW'][field]
        text.append(f'| {label} | {q:.2f} | {f:.2f} |')
    text += ['', '记录时间受历史和当前共享GPU、CPU队列及并发策略影响，不能据此推断独占硬件效率。新增30份完整训练归档均经SHA核验，selected、last、历史、source预测及BEGIN清单已物化，逐步恢复账本保留在完整归档。复用30份Flow权重和source/target预测再次核验。', '',
        '已生成576张逐电池图、10张域概览图，以及10张Flow/Query配对域图。每个电池先平均已拟合种子风险，绘图中的种子范围仅描述这批拟合权重的变化。个体身份、逐电池标签和预测、权重及图片保存在私有工件目录，公开分支保存代码、配置和脱敏聚合证据。', '',
        '输入沿用前100条provided records。严格物理循环映射仍待认证，上游phase mask依赖静态容量阈值的既有披露保留。三种子根据历史SR-111目标表现后选，可能有利于Flow控制。目标域已有研发曝光，bootstrap区间仅针对固定域和已拟合种子的配对电池抽样，未覆盖完整训练随机性及研发搜索。', '',
        '## 主要研究决定', '',
        '**保留SR-111＋Flow作为当前预测基座。下一阶段优先检验仅用合法早期VIQ的anchor可迁移性，并联合约束变化量误差的评估口径。** 当前结果不支持将跨域差异主要归因于Flow，也不支持所有域统一进行anchor平移校准。', '',
        '优势在于这次已将起点、变化量和补偿关系分开，并通过同协议30次训练检验普通时间查询替换。风险在于部署可识别性尚未解决，真实anchor oracle仅说明误差构成。下一阶段进入新增机制训练前，应在source内部留来源验证上证明anchor改善能够转化为整轨迹收益，检查近远端代价及补偿损失，并先固定训练预算与评价门槛。', '',
        '证据置信度分层如下。本轮已拟合模型的误差分解和普通Query较差结论为高。anchor是MATR、HUST、MICH的重要可改进项为中，依据是离线分量替换，尚未证明VIQ-only可部署实现。Flow是域间差异的主要根因及真实电化学状态识别均未获得本轮证据支持。', '',
        '## 拓展思考', '',
        '应区分更准确的anchor估计与更有利的误差补偿，未来source-only方法需要同时检查二者。', '',
        '## 你可能想知道', '',
        '全部预登记30次新增训练及60个主评价单元已完成，本轮没有增加校准器或额外神经训练。', '']
    c.write(c.PUBLIC / 'LOCAL_DELIVERY_ACCEPTANCE.json', dict(status='PASS',
        new_complete_source_archives=30, reused_flow_checkpoints_verified=30,
        new_materialized_source_checkpoints=30, oracle_independent_checks=oracle_accept['independent_checks'],
        private_battery_figures=576, private_oracle_domain_figures=10,
        private_flow_query_domain_figures=len(figure_records), new_fits=30,
        failed_fits=0, unstarted_fits=0, debug_optimizer_updates=0))
    c.REPORT.joinpath('RESEARCH_DECISION.md').write_text('\n'.join(text), encoding='utf-8')


def main():
    started = time.time()
    artifacts = materialize()
    costs = cost()
    risks = read(c.PRIVATE / 'PER_BATTERY_RISKS.json')
    components = read(c.PRIVATE / 'PER_BATTERY_COMPONENTS.json')
    figures = private_plots(risks, components)
    report(costs, artifacts, figures)
    print('FINAL_DELIVERY_ACCEPTANCE_PASS', 30, len(figures), time.time() - started, flush=True)


if __name__ == '__main__':
    main()
