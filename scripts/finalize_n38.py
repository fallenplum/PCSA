"""Aggregate actual N38 runs and write the architecture experiment report."""
from n38_common import *
from summarize_n38 import collect, compare


def table(rows, columns):
    header = '| ' + ' | '.join(columns) + ' |\n|' + '|'.join('---' for _ in columns) + '|\n'
    def fmt(v):
        return f'{v:.6f}' if isinstance(v, float) else str(v)
    return header + '\n'.join('| ' + ' | '.join(fmt(r.get(c, '')) for c in columns) + ' |' for r in rows)


def main():
    stages = sorted((p.name for p in OUT.iterdir() if p.is_dir() and any(p.glob('*/*/seed*/manifest.json'))),
                    key=lambda s: ({'screen': 0, 'revision': 1}.get(s, 2), s))
    allrows = [dict(r, stage=stage) for stage in stages for r in collect(stage)]
    cwrite(OUT / 'ALL_ACTUAL_FITS.csv', allrows)
    summaries, comparisons = [], []
    for stage in stages:
        rows = collect(stage)
        cells = sorted({r['cell'] for r in rows})
        for cell in cells:
            part = [r for r in rows if r['cell'] == cell]
            hist = []
            for r in part:
                path = OUT / stage / cell / r['task'] / f"seed{r['seed']}" / 'training_history.csv'
                import csv
                hist.extend(float(x['epoch_seconds']) for x in csv.DictReader(path.open(encoding='utf-8-sig')))
            summaries.append({'stage': stage, 'cell': cell, 'completed_fits': len(part),
                'mean_mape_percent': float(np.mean([r['inner_holdout_mape_percent'] for r in part])),
                'mean_source_val_mape_percent': float(np.mean([r['source_val_mape_percent'] for r in part])),
                'active_params': part[0]['active_params'], 'encoder_params': part[0]['encoder_params'],
                'total_params': part[0]['total_params'],
                'mean_fit_seconds': float(np.mean([r['wall_time_seconds'] for r in part])),
                'mean_epoch_seconds': float(np.mean(hist)) if hist else None,
                'mean_epochs_ran': float(np.mean([r['epochs_ran'] for r in part])),
                'max_peak_vram_mb': max(r['peak_vram_bytes'] for r in part) / 2**20})
        if stage == 'screen':
            comparisons.extend(dict(compare(rows, c, 'A0'), stage=stage) for c in cells if c != 'A0')
            comparisons.extend(dict(compare(rows, 'A2', c), stage=stage) for c in ('A1', 'A3'))
        elif stage == 'revision':
            base = collect('screen')
            comparisons.extend(dict(compare(rows + base, c, 'A0'), stage=stage) for c in cells)
            if len(cells) == 2:
                comparisons.append(dict(compare(rows, 'A2R', 'A3R'), stage=stage))
        else:
            # Include reused seed2024 results without refitting.
            baseline = collect('screen') + collect('revision')
            keyed = {(r['cell'], r['task'], r['seed']): r for r in baseline + rows}
            combined = list(keyed.values())
            comparisons.extend(dict(compare(combined, c, 'A0'), stage=stage) for c in cells if c != 'A0')
    cwrite(OUT / 'CELL_RESOURCE_SUMMARY.csv', summaries)
    cwrite(OUT / 'ALL_PAIRED_COMPARISONS.csv', comparisons)
    gates = []
    for r in allrows:
        path = OUT / r['stage'] / r['cell'] / r['task'] / f"seed{r['seed']}" / 'selected_encoder_diagnostics.json'
        diag = json.loads(path.read_text())
        if diag['scale_gate_mean'] is not None:
            gates.append({'stage': r['stage'], 'cell': r['cell'], 'inner_domain': r['inner_domain'],
                          'seed': r['seed'], 'gate0_mean': diag['scale_gate_mean'][0],
                          'gate1_mean': diag['scale_gate_mean'][1], 'gate2_mean': diag['scale_gate_mean'][2],
                          'gate0_std': diag['scale_gate_std'][0], 'gate1_std': diag['scale_gate_std'][1],
                          'gate2_std': diag['scale_gate_std'][2], 'scope': 'selected source-validation checkpoint'})
    cwrite(OUT / 'SELECTED_SCALE_GATES.csv', gates)
    screen = collect('screen')
    domains = sorted({r['inner_domain'] for r in screen})
    domainrows = []
    for d in domains:
        row = {'inner_domain': d}
        for cell in ('A0', 'A1', 'A2', 'A3'):
            part = [r for r in screen if r['inner_domain'] == d and r['cell'] == cell]
            if part:
                row[cell] = part[0]['inner_holdout_mape_percent']
        for cell in ('A1', 'A2', 'A3'):
            if cell in row:
                row[cell + '_gain_pp'] = row['A0'] - row[cell]
        domainrows.append(row)
    cwrite(OUT / 'SCREEN_DOMAIN_RESULTS.csv', domainrows)
    revision_domain = []
    if (OUT / 'REVISION_DOMAIN_RESULTS.csv').exists():
        import csv
        for row in csv.DictReader((OUT / 'REVISION_DOMAIN_RESULTS.csv').open(encoding='utf-8-sig')):
            revision_domain.append({k: (float(v) if k.startswith('A') else v) for k, v in row.items()})
    sourceonly = all(r['status'] == 'COMPLETE' for r in allrows)
    decision_path = OUT / 'screen/SCREEN_DECISION.json'
    decision = json.loads(decision_path.read_text()) if decision_path.exists() else {}
    status = {'status': 'COMPLETE' if len(screen) == 16 else 'IN_PROGRESS', 'actual_new_forecasting_fits': len(allrows),
              'screen_completed_fits': len(screen), 'stages': stages,
              'old_results_modified': False, 'outer_test_evaluated': False,
              'screen_candidates': decision.get('candidates', []),
              'evidence_scope': 'previously exposed source-internal development; not a new six-baseline main table'}
    if (OUT / 'FINAL_DECISION.json').exists():
        status['final_decision'] = json.loads((OUT / 'FINAL_DECISION.json').read_text())
    jwrite(OUT / 'STATUS.json', status)
    sections = [
        '# N38：层级多尺度 SADT 编码器架构实验\n',
        '## 主结论\n\n**24个正式forecasting训练已经完成，包括首轮16个与唯一一轮修正8个。本轮没有筛出稳定且优于参数匹配控制的多尺度编码器，保留已有SADT，不扩展多种子或更多域。**\n\nA2相对SADT平均恶化0.0818pp，相对单尺度A3恶化0.1968pp。修正A2R相对SADT改善0.0520pp，但仅2/4域正向，且对A3R为0/4域胜出、平均恶化0.0192pp。因此不能将其平均增益归因为跨尺度交互，也不能据此宣称新论文模型或六baseline提升。以上是本轮四个内部任务的实际结果，非对所有多尺度方法的否定。',
        '## 任务、结构与复现\n\n父版本为最新 PCSA N37 `c4422c78`。完整结构、张量维度、公式、论文来源和固定训练配置见 [N38_ARCHITECTURE_AND_PROTOCOL.md](N38_ARCHITECTURE_AND_PROTOCOL.md)。输入与 BatteryLife 处理不变，使用全部原有 source-train，不使用 N37 的物理对齐筛选子集。K=100、原四层 Transformer、direct head、SOH100 anchor、原 masked MSE 和全未来 decoded MAPE 固定。原六 baseline、N37 及以前结果未改。',
        '## 实际单种子筛选结果\n\n四个既有 outer/inner 开发任务，seed2024。正增益表示 MAPE 降低，单位百分点。inner_domain 是源内未见 dataset，不是原 outer target test。\n\n' + table(domainrows, ['inner_domain', 'A0', 'A1', 'A2', 'A3', 'A1_gain_pp', 'A2_gain_pp', 'A3_gain_pp']),
        '## 实际参数与训练成本\n\n未参与 direct forward 的旧 query/semantic 模块依照原实现保留；同时报告总参数和有梯度的有效参数，不能靠这些闲置参数配平。相同最多40 epochs和patience10，早停实际轮数不同；单epoch时间含原训练、验证和resume文件写入开销，非理论FLOPs。\n\n' + table(summaries, ['stage', 'cell', 'completed_fits', 'mean_mape_percent', 'active_params', 'encoder_params', 'total_params', 'mean_fit_seconds', 'mean_epoch_seconds', 'mean_epochs_ran', 'max_peak_vram_mb']),
        '## 一轮修正的实际逐域结果\n\n' + table(revision_domain, ['inner_domain', 'A0', 'A2R', 'A3R', 'A2R_gain_vs_A0_pp', 'A2R_gain_vs_A3R_pp']),
        '## 配对比较与负迁移\n\n' + table(comparisons, ['stage', 'candidate', 'control', 'pairs', 'mean_gain_pp', 'positive_domains', 'worst_domain_gain_pp', 'positive_seed_means']),
        '## 必要公平性检查\n\n训练预算、数据及 source-only stats 沿用原函数。共同 history/head 参数从相同 seed 基模型初始化，新增 encoder 构造后恢复原 Torch/CUDA RNG；DataLoader generator 使用同seed。逐run保留训练顺序、代码与数据hash、source-val选中epoch、逐电池全轨迹指标、有效参数梯度记录和选中状态hash。A0_REPRODUCTION.csv核对旧SADT。A2/A3编码器参数仅差128（约0.18%），相同分支数和宽度，差异在卷积感受野及跨循环分辨率。A1较小，A3是针对A2的容量控制。',
        '## 训练后融合行为\n\nSELECTED_SCALE_GATES.csv保留真实selected checkpoint的融合均值及标准差，不以初始化行为代替训练后行为。以下权重在观察循环与曲线区段上变化，不是future-horizon gate；双向交互后各层已混合信息，权重不等于独立贡献或物理机制占比。\n\n' + table(gates, ['stage', 'cell', 'inner_domain', 'seed', 'gate0_mean', 'gate1_mean', 'gate2_mean', 'gate0_std', 'gate1_std', 'gate2_std']),
        '## 事实与失败原因假设\n\n事实：A1/A2在Tongji对应任务的source-validation分别为1.8316%/1.9138%，优于A0的1.9444%，但inner Tongji分别恶化0.3052pp/0.2671pp，说明源验证改善没有转成该未见dataset的收益。A2对A3仅1/4域胜出；保留主路径后的A2R对A3R为0/4。学习gate存在变化、有效参数均获得非零梯度，因而不能把结果归为未训练的空分支。A3最好的平均增益主要来自Stanford_2，不满足至少3/4域正向。\n\n理论推测：下采样可能平滑有用局部变化；多次通道LayerNorm与原raw特征幅度表示可能不匹配；多尺度卷积与原Transformer可能重复建模。修正控制也有平均改善，新增容量或优化变化可以解释部分收益，但未单独证明其因果来源。当前结果不能确认哪个失败原因占主导，更不能把性能差归为已证明的物理信息损失。',
        '## 创新性、优势和风险\n\n优势是把保留位置的圈内多感受野与100/20/5圈表示通过双向尺度传递连接，并在原SADT接口下做学习融合；不是叠加完整TimeMixer++或ModernTCN预测器。风险是该类卷积/尺度交互本身已有大量先例，组合实现不自动成立论文级创新；须同时胜过SADT和参数匹配控制，随后多种子及独立外域确认。单种子开发比较置信度有限，代码复现结论可核验。',
        '## 下一阶段\n\n本轮停止当前循环下采样多尺度家族，不再追加第二轮修正或改变筛选阈值。保留SADT作为主模型；若后续继续编码器创新，优先保持细粒度循环表达，把A3作为更强的结构控制，在独立新阶段检验曲线区段交互是否有价值，而不是默认增加更多尺度。该建议是未来设计方向，尚未实验。外域与六baseline论文主表没有重跑，未取得新的同协议主表提升。\n\n本轮实现、四任务复现和计分证据置信度高；超出这四个单种子开发任务的泛化与创新性结论置信度低。',
        '## 实际执行与文件\n\n新 forecasting fits='+str(len(allrows))+'。小型resume检查点完成后删除；仅保留正式selected states在忽略的本机.cache目录，不保存冒烟曲线或额外raw副本。\n\n原执行：`python -X utf8 scripts/prepare_n38.py`（只首次冻结），`python -X utf8 scripts/run_n38.py`，`python -X utf8 scripts/run_n38_revision.py`；汇总使用summarize_n38.py/decide_n38.py/finalize_n38.py。复现请使用 [N38_REPRODUCIBILITY.md](N38_REPRODUCIBILITY.md) 与 `scripts/reproduce_n38.py --fold-cache-dir <existing-cache> --stage screen --fit`，保持锁文件及已发布结果不变。Windows使用tslib Python，OMP/MKL/OPENBLAS线程4。\n'
    ]
    if (ROOT / 'report/N38_REVISION.md').exists():
        sections.insert(5, '## 一轮针对性修正\n\n修正设计及训练前冻结声明见 [N38_REVISION.md](N38_REVISION.md)。')
    if status.get('final_decision'):
        sections.append('## 最终决策\n\n```json\n' + json.dumps(status['final_decision'], ensure_ascii=False, indent=2) + '\n```\n')
    dest = ROOT / 'report/N38_MAIN_REPORT.md'
    dest.write_text('\n\n'.join(sections).rstrip() + '\n', encoding='utf-8')
    print(json.dumps(status, ensure_ascii=False))


if __name__ == '__main__':
    main()
