"""Validate saved pilot summaries and create deidentified local review outputs.

No raw/processed/corpus inputs are opened, and no new prediction task is run.
"""
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import collections
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def write(name,obj):
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=True,allow_nan=False);f.write('\n')

def main():
    result=read('RESULTS.json');done=read('PILOT_DONE.json');coverage=read('COVERAGE.json')
    freeze=read('FREEZE_RECEIPT.json');tests=read('TESTS_DONE.json')
    assert hashlib.sha256((OUT/'FROZEN_PROTOCOL.json').read_bytes()).hexdigest()==freeze['protocol_sha256']
    assert all(hashlib.sha256((OUT/name).read_bytes()).hexdigest()==sha for name,sha in tests['executable_source_sha256'].items())
    assert done['status']=='COMPLETE' and done['entities_completed']==done['selected_raw_entities']==87
    records=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT/'local_private').glob('record_*.json'))]
    assert len(records)==87 and len({r['stable_id'] for r in records})==87
    assert all(r['source']['stat_unchanged'] for r in records)
    assert all(len(r['retained_index_mapping_and_capacity_summaries'])<=200 for r in records)
    eligible=[r for r in records if r['eligible']]
    assert len(eligible)==85
    assert sum(r['eligible'] for r in records)==sum(r['usable_entities'] for r in coverage)
    max_OLS_difference=0.
    grouped=collections.defaultdict(list)
    for r in eligible:
        rows=r['retained_index_mapping_and_capacity_summaries'];x=np.array(r['X']);y=r['Y']
        expected=np.array([v['Q']/rows[99]['Q'] for v in rows[:100]],dtype=np.float64)
        np.testing.assert_array_equal(x,expected)
        assert y==rows[199]['Q']/rows[99]['Q']
        assert r['prefix_invariant']['exact']
        assert r['prefix_invariant']['prefix_only_sha256']==r['prefix_invariant']['from_first200_sha256']
        # Independent Vandermonde least-squares check of the closed-form OLS.
        t=np.arange(81,101,dtype=float)
        coefficient=np.linalg.lstsq(np.column_stack([t,np.ones(20)]),x[80:100],rcond=None)[0]
        independent=float(coefficient[0]*200+coefficient[1])
        centered=t-t.mean()
        original=float(x[80:100].mean()+np.dot(centered,x[80:100]-x[80:100].mean())/np.dot(centered,centered)*(200-t.mean()))
        max_OLS_difference=max(max_OLS_difference,abs(independent-original))
        assert abs(independent-original)<1e-12
        grouped[r['domain']].append((y,independent))
    for domain,items in grouped.items():
        y=np.array([x[0] for x in items]);linear=np.array([x[1] for x in items])
        for name,pred in [('persistence',np.ones(len(y))),('linear',linear)]:
            error=pred-y;m=result['per_domain_metrics'][domain][name]
            assert abs(m['MAE']-np.abs(error).mean())<1e-12
            assert abs(m['RMSE']-np.sqrt(np.mean(error**2)))<1e-12
            assert abs(m['signed_bias_pred_minus_Y']-error.mean())<1e-12
    pairs=read('local_private/PAIRS.json')
    by_id={r['stable_id']:r for r in eligible}
    pair_rows=[]
    for group in ('near','far'):
        ids=[p[k] for p in pairs[group] for k in ('first','second')]
        assert len(set(ids))==len(ids)
        for pair in pairs[group]:
            a=by_id[pair['first']];b=by_id[pair['second']]
            distance=float(np.sqrt(np.mean((np.array(a['X'])-np.array(b['X']))**2)))
            assert distance==pair['prefix_RMSE']
            assert distance<=.01 if group=='near' else distance>=.05
            assert pair['abs_deltaY']==abs(a['Y']-b['Y'])
        for subset in ('all','same_domain','cross_domain'):
            pair_rows.append({'group':group,'subset':subset,**result['pair_diagnostic'][group][subset]})
    with (OUT/'PAIR_DIAGNOSTIC.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(pair_rows[0]));writer.writeheader();writer.writerows(pair_rows)
    public_unit_counts={
        'records_with_declared_discharge_capacity_in_Ah':sum(all(x['declared_Ah_field_present'] for x in r['retained_index_mapping_and_capacity_summaries']) for r in records),
        'records_with_conflicting_explicit_units':sum(bool(r['explicit_header_capacity_units']) and any(v.strip().lower() not in {'ah','a*h','a.h','ampere-hour','ampere-hours','ampere hour','ampere hours'} for v in r['explicit_header_capacity_units'].values()) for r in records),
        'unit_evidence':'exact supplied field discharge_capacity_in_Ah; external sensor calibration/conversion chain remains uncertified',
    }
    checks={'status':'PASS','raw_or_processed_files_reopened':0,'saved_records_checked':87,
            'saved_eligible_ratios_checked':85,'independent_OLS_max_absolute_difference':max_OLS_difference,
            'saved_baseline_metrics_reproduced':True,'pair_distance_target_difference_and_no_reuse_verified':True,
            'frozen_protocol_and_execution_sources_unchanged':True,
            'unit_summary':public_unit_counts,'current_provided_PKL_instrument_provenance_certified':False}
    write('FINAL_CHECKS.json',checks)
    metrics=result['primary_equal_domain_metrics'];p=metrics['persistence'];l=metrics['linear']
    counted=result['coverage_gate']['counted_domains']
    improved=[d for d in counted if result['per_domain_metrics'][d]['linear']['MAE']<result['per_domain_metrics'][d]['persistence']['MAE']]
    decision={'operational_decision':result['decision'],
              'near_diagnostic_decision':result['near_diagnostic_decision'],
              'scientific_conclusion':'INCONCLUSIVE_FOR_ROBUST_CROSS_DOMAIN_PREDICTIVE_INFORMATION',
              'interpretation':'The fixed linear slope improves MAE in7/9 counted domains and slightly improves equal-domain MAE, but equal-domain RMSE worsens and two domains degrade. This is descriptive development evidence, not an independent-confirmation or identifiability guarantee.',
              'performance_threshold_or_statistical_gate_added_after_results':False,
              'automatic_expansion_or_new_model_authorized':False,'publication':'LOCAL_ONLY_PENDING_REVIEW',
              'old_routes_resumed':False,'blockers':[]}
    write('DECISION.json',decision)
    lines=[
      '# 前100条记录容量比预测第200条的固定开发先导',
      '',
      '**执行有效性：GO_BOUNDED_PILOT_VALIDITY。稳健跨域预测信息的研究结论：INCONCLUSIVE。** 固定线性趋势在计入主统计的9域中7域优于persistence，等域MAE由0.024506降至0.022037；等域RMSE由0.026891升至0.027567。该混合结果只支持继续审查这一有边界的问题，尚不支持宣称跨域稳定预测能力或论文级创新。本轮已结束，不自动扩跑或发布。',
      '',
      '协议在选样和raw读取之前冻结，执行源码由通过合成测试时的指纹锁定。用户指定的Q_r为第r条保留记录自身discharge_capacity_in_Ah有限值最大值，要求其为正；输入X_r=Q_r/Q_100（r=1..100），目标Y=Q_200/Q_100。Q_100是截止时可见量。nominal capacity、SOC interval、域名和其它文件元数据均未作为特征或归一化条件。该任务描述当前提供记录的容量比，不认证真实SOH、标准全容量、物理循环寿命或EOL。',
      '',
      '## 固定样本与覆盖',
      '',
      '限定此前576条已曝光开发身份，每域按精确battery_id的Python Unicode字典序取前min(10,n)条。共87条，前轮十条首样本全部包含；无替换，定位均唯一。物理同体未认证，只能称记录级去重。没有读取旧183/170验证测试角色文件；选择阶段只读取已登记N46折中的battery_id和canonical_dataset_id身份成员，没有读取其目标或mask。重抽样不构成独立确认集。',
      '',
      '| 域 | 固定样本 | 可用 | 排除 | 计入主等域统计 | 前200条内循环号间断次数 |',
      '|---|---:|---:|---:|---|---:|',
    ]
    for c in coverage:
        lines.append(f"| {c['domain']} | {c['selected_entities']} | {c['usable_entities']} | {c['excluded_entities']} | {'是' if c['counted_in_coverage_and_primary_equal_domain'] else '否，仅描述'} | {c['cycle_number_positive_gaps']} |")
    lines += ['',
      '共85条可用。ISU_ILCC和UL_PUR各有1条不足200条，均按预设规则排除，没有换样本或horizon。计入覆盖的9域有84条，每域至少5条，超过60条、6域的门槛。UL_PUR仅1条可用，单列描述，不进入主等域均值。全部87条的前100条容量均有效，87项真实前缀截断不变量检查逐元素完全相等；没有触发真实数据提取修复。',
      '',
      '单位证据是所提供字段明确标注discharge_capacity_in_Ah，检查范围内无冲突单位字段；没有独立认证仪器校准或单位换算链。前200条范围内无缺失、非数值、重复或倒序cycle_number；RWTH和Tongji合计分别有10和33次正间断，原号原序均保留。没有容量非有限样本或前缀无效值。这里的间断统计涵盖新固定集合的前200条，与前轮单条完整轨迹的间断数范围不同。',
      '',
      '## 两个固定基线',
      '',
      'persistence预测Y=1。linear仅用X_81..X_100对序号81..100拟合含截距的最小二乘直线，并在200处外推，不截断输出。没有跨记录学习、超参选择或其它horizon。下表MAE、RMSE、bias均为无量纲容量比；signed bias定义为预测值减Y。',
      '',
      '| 域 | n | persistence MAE | RMSE | bias | linear MAE | RMSE | bias |',
      '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for d,ms in result['per_domain_metrics'].items():
        a=ms['persistence'];b=ms['linear'];label=d+('（仅描述）' if d not in counted else '')
        lines.append(f"| {label} | {a['n']} | {a['MAE']:.6f} | {a['RMSE']:.6f} | {a['signed_bias_pred_minus_Y']:+.6f} | {b['MAE']:.6f} | {b['RMSE']:.6f} | {b['signed_bias_pred_minus_Y']:+.6f} |")
    lines.append(f"| 主等域均值 | 9域84条 | {p['MAE']:.6f} | {p['RMSE']:.6f} | {p['signed_bias_pred_minus_Y']:+.6f} | {l['MAE']:.6f} | {l['RMSE']:.6f} | {l['signed_bias_pred_minus_Y']:+.6f} |")
    lines += ['',
      f"等域统计对9个计入域的各指标取算术平均；等域RMSE是各域RMSE的均值。MAE乘100分别为{p['MAE']*100:.4f}和{l['MAE']*100:.4f}个容量比百分点，差值{(l['MAE']-p['MAE'])*100:+.4f}个百分点，不是MAPE。linear在7/9域降低MAE，但CALCE和ISU_ILCC退化；ISU_ILCC的MAE从{result['per_domain_metrics']['ISU_ILCC']['persistence']['MAE']*100:.4f}升至{result['per_domain_metrics']['ISU_ILCC']['linear']['MAE']*100:.4f}个百分点。没有事后添加性能门槛或统计显著性检验。",
      '',
      '## 固定近前缀诊断',
      '',
      '按完整100点归一化前缀RMSE判定near≤0.01、far≥0.05，中间不计。这些是预设分辨率，不是测量精度或工业容差。near和far各自按距离、稳定身份升序贪心配对，每组内不复用记录；完成配对后才读取Y计算差异。一个记录可分别出现在near和far，两个组不构成相互独立样本。',
      '',
      '| 组 | 范围 | 不复用对数 | 平均绝对ΔY | 中位数 | p95 | 最大值 | 绝对ΔY>0.04比例 |',
      '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    names={'all':'全部','same_domain':'同域','cross_domain':'跨域'}
    for r in pair_rows:
        lines.append(f"| {r['group']} | {names[r['subset']]} | {r['n']} | {r['mean']:.6f} | {r['median']:.6f} | {r['p95']:.6f} | {r['max']:.6f} | {r['fraction_abs_deltaY_gt_0_04']:.2%} |")
    lines += ['',
      'near有1188条候选边，接受36个不复用对（28同域、8跨域），超过15对门槛；这36对中无绝对ΔY>0.04者。far有391条候选边，接受10对（1同域、9跨域），其中2对超过0.04。完整分布含min、p25、p75、p90、p95和max，保存在PAIR_DIAGNOSTIC.csv/JSON。近组跨域只有8对，远组同域只有1对；这些组的域组成不同，不能从近远差异直接作因果解释。没有开展元数据关联、检索预测，也不将任何配对结果解释为不可约误差下界或可辨识性的保证。',
      '',
      '## 执行验证与决定',
      '',
      f"19项合成测试在真实raw读取前通过。开发时修正过两个仅由合成测试发现的读取器问题，失败日志保留在受控本地；真实前缀不变量没有失败，也没有使用一次修复额度。一次性执行耗时{done['elapsed_seconds']:.3f}秒，CPU单线程、无GPU，共打开87个raw实体、解码17332条保留记录，任何实体均不超过前200条。PKL帧可能预取截止后的序列化字节，但没有解码第201条；输入指纹仅覆盖实际读取的序列化字节，并记录其范围与字节数，不冒称完整文件哈希。",
      '',
      f"87个源文件size/mtime读取前后一致。只基于已保存的本地摘要完成二次结果核验，没有重读raw：输入和目标容量比、配对阈值/不复用/目标差异、全部基线指标复核通过，独立最小二乘解与闭式解最大绝对差{max_OLS_difference:.3g}。冻结协议与执行源码未改变。",
      '',
      '操作层面为GO_BOUNDED_PILOT_VALIDITY，near诊断为DESCRIPTIVE_NEAR_DIAGNOSTIC_MINIMUM_MET；稳健跨域预测信息仍为INCONCLUSIVE。线性趋势提供了部分域上的描述性预测信号，但等域MAE与RMSE不一致、两域退化，且所有记录均已曝光。上述结果既不证明不存在更好的前缀预测器，也没有解决物理同体、仪器级溯源或独立确认问题。',
      '',
      '本轮不恢复scalar-wave、N46或N30，不与其旧分数混排。没有processed-SOH读取、权重或神经模型、正式测试评分、多horizon、额外种子、全量corpus重构、插值、平滑、补号或源文件写入。身份、输入指纹、原序号映射、逐记录容量摘要、配对和排除身份仅在local_private内；对外材料只有聚合。本轮本地完成，尚未推送GitHub，等待审查，不自动扩跑。',
      '',
      '核心交付为FROZEN_PROTOCOL.json、FREEZE_RECEIPT.json、pilot_core.py、prefix_reader.py、prepare_selection.py、run_pilot.py、test_pilot.py、TESTS_DONE.json、synthetic_tests_final.log、COVERAGE.csv/JSON、COVERAGE_GATE.json、BASELINE_METRICS.csv/JSON、PAIR_DIAGNOSTIC.csv/JSON、RESULTS.json、DECISION.json、FINAL_CHECKS.json及PILOT_DONE.json。prepare_selection.py含本机来源配置，仅本地使用；未来发布须继续遵守私有路径和输入清单禁传边界。',
      '',
    ]
    with (OUT/'REPORT_ZH.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    print(json.dumps({'status':'REVIEW_PACKAGE_COMPLETE','decision':decision['operational_decision'],
         'scientific_conclusion':decision['scientific_conclusion'],'near_pairs':len(pairs['near']),
         'final_checks':'PASS','raw_reopened':0,'remote_publication':'NOT_ATTEMPTED'}))

if __name__=='__main__':main()
