"""Chinese, coverage-backed decision without rebuilding or training models."""
import csv
import subprocess
import numpy as np
from . import common as c


DETAILS={
    'CALCE':('容量中值滤波及全局阈值筛选后重编号，个别电池再跳过首条',
             '原Excel日期/原Cycle_Index与过滤映射；全局容量筛选的前缀依赖'),
    'HUST':('原data字典按cycle+1取出并保留该号；跳过两条的公开特例不在本576队列',
            '确认原实验老化起点；连续编号路径已有代码支持'),
    'ISU_ILCC':('从原cycling数组编序号，删除RPT之后的记录，再压缩重编号',
                'Cycling_json/RPT_json与原时间边界，恢复被删除记录位置'),
    'MATR':('跳过原数组index0；两条公开特例在前100范围还替换为下一原数组条目',
            '原summary.cycle与实际V/I波形可直接核对；形成圈与老化起点另行登记'),
    'MICH':('按名为RPT_current的电流条件保留记录，重编号后再减2',
            '原timeseries/cycle_data中的Cycle_Index、记录类型与RPT间老化计数'),
    'RWTH':('由放电起点切分区间，跳过首个不完整区间，容量异常过滤后保留区间号',
            '原CSV的计数与分段边界；本地nms_size500与官方固定版本250存在差异'),
    'SNL':('筛除特定半圈记录后对Cycle_Index压缩重编号',
           '原CSV计数、半圈与完整循环定义，以及形成圈起点'),
    'Stanford_2':('对原cycle_index重新编号，删除形成记录并减1',
                  '原cycle_index到提供编号的映射及形成圈起点'),
    'Tongji':('保留原CSV cycle number，丢弃编号小于2和容量阈值筛除记录',
              '明确删除后的空槽，禁止用后续圈补足100条；确认形成圈计数约定'),
    'UL_PUR':('跳过原Cycle_Index小于12的记录，再减11',
              '原计数12是否为老化起点，前11圈的实验角色及原CSV映射'),
}


def csv_write(name,rows):
    fields=list(dict.fromkeys(key for row in rows for key in row))
    with (c.PUBLIC/(name+'.csv')).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def generate():
    census=c.read(c.PUBLIC/'SUPPLIED_COORDINATE_CENSUS.json')
    raw=c.read(c.PUBLIC/'RAW_IDENTITY_VERIFICATION.json')
    labels=c.read(c.PUBLIC/'LABEL_COORDINATE_AUDIT.json')
    sources=c.read(c.PUBLIC/'CONVERTER_SOURCE_AUTHENTICATION.json')
    original=c.read(c.PUBLIC/'ORIGINAL_MATR_COORDINATE_AUDIT.json')
    cutoff=c.read(c.PUBLIC/'MATR_ACTUAL_CUTOFF_VERIFICATION.json')
    cutoff_support=c.read(c.PUBLIC/'MATR_ORIGINAL_CUTOFF_INPUT_SUPPORT.json')
    gaps=c.read(c.PUBLIC/'WITHIN_PREFIX_INTERNAL_GAPS.json')
    tongji_gaps=next(row for row in gaps['rows'] if row['domain']=='Tongji')
    assert tongji_gaps['internal_gap_cells']==30
    assert tongji_gaps['internal_missing_cycle_numbers']==78
    assert cutoff['status']==cutoff_support['status']=='PASS'
    assert census['unique_batteries']==raw['raw_files_authenticated']==576
    assert raw['status']=='PASS'
    rows=[r for r in census['domain_cutoff_rows'] if r['cutoff']==100]
    affected=sum(r['changed_coordinate_batteries'] for r in rows)
    beyond=sum(r['visible_records_beyond_supplied_cutoff'] for r in rows)
    assert affected==70 and beyond==121
    assert all(r['raw_input_and_label_prefix_mismatch_cells']==0 for r in labels['domain_rows'])
    csv_write('DOMAIN_RECORD_TO_SUPPLIED_CYCLE',census['domain_cutoff_rows'])
    csv_write('LODO_ROLE_COORDINATE_IMPACT',census['lodo_role_rows'])
    csv_write('LABEL_QUERY_COORDINATE_IMPACT',labels['domain_rows'])
    lineage=[dict(domain=r['domain'],batteries=r['batteries'],
        supplied_coordinate_changed_cells=r['changed_coordinate_batteries'],
        converter_operation=DETAILS[r['domain']][0],
        evidence_or_required_original_material=DETAILS[r['domain']][1],
        all_physical_aging_cycle_origins_certified=False) for r in rows]
    csv_write('ORIGINAL_CYCLE_LINEAGE_STATUS',lineage)
    old_head=subprocess.check_output(['git','-C',str(c.SOURCE),'rev-parse','HEAD'],text=True).strip()
    assert old_head==c.BASE
    previous=c.read(c.SOURCE/'.cache/self_reference_selection_factorial_v1/FINAL_DELIVERY_COMPLETE.json')
    assert c.sha(c.SOURCE/'report/self_reference_selection_factorial_v1/FINAL_REPORT.md')==previous['final_report_sha256']
    rules=dict(status='AUDIT_DECISION_REBUILD_REQUIRED_BEFORE_STRICT_PHYSICAL100_CLAIM',
        preserved_cohort=576,original_training_models_reused_for_audit=0,
        new_neural_training=0,new_model_forwards=0,new_scalers_fitted=0,
        original_raw_files_or_labels_modified=False,old_80_unit_report_sha256=previous['final_report_sha256'],
        old_research_commit=c.BASE,
        supplied_coordinate_affected_cells=affected,visible_records_beyond_supplied100=beyond,
        explicit_origin_needed_for_formation_and_RPT=True,
        source_train_affected_in_every_fold=63,source_validation_affected_in_every_fold=7,
        MATR_original_counter_metadata_cells=original['original_summary_coordinate_vectors_recovered'],
        MATR_direct_actual_cutoff_unique_matches=cutoff['unique_expected_cutoff_matches'],
        MATR_visible_records_beyond_original_counter100=cutoff_support['network_visible_records_above_original_counter100'],
        all_domains_original_physical_cycle_mapping_complete=False,
        input_dataset_rebuilt=False,selected_checkpoints_promoted_to_physical100=False,
        numerical_old_results_recomputed=False,
        recommended_next_action='reconstruct_author_cycle_crosswalk_and_prefix_contract_before_new_matched_training')
    c.write(c.PUBLIC/'RESEARCH_DECISION.json',rules)
    c.write(c.REPORT/'REBUILD_ENTRY_CONDITIONS.json',dict(
        status='REQUIRED_BEFORE_ANY_STRICT_CYCLE100_TRAINING',
        conditions=[
            'retain every frozen battery and role; list unavailable physical mappings explicitly',
            'declare experimental aging origin and formation/RPT/incomplete-cycle counting rules',
            'recover record-to-original-counter mapping; do not infer it from compacted integers alone',
            'exclude observations after the declared physical cutoff before any preprocessing',
            'preserve holes with point masks; do not take the first100 valid or retained cycles',
            'form reference q_ref from the first20 physical slots under the same origin',
            'fit both original and reference scalers only on newly legal source-train prefixes',
            'join source supervision, predicted anchor origin and fixed query coordinates to the same axis',
            'freeze legal capacity supports and absent-label handling on the reconstructed axis',
            'validate upstream filtering dependence using the allowed prefix',
            'verify byte-equivalence before reusing any input or scaler artifact',
            'lock new matched baseline and candidate training identities before evaluation'],
        this_audit_starts_no_training_matrix=True))
    commit=sources['upstream_commit']
    def url(name):
        return f'https://github.com/Ruifeng-Tan/BatteryLife/blob/{commit}/process_scripts/preprocess_{name}.py'
    lines=['# 前100条记录与前100个实验循环的坐标审计','',
        '## 主要决定','',
        '**需要先重建严格循环坐标合同及受影响输入，再开展对应的匹配验证。现有80单元结果继续归档为前100条提供记录协议的结果。**',
        '本轮提供编号的计数核对已覆盖全部576块电池。物理老化循环的全来源映射仍有待补齐材料，已明确记录缺口。形成圈、RPT和不完整循环的计数起点须事前固定。',
        '', '## 审计覆盖与操作边界','',
        f"- 校验全部576份原始提供PKL的SHA256，合计{raw['total_raw_bytes']/2**30:.3f} GiB。重放576份缓存编号与实际SR输入mask的对应关系。",
        f"- 直接反序列化抽检{raw['direct_raw_products_deserialized']}份PKL的循环编号，覆盖全部10个来源。逐电池明细和路径保存在私有目录。",
        f"- 从四批原始MATR MAT恢复{original['original_summary_coordinate_vectors_recovered']}份summary.cycle。第一阶段对6块电池的首条、末条共12个端点进行V/I前128点及完整长度匹配，全部通过。",
        f"- 全队列MATR末条匹配的状态为{cutoff['status']}，比较{cutoff['battery_cutoffs_compared']}块，唯一符合转换规则的匹配{cutoff['unique_expected_cutoff_matches']}块。未逐点重放每块电池全部100条完整波形。",
        '- 核对576份旧标签序号到提供循环编号的映射，只解码坐标成员。新增训练、模型前向、指标评分、scaler拟合、输入数据集重建均为0。',
        '- 为核对完整编号和来源，读取了未来记录的坐标元数据。抽检PKL会反序列化完整产品，原MAT片段也可能包含未解码字段字节；这些访问仅用于本次审计。',
        '', '## 必须分清的四层坐标','',
        '1. 原始实验文件中的循环计数和记录角色，包括形成圈、老化圈、RPT及不完整段。',
        '2. BatteryLife转换后的cycle_number，可能继承原号、偏移原点或压缩重编号。',
        '3. cycle_data列表中的记录序号，即当前模型实际使用的前100项。',
        '4. 旧processed SOH行序号及128个query。它们当前主要按保留记录的序号计时。',
        '正整数编号连续只能支持第二层与第三层一致。它不能恢复被删除的原计数、原点或RPT间的老化循环数量。严格定义应使用经证据确认的实验老化计数，另行登记形成圈的处理；EFC不与该计数混用。',
        '', '## 全队列记录序号与文件自带编号','',
        '| 来源 | 电池数 | 前100条不等于编号1–100的电池 | 可见的编号>100记录 | 第100条自带编号范围 |',
        '|---|---:|---:|---:|---|']
    for row in rows:
        lines.append(f"| {row['domain']} | {row['batteries']} | {row['changed_coordinate_batteries']} | {row['visible_records_beyond_supplied_cutoff']} | {row['last_supplied_cycle_minimum']}–{row['last_supplied_cycle_maximum']} |")
    lines+=['',
        '**70/576块存在确定的提供编号截断差异，涉及69块Tongji与1块CALCE，共121条、36,297个有效VIQ点来自编号100之后。**这些记录的point mask有有效支持。',
        '四个目标域共337块，在这一层的前100条均带有编号1–100。来源训练池中的差异仍存在，并且后续原始实验编号核对进一步发现MATR偏移。',
        'K20参考窗口也受影响，同样70块的前20条已经覆盖文件编号21。Tongji前100条末号101–106包含删除后的缺口。所有辅助K40/K60/K80结果均列于DOMAIN_RECORD_TO_SUPPLIED_CYCLE.csv。',
        'Tongji有30块在前100条所跨区间内存在内部缺号，共78个缺号，其中51个处于编号100以内。这一现象需要保留缺失槽，仅调整统一起点不足以恢复相同循环跨度。',
        '', '## 四个LODO任务中的影响','',
        '| 目标域 | source-train受影响电池 | source-validation受影响电池 | target自带编号层受影响电池 |',
        '|---|---:|---:|---:|']
    for fold in c.FOLDS:
        selected={r['role']:r for r in census['lodo_role_rows'] if r['fold']==fold and r['cutoff']==100}
        lines.append(f"| {fold} | {selected['train']['changed_coordinate_batteries']}/{selected['train']['appearances']} | {selected['val']['changed_coordinate_batteries']}/{selected['val']['appearances']} | {selected['test']['changed_coordinate_batteries']}/{selected['test']['appearances']} |")
    lines+=['',
        '每一折都有63块训练电池和7块验证电池涉及提供编号截断差异。它们在不同fold中重复出现，不能将四折出现数相加称为独立电池。',
        '', '## 原始MATR文件给出的进一步证据','',
        '原MAT summary.cycle从1开始。转换器跳过原数组index0，并将后续数组index直接写成提供编号。普通情形的提供编号1对应原summary计数2，提供编号100对应原计数101。两条公开特殊转换路径还会在窗口内部取下一数组条目，使提供编号100对应原计数102。',
        f"全队列末条核验中，唯一匹配到原计数101的电池有{cutoff['matched_original_counter101']}块，原计数102有{cutoff['matched_original_counter102']}块。若严格截止原实验计数100，这些已匹配末条均位于截断之后。",
        f"将认证转换规则映射到当前前缀并结合实际point mask，原计数100之后有{cutoff_support['network_visible_records_above_original_counter100']}条可见记录、{cutoff_support['network_visible_points_above_original_counter100']:,}个有效VIQ点。这一全前缀计数依赖已核验转换规则，直接波形匹配覆盖全部103块的第100条及前述6块的首条。",
        '上述结论绑定原始实验文件的计数。若任务另有文献支持的形成圈/老化起点约定，需要在新合同中事前登记；窗口内部删除也必须保留空槽。不能根据模型效果选择原点。原MAT全文件没有重新下载并计算完整SHA，身份通过固定来源、ETag、精确HTTP范围及片段SHA认证。',
        f"本地MATR转换语法与本次固定官方版本一致，实际波形核对为产品来源提供直接支持。[固定MATR转换器]({url('MATR')})",
        '', '## 其余来源的转换与证据边界','']
    for domain in sorted(DETAILS):
        if domain=='MATR':
            continue
        name='Stanford' if domain=='Stanford_2' else domain
        operation,need=DETAILS[domain]
        lines.append(f"- **{domain}**。{operation}。{need}。[固定官方转换器]({url(name)})")
    lines+=['',
        'ISU_ILCC、MICH、SNL、Stanford_2等压缩编号路径需要原始CSV/JSON中的计数与记录类型，才能精确恢复物理老化轴。MICH代码按名为RPT_current的电流条件保留记录并重新编号，代码变量名不足以单独认证所有当前记录都是同一种物理循环。',
        '本地CALCE、RWTH和时间归一化文件与固定官方版本的整体AST不同。其中RWTH放电事件非极大值抑制窗口在本地为500、官方版本为250，涉及分段定义。当前官方脚本不能单独证明历史PKL的生成版本。相同编号的证据需要与实际原始计数链路结合。',
        'RWTH容量异常过滤使用前后窗口，CALCE使用中值滤波及全局阈值。严格前缀构造还须核验这些上游筛选对未来数据的依赖。已有缓存的后缀隔离证据只覆盖给定产品之后的处理边界。',
        '', '## 标签、anchor与预测时距','',
        '全部576块的旧输入前100条与旧标签前100行在提供编号层一致，表明当前任务内部共享记录坐标。Tongji与CALCE的偏移同时出现在标签序号中。',
        'RWTH前100条的提供编号一致，但未来有坐标映射的720个固定query位置中，624个位置的记录序号与提供编号不同。这里统计坐标映射位置，没有重新计算监督支持或模型误差。',
        '如果改用严格实验循环截断，应同步重建anchor的物理起点、未来query、合法容量标签支持和时距窗口。仅裁掉输入末尾会继续保留两套时间轴。MATR原始物理未来全轴、跨批连续实验及其他来源的RPT间隔仍需按原资料登记，不能将记录偏移直接改名为物理循环间距。',
        '', '## 重建范围与复用判定','',
        '- 首先恢复逐电池原实验计数、记录角色、原点及删除映射。固定前100个实验老化循环的语义。',
        '- 按允许的实验计数取观测，缺失槽保留mask。参考窗口改为同一轴上的前20槽。完整保留现有电池和划分，对材料不足的情况显式记录待恢复状态。',
        '- 重新从各折合法source-train前缀拟合R与N统计，核对phase mask的上游依赖，完成输入、anchor、query与容量支持的同轴验收。',
        '- 原始文件、划分、架构代码和认证未训练初始化可作为重建基础。具体输入/统计量只有经逐项等价性核验才复用。',
        '- 当前四折source-train及source-validation均已确定受影响。因此现有source-selected权重继续作为旧合同工件保留，新严格合同的公平比较须重新建立训练和选模身份。',
        '本轮生成的是坐标crosswalk与进入条件，没有重建VIQ数据集、改标签、删电池、重拟合scaler或启动新的训练矩阵。',
        '', '## 优势、局限与置信度','',
        '**置信度高**。70块提供编号截断差异、四折各63/7块source影响，以及已完成的MATR原文件计数/波形对应均有工件支持。需要先解决数据合同才能主张严格前100圈预测，证据充分。',
        '**置信度中或待补齐**。形成圈原点和其他来源压缩编号的精确物理映射，需要更多原CSV/JSON链路。没有把连续编号、当前官方版本或归一化时间轴当作完整物理认证。',
        '优势是覆盖固定576队列、实际模型输入mask、原文件SHA、坐标标签桥及原始MATR数据，所有结论均可追溯。局限是未恢复全部来源的原实验计数，也未估计重建后模型收益。',
        '旧SR-Mamba对比支持其既有记录协议中的结果。严格前100个物理老化循环上的收益需在重建后验证，各组共用当前数据不自动抵消与目标合同的偏差。',
        '', '## 工程执行与保存','',
        '原始MAT片段读取初始按每批16MiB控制，三批触及上限，失败记录完整保留。随后登记一次每失败批最多新增4MiB的有界修复，最终103块末条核验全部通过。公开成功回执的字节合计不作为含失败尝试的精确累计网络流量。记录与原始文件保持只读，波形片段和逐电池映射保存在私有目录。',
        f"官方转换器固定到提交`{commit}`，11份文件中8份整体AST一致，差异已单列。原SR分支仍为`{c.BASE}`，旧最终报告SHA为`{previous['final_report_sha256']}`。",
        '公开内容仅含审计代码、测试、脱敏聚合表、来源认证和本报告。原始波形、逐电池ID/路径/完整映射与缓存片段不发布。','']
    c.REPORT.mkdir(parents=True,exist_ok=True)
    (c.REPORT/'FINAL_AUDIT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    paths=list((c.ROOT/'scripts/prefix_cycle_audit').glob('*.py'))
    paths+=list((c.ROOT/'tests').glob('test_prefix_cycle_audit*.py'))
    c.write(c.REPORT/'AUDIT_EXECUTION_RECORD.json',dict(status='RECORDED_AT_AUDIT_COMPLETION',
        base_commit=c.BASE,branch=c.BRANCH,training_or_inference=0,
        all_domains_physical_mapping_complete=False,
        code_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in paths},
        aggregate_sha256={p.relative_to(c.ROOT).as_posix():c.sha(p) for p in c.PUBLIC.glob('*.json')},
        final_report_sha256=c.sha(c.REPORT/'FINAL_AUDIT_REPORT.md')))
    print('COORDINATE_AUDIT_REPORT_COMPLETE',affected,beyond,cutoff['status'],flush=True)
    return rules


if __name__=='__main__':generate()
