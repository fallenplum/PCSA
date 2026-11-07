"""Archive recovered evidence and the explicitly deferred physical-cycle protocol."""
from . import common as c
from .gate import record_entry_status


def generate():
    cohort = c.read(c.PUBLIC / 'COHORT_AND_SPLITS_FROZEN.json')
    isu_mich = c.read(c.PUBLIC / 'ISU_MICH_RECOVERY.json')
    crt = c.read(c.PUBLIC / 'CALCE_RWTH_TONGJI_RECOVERY.json')
    others = c.read(c.PUBLIC / 'OTHER_ORIGINS_RECOVERY.json')
    engineering = c.read(c.PUBLIC / 'ENGINEERING_REVIEW.json')
    entry = record_entry_status()
    assert cohort['batteries'] == 576
    assert entry['formal_trainings_started'] == entry['formal_trainings_completed'] == 0
    assert entry['gate_is_explicitly_closed_pending_real_reconstruction'] is True
    assert engineering['real_576_physical_array_validator_implemented'] is False
    assert others['documented_csv_head_status_counts'] == {'404': 68}
    assert isu_mich['isu_ilcc']['actual_provided_prefix_records_compared'] == 200
    assert isu_mich['isu_ilcc']['VI_paired_point_multiset_matches'] == 200
    spec = c.read(c.CONFIG / 'SPEC.json')
    assert len(spec['units']) == 16 and spec['new_fits'] == 16
    assert {unit['arm'] for unit in spec['units']} == {'PM16', 'SR-111'}
    spec['status'] = 'DEFERRED_ORIGINAL_PHYSICAL_COORDINATES_INCOMPLETE'
    spec['continuation_policy'] = 'separate_user_authorized_record100_ablation_keeps_its_own_identity'
    for unit in spec['units']:
        unit['status'] = 'NOT_STARTED_PHYSICAL_DATA_GATE_CLOSED'
    c.write(c.CONFIG / 'SPEC.json', spec)
    sources = {row['domain']: row for row in crt['sources']}
    rwth = sources['RWTH']
    assert rwth['events_recovered'] == 2217 and rwth['event_cells_recovered'] == 48
    assert rwth['source_event_axis_status'] == 'EVENT_AXIS_RECOVERED'
    decision = dict(
        status='DEFERRED_STRICT_PHYSICAL100_RECONSTRUCTION',
        frozen_batteries=576, frozen_LODO_tasks=4, reserved_formal_trainings=16,
        strict_physical_trainings_started=0, strict_physical_trainings_completed=0,
        strict_physical_trainings_failed=0, strict_physical_trainings_not_started=16,
        successful_optimizer_updates=0,
        strict_physical_model_comparison_available=False,
        phase1_acceptance='NOT_ACHIEVED_ORIGINAL_MAPPING_AND_REPLAY_INCOMPLETE',
        phase2_execution='DEFERRED_BEHIND_CLOSED_DATA_GATE',
        user_authorized_record100_ablation=True,
        record100_ablation_is_a_separate_protocol=True,
        public_original_file_request_sent=False,
        raw_data_or_legacy_labels_modified=False,
        prior_80_unit_SR_report_preserved=True,
        complete_576_array_validator_implemented=False,
        precise_private_required_file_lists_retained=True,
        next_strict_protocol_step='recover_missing_original_files_and_complete_joint_cycle_role_label_axis_replay')
    c.write(c.PUBLIC / 'RESEARCH_DECISION.json', decision)
    lines = [
        '# 严格物理前100圈数据合同恢复归档', '',
        '## 研究状态', '',
        '**DEFERRED。固定576块电池和四个LODO划分已封存，严格物理前100圈的全队列重建与逐电池验收仍未达到。登记的PM16与SR-111共16次训练，启动0次，完成0次，成功更新0次。**',
        '本轮取得了原始编号与记录角色的部分直接证据，并定位了原CSV访问和上游未来依赖方面的实质缺口。完整物理坐标、形成圈与RPT规则、标签支持、anchor、query和scaler的联合数组验收仍需实现。',
        '用户随后授权在原始恢复受阻时，先使用既有100条记录进行模块消融。该工作采用独立协议和分支记账。严格物理100圈研究保留当前延期状态。', '',
        '## 冻结队列与训练登记', '',
        '固定来源电池数为CALCE 5、HUST 44、ISU_ILCC 142、MATR 103、MICH 30、RWTH 48、SNL 32、Stanford_2 101、Tongji 69、UL_PUR 2，合计576。',
        'HUST、RWTH、ISU_ILCC、MATR四个目标域的原source train/validation与target成员文件均通过SHA核验。训练登记保留两模型、四折、3407和2024两个种子的16单元及每单元4000次更新上限。',
        f"原信号manifest SHA256固定为`{c.ORIGINAL_SIGNAL_MANIFEST_SHA256}`。电池身份和文件路径保存在私有清单。", '',
        '## 原始资料恢复的实际覆盖', '',
        '| 来源 | 固定电池数 | 已取得证据 | 严格合同仍缺的证据 |',
        '|---|---:|---|---|',
        '| ISU_ILCC | 142 | 原Cycling与RPT ZIP均定位全部142个成员。固定哈希次序的2块样本解码4个原JSON，与提供产品前100条共200条V/I及相对时间点组对应通过。两块提供第100条均落在原常规循环数组位置102 | 全142块映射、RPT完整循环及脉冲角色合并计数、形成起点与稳定时间排序 |',
        '| MICH | 30 | 原论文说明常规寿命试验与RPT不同，转换器名为RPT_current的2.37A筛选实际符合主寿命试验1C充电。原DataCite资料和作者代码可访问 | 原始CSV未恢复。DeepBlue原记录及直接文件403，BatteryArchive已知路径404。需原Cycle_Index、Step_Index、RPT边界和formation身份 |',
        f"| CALCE | 5 | 已认证5个原ZIP目录，1块固定样本从6份原日期文件恢复309个计数分组，唯一匹配前100条产品 | 全5块原始时间轴与老化起点，原前缀先于双侧滤波和全局阈值的合法重建 |",
        '| Tongji | 69 | 三个原ZIP定位全部69份CSV。1份原CSV确认原生1–100计数，产品99条前缀与原记录唯一匹配 | 全69块原计数、形成与缺失槽规则，以及受过滤前的合法输入重建 |',
        f"| RWTH | 48 | 原镜像事件索引状态为{rwth['source_event_axis_status']}，已恢复{rwth['events_recovered']}个事件、覆盖{rwth['event_cells_recovered']}块原电池；文献区分BOL、循环老化和周期RPT | 原ZYK/RPT的逐循环VIQ、Zeit/Zyklus/Prozedur边界与固定48块产品映射 |",
        '| HUST | 44 | 原官方ZIP尾部128KiB范围读取通过，目录含77个原PKL。代码保留原data字典cycle+1，公开跳圈特例位于本固定队列之外 | 原44块波形和实验起点逐电池认证 |',
        '| SNL | 32 | 固定32块均匹配官网公开标识。官方研究说明capacity check包含3个完整充放循环 | 原timeseries及cycle_data、RPT计数规则和清洗donor来源。现有公开曲线查询缺I/Q |',
        '| UL_PUR | 2 | 明确转换器经过容量异常检测与波形复制，再丢弃原Cycle_Index小于12的记录并减11 | 两块原CSV、前11圈的实验角色及原始donor来源 |',
        '| Stanford_2 | 101 | 原始最新版tgz已核实大小15,639,357,254字节。官方描述将raw formation与structured aging分别组织 | 原JSON的cycle_index及逐电池formation/aging边界。代码删除一条并称formation，仍需原资料确认其角色 |',
        '| MATR | 103 | 复用上一审计的103块原summary计数与实际第100条波形匹配，101块对应原计数101、2块对应102 | 原实验计数与形成/老化原点规则，以及完整标签、anchor、query轴重建 |', '',
        '这些覆盖数属于资料恢复、目录定位或有限直接匹配。全576块严格物理前缀数组验收完成数为0。原ZIP全文件SHA没有全部重算，部分恢复使用固定官方文件、ETag、Range、成员CRC及片段SHA绑定。', '',
        'CALCE样本还发现15,902行重复RAW快照及待原文确认的时间单位问题。309个日期/计数分组尚未认证为309个物理循环。RWTH的2217份事件元数据均独立重核Git blob SHA，覆盖48块，唯一元数据载荷为1,716,182字节；程序名称及事件边界仍需与原波形和完整循环角色关联。', '',
        '## 外部资料与访问边界', '',
        'SNL与UL_PUR固定34块对应的68个正式CSV路径已逐项HEAD，全部返回404。官网公开下拉标识均可匹配，合法公开看板读取1块SNL的原循环1、50、100共766个曲线点成功，但返回字段只有电池标识、相对时间、电压和行标签，完整VIQ所需的I/Q未提供。',
        'BatteryArchive现行FAQ与BatteryML官方数据准备说明均要求先申请原始数据。已保存精确私有文件需求清单和HTTP状态。外部邮件发送数为0。',
        '[BatteryArchive访问说明](https://www.batteryarchive.org/faq.html) [BatteryML原数据说明](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/dataprepare.md)', '',
        '## 上游未来依赖与工程修复', '',
        '保留原转换函数的有限合成反例。只修改原计数101之后的数据，CALCE前100圈的12个筛选槽、RWTH的1个筛选槽发生改变；SNL和UL_PUR的原前100圈分别有1个、3个复制来源变化。反例证明相关算子具有未来依赖，真实队列受影响比例尚未估计。',
        '独立工程复核发现并修复了三个边界。输入依赖检查覆盖被mask掉的原记录及空槽的筛选与缺失决策。冻结过程和训练入口核验固定manifest与roles SHA。训练入口采用明确硬关闭，声明式PASS JSON无法开启训练。',
        '**17项合成工程测试通过。**测试涵盖缺失槽、未来值与mask决策、NaN、标签和anchor坐标，以及硬关闭入口。尚未实现全576块真实数组重建validator，因此这些测试的通过属于工程原语验收。', '',
        '## 输入、标签与scaler完成边界', '',
        '已实现整数物理坐标到固定槽位的散射原语、缺失槽mask、前缀值与决策依赖检查，以及容量观测和anchor同轴原语。这些方法要求事先认证的原实验计数作为输入。',
        '严格物理VIQ数据集重建0份，严格source scaler拟合0次，严格label/anchor/query全队列数组验收0次，严格模型评分0次。原记录数据、原标签与80单元研究报告继续归档。576份原PKL的文件大小和mtime与上一审计一致，本轮完整原PKL重哈希数为0。', '',
        '## 后续研究决定与进入条件', '',
        '**严格物理100圈比较延期，进入下一步需先补齐原始观测链路并完成实物数组验收。既有100记录上的模块消融按用户新授权独立开展。**',
        '严格研究的进入条件依次是恢复固定电池的原计数与记录角色，依据原资料固定formation/RPT与完整循环计数规则，先截断原观测再构造phase和point mask，保留缺失槽，重建前20物理槽参考，按原source-train重拟合两视图统计，并同步对齐label、predicted anchor、query及评分支持。之后需对每块电池和K40/60/80/100完成原始源层面的后缀干预与独立数组复算，再封存16次完整训练的执行锁。',
        '优势是固定队列、角色与失败证据均可追溯，避免以压缩编号替代实验物理轴。风险与成本在于部分原始文件存在访问限制，其他公开原文件仍需完成大规模恢复、角色计数和重新预处理。',
        '置信度高的结论包括68个CSV请求404、原始有限样本的记录对应、合成算子的未来依赖，以及当前训练入口关闭。全来源物理轴与严格模型收益仍处于待验证状态。', '',
        '## 工件保存', '',
        '公开分支保存合同原语、固定配置、合成测试、脱敏聚合状态和本报告。原始VIQ、逐电池身份、完整坐标crosswalk、私有路径、原HTTP资料及缓存片段保存在私有目录。',
        '初始受沙箱网络限制的请求、API路径404、公开查询参数不匹配400、缓存未就绪404及随后成功的官方公开查询均有私有回执。RWTH事件恢复曾在1207项进度中断，随后复用认证缓存接续至2217项、失败0项。工程中断单独归档，训练尝试数为0。', '',
    ]
    c.REPORT.mkdir(parents=True, exist_ok=True)
    path = c.REPORT / 'FINAL_DEFERRED_REPORT.md'
    path.write_text('\n'.join(lines), encoding='utf-8', newline='\n')
    code = list((c.ROOT / 'scripts/physical_cycle100').glob('*.py'))
    code += list((c.ROOT / 'tests').glob('test_physical_cycle100*.py'))
    artifacts = list(c.PUBLIC.glob('*.json')) + list(c.CONFIG.glob('*.json'))
    c.write(c.REPORT / 'DEFERRED_EXECUTION_RECORD.json', dict(
        status='RECORDED_AT_PHYSICAL_RECOVERY_DEFERRAL', date='2026-11-08',
        base_commit=c.BASE, branch=c.BRANCH,
        code_sha256={p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in code},
        aggregate_and_config_sha256={p.relative_to(c.ROOT).as_posix(): c.sha(p) for p in artifacts},
        final_report_sha256=c.sha(path), reserved_trainings=16,
        started_trainings=0, completed_trainings=0, failed_trainings=0,
        not_started_trainings=16, physical_576_array_acceptance=False))
    print('PHYSICAL_RECOVERY_DEFERRED_REPORT_RECORDED', flush=True)
    return decision


if __name__ == '__main__':
    generate()
