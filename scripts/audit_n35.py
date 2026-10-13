"""Independent artifact checks; never infer completion from a checkpoint."""
from n35_common import *

def run():
    lock=json.loads(LOCKPATH.read_text());expected=sha(LOCKPATH);checks=[];failed=[]
    for p in (OUT/'P1').glob('*/*/seed*/manifest.json'):
        m=json.loads(p.read_text());ok=m['lock_sha256']==expected
        if m['status']=='COMPLETE':
            a=m['split_audit'];ok=ok and a['test_rows_after_pruning']==0 and a['outer_domain_rows_after_pruning']==0 and m['inner_assessment_count']==1
            ok=ok and all((p.parent/f).exists() and sha(p.parent/f)==s for f,s in m['artifact_sha256'].items())
        checks.append({'manifest':str(p.relative_to(ROOT)),'status':m['status'],'pass':ok})
        if not ok:failed.append(str(p))
    for task in lock['tasks']:
        ms=[json.loads(p.read_text()) for p in (OUT/'P1').glob(f'*/{taskname(task)}/seed2024/manifest.json') if json.loads(p.read_text()).get('status')=='COMPLETE']
        shared={m['shared_history_head_hash'] for m in ms};initial={m['base_initial_hash'] for m in ms}
        if len(shared)>1 or len(initial)>1:failed.append('paired common init mismatch '+taskname(task))
        orders={}
        for m in ms:
            p=OUT/'P1'/m['cell']/taskname(task)/'seed2024/training_order_hashes.csv'
            for r in csv.DictReader(p.open(encoding='utf-8-sig')):orders.setdefault(int(r['epoch']),set()).add(r['source_order_sha256'])
        if any(len(v)>1 for v in orders.values()):failed.append('paired loader mismatch '+taskname(task))
    jwrite(OUT/'INDEPENDENT_AUDIT.json',{'status':'PASS' if not failed else 'FAIL','failed':failed,'runs':checks,'assessment_boundary':'runtime declared manifest + saved artifacts; no OS-level label-read proof','outer_test_evaluated':False})
    status=json.loads((OUT/'STATUS.json').read_text());rows=[]
    for p in (OUT/'P1').glob('*/*/seed*/manifest.json'):
        m=json.loads(p.read_text())
        if m['status']=='COMPLETE':rows.append(m['summary_row'])
    means={c:float(np.mean([r['inner_holdout_mape_percent'] for r in rows if r['cell']==c])) for c in sorted({r['cell'] for r in rows})}
    report=ROOT/'report';report.mkdir(exist_ok=True)
    table='\n'.join(f'| {c} | {v:.6f} |' for c,v in sorted(means.items(),key=lambda z:z[1]))
    text=f"# N35 编码器机制审计\n\n## 状态\n\n`{status['status']}`；独立审计 `{ 'PASS' if not failed else 'FAIL' }`。主矩阵26 cells、104槽；补充必要控制6 cells、24槽。实际结果计数见 STATUS.json，阻塞不是完成训练。\n\n## 同协议结果\n\n仅四任务 source-internal development，seed2024；不能与N30 outer的2.763750%拼榜。\n\n| Cell | Inner MAPE (%) |\n|---|---:|\n{table}\n\n## 门禁与边界\n\n必要对照与成对增益见P1/paired_necessary_controls.csv、gate_status.json。新增模块的绝对分数不是独立机制证据；F9若单例阻塞，双视角特异性不能被确认。P2只有完全通过全部必要门禁才开启。\n\n## 优势\n\n固定SADT anchor/head/history、同初始化与loader；kernel5跨圈响应、独立乱序和位置不变性单测；source-only best checkpoint和SHA保留用于冻结probe。\n\n## 劣势与风险\n\ncanonical float16损失不可恢复；300坐标不是SOC；BatteryMFormer双视角是先行机制而非原创；四任务反复用于development，统计CI探索性质，不是独立终测。没有八任务三seed确认时，不宣称稳定机制。\n\n## 下一步\n\n若没有完全通过必要门禁，保留SADT，停止本轮结构追加；优先诊断真实输入轴对齐/可观测信息合同。置信度：实现审计高；跨新域科学泛化低或未测。\n"
    (report/'N35_MAIN_REPORT.md').write_text(text,encoding='utf-8')
    for name,body in {'N35_DECISION.md':f"# N35 decision\n\n`{status.get('decision','INCOMPLETE_OR_PROTOCOL_INVALID')}`\n\n只根据全部必要对照与P2决定晋级，缺失对照不能当通过。\n",'N35_NEGATIVE_RESULTS.md':'# 负结果与阻塞\n\n保留所有P1低分/反向结果；必要对照更好时标不可归因。F9无合法同分割donor时BLOCKED_SINGLETON_DONOR；物理SOC组BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE。\n','N35_MECHANISM_EVIDENCE_MATRIX.md':'# 机制证据索引\n\n| 假设 | 必要证据 | 当前边界 |\n|---|---|---|\n| H-I | B0/B1/B3，F1/F11/F9/F12 | gate_status.json |\n| H-C | B4/B0 等容量 | 缺同构控制不能晋级 |\n| H-T | L3/L0/L1/L6/L7 | P1 paired controls + P2 |\n| H-P | L3/L7/L8/L9 | 显式位置和对齐不同 |\n| H-F | F1/F0/F3/F9/F10/L3 | F9阻塞则不确认 |\n| H-R | F5/F1/F5C/F5N | 同宽abs duplicate/null |\n| H-M | F6/F1/F6C | 容量实际核对 |\n| H-A | 可信SOC/phase | BLOCKED |\n| H-X | 8tasks×3seeds | P2 gate后才测 |\n','N35_REPRODUCTION.md':'# Reproduction\n\n```powershell\nD:/Anaconda/envs/tslib/python.exe scripts/run_n35_batch.py --stage all --resume --max-gpu-hours 48\nD:/Anaconda/envs/tslib/python.exe scripts/audit_n35.py\n```\n\n环境、代码hash、原始父提交、额外任务生成规则见configs/N35_DUAL_AXIS_LOCK.json。local checkpoint只在.cache/n35_states，不提交Git；指标和manifest逐run保存。future/EOL不进入encoder forward。\n'}.items():(report/name).write_text(body,encoding='utf-8')
    if failed:raise RuntimeError('independent audit failed: '+repr(failed))
    return checks
if __name__=='__main__':run()
