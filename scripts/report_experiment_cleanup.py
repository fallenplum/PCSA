"""Produce a concrete cleanup and recovery index from executed operations."""
import csv,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent;OUT=ROOT/'report/cleanup'

def main():
    plan=json.loads((OUT/'SEALED_CLEANUP_PLAN.json').read_text());after=json.loads((OUT/'RETENTION_AFTER.json').read_text())
    remote=json.loads((OUT/'REMOTE_BRANCH_CLEANUP.json').read_text());local=json.loads((OUT/'LOCAL_BRANCH_CLEANUP.json').read_text())
    qa=json.loads((OUT/'CLEANED_EVIDENCE_QA.json').read_text());archive=json.loads((OUT/'REMOTE_ARCHIVE_RECEIPT.json').read_text())
    assert after['status']=='PASS_WITH_BLOCKED_CACHE' and qa['status']=='PASS'
    remainder=json.loads((OUT/'BLOCKED_CACHE_REMAINDER.json').read_text(encoding='utf-8-sig'))
    events=[json.loads(line) for line in (OUT/'LOCAL_EXECUTION.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    removed=[x for x in events if x['action']=='deleted_file'];moved=[x for x in events if x['action']=='preserved_move']
    reasons={r:sum(x['bytes'] for x in removed if x['reason']==r)/1024**3 for r in sorted({x['reason'] for x in removed})}
    table='\n'.join(['| 类别 | 实际删除GiB |','|---|---:|']+[f'| {r} | {v:.3f} |' for r,v in reasons.items()])
    index=[]
    for r in plan['preserve_moves']:index.append({'original_path':r['source'],'retained_path':r['destination'],'bytes':r['bytes'],'sha256':r['sha256']})
    with (OUT/'LOCAL_ASSET_INDEX.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)
    inventory=json.loads((OUT/'LOCAL_INVENTORY.json').read_text())
    retired={w['name'] for w in plan['worktrees_to_remove']}
    retired_bytes=sum(r['bytes'] for r in inventory['results'] if Path(r['root']).name in retired)
    free=after['D_free_increase_bytes']/1024**3
    remain=after['disk_after']['D:/']['free']/1024**3
    report=f'''# 实验文件清理报告（2026-10-16）

## 实际完成

- 实际删除 **{len(removed):,}个已校验文件**，显式文件删除共 **{sum(x['bytes'] for x in removed)/1024**3:.2f}GiB**。
- 完整移除 **{after['worktrees_removed']}个旧Git worktree目录**，共 **{after['worktrees_deregistered']}个旧worktree注册已退休**。计划内原目录合计{retired_bytes/1024**3:.2f}GiB；与上述删除量有重叠，不能相加当作释放量。
- 最后一个退休副本另清掉 **{remainder['accessible_duplicate_files_removed']:,}个逐hash核对的跟踪文件副本**；仅余Windows ACL拒绝访问的`.pytest_cache`，详见下方人工步骤。
- 将 **{len(moved)}个独有本地文件、{sum(x['bytes'] for x in moved)/1024**3:.2f}GiB**迁入 `{BASE / '_local_research_assets'}`，移动后逐SHA核验。
- D盘可用空间实际增加 **{free:.2f}GiB**，核验时剩余 **{remain:.2f}GiB**。该值是前后磁盘空闲差，可能受其他系统活动影响。
- 删除 **{len(remote['removed'])}个GitHub冗余分支**及 **{len(local['removed'])}个未使用本地分支**。
- 待删远端分支的 **{len(archive['tags'])}个精确标签**已在PCSA核验；本地独有旧提交保留本地归档标签。未重写历史，未执行激进Git对象清除。

{table}

## 明确移除的错误/临时产物

1. N34修正前P1/P2及旧RK4/错误匹配控制尝试；权威结果仍是 `results/n34_batch/V4_REPAIRED_PROTOCOL/`。
2. N7R受额外pretrain-validation selection混淆的旧详细结果；有效修正版 `results/n7rr/` 保留。
3. N39错误辅助horizon汇总；保留 `results/n39/HORIZON_RESULTS.csv`、`corrected_horizons/`及全部有效主结果。
4. N45被数值过滤修复替代的原始相似度/候选误差诊断表；保留 `diagnostics_corrected/`、`VALID_SIMILARITY_CORRELATIONS.csv`、全部正式预测指标和STOP决定。
5. 明确命名invalid/smoke/failed的旧目录、临时包复核副本、性能测试模型权重、已完成fit的resume/optimizer状态、Python缓存和临时论文下载。

**有效负结果未按性能删除。** 已修复的N3 residual Mamba2结果完整保留，未因旧报告提到裸mixer错误就误删正确版本。N5协议不可行这一有效诊断也保留。

## 保留范围与核验

原始BatteryLife数据、raw_compat junction的真实目标、本机WSL/Mamba环境、预训练基础模型均未删除。正式六Baseline及anchor扩展的输出和选中模型保留。{len(json.loads((OUT/'RETENTION_BEFORE.json').read_text())['formal_baseline_outputs']):,}个正式输出文件的大小/时间戳未变，指定正式小型指标文件SHA未变；活跃fold corpus逐SHA未变。

新旧工作区共享缓存可能经junction链接。盘点没有沿链接进入外部原始数据；退休worktree内的junction只移除链接项，真实缓存先保留迁移。`_n40_prefix_adaptive_refinement_worktree/cache/fold_corpora`仍保留，N44/N45默认数据回退路径仍可用。

对未提交且用途未能证实无效的文件，保留至 `_local_research_assets`，不当作临时垃圾删除。主paper工作区、PCSA副本及forensic工作区的用户未提交有效修改未被重置。旧 `_n3m_residual_worktree` 的Git元数据异常没有作为删除其唯一文件的理由；保留该目录。M0工具链、M8当前独立研究线及N40缓存依赖也保留。

## 现在从哪里查看实验

- 当前清理分支：`codex/cleanup-experiment-artifacts`。
- N45：`report/n45/N45_RETRIEVAL_REPORT.md`；Gate A仍为STOP。
- N44完整BMF：`report/n44_bmf_core/N44_BMF_RESEARCH_REPORT.md`。
- N44机制：`report/n44_mechanism/N44_MECHANISM_REPORT.md`。
- 旧有效N系列实验：当前 `report/` 与 `results/`，或相应归档标签。
- M系列独立线：保留 `codex/m8-cross-architecture-audit`，其余已归档。
- 正式Baseline：保留 `codex/li-lodo-anchor-baselines` 和 `codex/server-reference-108-final`；本地正式outputs保持原位。

## 归档与恢复

远端标签示例：`archive/2026-10-16/codex/n39-joint-trajectory-decoder`。本地旧提交示例：`archive/local-2026-10-16/codex/n34-info-dynamics-mechanism-batch`。恢复旧代码/当时完整结果可在另一工作区checkout标签；本地独有权重/数组由LOCAL_ASSET_INDEX.csv给出准确路径和SHA。标签归档保留Git中的历史，不等于在当前目录继续保留错误结果。

历史N44/N45 `DONE.json` 和DELIVERY_MANIFEST未改写为虚假的“删除后仍全量存在”。它们记录清理前交付；缺失的错误产物明确列于REMOVED_INVALID_ARTIFACTS.csv。当前核验使用 `scripts/verify_cleaned_experiments.py`，保留工件hash与历史回执一致；要运行旧逐字节交付核验，请checkout原标签/原N45提交。旧报告中“错误原件保留”指归档历史，当前目录以此清理索引为准。

## 审阅文件

- SEALED_CLEANUP_PLAN.json：逐路径删除/保留清单及SHA。
- LOCAL_EXECUTION.jsonl：实际移动/删除/退休worktree回执。
- REMOTE_ARCHIVE_RECEIPT.json、REMOTE_BRANCH_CLEANUP.json：远端标签和分支核验。
- RETENTION_BEFORE.json、RETENTION_AFTER.json、CLEANED_EVIDENCE_QA.json：保留结果与旧指标核验。
- LOCAL_ASSET_INDEX.csv：迁移后的独有文件位置。

## 唯一未清除的权限残留

`{remainder['blocked_path']}` 是旧工作副本的pytest缓存。其余可访问文件均已核对归档Git blob并删除，父目录当前仅剩这个缓存。Get-Acl、icacls重置及takeown均被Windows拒绝；这不是自动审批拒绝。当前权限无法继续删除，需要用户在**管理员PowerShell**执行：

```powershell
Remove-Item -LiteralPath '{remainder['blocked_path']}' -Recurse -Force
```

删除后父目录可以按空目录清理。该残留未计为完整删除，清理状态明确为`PASS_WITH_BLOCKED_CACHE`。

优势是释放重复存储并移除错误版本，同时保留科研证据和精确恢复入口。代价是旧的绝对路径和原交付全量验证器需要使用标签/迁移索引；未经确认的唯一旧资料仍保留，不能宣称整个103GiB实验库都没有可进一步清理的内容。置信度：已执行清单和保留核验高；未审定目录的后续研究价值未作判断。
'''
    (OUT/'CLEANUP_REPORT.md').write_text(report,encoding='utf-8')
    (ROOT/'EXPERIMENTS_INDEX.md').write_text('''# 实验文件入口

当前整理入口为 [清理报告](report/cleanup/CLEANUP_REPORT.md)，包含有效结果、归档标签、独有本地资料位置和恢复方法。

| 内容 | 入口 |
|---|---|
| N45当前结论（Gate A STOP） | [报告](report/n45/N45_RETRIEVAL_REPORT.md) |
| N44完整BatteryMFormer | [报告](report/n44_bmf_core/N44_BMF_RESEARCH_REPORT.md) |
| N44检索/梯度/双视角机制 | [报告](report/n44_mechanism/N44_MECHANISM_REPORT.md) |
| 被修正替代的错误文件 | [移除及替代清单](report/cleanup/REMOVED_INVALID_ARTIFACTS.csv) |
| 独有本地资料迁移位置 | [路径/hash索引](report/cleanup/LOCAL_ASSET_INDEX.csv) |

有效负结果保留；旧分支已归档为标签。当前清理树删去了明确错误/临时产物，历史交付manifest不再等同当前目录完整性声明；当前核验脚本为 `scripts/verify_cleaned_experiments.py`。
''',encoding='utf-8',newline='\n')
    print(json.dumps({'report_complete':True,'D_free_increase_GiB':free,'remote_branches_removed':len(remote['removed'])}))

if __name__=='__main__':main()
