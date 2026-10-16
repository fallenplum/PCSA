"""Generate a repository audit report from completion artifacts, not model selection."""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
from audit import HERE,dump,sha

def read(name):return json.loads((HERE/'artifacts'/name).read_text(encoding='utf-8'))
def main():
    data=read('data_summary.json');cells=read('cell_manifest.json');frozen=read('immutability.json')
    baseline=read('baseline_DONE.json');repair=read('baseline_mlp_repair_DONE.json');neural=read('neural_smoke.json')
    rows=list(csv.DictReader((HERE/'artifacts/baseline_smoke.csv').open(encoding='utf-8')))
    repaired=list(csv.DictReader((HERE/'artifacts/baseline_mlp_repair.csv').open(encoding='utf-8')))
    final=[r for r in rows if r['model']!='MLP']+repaired
    lines=['# BatteryLife v10 首阶段审计与有限验证（2026-10-16）','',
        '结论：本地审计、前缀测试和有边界的真实训练已经完成；可以进入标签与协议修复轮。当前证据不足以启动大规模网络搜索，也不足以宣称风险约束观测停止或外域泛化收益。目标仍是争取 CCF B/A 水平，2027 年 5 月前形成结果；本报告不保证录用，也没有确定会议。','',
        '## 仓库、环境与不可变边界','',
        '- 原目录 `D:/develop/patchtst/BatteryLife`，官方 origin 为 Ruifeng-Tan/BatteryLife，HEAD `db6b38a16aee19872c1dbb5dd71c745302e8ea41`。已修改的 requirements.txt 和大量用户实验文件全部保留；241 个代码/配置文件在本任务忽略目录留有快照和逐文件哈希。数据版本 v10 来自用户说明与本地材料，本轮用内容哈希冻结实际状态；未取得官方完整发布包校验和，不能证明各目录没有混版。DATA/NASA 等额外原始资产仅清单冻结，未解析为额外电池。',
        '- 新隔离克隆位于 `C:/Users/23301/Documents/Codex/2026-10-16/task/pcsa-life-stage1`，分支 `research/20261016-life-prefix-audit`；起点为远端已验证的 PCSA N45 `c0c03a1f9ee4951080e4b5cceb727f361e783256`。Git 对象只读共享原本机对象库，工作区和分支独立。原工作区及其他分支未切换、重置或提交。',
        '- 已检查相关 AGENTS.md/.agents 路径，未发现适用文件；只读查看本机 memory_summary 与 N30/N22/N37/MS01/N45/M8 报告。',
        '- POLARIS；RTX 4060 Laptop 8188 MiB，探测时使用约 2.0–2.2 GiB，开始时未发现已有 Python 训练。全部本轮拟合使用 CPU、2 线程，未占用 GPU 或停止进程。初始 C/D 可用约 72/94 GB。',
        '- Python 3.11.14、torch 2.4.1+cu121、NumPy 1.26.4、pandas 2.1.4、scikit-learn 1.7.2、SciPy 1.11.4。和官方 requirements 并非完全相同环境，不能称为精确官方复现。',
        '- Git 配置代理为本机 10090 端口，TCP 连接检查未成功；终端代理与直接 Git HTTPS 均失败。没有修改 VPN/TUN、防火墙或系统网络配置，也未输出凭据。GitHub 连接可读写 PCSA。',
        f'- 原始资产共 {data["files"]} 个、{data["all_bytes"]/1e9:.3f} GB；每个文件已建立 SHA-256。PKL {data["processed_pkls"]} 个、{data["processed_bytes"]/1e9:.3f} GB，全部反序列化成功；主审计 {data["elapsed_s"]:.2f} 秒，补充冻结 {frozen["elapsed_seconds"]:.2f} 秒。前后 size/mtime 未变化，标签 JSON 重新哈希一致。没有第二遍重读全部 PKL 校验内容，不能把 stat 一致说成双重内容哈希。','',
        '## 数据记录、独立性、标签和预算','',
        '1,214 个文件对应 1,214 个不同 cell_id；完整内容重复组、cell_id 重复组、前 10 循环完整 V/I/Q 字节重复组均为 0。这证明了本地记录层面的去重，不能证明缺少物理序列号映射的跨源电芯绝对独立。真正独立物理电芯数暂以 1,214 条候选记录为上限，后续需用原数据发布方序列号/续接记录确认。未把 cycle/window 当作独立样本。','',
        '| 来源目录 | PKL/不同ID | 有寿命标签 | 循环槽位范围 | K10/20/50/100 可用记录 | 缺充/放协议 |',
        '|---|---:|---:|---:|---|---:|']
    for source,s in data['sources'].items():
        b='/'.join(str(s['budgets'][str(k)]) for k in [10,20,50,100])
        lines.append(f'| {source} | {s["files"]}/{s["unique_cell_ids"]} | {s["label_present"]} | {s["cycle_min"]}–{s["cycle_max"]} | {b} | {s["missing_protocol"]} |')
    nlabels=sum(s['label_present'] for s in data['sources'].values())
    status=Counter(r['eol_audit_status'] for r in cells)
    lines += ['',f'标签可关联 {nlabels} 条、缺失 {len(cells)-nlabels} 条；未发现同名记录的多标签文件数值冲突。Tongji 的 `--`→`-#` 是原官方标签查找规则，已在派生审计中应用，未改原文件。表中“预算可用”仅表示记录长度足够，不表示标签、物理质量或标签定义均合格；带标签预算数另见 data_summary.json。所有文件有 nominal/SOC_interval 元数据，但 NA-ion 的 64 条阴极化学标注为 Unknown，不能误作已知锂离子体系。',
        '',f'以逐周期最大放电容量、官方 nominal 特例和 SOC 协议跨度核对阈值：与首次越阈序号相差 ≤1 的 {status["observed_crossing_matches_ordinal"]} 条，标签超出已记录长度 {status["label_beyond_recorded_cycles"]} 条，有标签但未观测到阈值越过 {status["label_without_observed_threshold_crossing"]} 条，其余越阈不一致 {status["label_crossing_mismatch"]} 条，缺标签 {status["missing_label"]} 条。这是审计告警分类，不能全部等同于错标或右删失。RPT、瞬时零容量、formation 排除及 EOL 坐标须进一步解释。',
        '', '- HUST 77/77 标签比记录长度长 22–124 个循环；末端 SOH 0.80979–0.82394 均落在旧标签脚本 (0.8,0.825) 的外推区间，支持“包含外推标签”的判断，尚未逐条重建末 20 周期回归值。',
        '- CALB 27 条全部在 v11 标签/充电容量修正影响源内，26 条标签超出已记录长度；17 条只有 99 个槽位，K100 只能覆盖 10 条。不能从前 99 个周期重建全寿命 EOL。未找到 CALB 原始完整容量汇总工作簿，也未下载/声称已经采用 v11 标签，实际有多少条标签改变仍未知。',
        '- 原标签脚本 CALB 用初始容量 90%，其他多数源用 nominal 容量 80%；部分尾部 0.8–0.825 使用外推，较高保留率样本被排除。所有 1,214 条均缺少显式 censored/event_observed/eol_source 元数据。未到阈值及被排除样本不能当成已知失效，也不能直接以剩余记录长度替代寿命。',
        '- ISU_ILCC 有 151 条阈值序号不一致，需复查 RPT/零容量及连续越阈规则，暂不据此改标签。MATR 有 69 条有标签但未见相同阈值越过，12 条标签超出记录。',
        '- CALCE 13 条缺充/放电协议；HUST 77 条和 RWTH 48 条存在 rate_in_C 缺项。HUST 的恒压步骤 rate 缺失有物理原因，不表示整个协议未知，不能直接全删。',
        '', '## v11、本地路径与历史路线审计','',
        '官方 [v11 更新说明](https://github.com/Ruifeng-Tan/BatteryLife/blob/main/assets/Version11_Update_Details.md) 已核对；相关代码与内容哈希保存在 upstream_provenance.json，本轮没有改写 v10。',
        '', '| 修正/风险 | 本地范围与处理 |','|---|---|',
        '| CALB 标签、充电容量 | 27 条列入隔离检查；确定实际新旧标签差异需 v11 标签/完整工作簿，未伪造修正。 |',
        '| Zn-ion loader | 140 条；旧分相条件把 ZN-coin 无条件归为先放电，使初始化列出的 11 个先充电例外无法生效。尚未对 140 条逐轨迹确认相序；本轮不训练该源。 |',
        '| MATR seen/unseen | 本地 MATR_b3c0.pkl 仍标 unseen；v11 改为 seen。保留原标签，未来派生映射单独版本化。 |',
        '| XJTU 时间顺序 | 没有本地 XJTU 处理目录，官方 split 中 23 个文件缺失；无法检查原时间顺序。 |',
        '| RWTH 多充放电与 C-rate | 48 条需逐段检查；缺 rate 元数据已证实，未假定全部波形错误。 |',
        '| CALCE 协议元数据 | 13 条缺失已证实；补充元数据应来自可追溯 v11。 |',
        '| 路径布局 | NA-ion 实际多一层 NA-ion；Stanford 只有 Stanford_2，原 loader 指向 Stanford；MICH_EXP 缺 18 个 split 文件。MICH loader 会自动创建/合并 total_MICH，禁止直接以原始根目录运行该写入路径；本轮只读抽取方法没有触发它。 |',
        '', '官方 splits 的 train/val/test 文件名交集均为空，但存在上述缺文件和目录不匹配，不能从 split 列表存在就认为官方 MIX_large 可以直接复现。',
        '', 'N30 的 10 域、3 seed、60 fits、SADT 2.763750% 对 ABS 3.529104%（9/10 域改善）已从本机报告核对，属于 SOH 轨迹预测协议。N22 T2R、N45 retrieval Gate A、M8 carry 的负结论保留；MS01 random K25–100/76 截断点已做，不能作为新创新重做。N7 SSL 额外验证选择偏差修正后的收益小，保留该限制。它们的数值均不与本轮总寿命回归 MAPE 横比。',
        '', '已执行实际旧 `_get_cache_key`：CPTransformer(capacity) 与 BatteryMFormer(protocol_soc) 返回完全相同 key，碰撞得到复现。第 4 通道由每周期容量与协议区间推导，并非直接测量的物理 SOC；旧 canonical float16 在 N37 有记录，但本机 N45 corpus.npz 不在该工作树，未独立复读量化影响。本轮完全不复用这些缓存，派生特征 float32，cache identity 区分原数据哈希、预算、对齐和标签版本。官方电流 A/Ah→C-rate 的转换与新特征一致，未二次归一化。',
        '', '## 前缀与评测边界','',
        '- 冻结开发源为 HUST/MATR，仅官方 train/val：47/15 和 102/34；所有 test 及其他源没有运行模型评分、模型选择或调参。本次审计读取了全轨迹与标签以核查来源，因此“未触碰评测”指未做性能评估和选择，并不声称从未读取标签文件。',
        '- 每个 cell 的 K10/20/50/100 前缀使用同一划分。K 是绝对循环数，与真实寿命比例无关；无按 EOL 计算预算、无 cycle/window 随机拆分。只有训练 cell 拟合 scaler 和 MLP 目标尺度。',
        '- 新特征先切片再读取值，保留容量幅值与衰退；补齐未来不提供信息。11 项单元测试首次全部通过（0.113 秒），原日志 SHA256 `A03892EB48061279E4832E0F102E8CD40455222C6D6A2CD1DF0AA5B934243A6A`；修复共享预测函数后再次 11/11，通过日志独立保留。',
        '- 对原 CPTransformer/PatchTST 直接 API 注入隐藏未来值，最大差分别 0.300580/1.128263；经过原官方 collate 清零后，两者差异均为 0。因此没有据内部 mask 直接判实际管线泄漏。两者固定 flatten head 均拒绝更长 padding；PatchTST 可见点的归一化随零 padding 长度改变，差 0.546423。',
        '- 新 H0 寿命适配器的 padding 变化差为 0 和 5.96e-8，真实官方曲线提取的未来值不变性通过。以上测试覆盖所执行路径，不是对所有配置/augmentation/train-mode batch coupling 的完备证明。',
        '', '## 有边界真实训练结果与成本','',
        '任务为总循环寿命标量回归，标签为冻结 v10。不是未来 SOH 轨迹，也不是 RUL。指标 MAPE=100×mean(|预测总寿命−标签总寿命|/标签总寿命)，另存 MAE/RMSE（循环）。每个固定 K 每 cell 一条记录，没有通过前缀数量给长寿命电池额外权重。','',
        '下表为源内 development-val MAPE（%），随机模型对 seed42/2024 等权平均；没有选最优 K/seed。Ridge alpha10；ExtraTrees100树/leaf2；MLP64–32，训练集标准化 log 标签，Adam 最多1000次迭代。每个模型所有预算均保留。','',
        '| 开发源 | K | 训练中位数 | Ridge | MLP 修复版 | ExtraTrees |','|---|---:|---:|---:|---:|---:|']
    for source in ['HUST','MATR']:
        for k in [10,20,50,100]:
            vals=[]
            for name in ['TrainMedian','Ridge','MLP','ExtraTrees']:
                rr=[float(r['mape_percent']) for r in final if r['source']==source and int(r['budget'])==k and r['model']==name]
                vals.append(sum(rr)/len(rr))
            lines.append(f'| {source} | {k} | '+' | '.join(f'{v:.3f}' for v in vals)+' |')
    lines += ['',f'初版 48 个单元完成，用时 {baseline["elapsed_seconds"]:.3f} 秒（包括 8 个中位数预测单元，实际拟合 40 次）；其中 16 个 MLP 单元全部达到200迭代上限、异常误差最高232.8%。原 CSV、警告与日志保留，不能拿它们充当强基线。修复仅为训练集目标中心化/标准化并提高训练上限，16 次重跑 {repair["elapsed_seconds"]:.3f} 秒，无收敛警告；没有重新选择超参或读取 test。MLP 源内表现仍不稳定，后续要以 cell 分组的内层训练验证完成公平调优。',
        '', '神经网络仅验证可运行性/成本：每源按文件名固定取24 train/8 val，K20、seed42、5 epochs、batch≤8。两个模型使用相同官方逐周期 V/I/Q 提取方法；它们与上表全开发集特征模型样本量不同，不能据此排名。','',
        '| 开发源 | 模型 | 参数 | MAPE % | 5 epoch 训练及评估秒 |','|---|---|---:|---:|---:|']
    for r in neural['results']:
        lines.append(f'| {r["source"]} | {r["model"]} | {r["parameters"]} | {r["mape_percent"]:.3f} | {r["seconds"]:.3f} |')
    lines += ['',f'神经 smoke 总用时 {neural["elapsed_seconds"]:.2f} 秒，含原始读取和曲线提取，4/4 完成，无失败、无权重上传。H0 复用已验证提交的 GlobalConv/4-layer Transformer/masked mean，输入从4通道改3通道、physical从3维改容量/nominal一维，改为标准化 log 总寿命 head；没有把 SOH anchor 相加到寿命。官方 CPTransformer 使用本地 shell 的 d128/e12/d0，但 K20、5轮和lr3e-4均不是官方完整配置。这是适配与成本试跑，不能标作 N30 复现或官方 published baseline score。',
        '', '657,601/912,001 参数的 FP32 参数+梯度+Adam状态约10.5/14.6 MB；激活和库工作区不包含在此估算。本轮 CPU 足够，GPU 峰值显存未实测。正式 K100 的注意力成本与 K20 不线性等价，不能据此保证所有设置都适合8GB；下一轮先 batch8、num_workers0、单任务 profile 一个 source-only epoch，再确定正式预算。',
        '', '## 依赖修复、仍未完成事项','',
        'BatteryML 仅导入的 BatteryData 在原 loader 中未实际使用，但无条件 import 阻止启动；DenseWeight 只在 KDE 权重分支调用，同样无条件导入。原环境/其他 conda env 未发现它们；从已核实的微软本地提交 `2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd` 归档构建 BatteryML0.0.1，标准 PyPI 安装 DenseWeight0.1.2/KDEpy1.1.12/addict2.4.0/fire0.7.1/numba0.60.0/llvmlite0.43.0/termcolor3.1.0，仅位于 local_private/isolated_deps。未修改全局 site-packages。初始 PyPI BatteryML 无匹配包、缺 addict/numba 的失败均留档，后续依赖与原官方 loader 导入成功。',
        '', '完整 run_main.py --help 目前仍因缺 evaluate 而失败（official_cli_checks.json）；本轮未继续扩展完整训练框架依赖，不声称完整 CLI 或论文分数已复现。可运行的真实基线与本轮数据审计不依赖它。TabM 尚未安装或运行。',
        '', '## 下一轮及 go/no-go','',
        '1. 先修复只读文件路由和标签来源：为缺文件、别名、嵌套路径生成派生映射；补齐官方 v11 CALB 标签与完整容量汇总，逐条生成差异表；区分 observed EOL、外推 EOL、删失/排除。原 v10 保留，派生标签另文件。80%nominal 与90%initial 不混合成单一不加说明的终点，旧 published scores 独列。',
        '2. 锁定开发与确认域：HUST/MATR 本轮已用于源内开发，不能再包装成未见确认域。其他域可作未评分确认候选，但要先通过来源、物理ID、标签、K预算质量门。推荐至少6个合格锂电来源、每个确认域至少30个有明确终点且支持同预算的电池；不足则降低问题范围，不作任意外域风险保证。',
        '3. 基线正式协议先写锁文件：Ridge/ExtraTrees/训练充分MLP/TabM、官方寿命 CPTransformer/PatchTST 和 H0 scalar-head adapter。统一 cell cohort、输入、终点、预算、内层 source-only 选择窗口与计算预算；三 seed42/2024/3407，按cell和source同时报告micro/macro与置信区间。官方复现和纠正实现独列。测试访问只在协议固定后一次。',
        '4. 候选问题保持为“未见工况下，在匹配误差风险与有效预测比例时减少绝对早期观测循环”，不是通用 adaptive stopping 首创。[Ringel 等 ICML2024](https://proceedings.mlr.press/v235/ringel24a.html) 已研究校准早停；[2025 Cell Reports Physical Science](https://doi.org/10.1016/j.xcrp.2025.102618) 已包含试验停止准则。source-only 校准的 iid/可交换假设不能自动外推到任意新域。',
        '5. 只有标签/质量和基线门通过才做小 pilot：固定10/20/50/100、固定策略随机混合和自适应策略；所有电池的采集成本均计入，包括拒答者实际观察成本。事先固定风险阈值、coverage、最大预算和失败判据，使用 source-only 校准。若在同风险+同coverage下成本优势不足10%，跨域不一致或靠拒答隐藏成本，则 NO_GO，不扩网络。10%为下一轮待预注册的研究门槛，不是本轮已测结论。',
        '6. 架构采用条件门：[TabM ICLR2025](https://github.com/yandex-research/tabm) 优先作为特征强基线；[TS-InvConv ICML2025](https://github.com/sissykosm/TS-InvConv) 仅做有物理依据、保留容量幅值/退化统计的局部不变性；[TimeDART](https://arxiv.org/abs/2410.05711) 仅在波形增量与匹配计算的 SSL 对照支持时启动。不重复已失败的 T2R、retrieval、carry 或一致性路线。',
        '', '当前 go/no-go：GO 数据与协议修复、正式基线筹备；NO_GO 全量 sweep、外域风险保证、创新/论文达标结论。所有本轮正式 test 评分次数为0。','',
        '## 复现与文件发布','',
        '精确命令与失败记录见 REPRODUCE.ps1、artifacts 各 completion JSON/log；原数据、数值标签/逐电池预测、源代码快照、依赖文件和模型权重均在忽略目录，不上传。清单只含文件/划分身份、内容哈希和质量统计。',
        '', '终端无法直推时使用已授权 GitHub API 创建基于同一 c0c03a1 的新提交和同名分支；API 提交的 SHA 与本地 commit 链会不同。发布必须验证远端 branch SHA、parent/base 和所有任务文件 blob SHA，绝不声称本地原 commit 已上传。实际核验 URL/commit 另见根任务目录 REMOTE_VERIFIED.json；该文件只在核验成功后写入。','']
    (HERE/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    dump(HERE/'artifacts/report_facts.json',{'candidate_records':len(cells),'unique_ids':len({r['cell_id'] for r in cells}),
        'labeled_records':nlabels,'eol_audit_counts':dict(status),'first_unit_log_sha256':sha(HERE/'artifacts/unit_tests.log'),
        'final_feature_model_rows':len(final),'initial_units':len(rows),'repair_units':len(repaired),'neural_fits':len(neural['results'])})
    print(json.dumps(read('report_facts.json'),indent=2),flush=True)

if __name__=='__main__':main()
