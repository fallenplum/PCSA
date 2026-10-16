# 当前BatteryLife观测任务的十条来源与前缀依赖可行性审计

**结论：十条固定样本均通过“当前保留记录的容量通道”输入合同；完整的原始实测来源/物理同体/严格processed-SOH前缀认证仍为UNKNOWN。** 可据此审查一个另立版本的“前100条提供记录→后续提供记录的放电容量”小型开发任务，但目前不能把它称为已经认证的仪器原始实测、物理循环坐标或精确恢复旧canonical。没有构建corpus或启动模型实验。

## 范围与选择规则

只在此前已核验的576条开发记录身份联合体中，按canonical_dataset_id分域、对精确battery_id按Python Unicode字典序排序，固定各域首条，共10条；没有读取目标或模型误差参与选择。规则、身份与角色先写入local_private/selection.json，再定位原始文件。所有身份、路径和当前输入指纹仅留受控本地，未在本报告、CSV或日志中输出。

原始来源固定为获准BatteryLife目录的dataset/{domain}；processed-SOH来源由当前formal配置明确指定。MICH依当前loader规则使用total_MICH处理目录；其raw兼容路由为指向原始MICH目录的junction。当前记录的Tongji重命名规则是-#→--，没有用数值近似匹配。十域各有唯一raw和唯一processed-SOH候选，未更换第二条。

当前处理manifest记录2026-07-25完整执行，明确本地快照不是官方v11；其中原地时间归一化被跳过，以保持源PKL不可变。它为当前文件提供定位上下文，不能自动证明某个文件的历史生成版本或解决旧canonical来源链缺口。

## 每域结果

每域仅1条样本，下表不能外推到该域全部电池。raw容量合同PASS的含义是：精确文件名和embedded cell_id一致、cycle_number唯一递增、前100条各有有限正discharge_capacity_in_Ah、存在后续相同通道、记录中额定容量有效、通道长度一致。它不认证传感器校准、清理前原始性或物理电芯序列号。

| 域 | raw合同 | raw记录数 | 前100可用 | 后续可用容量记录 | 循环号间断次数 | 当前SOH坐标连接 | 无raw对应的SOH点 | 完整认证 |
|---|---|---:|---:|---:|---:|---|---:|---|
| CALCE | PASS | 660 | 100 | 560 | 0 | PASS | 0 | UNKNOWN |
| HUST | PASS | 2678 | 100 | 2578 | 0 | UNKNOWN | 50 | UNKNOWN |
| ISU_ILCC | PASS | 2358 | 100 | 2258 | 0 | PASS | 0 | UNKNOWN |
| MATR | PASS | 1849 | 100 | 1749 | 0 | UNKNOWN | 15 | UNKNOWN |
| MICH | PASS | 459 | 100 | 359 | 0 | PASS | 0 | UNKNOWN |
| RWTH | PASS | 2393 | 100 | 2293 | 17 | PASS | 0 | UNKNOWN |
| SNL | PASS | 4569 | 100 | 4469 | 0 | PASS | 0 | UNKNOWN |
| Stanford_2 | PASS | 919 | 100 | 819 | 0 | PASS | 0 | UNKNOWN |
| Tongji | PASS | 548 | 100 | 448 | 21 | PASS | 0 | UNKNOWN |
| UL_PUR | PASS | 164 | 100 | 64 | 0 | PASS | 0 | UNKNOWN |

没有missing/ambiguous记录、embedded-ID矛盾或重复cycle_number，因此没有触发定位/唯一连接的FAIL分支。HUST和MATR为部分连接：在真实已有raw坐标上连接唯一，但另有50和15个SOH坐标在raw中找不到，不能将其认证为实测；这不是多重连接，也没有为这些点补配raw记录或改换样本。该差异与当前代码的末端生成机制相容，但不能仅凭数量自动断言这些点的具体生成来源。

各域整体UNKNOWN的共同原因是：文件名、embedded ID和当前连接不等于物理同体认证；所提供BatteryLife记录不含本次可认证的仪器级或逐点观测来源。processed-SOH的实际最大处理依赖也没有逐点登记。所有域均缺少本次检查的显式物理序列号与点级观测来源字段。结论是未获认证，不是认定文件错误。

## 当前实际文件证据

- 十个raw文件均有100条完整前缀容量记录及后续有限正容量；每条记录的current_in_A与discharge_capacity_in_Ah长度一致，存在负电流及其上的正放电容量。额定容量Ah和SOC_interval字段均有效。这里审核的是已有通道的有限正峰值候选定义，没有构建目标数组、积分重算、插值或外推。该峰值尚不等价于统一条件下的标准RPT容量，也不证明仪器测量链已经认证。
- 十条raw样本的cycle_number均为数值、唯一且严格递增。八条从1连续编号；RWTH与Tongji分别有17和21处正间断。保留记录序号与原循环号不能因此混称。没有把间断解释成RPT删除或补齐缺号。
- 所有raw记录的time_in_s向量完整、圈内非递减，各raw记录首个time值也跨记录严格递增。processed-SOH的cycle_start_time_in_s与其cycle_numbers向量等长；按精确cycle_number先连接后，所有可连接时值逐项一致。此比较只在身份与坐标已确定后验证时值，不用时值或SOH数值寻找身份。仍未独立认证硬件时钟、跨域秒制校准或绝对日期。
- 十个processed文件实际都有SOH、SOH_original、cycle_numbers和processing_params。只有所选ISU文件带rpt_smoothed_regions字段，且该列表为空；其cycle_start_datetime字段也为空。不能据单条空列表推断整个ISU域无RPT或无处理。
- 所选RWTH文件有115条异常记录，SNL有60条。与同文件SOH_original比较，映射到raw前100条的位置中分别有21和2个值发生变化；其他八条为0。SOH_original只表示该处理阶段之前的数组，不能等同仪器原始观测。

## 当前代码所提示的前缀依赖

当前RWTH/SNL处理代码会读取异常区间之后最多anchor_points个位置作为PCHIP锚点；异常检测本身也可能向后查找稳定点。本轮只解释已有元数据与当前代码，不调用处理函数、不生成新值。

所选RWTH文件中，7个已记录异常区间触及raw前100条；其中1个按当前代码的后锚点边界可能越过cutoff。所选SNL文件有1个触及前缀的异常区间，这个区间的当前代码锚点上界未越过cutoff。但未越界不等于全流程因果安全：检测范围、先前处理及实际producer版本没有完整逐点依赖记录。

因此，不能直接把这些processed-SOH前缀当成已经认证的严格K100输入。这个发现适用于当前选定文件及代码解释，**不证明历史canonical或N46实际使用了相同处理，不在本轮认定历史发生泄漏**。

若下一步定义容量记录级任务，输入应从前100条所提供raw记录的容量通道直接取用，并明确其数据产品级含义；不利用未来真实标签或processed-SOH修正前缀。输入K首先定义为100条保留观测记录，不宣称100个真实硬件循环。

## 历史仍未知的部分

旧三份样本缓存与原始输入/生成器版本的绑定仍缺失，没有因当前文件可连接而补足。当前raw与processed文件的指纹只锁定本次读取对象，不能证明历史使用过它们。物理电芯别名/序列号、清理前RPT保留删除链、仪器级观测来源、真实终止原因和EOL事件状态仍未知；不从这些未知推断右删失或事件。

## 是否足以建立小型开发任务

**记录级操作合同：十条均可作为候选。** 若问题明确为“前100条当前提供记录的放电容量→后续当前提供记录的放电容量”，容量通道、记录顺序和当前身份连接具备最小数据条件。可以进入独立版本的合同审查，尤其要固定峰值容量定义、SOC/协议范围、记录索引坐标、有效观测规则和已有开发角色。

**原始实测认证任务：尚不能通过。** 若要求传感器级实测、真实硬件循环号、物理独立电芯或processed-SOH严格前缀均已认证，则本次十域都保持UNKNOWN。不能把通道名或文件名替代来源证明，不能把生成的SOH尾部作为实测容量。

下一步即使获准，也应先限定到同十条固定记录，审查来源表和直接容量定义后再决定是否构建少量窗口；不是自动扩到576条、重分test或启动训练。新版本的目标、mask、样本和坐标改变后，分数必须与旧N30/N46单列，不与旧结果混排。

## 执行与交付

9项unittest通过（0.001秒），另有2项合成断言验证异常区间与cutoff边界；均未读取真实标签用于修正输入。主记录审计5.781秒，补充时间/异常元数据检查2.828秒，CPU单线程、无GPU。始终只有10个预先选定身份：主检查各读取10个raw和10个processed文件；补充检查仅对同十个身份再读取时间与异常元数据，没有新增身份或重复容量统计。输入指纹匹配，文件size/mtime前后一致。

本地源码包括select_records.py、locate_records.py、feasibility_core.py、audit_records.py、supplement_metadata.py及test_feasibility.py。去身份产物包括DOMAIN_RESULTS.json、DOMAIN_FEASIBILITY.csv、METADATA_SUPPLEMENT.json和AUDIT_DONE.json。身份清单、路径、当前输入指纹及异常详情仅在local_private内，不发布。没有原始数组输出，没有新建corpus、修复标签、模型加载、训练、推理或测试集评分；源数据和N46保持只读。

