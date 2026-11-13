# P0 旧证据复用与本轮缺口

## 本轮结论

**既有576块电池的前100条保留记录可支持带mask的VIQ观测代理。本轮取得23块原供应PKL的直接重放与576块既有prefix trace的白名单复算。严格物理循环、SOC、真实老化时间、极化或可识别电化学状态仍缺认证。**

本轮以冻结VIQ-only任务继续P1、P2和有效记录坐标P3。原研究计划的结果门控保留为报告项，用户已授权完整执行全部阶段。P0资格不会转化为尚未完成训练的正结果。

## 当前输入身份

当前基础数组为FP32的576×100×2×150×3物理单位VIQ，另有576×100×2×150 point mask。记录轴沿用冻结的前100条retained provided records，两个相位仍使用存储编号。576块电池、原十域成员及LODO划分保持冻结。

旧N32、N35、N37涉及的float16四通道canonical属于另一输入版本。当前数组已具备FP32 VIQ，升精度不等于传感器校准、物理对齐或旧量化损失的恢复。旧物理循环审计的70块提供编号截断差异与MATR原计数偏移继续披露。上游phase mask的静态容量阈值依赖继续披露。

## 本轮实际读取与认证覆盖

| 项目 | 实际完成 | 认证边界 |
|---|---:|---|
| 固定ID到现存原PKL与prefix trace映射 | 576 | 历史完整SHA记录加当前size/mtime一致，未重扫全576原PKL |
| 新读取并完整重哈希原PKL | 23 | 每域固定ID哈希前2块，再加入预先确定的ISU/Tongji异常所属电池，去重23块 |
| 直接原C生产链prefix重放 | 23/23精确一致 | VIQ、mask、grid_time及插值来源索引/权重均核验 |
| prefix trace六成员白名单复算 | 576/576精确一致 | RAW与point_valid对当前纯前缀数组逐位一致，附成员数组SHA与ZIP CRC |
| 样本原PKL读取字节 | 1,597,227,424 | 完整pickle反序列化，未来容器内容曾临时物化于内存 |
| 本轮P0标签数组解码 | 0 | 23份prefix trace全文件SHA扫描经过压缩的已观测prefix SOH字节，SOH成员没有解码 |
| 全576 trace追加批次 | 六成员白名单 | RAW、point_valid、grid_time、left、right、weight，无混合容器全文件重哈希 |
| 本P0新增神经训练与模型前向 | 0 | 后续阶段单独记账 |

原PKL特征计算与导出严格限制在前100条保留记录。未来值进入特征或阈值的次数为0。本轮完整容器反序列化的真实范围已记录，不能将其描述为操作系统只读取前缀字节。

## 五类观测的资格

| 组别 | 资格与覆盖 | 可支持的内容 | 仍缺的条件 |
|---|---|---|---|
| Q | B，576块 | 观测Q起终点、极差、相位内方向、mask和自参考跨度 | 额定容量、绝对SOC、起始SOC、真实物理循环和传感器校准 |
| Curve | B，576块 | 带支持mask的V/I/Q几何摘要及prefix变化 | 跨源同SOC、同工况、电流/温度匹配和稳定ICA/DV峰认证 |
| Polarization | C，576块 | 本轮48维仅保留VIQ代理 | 可认证OCV、SOC、受控电流激励与稳定时钟 |
| Time | 处理后时钟B，576块 | 原处理链grid_time、相位duration、相对duration和插值质量 | 原calendar时间、真实停歇、形成/RPT角色与物理老化轴 |
| Temp | 样本6有值、17缺失、553未知 | 已抽检传感器字段与prefix长度一致 | 全队列覆盖、校准身份、插补来源与跨域可比性 |

A级物理校准完成数为0。B表示可定义的观测量或代理，C表示当前证据不足以建立对应物理解释。553块温度未知保留未知，不能按已抽检缺失比例外推。

## 原始数据追溯中的具体边界

- 供应时间处理源码包含记录内reset修接、长gap压缩与按记录拼接。处理后秒坐标可重放，真实calendar时间和真实停歇尚未恢复。当前转换器版本与历史PKL生成版本仍有绑定缺口。
- 本轮23块没有认证的记录级stage或RPT字段。旧报告已定位部分原计数/角色证据，严格全队列物理100圈合同继续保持DEFERRED。
- 已预登记的19条ISU异常在原供应prefix的相应Q采样中已有端点回0现象，C插值可精确重放。仪器、上游拼接或加工原因尚不能唯一定位。
- Tongji预登记孤立支持样本的原负相位有1373点。10×相邻正dt中位数的gap规则形成299个run，其中288个singleton，150格点只保留3个有效位置。该3点描述当前重采样支持，原测点数量已单独追溯。
- HUST缓存充相均判增，源码含有某个分支不足以证明该分支造成当前结果。分支可达性与缓存事实需分别保留。
- I–Q–处理后时间比值在有限样本上跨域存在差异。RWTH本次样本约1，MATR/SNL部分样本约1.1。没有据此修改单位、比例或旧数组。

## 旧报告复用登记

以下状态基于本轮实际可读文件与所列范围的静态复读。报告由既有本地祖先checkout取得，逐文件SHA写入P0_PHYSICS_READINESS.json。旧训练、标签探针与全部附录没有在本轮重算。将来文件不可取得时状态应转为NEEDS_REFRESH。

| 报告 | 状态 | 本轮复读范围 | 可复用内容与限制 |
|---|---|---|---|
| report/prefix_cycle_coordinate_audit_v1/FINAL_AUDIT_REPORT.md | REVIEWED_AVAILABLE | 已复读40–61行及既有合同摘要 | 复用576映射、70块提供编号截断差异及MATR原计数证据。逐电池物理循环合同仍需原始计数与记录角色重建。 |
| report/physical_cycle100_pm16_sr111_v1/FINAL_DEFERRED_REPORT.md | REVIEWED_AVAILABLE | 已复读1–61行 | 复用严格合同DEFERRED、原始访问与上游未来依赖边界。该16次严格重训启动0次，不作为当前完成实验。 |
| report/N32_P0_OBSERVABILITY_REPORT.md | REVIEWED_AVAILABLE | 已复读1–23行 | 复用坐标、量化和跨域可比性警示。其float16四通道canonical属于旧输入身份，当前输入为FP32两相位VIQ。 |
| audit/N35_PHYSICAL_COORDINATE_SEMANTICS.md | REVIEWED_AVAILABLE | 已复读1–3行 | 复用SOC和物理轴未认证结论。当前重新定位processed grid_time，因此旧canonical无可信时间的结论需要在新输入上更新范围。 |
| report/N37_MAIN_REPORT.md | REVIEWED_AVAILABLE | 已复读1–21及130–180行 | 保留NO_STABLE_CONDITIONAL_INCREMENT与严格电流/电压筛选边界。旧SOH输入、520块source并集、旧canonical和探针数值不移植为当前VIQ-only证据。 |
| report/N33_INPUT_REPRESENTATION_MAIN_REPORT.md | REVIEWED_AVAILABLE | 已复读1–45行 | 保留输入表示与位置控制未达到原门槛的历史结果。旧SADT、SOH anchor与单种子任务身份不同，不复用为本轮模型结果。 |
| report/N34_P0_INFORMATION_DIAGNOSTIC_REPORT.md | REVIEWED_AVAILABLE | 已复读1–45行 | 复用前缀存在未来歧义及oracle/deployable区分。旧H0读出因checkpoint缺失BLOCKED，不能声称该潜表示已经核验。 |
| report/self_reference_selection_factorial_v1/FINAL_REPORT.md | REVIEWED_AVAILABLE | 已复读1–45行 | 复用SR路由、共享参数、四域80单元及来源反例。四域结果具有历史曝光，物理状态识别仍无认证。 |
| report/pm16_flow_vs_query_v1/FINAL_RESEARCH_ANSWER.md | REVIEWED_AVAILABLE | 已复读1–45行 | 复用Flow/Query在同任务的结构与监督约束、总体及域间反例。当前P3为新候选，结果待执行。 |
| report/mamba_flow_v2/STATE_OBSERVABILITY_AND_STABILITY_REVIEW.md | REVIEWED_AVAILABLE | 已复读1–45及95–138行 | 复用潜状态收缩、增量读出和可辨识性边界。该文是静态算子审阅，不是实证物理状态认证。 |

## 本轮48维特征的选择身份

执行代理在用户完整阶段授权下，将新特征操作化为四组，每组6个值与6个可用性指示，共100×48。该选择已在新增预测结果读取前写入固定规格。它是本轮自主设计决定，原研究计划没有逐项给出这48列。

四组为绝对VIQ摘要、相对首个有效记录的变化、相对前一个有效记录的差分创新、观测质量。所有特征都由允许的VIQ与mask确定性计算。它们提供重表达与计算路径，新增独立观测信息仍为0。真实ICA/DV峰、极化、SOC、物理时间、温度与元数据均未进入这48维。

## 优势、风险与置信度

优势在于固定队列、精确prefix重放、显式缺失指示与source-train专属scaler。输入同源与标签隔离可核验，允许对新增表示是否改善预测进行匹配研究。

风险包括上游筛选依赖、保留记录与物理循环不一致、插值和mask碎片、跨源工况未对齐，以及有限原始样本不能代表全576的原始仪器链。B代理取得收益只能支持当前任务下的预测计算价值。

当前数组和读取范围认证置信度高。全队列原始传感器校准、真实时间与电化学机理归因置信度低。P1/P2/P3的预测价值须由各阶段完成后的预登记评分回答。
