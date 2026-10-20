# 固定 source 前缀：自有暴露与容量事件资格核验

日期：2026-10-21。本阶段独立于旧 source pilot；实现/人工验收后由 root 审查、冻结并推送，才允许 prepare/run。当前文件是事前合同，不是实际资格结论。无训练、scaler、数据清洗、模型样本或新划分。

## 固定身份与预算

完全复用旧 pilot `SELECTION.json`，SHA256 `ea85a2cf8e0b8e6d3c81c7e264637fa27f6f55b389184be176a8c2822cd2c342`，原 10 例、角色、seed 不变；旧 reader SHA256 `cbdd830104a9bccbf9364652acf422332f87b5bd99567ef0f35aa7654b73f57b`，原 manifest SHA256 `07c9487ead8632352a71e3e64bee5bc6a086364d9a9675edea57e6e46ad5e151`。逐例 RPT 白名单只读已保存、由旧 `SOURCE_PILOT_RESULT.json` 绑定的缓存，不重新打开 RPT 工作簿。sealed 一律拒绝数值读取。

prepare 只读取选择/公开收据元数据并核验整文件不透明 SHA，不解析 sensor 或 RPT 值；run 再核验相同选择、私有准备记录、旧缓存及原始文件身份。每例最多 1048576 个返回 Arrow 行、batch 8192、物理 read 512 MiB 硬 cap、返回 Arrow payload 累计 512 MiB（batch 返回后检测，越界批不消费；SDK 内部解码量不可见）。不按 provided counter、暴露阈值、RPT 支持或标签停止/扩大窗口。不替换病例。

单次执行 claim 在读取数值前排他创建。预算终止为 PARTIAL，继续其他固定病例；时间倒退、重复/非正时间差、解析失败或有/无时区不可比为 UNCERTAIN 并停止该例。程序/身份错误保存 case 阶段与 read ledger 后停止剩余病例；无自动重试。不修改旧 pilot 或原始文件。

## 自有时钟与 Eobs

按文件原顺序，以首条可解析观测时间为 elapsed-time 原点；它不自动等于投运或新电池起点。仅当相邻时间 `0 < dt <= 60s`、两端 current 有限、source 非缺失且相同，才积分：

\[
Q^+_k=\frac{[\max(I_{k-1},0)+\max(I_k,0)]\Delta t_k}{7200},\quad
Q^-_k=\frac{[\max(-I_{k-1},0)+\max(-I_k,0)]\Delta t_k}{7200},\quad
E_{obs}=\frac{\sum_k(Q^+_k+Q^-_k)}{Q_{nom}}.
\]

单位分母为 SI 静态 nominal Ah，两个 Q 为采样梯形 Ah。名称固定为**自有观测绝对电荷暴露**，不称 EFC、不另除 2，不声称等于连续真实电流积分。默认包含合格记录区间中的充、放电及 RPT。长缺口、source 边界、未知 source、缺失 current 不跨接、不补零；覆盖秒数与未积分区间秒数/原因单列，不能把它称完整运行暴露。

provided counter 仅登记首末值、负值和负差分次数，既不触发停止，也不翻符号、取绝对值或拼接。实际小时/覆盖/积分均只依赖已读 sensor，不以未来容量、寿命、全序列最小值或作者 EFC 作分母。

## 连续块、容量/DCR 与时间关系

sensor 白名单仍为 `time_stamp,current (A),voltage (V),temp,source,rpt,step_no,total_dischg_thrgh_ah_rounded`。捕获三个层次：相同 source 字符串连续块；相同 `(source,rpt,step)` 块；加 current 正/负/精确零/缺失类别的块。source 字符串原样保留，未认证为原文件 EOF。首块保留左截断，预算/不确定停止的尾块右截断。仅在两侧观察到不同记录块、边界时间间隔均不超过 60 秒、内部无缺口/缺电流时标“观测块候选闭合”；不等于完整标准测试、全放电或在线容量发布。

逐块私有 JSONL 保存正/负/Ah 积分、覆盖秒数、缺口、持续时间、电压首末/净变化、电流符号与极值、温度范围。块积分不跨块边界，因而边界相邻采样间的电量不被擅自归给某一个 step。固定描述性桶为 duration >=1800s 且 |净电压变化|>=0.2V；不是 capacity/DCR 分类器、异常过滤或目标 mask。两个电流符号都报告与电压方向的关系，不凭符号预设充/放电。

RPT 缓存只取编号、原容量字段/原值、原容量时间、原 DCR 时间与 file_name。数值 Excel DCR 时间如旧缓存缺存储类型，不猜测换算。时间定位保留全部同编号或 exact basename 相等候选，逐个报告 table 时间在已观测 source/step 块的前/后/内部/首尾/不可比；不使用容量量级、误差或 nearest-time 强选唯一配对。一对多与无配对保留。对候选闭合 step 保存原容量分别除以正、负电流 Ah 的比值，供单位兼容性核验；不自动换单位、不自动选极性/step、不宣称唯一 capacity 或 DCR 事件。

source 名含 `rpt` 为 RPT 命名候选；不含 `rpt` 而含 `cycling` 为非 RPT cycling 命名候选；其余未知。登记 r-name→c-name 转换及 source 再访。它是字面与真实观测片段的支持检查，不认证未来完整工况、原文件闭合或测试完成；不能将未来再访信息用作更早部署截点的输入 mask。

## 私有复算材料与有限交付

每例把**实际消费的** sensor 白名单前缀保存紧凑 Arrow，并保存 read ledger、事件 JSONL、summary 和独立缓存复算收据。时间停止时触发停止的那条记录属于审计已消费行，后续模型不得因此把它认作合法输入；同 batch 未消费后缀不保存。缓存没有容量标签，不命名为 model features。Arrow 返回行、实际消费/缓存行、物理字节范围与 payload 分开；footer/压缩 read-ahead 可触及后缀字节，不能宣称物理 I/O 只含因果前缀。

从新入口只读私有 Arrow 和旧 RPT 白名单缓存，使用**同一个 reducer 算法**重新计算，比较全部 summary 数值/块计数，并流式核对规范化逐块事件 JSONL 的 SHA256。它证明原始已消费流与保存前缀一致，不是独立第二套数值实现。I/O 停止原因与 reducer 数值分开；若物理预算在建立缓存前已触发，记 PARTIAL、无缓存且不能重放，不包装为重放通过。公开仅病例别名、匿名数量、状态与 artifact hash；真实 source 字符串、标识、时间、容量与 sensor 数值均私有。

有限交付必须实质回答：固定 10 例中观察到多少 source/step 块、多少左右边界与内部采样支持完整的长 step 候选、是否出现 RPT→非 RPT 命名转换和实际非 RPT 记录、容量/DCR 时间在这些块中如何对应、哪些病例因预算/时间/配对歧义未满足。不会把没有观察到写成不存在，也不把“有一个闭合长 step”写成标准容量已认证。

下一模型任务以预登记固定日历 query 网格为主候选；本阶段不设计训练矩阵或用新证据挑网格。未来 RPT 时间只供冻结预测后的 scorer 定位，不进入 predictor；未知未来计划限制条件/反事实主张，不能据此阻断当前 source 资格核验。参考 [设计复核](COORDINATE_EVENT_DESIGN_REVIEW.md) 与 [字段来源追溯](SOURCE_FIELD_PROVENANCE_REVIEW.md)。

优势：无需复现作者 EFC，可用同一有限前缀直接复算时钟、观测暴露和事件积分；限制：有限前缀、source 命名与下一块记录不能单独认证全放电/在线发布，上游字段单位和标准测试规程仍需依照具体对应证据判断。所有训练、优化器更新、scaler、模型样本和原数据修改为 0。
