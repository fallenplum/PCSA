# 十来源 VIQ-only 数据合同与源辅助标签认证

## 队列与输入身份

本轮保留 576 块锂离子电池和原十个来源的有序 LODO 划分。每折训练池来自其他九个来源。当前模型输入为原始数据产品的前 100 条提供记录及 point mask。其物理循环含义仍受上游记录映射限制。

| 来源 | 电池数 | source train | source validation |
|---|---:|---:|---:|
| CALCE | 5 | 515 | 56 |
| HUST | 44 | 480 | 52 |
| ISU_ILCC | 142 | 392 | 42 |
| MATR | 103 | 427 | 46 |
| MICH | 30 | 493 | 53 |
| RWTH | 48 | 477 | 51 |
| SNL | 32 | 491 | 53 |
| Stanford_2 | 101 | 429 | 46 |
| Tongji | 69 | 458 | 49 |
| UL_PUR | 2 | 518 | 56 |

VIQ 物理数组、显式 point mask、原 processed SOH 数值及 V1.1 容量观测支持均沿用现存认证工件。原 R 通道仿射标准化按各折 source-train 统计冻结。SR 的 N 使用前 20 条提供记录计算自身 Q 跨度，再使用各折 source-train 的参考视图标准化。参考无效时 N=R。原上游 phase mask 使用静态容量阈值的披露继续保留。

十折 source-train/source-validation 共 20 个数值包与 576 个物理输入缓存已生成。缓存、身份摘要及新实现全部位于本轮 E 盘工作树。历史输入目录以只读方式访问。

原 HUST、RWTH、ISU_ILCC、MATR 四折的角色列表、R scaler、N scaler 文件哈希与旧实验相等。R、N、point mask、标签、合法支持、查询、anchor 及辅助前缀容量状态逐数组精确相等。此项提供旧四折 PM16/SR-111 的数据复用依据，模型身份和训练选择合同另行认证。

## 原标量 Life 辅助的证据与角色限制

旧 canonical corpus 的 eol_index 在构建时被覆盖为 trajectory_mask 最后有效位置加一，因此其语义是旧目标支持边界。

独立的官方 Life labels JSON 为 576 块电池提供有限且大于 100 的标量。源码按 raw cycle_data 列表的一基枚举定义记录寿命，可在终末 SOH 位于 0.8 与 0.825 之间时对最后 20 条记录进行线性外推。JSON 未保存逐标签 observed/extrapolated 标志，原始提取运行身份无法逐标量复核。

本轮分开核对 raw 列表枚举、provided cycle_number 属性和 old processed label 行。576 块电池在前 100 条及完整可比较区间内，raw 枚举经原 cycle_number 再到 processed_ordinal_index 的反向映射均通过。直接比较 cycle_number 与序号会产生 118 块非恒等映射，该现象源于坐标属性差异。

| 官方标量位置的既有证据 | 电池数 | RUL 辅助 |
|---|---:|---|
| 容量状态 1 且原记录容量比不高于 0.8 | 428 | 仅 source-train 启用 |
| 容量状态 1 但原记录容量比高于 0.8 | 78 | mask 为假 |
| 容量状态未确认 | 10 | mask 为假 |
| 标量超出原 raw 记录列表 | 60 | mask 为假 |

该支持规则由研究执行者在正式训练前固定。428 个标签使用原官方值，缩放为 float32((Life-100)/100)。其余 148 块电池仅关闭标量辅助，主轨迹与合法历史监督继续保留。没有创建阈值交叉标签或用未来支持长度替代 Life。

数据接口仅在 role=train 且显式 include_aux_life=True 时返回辅助值、mask 与 100 记录单位。val/test 请求该辅助会在读取数组前失败。部署输入继续为 VIQ 及 point mask。

## 监督支持范围

128 个查询节点保持原定义。ISU_ILCC 留出折的 source-train 有 47 个查询行没有直接监督，首个为记录 3226。其 source-validation 有 74 个空查询行，首个为 2184。其他九折 source-train 的空查询行为 4923、4961、5000，source-validation 有 38 个空行，首个为 3573。

逐查询、逐来源和 K40/K60/K80/K100 anchor 的支持数保存在 SOURCE_QUERY_ANCHOR_SUPPORT.json。无直接监督的输出仍可通过共享参数受其他输出约束，风险解释应保留这一边界。所有查询与电池继续保留。

## 数值复算与修复记录

576 块电池的 count、mean、M2、minimum、maximum 均逐值精确复算相等，这些字段决定原稳定 source scaler。NPZ 存储后数组布局变化使未参与 scaler 的 sum/square 归约顺序产生 FP64 舍入差。sum 最大相对差为 3.55e-16，square 最大相对差为 5.39e-13。初次要求所有统计字段逐位相等的验收失败，随后按实际 scaler 依赖字段严格认证，并对其余合计保留差异与数值容差检查。原统计量和 scaler 均未修改。

## 解释范围

本数据工作有利于把新模型放到同一队列、输入与合法评分支持下比较，并保留旧四折结果的可审核复用路径。

主要限制包括提供记录与物理循环的差异、上游静态 phase mask、官方 Life 标量来源标志不完整，以及远期 source 查询监督缺口。CALCE 仅 5 块和 UL_PUR 仅 2 块，十域等权指标需与电池等权和逐域支持并列。全部来源已有历史研发曝光。

当前交付完成数据准备及身份认证。target 数值包尚未生成，target 评分尚未开始。本子任务没有新增训练更新。
