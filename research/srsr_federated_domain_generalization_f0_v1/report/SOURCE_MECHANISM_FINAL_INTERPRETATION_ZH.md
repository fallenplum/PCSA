# F0源域机制证据的最终解读

日期为2026-11-13。本文件仅读取已发布的SOURCE_CONFLICT_EVIDENCE聚合与K40执行修订记录，没有读取目标或历史AdamW风险文件，没有新增统计检验、梯度、模型或训练。原有source风险出现在输入汇总中，本次不据此推断目标收益。

## 1. 当前证据支持什么

**Content与Selection的客户端方向关系存在明确的fold及参数点差异，现有记录不能支持“Selection普遍更适合全局共享”的统一结论。** RWTH折的已训练点在样本权重下有利于Selection相对随机分组的方向一致性，UL_PUR折给出四个同向反例，ISU_ILCC折则依优化策略改变。

这里的“UL_PUR折”指以UL_PUR为留出来源时，其余九个来源组成的source池。它不表示分析了UL_PUR目标数据。三个source池重叠，15个θ点是每折INITIAL与四个source-selected全局模型，不能当作15个独立种子或独立确认。

已登记机制记录包括15个共同K40任务梯度上下文、198份逐轮实际E20客户端delta记录、每组135次两batch比较和95次小客户端LOO比较。K40修订合计执行390次既定source梯度计算，其中probe1/2各135次、small-complete25次、small-LOO95次。本次文件解读新增梯度为0。

## 2. 语义分组与随机控制的含义

Content为8512个标量，Selection为812个标量。固定随机种子20261113的控制，仅在局部输入投影行和depthwise通道内重新划分这两组，保持逐张量的组大小及卷积weight/bias对应关系。四个dt_bias仍属于Selection。

Shared-local、history、state-condition、anchor、future五组坐标没有被随机重分。因此全部15点中这五组的semantic−random精确为0，是控制构造的恒等事实，不能当作五项独立的阴性结果。该布局补充身份由执行主代理按原源码SHA`605759c94ca5033e90c5cdcc31e4d8128ddc9627bb2157891183a8a433802244`确认，本次没有重新读取科学实现。

这个控制检验诊断坐标的分组意义，没有重新训练随机路由模型。语义方向与随机分组的差值不能替代网络消融或证明物理因果。它也没有将共享embedding、归一化和后续模块错误划为互斥的R/N通路。

以下记ΔC、ΔS分别为Content、Selection语义组减同维随机组的pair cosine，正值表示该组在当前诊断下更同向。所有差值使用共同已定义pair，本轮这些表内的semantic与random未定义pair数均为0。

### 全部已训练θ点

下表采用αᵢαⱼ加权，αᵢ=nᵢ/N。数字是方向指标，不是误差下降量。

| Source折 | θ点 | Content cosine | Selection cosine | ΔC | ΔS | ΔS−ΔC |
|---|---|---:|---:|---:|---:|---:|
| UL_PUR | CENTRAL | 0.01127 | −0.08959 | 0.00280 | −0.17510 | −0.17790 |
| UL_PUR | FEDAVG | −0.01044 | −0.07892 | 0.00133 | −0.10879 | −0.11012 |
| UL_PUR | FEDPROX | −0.00983 | −0.07723 | 0.00138 | −0.10932 | −0.11070 |
| UL_PUR | SCAFFOLD | 0.00368 | −0.09259 | 0.00412 | −0.17478 | −0.17889 |
| RWTH | CENTRAL | −0.11526 | −0.05320 | −0.00112 | 0.08574 | 0.08685 |
| RWTH | FEDAVG | −0.10907 | −0.04724 | −0.00141 | 0.09061 | 0.09202 |
| RWTH | FEDPROX | −0.10906 | −0.04719 | −0.00141 | 0.09065 | 0.09206 |
| RWTH | SCAFFOLD | −0.12150 | −0.08187 | −0.00071 | 0.05060 | 0.05130 |
| ISU_ILCC | CENTRAL | 0.03913 | 0.23590 | −0.00083 | 0.22823 | 0.22906 |
| ISU_ILCC | FEDAVG | −0.06894 | −0.01319 | 0.00239 | 0.01151 | 0.00913 |
| ISU_ILCC | FEDPROX | −0.06893 | −0.01314 | 0.00238 | 0.01159 | 0.00921 |
| ISU_ILCC | SCAFFOLD | −0.02573 | −0.07112 | −0.00147 | −0.00615 | −0.00468 |

RWTH的Selection相对Content更同向，但两者绝对cosine仍为负。相对改善不等于已经没有方向分歧。UL_PUR四个已训练点的Selection同时低于Content和随机控制。ISU_ILCC的CENTRAL有明显相对差异，FEDAVG/FEDPROX差异较小，SCAFFOLD方向相反。

INITIAL也没有提供Selection优先共享的普遍起点证据。UL_PUR、RWTH、ISU_ILCC三折的加权Selection−Content分别为−0.46830、−0.50070、−0.33004，ΔS分别为−0.41845、−0.45125、−0.24030。训练后出现的分工依赖于实际优化位置。

## 3. 小客户端、未加权与α加权

### 小客户端在pair计数和权重中的占比不同

| Source折 | Source电池数 | n≤8客户端 | 涉及小客户端pair/全部pair | 这些pair的αᵢαⱼ质量占比 |
|---|---:|---|---:|---:|
| UL_PUR | 518 | CALCE，5块 | 8/36，22.22% | 2.27% |
| RWTH | 477 | CALCE，5块；UL_PUR，2块 | 15/36，41.67% | 3.53% |
| ISU_ILCC | 392 | CALCE，5块；UL_PUR，2块 | 15/36，41.67% | 4.23% |

因此未加权pair均值会给小客户端相关比较更高相对比重。α加权描述接近已登记样本权重的方向敏感性，但它没有乘梯度范数。**较小的αᵢαⱼ质量不能证明小客户端对实际参数更新影响很小。**

方向结论确实有翻转。RWTH CENTRAL的Selection−Content未加权为−0.02708，加权为0.06206；随机调整差ΔS−ΔC由−0.01799变为0.08685。ISU_ILCC FEDAVG的Selection−Content由−0.01418变为0.05575，随机调整差由−0.00806变为0.00913。UL_PUR CENTRAL则相反，Selection−Content由0.00945变为−0.10086。

### 固定规模分层保留的反例

下表给出ΔS−ΔC的α加权结果。阈值8继承原诊断登记，没有事后改变。

| Source折 | θ点 | 全部pair | 两端n>8 | 涉及n≤8 |
|---|---|---:|---:|---:|
| UL_PUR | CENTRAL | −0.17790 | −0.17969 | −0.10079 |
| UL_PUR | FEDAVG | −0.11012 | −0.11125 | −0.06152 |
| UL_PUR | FEDPROX | −0.11070 | −0.11195 | −0.05664 |
| UL_PUR | SCAFFOLD | −0.17889 | −0.18033 | −0.11671 |
| RWTH | CENTRAL | 0.08685 | 0.09592 | −0.16118 |
| RWTH | FEDAVG | 0.09202 | 0.09956 | −0.11411 |
| RWTH | FEDPROX | 0.09206 | 0.09959 | −0.11408 |
| RWTH | SCAFFOLD | 0.05130 | 0.05799 | −0.13148 |
| ISU_ILCC | CENTRAL | 0.22906 | 0.22290 | 0.36833 |
| ISU_ILCC | FEDAVG | 0.00913 | 0.01090 | −0.03100 |
| ISU_ILCC | FEDPROX | 0.00921 | 0.01097 | −0.03084 |
| ISU_ILCC | SCAFFOLD | −0.00468 | 0.00922 | −0.31916 |

RWTH的相对Selection优势主要出现在大客户端pair，小客户端pair给出相反方向。ISU_ILCC SCAFFOLD在大客户端pair上略为正，涉及小客户端时为−0.31916，导致全部pair微负。UL_PUR即使只保留大客户端pair仍全部为负，因此小客户端不能解释全部fold差异。

这些是保留完整队列后的分层描述，没有删客户端，也没有据其符号设计部署路由。

## 4. 两batch与LOO稳定性

独立batch比较同时改变抽样和dropout，LOO也含dropout扰动。高cosine只能支持这两次扰动下当前方向相近，不能给出小客户端总体梯度方差。batch32有放回抽样还会反复使用同一组2或5块电池。

### 两batch平均cosine，均保留九客户端

| Source折 | θ点 | Content | Selection |
|---|---|---:|---:|
| UL_PUR | INITIAL | 0.99751 | 0.99668 |
| UL_PUR | CENTRAL | 0.88588 | 0.96151 |
| UL_PUR | FEDAVG | 0.82413 | 0.76319 |
| UL_PUR | FEDPROX | 0.82430 | 0.76160 |
| UL_PUR | SCAFFOLD | 0.86142 | 0.98307 |
| RWTH | INITIAL | 0.99878 | 0.99589 |
| RWTH | CENTRAL | 0.99579 | 0.95566 |
| RWTH | FEDAVG | 0.99725 | 0.96620 |
| RWTH | FEDPROX | 0.99724 | 0.96621 |
| RWTH | SCAFFOLD | 0.99430 | 0.97241 |
| ISU_ILCC | INITIAL | 0.99788 | 0.99711 |
| ISU_ILCC | CENTRAL | 0.70400 | 0.91266 |
| ISU_ILCC | FEDAVG | 0.99651 | 0.99614 |
| ISU_ILCC | FEDPROX | 0.99651 | 0.99614 |
| ISU_ILCC | SCAFFOLD | 0.91499 | 0.87919 |

RWTH所有θ点、九客户端的Content/Selection两batch比较都为正。小客户端CALCE与UL_PUR的全部LOO方向也为正。例如RWTH SCAFFOLD下CALCE的Selection LOO范围0.96408–0.98658，UL_PUR为0.89166–0.98850。这里跨客户端分歧与单客户端重复方向较稳定可以同时成立。

反例同样具体。

- UL_PUR FEDAVG/FEDPROX的CALCE Content两batch分别为−0.12746、−0.12684，各有1/5个LOO方向为负。UL_PUR SCAFFOLD的CALCE Content LOO范围为−0.72705–0.97357，2/5为负。
- UL_PUR FEDAVG/FEDPROX的ISU_ILCC客户端有128块训练电池，其Selection两batch分别为−0.45568、−0.47872。方向不稳定并非只发生在n≤8客户端。
- ISU_ILCC CENTRAL下CALCE Content两batch为−0.82976；Content LOO范围−0.80025–0.86788，Selection为−0.56543–0.38672，两组均有2/5为负。
- ISU_ILCC SCAFFOLD下UL_PUR客户端的两batchContent/Selection分别为0.99681/0.99464，但LOO分别跨越−0.91794–0.97914与−0.87178–0.99420，各1/2为负。相同小队列有放回重采样稳定，并不能保证去掉其中一块电池后仍稳定。

这些病例只用于说明已登记记录的边界。全部135次两batch与95次LOO、每次七个组的值继续保留，没有按符号筛掉反例。

## 5. 原始目标梯度与实际E20更新必须分别解释

下表为第22轮实际客户端delta的αᵢαⱼ加权cosine。全部22轮都保留在原CSV，表格只提供共同末轮定位。

| Source折 | 策略 | Content | Selection |
|---|---|---:|---:|
| UL_PUR | FEDAVG | −0.03504 | −0.00095 |
| UL_PUR | FEDPROX | −0.03435 | 0.00377 |
| UL_PUR | SCAFFOLD | 0.42523 | 0.65801 |
| RWTH | FEDAVG | −0.02285 | −0.01144 |
| RWTH | FEDPROX | −0.02279 | −0.01129 |
| RWTH | SCAFFOLD | 0.56993 | 0.78091 |
| ISU_ILCC | FEDAVG | −0.09399 | 0.09022 |
| ISU_ILCC | FEDPROX | −0.09397 | 0.09016 |
| ISU_ILCC | SCAFFOLD | 0.31278 | 0.60066 |

在FEDAVG的22轮轨迹中，全部pair加权Content均值在UL_PUR、RWTH、ISU_ILCC分别有12、16、17轮为负，Selection分别为2、4、0轮。FEDPROX对应为Content 12、16、17轮，Selection 1、4、0轮。这是每条相关训练轨迹的逐轮计数，不能当作独立重复。

SCAFFOLD的Content在三折全部22轮为正；Selection在UL_PUR、RWTH全部为正，ISU_ILCC有1轮为负。ISU_ILCC SCAFFOLD的Selection范围为−0.11973–0.89004，故末轮的高同向性不能替代完整轨迹。

与此同时，source-selected SCAFFOLD参数点的原始任务梯度Selection在UL_PUR与ISU_ILCC仍为−0.09259与−0.07112。两类记录的算子和评价位置不同，实际E20轨迹还包含control校正。它们可以同时出现，不能把校正后更新更一致直接解释成原始任务目标已经对齐，更不能证明新的SRSR聚合机制必要。

实际delta只记录语义分组，没有对应的随机分组delta记录。本报告没有补造这种对照。CENTRAL和LOCAL也没有登记的独立E20聚合端点方向表。

## 6. 对F1前提的证据判断

| 前提或解释 | 当前源证据 | 尚缺内容 |
|---|---|---|
| 语义参数组呈现不同方向关系 | 有，Selection相对随机及Content的差异随fold/θ点变化 | 这些差异是否带来目标预测增量，以及是否可重复 |
| Selection应统一更强共享 | 存在明确反例，UL_PUR四个已训练点均不支持 | 不能用当前表直接确定全局共享/抑制规则 |
| 小客户端影响未加权诊断 | 有，pair计数占比与α质量不同，部分结论翻转 | 缺范数和完整小客户端监督分母，不能量化精确更新能量贡献 |
| 小客户端是全部冲突的来源 | 不成立，UL_PUR大客户端pair仍给反例，128电池客户端也出现两batch反向 | 仍需区分优化位置、采样与不同来源的任务差别 |
| 冲突纯由随机扰动构成 | 当前记录不足以支持，RWTH与部分ISU点重复方向较稳定 | 两次batch加dropout和有限LOO不能构成总体稳定性证明 |
| 普通control校正不能改善方向 | 现有实际delta已给反例，SCAFFOLD显著改变方向一致性 | F1需与普通优化解释区分，不能只复述去冲突 |
| 同向性可推出更好预测 | 没有这种证据 | 主报告须结合预登记风险、近远端及来源代价独立判断 |
| 可以从cosine重建梯度方差或抵消能量 | 原pair记录缺L2范数 | 当前不能计算，也没有追加估算 |

因此可以继续研究“语义组的条件性差别如何影响迁移”这个问题，但源证据尚不能决定某个统一聚合规则，更不能单独成立“Selection具有普遍跨域性”的论文主张。本文件不新设F1硬门槛，主决定由主报告结合预登记结果形成。

优势是共同K40、同参数点、规模分层、随机诊断分组和稳定性反例均已保留。风险是单seed、重叠source池、15个相关θ点、单个随机分组实现、范数缺失及dropout混合。对表内方向事实的置信度高，对未知来源、因果机制与下一模型效果的置信度有限。

## 7. 复算与读取身份

本次核对了汇总JSON登记的各CSV/Markdown输出SHA，并核对K40修订记录与输入provenance的SHA一致。没有运行汇总器、模型或新的梯度计算。

| 文件 | SHA256 |
|---|---|
| SOURCE_CONFLICT_EVIDENCE_SUMMARY.json | 0b891487557efbbdb2757f3dda7a6eb3ebae4f385aedaf97ea9a127806cb7108 |
| OBJECTIVE_GROUP_PAIR_SUMMARY.csv | 1db6d2841deb7e221defdef272fa404ebcd883d18bed4e05923b5be7d8bc0303 |
| OBJECTIVE_CONTENT_SELECTION_COMPARISON.csv | e8a6b0f51d4cd0ee8c9784dde29bb2aaef460fbe23b7bcec4461d7462d59f1f7 |
| WITHIN_CLIENT_BATCH_AND_LOO.csv | 53a03245de1c0c4533ca2451ecdaa42192795471d8243da33edc2ec8d86daca0 |
| UPDATE_GROUP_PAIR_SUMMARY.csv | af1afff0c371dac5d508a0b7b6ef903a8c52b83f8cc0c13349cbe570054d7378 |

