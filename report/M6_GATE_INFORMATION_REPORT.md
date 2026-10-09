# M6.0 — Gate Information Necessity Audit

**结论：四项预设比较均为 NO_GO。当前证据不支持把逐 token 动态 z 门控作为电池预测的独立必要机制。**

## 设计与适用范围

在原 HUST source-train 的 480 个物理电池上做 3 折 OOF，每折另分内部选择集，3 个种子（2024、42、3407）、4 个变体，共 36 次从头训练。折内训练/选择/assessment 数量为 284/33/163、286/33/161、290/34/156。9 个 source domains：CALCE、ISU_ILCC、MATR、MICH、RWTH、SNL、Stanford_2、Tongji、UL_PUR。

所有变体 k4、B/C、Δ、每周期 reset scan、SOH100 Anchor、Direct Head、输入、损失及预算相同，均有 631424 个可训练参数。每折统计量只从内层训练集拟合。每次训练依据内部选择集 MAPE 挑 epoch；assessment 在选择后评价一次。交付复算只核验既有选中权重，不用于更换 epoch 或结构。

此轮是同来源内部交叉验证，不能视为新的外部泛化检验。M5 使用旧开发集与更多训练电池，本轮结果不能与 M5 的绝对 MAPE 直接配对。

## 模型结果

| 模型 | 9 个 CV×seed cell 的平均 domain-macro MAPE (%) |
| --- | ---: |
| DYNAMIC_SILU | 1.668412 |
| STATIC_SILU | 1.709107 |
| DYNAMIC_SIGMOID | 1.654161 |
| NO_GATE_MLP | 1.665573 |

主统计按原冻结规则对 9 个 cell 等权平均。额外 POOLED_OOF_MODEL_SUMMARY.csv 先对同电池的三个种子平均，再对完整 OOF 的 domain 等权，二者有不同加权方式，不互相替换。

## 预设门槛与匹配比较

门槛：均值收益 ≥0.03 pp；3/3 折均值为正；≥2/3 种子均值为正；≥7/9 配对为正；≥50% 物理电池改善；无负向折均值；最大 source-domain 回退 ≤0.15 pp。门槛用于研究资源分配，不代表显著性或等价检验。

| 比较（正值表示后者更好） | 平均收益 pp | 正向配对 | 改善电池 | 状态 |
| --- | ---: | ---: | ---: | --- |
| NO_GATE_MLP → DYNAMIC_SILU | -0.002839 | 5/9 | 262/480 | NO_GO |
| STATIC_SILU → DYNAMIC_SILU | +0.040696 | 6/9 | 313/480 | NO_GO |
| DYNAMIC_SIGMOID → DYNAMIC_SILU | -0.014250 | 4/9 | 253/480 | NO_GO |
| NO_GATE_MLP → STATIC_SILU | -0.043534 | 2/9 | 201/480 | NO_GO |

## 机制解释及风险

- 动态 SiLU 相对静态 SiLU+MLP 平均改善 0.040696 pp，3/3 折和 3/3 种子均值为正，313/480 电池改善；6/9 正向配对未过门槛。只能记录为有方向性但不稳定的结果。
- 动态 SiLU 相对无门控+MLP 平均收益 −0.002839 pp，5/9 正向配对，262/480 电池改善。当前配置没有支持动态门控的独立收益；这不是数学等价性结论。
- Sigmoid 的均值较 SiLU 低 0.014250 pp，但反向比较没有预设 PASS。不能据此宣布 Sigmoid 是新模型。
- 静态 z 初始值为全零，因此首次前向 SiLU(z)=0，主分支输出为零；该初始化与动态门控不同，训练仍有静态 z 梯度，但主分支第一步梯度受到影响。静态比较不能纯粹归因为输入依赖性。保留原实验，禁止按结果改初始化后替换原记录。
- 移除 z 投影后补偿的是普通 token MLP；等参数不等于相同函数空间。动态路径优势缺失可能反映归纳偏置或优化差异。
- 常规 RMSNorm、门控位置及前缀均值门控未被本轮独立检验。起初讨论过前缀均值门控，但最终冻结锁仅含上述四组，不能宣称运行了该组。
- metric_rows/summarize 沿用 M0，CSV/metrics 的 scope 文本仍是 development_source_validation；真实用途以 run_manifest 的 source_train_internal_3fold_oof、assessment ID 哈希与路径为准。这是继承的元数据命名问题，未改写完成文件。
- load_fold 会在内存中保留旧 source-validation 的数组，未把这些电池传入任何训练、选择或 assessment Dataset；因此 old_source_validation_accessed=False 应理解为未被使用或评分，不能解释成磁盘加载器从未读取这些列。NPZ 列解压同样不证明使用了 outer-test；HUST outer-test 没有进入 Dataset 或评估。
- 冻结依据是 preflight 的源码与协议 SHA。执行前未建立 Git 冻结提交；交付提交晚于实验，不能声称有远端预注册。M6 的 source_sha256 未覆盖所有继承依赖；补充交付清单记录实际依赖与 M5 基线一致性。

从结构角度：z 影响归一化前的通道方向与符号。统计角度：各 seed/CV cell 共享来源且训练集重叠，不能当 9 个独立外部样本。电池角度：source-domain 与时距收益分化，不支持统一物理退化机制。三者共识是继续审计局部混合的独立收益。

## 验证与交付

36/36 COMPLETE；1270 epochs；训练累计 937.614 s；AMP 溢出 0 次。4 项实现测试通过。独立标准库复算 5760 条 assessment 记录、4 项比较、480 个唯一电池。选中权重全部 FP32 复算，逐电池/总体浮点指标绝对容差 1e-8。pipeline 日志记录 EXIT=0。

优势：assessment 未参与早停，物理电池去重且统计量折内拟合。风险：单一 source-train pool、静态门控初始化与补偿函数空间差异、执行前无 Git 冻结提交。数值及门槛结果置信度高；门控必要性或物理机制归因置信度低。

## 下一阶段

M7.0 — Local Mixing OOF Necessity Audit：在同一固定 source-train CV 上检验 k4 对 k1+参数补偿的收益，并分别保持动态 SiLU 门控和无门控+MLP条件。必须从头训练、提前冻结门槛并保留负结果。

![M6 OOF evidence](figures/m6_gate_information/M6_GATE_INFORMATION.png)
