# 诊断内重复测量是否具有条件预测增量：source内部OOF信息审计

2026-10-21，V1。此协议在新增OOF模型拟合与结果读取前冻结。自治研究授权覆盖本阶段，不另索要训练许可。目的只是判断具体可用测量量值不值得进入架构研究，不将信息检验称为新网络、物理因果识别或CCF成果。

## 问题、来源与保留的边界

Lam等Joule长期日历老化的第三次C/5放电容量比已完成强函数、共享趋势、GP和直接MLP控制；简单POOLED_TREND在已暴露val上整体最佳，复杂方法出现近远反转。固定官方builder及Joule协议还给出同一完整RPT的三组charge/discharge提供量。已完成的source资格证明120个旧合格前缀的9列×4槽均完整，五个固定响应非恒定。尚未证明给定容量历史及type/SOC/T之后的增量，不能据此设计更大adapter。

新信息固定为d02=(D0-D2)/D2、d12=(D1-D2)/D2、cv0/cv1/cv2=(C_CV-C)/C_CV，依次拼接四个原固定记录，20维，另带20维mask。D0不是即时储存后放电，C_CV是含CV的整段charge，CC切分为作者启发式，不能称恢复率/库仑效率/物理健康分解；大值保留，不筛选、不裁剪、不新增幅度门控。完整RPT离线产品可用不等于诊断开始日在线已发布。主标签、日期坐标、旧前四记录和旧mask不改。

所有新数值只来自已资格的120个source前缀；保留1个无未来监督的前缀用于fold训练输入统计及预测。未来监督119例、5,165点、36条件；前缀37条件。其它20个原source短前缀不扩展，val46/test46/pending27不读取新数值；不读outer。既有资料及source标签有历史开发暴露，OOF重新分折不抹去它，不能称独立外部泛化确认。

## 五折、输入和统计

五折仅依静态匿名UID及原名义条件Gxxx分配。salt=`PCSA_CAL_WITHIN_INFO_20261021`；每条件内部按SHA256(salt+'|'+uid)排序，offset=int(SHA256(salt+'|COND|'+alias),16)%5，第rank例fold=(offset+rank)%5。不得按未来容量、长度、误差或拟合结果改折。所有120例恰好held一次；训练为其余四折完整补集，保持旧registry顺序，不因单例/未知条件删样。

旧10个连续prefix特征及type编码的统计/词表只由本fold训练补集形成；新增条件tuple one-hot词表、20个响应z-score均只由该补集形成，std为总体std、退化尺度置1；缺失响应置0并保留mask。held未知type/条件走明确unknown编码。现资格中mask全真，但工程必须支持缺失。

H与HR均含同一容量历史、已知历史日龄、type、SOC、T、条件one-hot及相同mask。H仅把标准化后的20个响应数值槽置零，HR使用其值。条件/数据集匿名UID及fold只用于控制与记录，不作数值输入。H/HR参数形状、数量、初值、训练记录顺序相同；H部分输入权重不活跃，不能称有效容量完全相同或纯容量效应。年龄query沿用原三项已知函数：age_weeks/52、sqrt(age_weeks/52)、log1p(age_weeks/52)，不按未来长度/寿命归一化，不输入绝对Ah/Q0或未来操作。

## 固定模型、损失及预算

最多40次正式共享参数拟合，调试/人工optimizer更新0、自动正式重试0。P0为5fold×6单元=30：POOLED_TREND、BLOCK_GP、RIDGE_H、RIDGE_HR、MLP_H__seed42、MLP_HR__seed42。每fold GP严格复用该fold保存的POOLED均值，不另拟合mean；原POOLED与GP的公式、超参、条件分块、MLE预算及anchor-difference核不改，不救援上轮GP。Native两组只用旧prefix接口，另四组使用上述相同扩展输入槽。

Ridge使用设计outer([1,context], basis(age+h)-basis(age))，最终q4+Xβ；一次float64闭式求解，目标为条件/电池/记录等权平方误差均值+1e-3||β||²，全部系数罚，不搜索。该强直接函数控制包括条件one-hot及时距交互。

MLP为128/64 GELU、无dropout、最后无bias零初始化，最终q4+net(query_h)-net(query_0)。weighted L1、AdamW lr1e-3/wd1e-4、batch256、clip1、CPU float32，固定100 epoch，使用最后checkpoint；没有held/val标签早停。fold实际初始化seed=logicalseed+100003*(fold+1)，shuffle seed=logicalseed+200003*(fold+1)，H/HR各epoch相同shuffle。零头初始上游梯度为零是预期现象，保存实际后续梯度记录，不能据此调预算。此固定100规则不同于旧全source模型的val早停，不借跨轮比较证明单因素效应。

P1仅在下面P0 gate全部通过后启动5fold×MLP_H/HR__seed3407=10新拟合；不重新训练P0或换折/特征/超参。若P0失败，10次记条件未启动，不记训练失败；停止此具体信息路线，不追加seed/响应子集/损失/门控/校准/路由或联合微调。本预算不含全source最终refit、外部val新字段评估或任何sealed评估。

## 工程屏障与执行顺序

先纯人工验收，再提交代码/测试/协议，prepare仅读120个INPUT及已资格的20维响应、生成五fold/scaler/参数初值身份和运行清单，不读TARGETS。执行锁包含原产品/资格/独立核验哈希、新代码/测试/协议哈希、完整运行参数、40清单、fold与scaler哈希、零调试消耗；推PCSA并核远端后正式fit。

每单元只加载非held补集标签，保存完整最终模型/优化器/RNG/训练史/scaler/访问账本及本fold全部held前缀0..7305日（7,306格）预测。h=0必须精确等于本电池q4，anchor一次。持久化后恢复并复算全部预测，NN容差1e-5，其余1e-10。不同臂目标、有效分母及支持一致；H/HR初始化和100个shuffle哈希一致。每单元回执完成后提交/推公开记录，不推私有数组/标签/权重。

P0全部30模型及held预测冻结、唯一fold覆盖核验、预测屏障提交推送并核远端后，才统一读取source held标签评分；并非标签从未开发曝光。P1若触发，同样全部10新增预测冻结/发布后评分，且P0所有回执/预测仍必须哈希不变。评分阶段模型forward、fit与optimizer更新0；保存逐例标签/预测/mask、独立Python/math.fsum复算及DONE。失败记录原样保留，不无限重跑或改锁。

## 主指标、配对与事前晋级门

沿用原容量比Q/Q0单位，0.01对应容量比例1个百分点，非Ah/未认证intrinsic SOH。主指标为完整期(0,7305]的condition等权、condition内cell等权MAE；同时全部报告RMSE/MAPE/有符号偏差、逐电池/条件/type改善比例、type/SOC/T风险、支持数，以及near(0,90]、middle(90,365]、long(365,1095]、extended(1095,7305]。窗口队列不一样，不能事后挑窗替代主结果。固定整条水平/残余MSE及各窗交叉项，不把全部收益推成水平校准。

P0的RIDGE_HR对RIDGE_H、MLP_HR(seed42)对MLP_H(seed42)两对必须各自全部满足：

1. 完整期MAE相对改善≥3%，且绝对改善≥0.0003比例（0.03比例百分点）。
2. 严格改善cell比例≥60%、condition比例≥60%、type比例≥60%（实际119/36/8支持应至少72/22/5）。不把两种子当独立cell。
3. 完整期RMSE不恶化；near MAE恶化不超过5%。

另外MLP_HR(seed42)完整期MAE必须严格优于每一个H-only强控制：POOLED_TREND、BLOCK_GP、RIDGE_H及MLP_H(seed42)。所有子条件和失败原因公开，不仅报winner。空支持或非有限值不通过；near参考MAE为0时仅候选也为0可通过此子条件。condition/type改善按相同配对支持、相应层级宏MAE严格比较。以上为事前实用筛选门，不是显著性/因果门；无事后CI挑阈值。

P1确认要求seed3407的MLP H/HR独立也通过上面三条、两个seed逐cell风险均值的H/HR也通过上面三条，并且其HR总体MAE严格优于同四H-only控制（MLP_H用两seed风险均值）；P0 Ridge不重复拟合。种子先算同cell风险再平均，不平均预测抵消误差。确认仍只是这个有限sourceOOF合同下测量信息候选，不宣称泛化、结构创新或CCF达标。

## 解释、优势与风险

若两类直接模型没有稳定增量，不能用更大网络掩盖缺少信息必要性的结果，也不能断言响应在所有任务无信息。若只有MLP有效、Ridge无效，本门仍不晋级，说明证据依赖函数类。若通过，也需下一轮原文/官方代码界定网络差异，并以普通拼接/加性条件化为强对照；当前不自动启动高级结构。

优势：具体观测接口、完整源队列、逐折统计、强函数/群体/GP控制与预登记停止门。风险：同条件插值式跨cellOOF不等于新type/温度泛化；历史source/val开发暴露、提供产品处理与仪器误差、完整RPT可用时间、响应与域/诊断启发式混杂均保留。条件one-hot和第三D容量比历史控制降低部分替代解释，但不识别电化学因果；冻结后不按结果换故事。实现/保存复算可给高置信度，信息与网络价值只按实际结果评级。
