# N44 后续：完整模型的三个机制问题

父提交bec8abd965c4ecc842f17308b47d2b5b4cf52296。旧N44源码、锁文件、指标、报告全部只读；不训练新forecasting架构，不改Decoder/数据/损失/选模。任务仍是四个既有source-internal任务、K100、seed2024。外层域始终排除。

## 问题与可证伪边界

1. Stanford_2的失败参照是SOH-only MLP，不是SADT：M0实际上优于SADT。比较源训练/源验证/内部留出域的canonical输入、source-only标准化后分布、固定采样索引语义及逐电池误差。既有N37追溯只读复用，不重新读38GB原始数据或重新物理对齐。分布差异和误差相关不证明因果。
2. M0/M4/M6/M7的重训消融混合了表征学习和优化效果。补充同一选中模型中的检索旁路、source-train均值检索、均匀Top2和域内错配检索；区分训练作用与推断作用。四个source-train固定随机batch、原batch32，对prediction/recovery/alignment分别求梯度；报告权重1/100/10、共享参数和共同clip1。梯度诊断使用FP32、关闭dropout，不作optimizer step，不能说已记录原训练全程梯度。
3. 风险负交互不等于表征冗余。使用flatten和pooled两种视角的linear CKA及去高维偏差HSIC、域内CKA、source-fitted SOH调整。source-only Ridge跨视角预测是非forecast probe；固定alpha10不选超参。完整Decoder内域内置换SOC/Temporal RAW，SOH始终保留真实值；分别独立置换与相同置换。置换种子4401/4402/4403，属于干预重复，不是训练三种子。

## 权重与重放

原N44未保存权重。仅对M0/M4/M6/M7各四任务重放原seed和已锁source-validation-selected epoch（16项），不重新选择epoch；原source-val调用、DataLoader次序、AMP、AdamW和clip均保留。优先执行Stanford_2/M0。模型权重只在RAM。

先核对原初始化、逐epoch样本顺序、source-validation轨迹及selected state SHA，再分析。若selected SHA不一致，停止该项机制归因，保留工程失败回执；不能静默把重放当原checkpoint，也不能覆盖旧结果或挑选另一个epoch。

## 干预与归因

所有干预在既有source-validation与内部留出集上完整报告，不据结果修改架构。域内置换只使用已有前缀表征，保持每域边际；单例不置换并记录，不能算有效破坏。它是多电池批次诊断，不是可部署预测器。均值Memory仅由source-train生成，不用内部域统计量。

CKA反映几何相似，不是互信息、因果冗余或性能保证；非正的debias估计保留原值/明确未定义，不取绝对值造高相似。损失/梯度大小和冲突仅给局部优化证据，不能单独解释跨域误差。所有结论单种子、四个内部任务，保留负结果和未知原因。

## 输出

保存重放hash与逐epoch核验、source-only输入分布与OOD分数、逐电池误差/干预结果、各域Memory使用、梯度分组和双视角统计；不保存checkpoint、优化器、原始曲线或大表示数组。完整报告区分事实、支持/反驳的假设、尚无法回答的问题。完成后推送PCSA独立分支。

文献依据：[BatteryMFormer](https://arxiv.org/abs/2605.27044)、[CKA/ICML2019](https://proceedings.mlr.press/v97/kornblith19a.html)、[Gradient Surgery/NeurIPS2020](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)。借用诊断，不引入PCGrad等优化改动。
