# 观测残差状态更新：有界机制资格协议

登记日期：2026-10-23。当前是机制资格筛查，不是已验证创新、完整世界模型、RL实验或CCF B达标模型。用户已授权自主研究和跨领域方法迁移。本阶段不恢复任何旧STOP，也不复用旧32次预算。

## 问题与原文边界

只检验一个问题：在同信息、同观测预测辅助训练下，用“观测减模型预期”更新预测状态，是否比直接用观测更新更有利于未来SOH预测？这对应状态估计中的innovation，不是把预测误差改名reward。

DreamerV3（Nature2025）提供观测后验/无观测先验分离及双stop-gradient KL的参照；本轮只核可访问Methods公式与官方rssm.py/agent.py，不称全文/论文提交的完整复现。TD-MPC2（ICLR2024）正文Eq3–5及官方world_model.py、tdmpc2.py、layers.py表明任务相关潜预测亦有先例；其latent target是同encoder的stop-gradient，EMA用于Q，不误写为EMA encoder。动作、奖励、actor/critic、规划及真实未来I均不迁入本任务。

- https://www.nature.com/articles/s41586-025-08744-2
- https://raw.githubusercontent.com/danijar/dreamerv3/main/dreamerv3/rssm.py
- https://raw.githubusercontent.com/danijar/dreamerv3/main/dreamerv3/agent.py
- https://proceedings.iclr.cc/paper_files/paper/2024/file/cf73d57b6dcda32b293df7c2d5341f49-Paper-Conference.pdf
- https://raw.githubusercontent.com/nicklashansen/tdmpc2/main/tdmpc2/tdmpc2.py
- https://raw.githubusercontent.com/nicklashansen/tdmpc2/main/tdmpc2/common/world_model.py
- https://raw.githubusercontent.com/nicklashansen/tdmpc2/main/tdmpc2/common/layers.py

另核PlaNet ICML2019正式入口，latent overshooting已有明确先例，不能以多步潜一致性本身主张原创：https://proceedings.mlr.press/v97/hafner19a.html 。此次没有运行官方RL代码；访问日main不认证为论文固定提交。

SAED3已有latent rollout，N46已有前缀辅助，N36已有参考调制与冻结参考读出。本阶段不宣称解决SAED3的单调性问题，也不再提出参考attention优势。创新性仍需后续证据和更完整近邻评审；本试验可以直接否定当前具体构造。

## 数据及两臂

复用冻结N36旧L四任务全部source-train/source-validation，包括Tongji任务；不换标签、不重新清洗、不加新split、不物化inner/outer数值。仅通过verify_n36_retrospective_cache.load_task_data(phase='source')加载，核原corpus/split/scaler哈希；压缩流可能遍历被跳过字节，不将其转换为数值数组。四任务source计数352/38、299/32、386/41、365/39。

每条记录仅取原source-train标准化后的VIQ前三通道，各15个固定20槽区间均值，再拼原标准化SOH，共46维。区间是存储坐标，不是SOC/物理时间。早期参考严格先按原流程标准化，再以最早五固定槽的带mask 25/75 winsorized均值计算；随后才汇总45维。观测RAW槽为该参考的自身差分，不再额外z-score。两臂获得完全相同的45维参考、100×46观测、mask和本电池anchor；没有温度、体系、未来I、身份、寿命或未来长度输入。

GENERIC与INNOVATION完全同结构/参数/初值。参考45→16；初态16→32；prior为32→64→32残差MLP；观测预测为[prior32,reference16]→64→46；更新为GRUCell(46+16,32)。GENERIC输入观测，INNOVATION输入观测减prior观测预测，均拼参考16。prior观测预测在读取当前观测之前形成。最后有效状态和masked平均状态拼接，经64→128→128 direct head输出，anchor仅加一次。不增加未来潜状态递推或硬单调约束。

因此本实验区分的是确定性观测状态估计的两种参数化，并非Dreamer全算法；不声称是普通随机RSSM的匹配对照。45维摘要不是完整RAW编码，既有完整RAW的R0/R3仅为历史参照，不将其差值写成纯机制效果。

两臂均为45,646个可学习参数。INNOVATION的decoder还通过残差更新路径接收未来SOH主loss的梯度；GENERIC的decoder主要接受共同观测辅助loss。这是两种参数化的结构差别，不称梯度作用完全相同或纯信息实验。

## 预算、训练及门槛

P0：四任务×两臂×seed42，共8次正式source训练。P1仅在P0通过后，同四任务同两臂追加seed3407共8次。合计最多16次，不追加seed、窗口、损失、网络或救援实验。

训练固定CPU FP32、threads1、AdamW lr3e-4、weight_decay1e-4、batch32、40epoch上限、patience10、clip1。为CPU有界资格阶段明确不同于旧CUDA AMP，不冒称旧执行逐位复现。两臂同shuffle generator，全部模块联合训练；主loss沿用128固定query masked encoded-SOH MSE；辅助项固定0.1×前缀prior观测预测MSE，两臂相同。最早五槽为已知参考warmup，t=0..4全部不算辅助监督；仅t>=5且相邻两槽均valid时计入；分母为真实有效位置×46。无未来VIQ辅助监督。checkpoint按source-validation等域全轨迹MAPE严格改善选择，平局保留更早epoch。调试/人工optimizer更新均0；合成backward验收与正式fit区分。

P0事前门槛（必须全部满足）：四任务等权主MAPE收益GENERIC−INNOVATION≥0.03个百分点；至少3/4任务正向；最坏任务恶化≤0.10个百分点；等域MAE不恶化；等域τ50和τ100 MAPE均不恶化；每任务先逐电池配对再等任务的改善比例>0.5。阈值是资源筛选规则，不是显著性、临床意义或论文充分条件。P1在两seed方向均正且两seed合并仍满足上述门槛才记为资格阳性；否则停止该构造。支持不足不计为改善。

主指标沿用旧L真实SOH=.8+.2encoded，逐电池有效未来记录MAPE，再域等权、任务等权。MAE/RMSE另外按同一层级报告。τ取数组99+τ，为记录偏移。报告全部域/任务/seed、支持、逐电池比例及MSE水平/残余分量；任务间重复电池不冒称独立样本，不作CI。本次source-validation用于选模和筛查，已经历史暴露，不称OOF、新域或独立泛化。

P1的改善比例先在同一电池内平均两个seed的MAPE再比较，随后域/任务等权；单seed比例另外保存。种子不充当独立电池，跨任务重复出现也不按独立泛化计数。

## 验收、执行与交付

正式训练前锁定代码/协议、结构/初值、原数据/划分/scaler哈希、派生特征与标签/mask哈希、预算及完整任务清单。合成验收覆盖参数匹配、mask/NaN、anchor、输入/参考敏感性、decoder梯度路径和checkpoint恢复；新runner检查合法角色、支持和保存复算。每正式单元完成后推送公开回执，推送失败则停止后续单元并保留本地，不改remote/绕过权限。

完整checkpoint/optimizer/RNG、逐电池预测/标签/mask、历史、原scaler和身份本地保存于被忽略的.cache/autonomous_research_20261020/observation_state_audit_v1。远端仅代码、协议、锁、测试、匿名聚合与不透明hash；不上传原始值、标签、权重、ID或私人绝对路径。

工程可复用性核对中，代理为枚举schema曾对一份旧inner指标JSON做json.loads，仅输出键名，未查看/输出/用于选择指标值；另有一份旧source-val指标同样处理。本阶段不将其写成0 inner指标JSON解码。它没有打开inner预测/标签数组或任何outer数值。本阶段正式训练/评分均限定source。

旧L前缀与上游标签风险仍存在，不能以共享输入抵消；阳性也只能支持该旧数据构造下的研究资格。只有找到值得保留的机制，才另立严格前缀合同与强SOH-only/同信息直接/普通状态模型的完整匹配验证，不把本阶段替代该验证。收益不通过则停止，不自动增加复杂度。优势是唯一变化和失败边界清楚；风险是观测辅助可成功而预测无收益、低维摘要可丢信息、模型可学习域特征且缺少未来工况。有效性与投稿新颖性均待证。
