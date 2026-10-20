# Kim 固定外部预训练强直接基线：正式12-context协议

2026-10-21。在人工资格PASS后、真实context准备和模型调用前登记。**本阶段是强基线比较，不提出新网络，不改变已完成144/99次拟合、其DI及信息gate的STOP。** 标签已在既有开发中暴露，不称独立确认。模型与官方实现依据见同目录原文/接口及比较评审。

## 问题、主配对和信息

问题是：在相同可见特征下，固定外部合成预训练直接预测器能否复现或超过旧GRU的风险，并改变普通MLP呈现的过去类别/顺序表示损害？**唯一primary为TABPFN_HO对旧项目GRU_H两种子逐电池风险均值，全程24原组等权MAE（Ah）**，收益定义GRU减PFN。旧H=此处HO；不是Kim作者模型，也不是最终outer。主指标不由MAPE、远期或最好seed替代。

继承旧Kim提供记录产品V2的全部72电池、24完整操作顺序组、三折group OOF、5项历史容量、20未来查询、标签和完整mask。每折48电池/16组拟合、24电池/8组预测；不删例、不换起点、不重加工原始数据。Q4起点为100名义老化程序循环；查询是20个RPT槽、距起点25–500名义程序循环，不称EFC、日历时距或寿命比例。提供记录顺序与物理时钟认证之间的限制保持，`physical_chronology_certified=false`；共享风险不自动抵消。

输入为旧133维features：5标准化Q、5Qmask、10永零DI、10共同DImask、16过去计划、80到query的计划槽、4累计类别数/20、固定h/sqrt(h)/h²。HF将过去及未来计划槽全零；HP仅保留过去；HC保留过去、当前查询类别及累计暴露；HO保留原有序前缀。严格复用旧`kim_information_features.py`。不读取query之后的计划槽，不输入未来实测诊断、容量、有效长度、标签派生寿命、group/电池身份。已给操作计划是情景条件，不是未知未来预测。

只复用各折旧H-ET的已核FINAL prefix scaler（48拟合电池membership、数值和哈希），**新增PrefixScaler.fit为0**。保持历史标准化和原锚点口径。拟合残差为`target_Ah/3.2 - float32(Q4/3.2)`；预测还原为`(float64(float32(Q4/3.2)) + residual)*3.2`，本电池锚点只加一次。3.2是既有数值尺度，不是标称3.5Ah或新的SOH定义。

## 固定模型、资格和运行保护

固定TabPFN2.0.9源码commit `9b8f498fef327548c51c17edb747f705fc7dcaac`；唯一HF revision `4972a65a1b30806315c6f92499959ffbfc69a673` 默认权重，44,390,977字节，SHA256 `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`。源码/权重许可分别为Prior Labs1.0/1.1，保留归属，不上传权重。外部预训练来源的未认证范围和未知计算成本必须披露。

固定`n_estimators=8, random_state=42, device='cuda', inference_precision=torch.float32, fit_mode='fit_preprocessors', n_jobs=1, memory_saving_mode='auto'`，其余固定源码默认，输出mean残差。八成员是预测集成，不是八seed；与旧两seed风险均值的资源和归约方式不同。无本任务梯度更新，但source残差标签进入context，不能称零标签学习或算力匹配。

人工资格已实测4context/17predict/136根forward、0优化更新，最大差5.69969413888316e-8Ah，峰值分配1,178,094,592字节；测试范围和未执行旧prepare保留在资格协议/更正账本。FP32、autocast关闭、参数未变及持久化均通过。实际checkpoint的features_per_group=2、normalize_on_train_only=True、normalize_by_used_features=True。有限人工例不能证明普遍独立。

因此正式预测另加**只读used-feature统计检查**：在实际VariableNumFeaturesEncoderStep的输入上按固定源码相同公式，比较训练前缀与train+query的clipped used-feature计数；只对启用缩放的step检查。必须使用真实传入的single_eval_pos、记录检查数；计数不同或边界不明立即停止，不修改官方状态或输出。hook在每次predict期间注册/移除，不写进joblib，不多做预测。它阻断已识别的统计传导路径，不把该检查升级为所有代码的形式证明。

运行前核本地精确权重、官方安装源码字节和环境；模型执行期socket/urllib网络拒绝，optimizer/backward拒绝。独立工作区venv使用sklearn1.6.1/hub0.30.2，完整版本回执绑定；不能套用旧环境版本伪装复现。不得CPU、半精度、其他fit_mode、checkpoint、集成数、seed或新预处理救援。

## 预算、标签角色和发布

**四信息臂×三折＝最多12次正式context `.fit`，0新增内层拟合/超参搜索/优化器更新，24次predict调用＝每单元1次预测＋1次落盘恢复重放。** 每次context为48×20=960source行，查询24×20=480行；不是960个独立电池。TabPFN内部预处理fit属于context构建，须计为任务学习，不伪称全部scaler拟合为零（零仅指复用的外部PrefixScaler）。同权重不同context不是12个新训练神经网络。

prepare由旧基础环境核产品/旧锁/旧收据，在分组角色隔离后每折解码48拟合电池标签一次，共144个目标文件读取，再为四臂复用；每单元heldout标签解码0。prepare不拟合模型或prefix scaler。跨折同一电池可合法用作其他context的source标签，故prepare和整个开发全局均不盲。私有文件保存X/y/mask/query/anchor、角色、scaler和完整哈希，公开只发匿名计数/哈希。

执行前冻结代码、协议、人工资格、旧数据/划分/目标身份、scaler、context数组、12任务及环境；每单元独占claim，失败停，不自动重试或继续其他单元。`.fit`后冻结参数并核加载参数哈希；保存完整context/预处理/权重引用、预测和恢复预测，恢复不重新fit，最大差≤1e-5Ah。实际调用、forward、峰值资源和失败消耗均记录，包括fit成功后predict失败的单元。

每个完成单元先提交推送固定`fallenplum/PCSA`分支`codex/autonomous-research-20261020`并核远端SHA，再进入下一单元；发布失败停，不换目的地。全部12预测网格完成后发布屏障及远端证明，再统一评分。不得边看本轮heldout误差边改剩余单元。

## 评分、解释与停止

统一评分优先复用已核旧144/99-fit的scored packs标签/mask；两包身份、标签、metadata、旧HO与函数预测必须一致。此为既有保存标签复用，不称独立标签解码。评分期模型load/forward/fit/新TARGETS解码均0。私有另存完整21原始预测网格及共同target/mask，便于独立NumPy复算。

固定主表为HF/HP/HC/HO×旧ET/旧MLP风险均值/TabPFN，GRU只在HO列；两direct参考完整报告，不按新结果挑弱者。Secondary固定PFN内HP/HF、HC/HP、HO/HC；各信息层PFN对ET和MLP；HO对GRU逐seed；HF对既有本电池函数作为背景。h1–14累计/current已确定顺序，该处HO/HC差异是表示/管线差异；15–20的顺序组合为不同电池，不是同潜态反事实。

报告全程、近1–2/中3–8/远9–20、1–14及15–20全部既有窗口，MAE/MAPE/RMSE/有符号偏差/水平和残余MSE，分fold、首类别、逐电池改善比例及支持。每电池/窗口先计算风险，神经参考先平均42/3407的风险，不平均预测。24组配对bootstrap10000次seed2024，保留组内三重复和seed配对；区间条件于固定预测，不含重训/开发选择/多比较不确定性。

**不设置新的模型晋级gate。完成12context及一次评分后停止本阶段，无论结果方向。** 不把PFN当第三家族救旧gate；不追加DI、seed、checkpoint、窗口、联合微调、额外8例、sealed/outer或下一网络训练。若新基线胜出，只更新直接预测的强参考和管线敏感性；不能唯一归因优化、证明递推不必要、信息充分、物理因果或会议级新颖性。若无改善，也不能证明信息为零。

优势是用固定外部强先验检验旧小样本基线的局限，并保留完整信息链；风险是预训练/ensemble预算差异、24小组和反复开发暴露、提供记录而非已认证在线时钟、有限不变性审查。最终报告必须区分执行事实、预测风险和创新证据，保留全部反例与未完成目标。
