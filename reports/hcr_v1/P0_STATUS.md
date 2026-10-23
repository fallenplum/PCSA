**HCR v1 P0已完成、P1尚在资格阶段，2026-10-23**

本轮依用户新方案实施，不把方案内容当成已经验证的创新。推荐固定base `0d7ced3792f555cec10cda69c512bce9ad008246` 已在研究母仓核验；独立分支 `codex/hcr-v1`，保留所有旧分支、旧结果和脏工作区。用户外层目录是另一仓库，嵌套PCSA又是旧main，均未在其上开发；远端明确为 fallenplum/PCSA。

只读清点当前远端16个head及母仓已有refs，在限定代码/报告目录的路径、日志、关键词范围没有发现既存HCR实现/运行；新创建的HCR工作树不算历史记录。唯一缺失分支对象经明确PCSA fetch补核，未改写其它分支。这不构成穷尽语义等价性或文献新颖性检索。首次远端读取的sandbox本地代理拒连、一次获准网络读取、官方API404/connector关闭均保留为访问范围限制，没有绕过。

**源码合同核对**

正式CPTransformer为每圈6层原MLPBlock、1层历史attention、d128/d_ff256/heads4/dropout.2；原active flatten输出head有64,005,000参数，另同尺寸SOH head在原current_voltage路径闲置，HCR不把闲置参数充容量。新核心及桥接共用新增绝对/相对SOH融合；核心masked_mean/query重构不称与旧flatten无差别。桥接输出为native anchor+.2×原encoded active head，anchor只加一次。

旧runner即使validation_only仍无条件构造test_loader，run_paper_cell还会随后评估outer，故新source-only API不调用它们。原数据通道V/I/Q/合成coordinate，HCR只用前三通道。旧SOH输入及目标都encoded，边界转native且再次mask。原loss是有效点pooled encoded MSE；原grad_clip flag虽存在但没有实际clip调用，不能照flag写成已执行。旧选模为全K pooled MAPE、平分也保存，保持250epoch/patience50，不把K100专用选模混入。

**P0真实缓存资格结果**

L容器实际字节SHA `431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d` 与旧锁一致。使用两份实际split文件SHA（旧INDEX的SHA已过时），并逐角色验证seed20260908原哈希规则，不重划分成员。HUST为train480/val52、Stanford_2为train429/val46；源val交集42节、联合56节，两任务不独立。

读取锁 `6c093b8ff706ba3da4ce99fe119ae5f7d9956a11e0f3f899b6aaddcc6eaa76f5` 后一次实际执行exit0：两折source分别532/475节，100历史槽完整且stored标签mask都符合 `[100,record_end)`，失败0；三身份字符串成员每fold读取一次共6成员，source mask行解码2,014，当前任务outer数值行、目标值、RAW、权重、模型调用、optimizer均0。压缩容器跳过未选行会遍历/解压字节，因此不称outer文件字节读取0。record_end不是已核实真实EOL。

初版实现曾把stored mask误写为[0,end)，由独立源码审阅在任何真实mask执行/锁冻结前发现；已修协议、代码、合成producer regression后执行，没有据此制造真实数据STOP或静默修复缓存。K<100旧adapter扩展[K,end)的早期标签尚未由本次mask资格证明，必须后续验证Y前100与输入SOH一致且有限。

数据只能称 **L-retrospective**。原始加工因果性为NOT_ESTABLISHED，Tongji修复函数有可达未来依赖反例，不等于已证明所有缓存受影响，也不表示共享风险必然抵消。没有换C或删除Tongji，没有重清洗数据。

**已实现与尚未执行**

已实现HCR静态/动态同参数构造、FP32健康坐标反馈、3层有符号更新、固定5000原位置query、原CP历史编码、桥接臂、连续段多尺度Huber、point/mid和整effective-batch分母；明确static第三输入恒零，不能称有效容量完全相同。纯合成与mock测试分批通过59项独特用例，包含dropout=.2下checkpoint开关输出/梯度/RNG、mixed-K/suffix、Huber与microbatch权重、预算守卫、source角色及选模语义。初始30项、mask修订后受影响5项、后增4项、后增24项是执行批次，不将重复执行充为更多独特用例。测试有backward但真实optimizer更新0。PyTorch内部CPU autocast弃用警告保留，未据此修改科学实现。

旧四个CPTransformer源validation数组和checkpoint都存在；权重未反序列化。已有split重绑定审计说明文件哈希改变不能直接等于训练重叠。已另做四数组定向读取plan与队列资格代码，尚未以它们给HCR收益结论；旧test数组只作路径存在性清点。

P1真实训练小样本/显存/完整状态后继资格尚未完成；新锁绑定最多200全局step，预登记44step，调试权重弃用。正式P2启动/完成/失败均0，授权上限20但须P1通过及新正式锁；P3/P4/Mamba/outer未启动。source-only训练API已实现并通过合成/mock测试，不代表正式训练完成。FLOPs与实际显存/吞吐将由资格及正式记录补齐，当前不虚构。

P1第一次plan仅生成锁、尚无任何真实P1读取/更新时，根复读发现桥接没有内部q_l，不能套用核心HCR逐层anchor断言；在执行前修改了验收分支及说明，原r1锁原字节保存在preexecution_r1文件，新锁另生成，修订原因及0更新状态单独公开。没有依据验证指标或训练结果修改结构或预算。

优势：新动态/静态对照直接隔离健康坐标反馈，早期发现旧outer入口和mask语义差异。风险：L加工边界、开发暴露、静态输入活跃性差异和query/池化重构仍在，桥接不是反馈的单因素对照。模型有效性与CCF创新性均未验证。后续仅按P1/P2既定门槛执行，不扩张预算或在outer选择模块。
