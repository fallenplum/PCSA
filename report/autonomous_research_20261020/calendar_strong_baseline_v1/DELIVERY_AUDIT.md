# Calendar 强基线：最终本地交付审计（结果发布待root完成）

**结论：10个固定执行单元、全部训练工件、评分DONE关联和保存数组独立复算记录的本地交付复核通过；最终评分/报告尚待root统一推送并核远端。** 本报告保留训练与评分两阶段证据，不把已发布的预测屏障误当成最终结果已经远端发布。

本次只读取公开JSON/Markdown、私有LOCK/CLAIM/CONSUMPTION/PROGRESS/RESTORATION/ACCESS/ARTIFACTS元数据，以及来源REGISTRY的角色字段；对模型文件、预测包与scaler只计算opaque SHA。没有解码预测/标签数组、容量值或模型参数，没有反序列化权重/joblib，没有打开ZIP/test/pending成员，没有fit/forward、测试suite、网络或Git写操作。实际恢复数值来自已保存恢复记录，本审计没有再运行恢复模型。

## 身份与完整工件

|核验对象|结果|
|---|---|
|执行公锁|`af232db16ae635cfe270d7b083294cfdf35b71d7fa86f61fd1df6642242f9c04`；11个代码/测试/协议身份仍全部匹配|
|本地完整预测屏障|`abbfd84d617922cd946577025546be5a61502d221b6b1cfe8294f3e79f62576a`；恰10unit，全部receipt SHA及prediction-pack SHA逐项匹配|
|私有锁、前缀包、scaler|与公锁登记原字节SHA全部匹配；未解码scaler数值|
|10份ARTIFACTS|逐一与目录实际文件集合完全一致，1368文件、188507216字节opaque hash全部通过；10份manifest自身另与公开receipt SHA关联|
|持久化模型状态|650份：4局部臂×161及6共享模型；包括HOLD非参数上下文，不全称650次拟合|
|神经训练恢复包|两份`training_checkpoint.pt`及两份最终MODEL文件均存在并hash绑定；未反序列化检查selected/last内部内容，其保存路径/结构由已锁代码保证|
|失败/重试|10个独占CLAIM均attempt1、公开COMPLETE、PROGRESS完整；工件集合无FAILURE；未见额外/重试单元|

完整私有核验表SHA256为`4201683dd01c4d4ed8839bf67edf5a5aaa61579eaf017cf5d2917b8cd4ed1ccf`，包含逐unit manifest和工件SHA、消费/访问统计及11项全部为真的检查；不公开其模型路径/个体链接或数据内容。此原字节核验不等于跨平台重新运行，Git换行规范化后的blob身份应由发布检查另核。

## 已核实际消耗

|臂|实际完成参数估计/拟合|其它已保存执行证据|
|---|---:|---|
|HOLD|0|161上下文|
|LINEAR|161|161启动/完成；0optimizer更新|
|SQRT|161|161启动/完成；0optimizer更新|
|POWER|161|161均converged；0到预算有限结果；DE评价合计68940、迭代合计4435；每case≤200迭代/3015评价，无重启|
|POOLED_TREND|1|source train监督；0optimizer更新|
|BLOCK_GP|1|24 NLL尝试/24完成、17迭代、900 Cholesky、36 posterior块；converged，未耗尽预算；未重复拟合mean|
|ET42 / ET3407|各1|各300树，0optimizer更新|
|MLP42|1|81epoch、1701更新、选中71epoch；81次source-val选模评价|
|MLP3407|1|88epoch、1848更新、选中78epoch；88次source-val选模评价|

合计**483局部参数估计＋6共享拟合＝489，attempt=completed=489**；不是489个神经训练。只有两NN、两ET；两NN实际169epoch、3549更新，低于合计4200更新上限。POOLED/GP/ET的数值拟合不伪装成optimizer更新。另有prepare时一次120-train-prefix scaler与HOLD上下文；本审计只核该已存scaler身份，没有新增scaler估计。调试/人工optimizer0来自已冻结验收记录，不与正式3549混计。

四局部臂每份CONSUMPTION均161项；局部161次启动=完成。各共享fit_attempts=fits_completed=1，消费JSON与公开回执一致。MLP每epoch21batch更新、supervised_rows5165，选择epoch不超实际终止epoch；选模best是否为全部历史的严格最小值未另解码HISTORY数值复算。POWER不存在单独HISTORY文件，收敛/评价证据来自161项CONSUMPTION；不臆称核过不存在的文件。

## 恢复与访问边界

- 全10个RESTORATION与公开回执一致，status PASS、max-absolute-difference均为0；MLP容差1e-5，其余1e-10。原网格各为161前缀×7306日格，包含120 train和41 val；此处网格维度来自回执和锁，未重新解码数组核维度/锚点。
- wrapper层实际记录1300次prediction API：局部4×322＋共享6×2；其中650原状态及650持久化恢复状态。**不是本审计新增650次重放，不是总NN forward数**，也不计GP递归mean路径或神经选模内部预测。保存状态用同模型实现重放，不是第二套算法。
- 单元ACCESS共720次train TARGETS文件解码（6共享臂各120，含无future前缀的空监督材料）；仅两个MLP各41次val TARGETS，共82。局部臂0目标解码，其他共享臂0 val目标解码；无test/pending或非INPUT/TARGETS访问记录。单元INPUT解码0是因为复用prepare前缀包，**不是整个阶段未读INPUT**；prepare时已按合同读取161前缀。
- 来源registry全部test/pending角色对应的产品payload目录仍不存在；sealed46/pending27资格仍unknown，不能将其公开占位0称为失格。没有按未来支持删去1个train及2个val无future的有效前缀。
- MLP屏障前已使用val标签选模，不能称label-blind或独立测试。当前屏障各回执最终比较评分计数0是**训练回执的冻结事实**，不是断言此后root未运行评分。

## 公开边界和最终待验清单

目前执行锁、10匿名进度回执及屏障只含预定模型/种子、聚合成本、环境版本和hash；未见私人绝对路径、凭证、真实cell ID、逐电池容量/日期、预测数组或learned参数/权重。Gxxx为同源匿名条件，没有公开原ID链接。协议的`Test_id`是禁止输入的字段名，不是身份值。早期interface静态review保留旧wrapper快照；最终以11项执行锁身份为准。

|最终评分/发布项|已核事实与边界|
|---|---|
|预测屏障发布|保存的publication回执为PCSA固定分支`c0b80a1fd90301ab7dbb17cfc74f0f041030a3f2`、当时remote head同SHA；12文件（公锁+屏障+10receipt）登记原字节SHA与当前本地一致；本审计不新增网络/Git验证|
|一次最终评分|SCORING_CLAIM status ONCE_NO_RETRY；无FAILURE；私有DONE与公开SCORING_DONE逐字段相同并绑定private DONE SHA|
|评分工件|DONE登记5私有输出及3公开输出全部opaque SHA吻合；私有逐电池误差、保存数组仅hash，未解码重算|
|评分新增消耗|fit_calls=optimizer_updates=prediction_calls=sealed_test_accesses=automatic_retries=0；RESULTS new_model_forward_calls=0。最终评分读取120 train/41 val TARGETS各一次是合法描述评分，不改写屏障前MLP选模曝光|
|结果状态|RESULTS及DONE均`COMPLETE_FIXED_BASELINES_SOURCE_AND_DEVELOPMENT_RISKS_STOP`；scorer/test SHA均由原执行锁绑定；十个unit consumption仍对应原账本|
|原支持保留|公开12模型条目（10原执行结果+ET/MLP两seed风险均值）全部train120注册/119支持/5165点/36支持条件，val41注册/39支持/1809点/35支持条件；两侧各37有前缀条件，空标签条件/3无future前缀未删|
|独立公式复算记录|501302项比较、0失败，cell183697/public risk308503/public pair9102；最大绝对差1.0913936421275139e-11，atol1e-10/rtol1e-9；保存数组/元数据SHA与DONE一致。本审计只核该已有复算记录和绑定，**未再次运行复算**|
|两实现与标签边界|生产指标与独立math.fsum公式已在执行前审查，记录涵盖cell/seed/条件/配对及full-bias窗口cross；保存pack是误差源，不是独立生成的原容量标签，也不是新的模型实现/forward|
|公开隐私|当前23个JSON/Markdown经字段/路径/凭证模式及文档阅读未见私人绝对路径、真实cell ID、个体容量标签、预测数组、参数/权重；只有聚合条件/类型风险、计数、允许环境信息和hash|
|最终发布|上述12文件屏障发布证据已登记；本轮RESULTS/RECOMPUTATION/SCORING_DONE及最终报告的最后提交/远端SHA仍由root随后完成，本报告不提前认证|

本次最终metadata/hash/隐私核验15项均通过，私有核验表SHA256为`dcc5480867ef48ee46185fae83e44334b45af640ec8a6f67db2e2dbb0e18b4c9`。其首次仅元数据审计helper因局部正则变量重名发生AttributeError，未修改任何冻结工件；修复helper后完成第二次元数据检查，未新增数据数组解码、fit或forward。该审计工程错误不混为正式模型失败或重试。

公开评分文件原字节身份：

- `RESULTS.json`：`49406cdc9fab0910af129c88f94f3f7cb3be75cffd2c1421b2948710784a4515`。
- `RECOMPUTATION.json`：`2acd0693890733ce6680b74877b29cfb40ca93c9f14efe27a6cf9c366e0a8b2d`。
- `RESULTS_REPORT.md`：`977253b59627b1cdd6af5da1e60cbd4e042bdd35ab705f5d1241890e3e3eb2d5`。
- `SCORING_DONE.json`：`4ffba20d8bec9109882cb7ac07c5667bbd8f6c832f66f67ff0ede2f2e2b555ee`。

优势是固定全清单与落盘工件使函数、群体趋势及共享预测器可追溯；限制是小样本、同名义条件、val开发曝光、四记录跨度不等、离散非均匀诊断点及离线提供产品假设。target是第三次C/5提供放电容量比例，不是独立认证的内禀SOH或在线完成时刻；无未见条件泛化、电化学因果、新颖模型或未评分20年尾部有效性结论。对本报告所核哈希、执行账本与已有复算记录的证据置信度高；本审计不重做性能数值分析，也不把基线完成升级为机制/创新结论。
