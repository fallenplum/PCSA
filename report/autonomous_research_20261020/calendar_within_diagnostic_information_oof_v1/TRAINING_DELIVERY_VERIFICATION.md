# P0全部30单元：训练交付独立审计

**PASS，仅限P0训练单元与不可变来源工件。** 53项检查族全部通过；30单元完成、正式失败0、P0未启动0，10个条件P1单元在本次核验时没有CLAIM/receipt。本报告不核P0最终评分或P1 gate，不把并发新增的barrier/scoring文件误作训练目录的异常，也不预支任何信息增量结论。

公锁`05535ae819451b6230aea3d4617bf06566509e302cad04d5284d61ddc63c60be`、14份代码/测试/协议、先前prepare39项证明、FOLDS/五scaler/前缀NPZ原字节身份不变。root报告30回执已推送至`cb92153cba77814d46c3812a82a156e940b99a14`；本审计0网络/Git查询，不另造远端确认。正式phase发布/评分仍按runner另行验收。

## 实际预算与保存工件

- 30份CLAIM均正式attempt1；全部公开COMPLETE，CONSUMPTION `fit_attempts=fits_completed=1`，PROGRESS启动1次且complete，工件无FAILURE。合计**30次共享拟合**，不是推测自PID或网络日志。
- 5 POOLED、5 GP、10 Ridge、10 MLP。10个NN各100epoch，共1000epoch、**16400次optimizer更新**；没有held/val选模或早停。其它20拟合optimizer更新0。Ridge各仅一次闭式solve；没有额外搜索/seed/refit。
- 30份ARTIFACTS与实际单元目录文件集合及字节SHA完全一致：**280工件、70800877字节**；含30最终模型状态、30完整held网格包、30 HISTORY/访问/恢复/消费账本及10个周期训练checkpoint。模型、optimizer/RNG及grid只作opaque hash，不反序列化验证内部张量内容。
- 各unit wrapper记录原状态预测1次及保存恢复预测1次，共60 API调用、30次已登记保存状态恢复。RESTORATION与receipt一致，最大差全0，固定容差NN1e-5、其它1e-10；**本审计新增模型重放0**，不把wrapper API数称为总NN forward数。

|fold|完整非held训练前缀|held前缀|训练监督点数（既存元数据）|MLP H / HR 更新数|
|---|---:|---:|---:|---:|
|0|97|23|4045|1600 / 1600|
|1|97|23|4251|1700 / 1700|
|2|95|25|4302|1700 / 1700|
|3|96|24|4039|1600 / 1600|
|4|95|25|4023|1600 / 1600|

各NN更新数等于100×ceil(本fold监督点数/256)，H/HR使用同一支持、分母和完整训练补集；原1个无future前缀仍存在于相应统计/预测队列，不因缺标签删去。

## 初始化、顺序与访问边界

模型manifest的kind/arm/fold/seed、状态文件SHA、scaler原字节SHA、消费和config初始化签名均与公锁/receipt一致；training UID顺序哈希为静态非held补集。五组H/HR实际记录的初值hash、init/shuffle seeds、维数/参数数一致，**完整100个epoch shuffle_order_sha256逐项相同**。逐epoch完成更新/epoch编号/0validation记录匹配。未重新构造初值模型或从原训练数据重放permutation，因此不把元数据核对称为参数或顺序的第二套独立数值实现。

30份访问账本合计3600 INPUT、3600仅responses对象、2880 TARGETS文件调用。每单元均是120原source前缀准备读取＋恰好该fold非held TARGETS补集，目标次序和UID集合准确，训练held目标/val/test/pending目标记录0。不同fold之间一个cell可为其它fold训练监督，这是OOF设计本身；**不能把它说成整个研究从未见过该source标签**。本审计没有解码任何TARGETS/容量/响应值。

scaler文件原字节SHA与manifest登记一致；config另用canonical JSON的语义scaler SHA，六个同fold模型均相同。二者序列化口径不同，不误比为同一raw SHA。本审计不解码其均值/std，也不重新估计统计量。

## GP复用及有限优化

五GP各只记一次本身拟合，manifest `mean_fits_reused=1`，对应同fold已完成POOLED；冻结pipeline核同fold/训练顺序/scaler后复用保存mean，没有在GP内调用新POOLED拟合。后验块总176，NLL实际评价总117、迭代总80、Cholesky总4288，分别满足固定上限与块计数关系；五fold均converged，无到预算有限结果标记。HISTORY仅读取evaluation索引，**跳过NLL值和log_parameters**；没有读取嵌套joblib mean状态，复用结论限于冻结路径与保存元数据证据，不宣称独立重建其参数。

## 不可变来源及传输记录

新字段资格245件、旧提供产品744件及186ledger、旧强基线1368件工件opaque SHA全部不变。原source公锁/结果/私有proof固定身份保持，旧基线receipt仍被原预测屏障SHA绑定，再据receipt绑定其manifest；没有用当前自洽hash冒充原身份。此前39项prepare证明原字节和私有核验表仍相同。

结构化transport账本共15条：7条before-CLAIM发布预检、5条push、3条ls-remote；7条明确记录formal_claim_exists=false，另8条没有该字段，不能擅自补成无CLAIM。账本记录model_fit_retries合计0；存在`.attemptN`进程日志不等于正式fit retry，正式次数来自30份唯一CLAIM及消费。此15条**不是全部HTTP请求/全部早期网络错误的完整普查**；本审计未重跑传输，也未据status就断言模型完成。root先前保留的独立早期失败记录与本账本可能重叠，本报告不重复相加制造总失败数。

公开核验JSON SHA256 `4981ad6a2364c7f4bd01b071e3fe5b9ea84720ef69bd9291eb2d0e6e895165aa`；完整私有审计表SHA256 `bb21d0a8b765a1e0630876f53956ff85b742c3fbcfe3eff988884ea88061553a`。公开仅匿名unit/fold计数、消费、GP优化计量及SHA，无真实cell ID、容量/响应/目标值、逐电池预测、参数/权重或私人绝对路径。HISTORY只选择epoch/update/shuffle/validation/evaluation-index元数据；loss、GP超参和model states不解码。

本审计fit、forward、模型恢复、optimizer更新、目标/grid/prefix/response数值解析、网络及Git均0。优势是实际一次拟合与完整落盘工件可追溯；限制是opaque身份不替代模型再次加载、保存数组独立评分或物理接口认证。训练交付证据置信度高；P0信息gate、后继P1及任何模型/机制价值须按正式评分结果另论。
