# Native曲线正式source worker：实现与验收边界

2026-10-23。**已完成单fit worker、独立source/held制品重放、外部exit/出版守卫及96单元屏障代码。最终18项人工测试通过、进程exit0；新增实际optimizer.step为0，真实数组/权重读取为0，正式fit为0。** 本报告不替代根代理后继综合测试、正式执行锁、原输入/8步资格或真实执行回执。

## 精确新增文件与本次实际执行

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/run_native_curve_probe_formal.py`|`b3cd8351dfcdb450595f4673fbc9b64cc1fc097714fa5bda12f51aee0ab361d0`|
|`tests/test_native_curve_probe_formal_runner.py`|`bcf00fcb8ebebbe626699c743db5a23ea214d579f725eef9d1d97da95a9495bb`|

首次16项人工测试通过、6.46秒，实际进程exit0。随后针对静态发现补齐checkpoint的冻结source/H/contract绑定、AdamW step cursor和嵌套replay布尔检查，再新增两个人工磁盘state测试；最终18项通过、6.47秒，已实际轮询确认exit0。两轮分别使用全新workspace短测试目录，没有覆盖旧资格路径或重跑已消耗的8步。源码AST解析通过。两轮合计34个测试实例执行，不是34项不同测试或34次训练。

测试包括严格降/平局保留最早、patience10、非法selection值、共同seed shuffle、完整CPU RNG的对象恢复、标签容器预测拒绝、四字段白名单、source角色/成员/shape/anchor/有效NaN守卫、未满96屏障拒绝、无自动重试及外部exit/pub文件不能由worker产生。

其中一个完整编排测试**明确mock了train_batch和磁盘重放**，11个人工epoch只验证callback计数、earliest selection和patience，不调用优化器step；伪计数不能成为任何学习证据。另两项磁盘测试实际保存/载入人工模型初始state，AdamW moments/step由测试手工填充，decoder/score为stub，仅核自己的磁盘/绑定/replay逻辑；不冒充真实更新后的优化器资格或原插值评分公式复现。没有真实checkpoint读取。既有19项训练纯函数及先前8次真实合成step资格未在此重跑或增加额度。

## 执行入口与单次fit

CLI固定为`train --unit-id <registered_uid> --lock-sha256 <expected_sha>`；屏障为`barrier --phase P0|P1 --lock-sha256 <expected_sha>`，另有只读metadata snapshot。import不训练；没有held标签reader、held scorer、Git、自动fit retry/resume、driver或外部exit/pub writer。

worker经新common校验当前已发布lock与phase资格，source fit/selection只经新合法loader读取，selected H只经绑定的builder加载。已有私有run目录或公source receipt即拒绝，不将已存在checkpoint视为完成或借其续训。新run采用排他目录和CLAIM；失败保留部分权重、optimizer/RNG/cursor、历史与错误，绝不删claim、重置seed、重放更新或跳过失败单元。

三臂沿原Native模型和已资格training helper，49,056新增参数唯一AdamW，base93,355参数不入optimizer。CPU FP32、线程1、batch32、原128-query encoded masked MSE、clip1、max40、patience10。模型初始化及独立shuffle generator按登记seed，三臂相同epoch有相同randperm。source query label只取原固定indices，不把评分的真实容量>0.01门额外加进训练。

step前持久化attempt，返回后持久化returned calls；空支持不step且单列计数。attempt预写不等于已经完成更新，更新中异常可能留下部分状态，必须保留两种计数并停止。有效loss/gradient/权重/AdamW非有限由既有helper及source预测fail closed。整epoch无监督停止，不补分母或删样本。

source选模仅fused全程真实C容量比例的原等域等电池MAE，严格下降才更新，平局保留更早epoch，连续10个未改善epoch停止或40封顶。旧H预训练加新头训练不与H单独训练等总预算；实际早停更新数不同不称三臂同step数。

## 冻结H、梯度和保存

每次训练/预测由原helper核base frozen/eval/no gradient；每epoch及恢复核base完整state SHA与对应旧selected H一致。没有宣称每个中间算子之后都另做完整权重哈希。新增参数逐batch记录真实数据梯度连接、非零计数与norm，零头首步上游零梯度、Z数值通道不活跃允许；不要求全部scalar均非零，也不把weight decay的参数变化算数据梯度。实际数据上某模块未获非零梯度会如实记账，不能因单个scalar零值无限追加训练。

本地保存selected/last完整checkpoint，含model、新optimizer、Python/NumPy/CPU Torch及独立shuffle RNG、完整epoch/batch cursor、source/input/H身份、初始化、训练历史/order/梯度支持和实际step计数；selected/last的source查询、dense、标签与原mask/评分mask单独私有保存。每epoch更新last，严格改善才更新selected；最终交付的两个文件分别从磁盘恢复并逐值复算，不将文件存在当验收。

source重放先核自己的文件hash、unit/lock/schema、原input/source/H/contract绑定、完整epoch cursor、model/base SHA、AdamW moments/step与实际更新cursor。恢复optimizer与CPU RNG到对象后不新增优化step。selected/last的source queries、dense、原target/mask、评分mask、ID/domain顺序、anchor/grid和汇总均检查一致。这里是同一已锁推理实现的独立磁盘恢复，不是第二种模型算法实现，也不是正式数据迭代器中途恢复/next-update证明。失败cursor仅用于保留现场，不自动批准恢复。

selected另生成target-free held预测，再从交付selected文件建立fresh model复算，比较query/dense及保存包逐值一致。本阶段每fit预期两次source完整model/optimizer恢复及一次fresh held model恢复，共3次自己新checkpoint反序列化；这与初始旧H checkpoint载入不同，不能合称3次完整optimizer恢复。实际次数须由正式ledger给出。

## 输出合同、外部退出与出版

held pack键恰为`queries/base_queries/residual_queries/prediction/base_prediction/ids/domains/anchor_encoded/soh_encoded/query_positions`。前三项128节点，dense5000；没有target、mask、未来长度或风险。保存ID仅为本地配对管理，不进forward。模型预测始终显式四字段`S/RAW/point_valid/z100`，目标和评分mask不能随完整role pack进入predictor。

完整weights、逐电池预测/标签/mask、训练历史与错误仅私有。本地`DONE.json`和公`source_receipt.json`/`execution_receipt.json`代表逻辑source完成，不声称进程已退出或已推送。公receipt只含登记unit、计数、hash、安全summary与必要模型统计，不包含ID明细、数组值、权重、scaler数值、凭证或私人绝对路径。通用SafeIO收据中的I/O重试计数不替代实际fit/optimizer ledger，也不授权模型更新重放。

默认`checked_receipt`要求根代理外部观察真实process exit0后另写`PROCESS_EXIT_RECEIPT.json`，并由父driver精确推送三个公开receipt、核远端SHA后私有写`UNIT_PUBLICATION.json`。worker不会生成这两份证明。只有worker内部最后一次逻辑自检显式关闭这两个尚不可能满足的外部要求；屏障始终要求二者。根代理另写的driver已只读核对其接口、固定Git白名单和先exit后pub再下单元的流程，未由本审阅者运行其真实subprocess/Git。

## 阶段完成屏障与当前未实测项

P0/P1各自只取登记96个唯一unit；每个均须logical complete、实际exit0、远端pub proof和全部私有工件hash/replay一致，才生成本phase`SOURCE_COMPLETION.json`。屏障前不解码任何本阶段held目标。每unit重新从history核严格最早selection、patience、由seed重建的orderhash、逐batch监督支持和step总数；32个Z/C/F triplet再核共同完整初始化/new branch/base SHA及共同epoch顺序/监督一致。短早停之后不存在的epoch不伪造。

屏障包含96新fit、实际epoch/step汇总及每unit source/execution/真实exit/出版/selected/last/heldpack hash；它还需根代理实际发布后才可由独立finalizer打开held评分。P1资格由common的事前P0全门及出版链控制，worker不自行解读局部风险或追加seed。metadata snapshot明确不是屏障，有receipt文件不等于实际退出或远端完成。

当前没有正式source fit，故真实训练吞吐/峰值内存、real source loss/选择、真实磁盘replay、完整96 triplet屏障及root driver actual subprocess/pub均**尚未由本阶段实测**。真实输入和8步资格已有独立冻结链，由common核验，本审阅者没有重跑它们。后继仅允许根代理做新源码综合验收并冻结后按原96清单执行，不隐含救援预算。

优势是source执行、选模、恢复与出版/退出证据分开，能保留失败而不把checkpoint或伪计数当效果。风险是完整RAW计算开销、source开发曝光、独立早停与活跃容量差异、标签代理及未知未来操作仍在。对已覆盖人工逻辑的置信度高；对真实执行一致性需实际回执，对增益/机制/论文价值目前没有新增结果。
