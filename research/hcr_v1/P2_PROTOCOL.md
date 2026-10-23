# HCR v1：P2正式执行与统计锁

本文件在任何P2正式训练前冻结，解释用户v1方案中执行所需的数值和统计细节。研究层级为 **L-retrospective**；既有Tongji上游未来依赖可达反例和历史开发暴露不因共享输入、固定划分或新分支而消失。不得称严格原始前100圈无泄漏预测，不宣称识别了电化学状态。

## 授权范围与数据

仅CPTransformer历史编码器，两套原划分HUST、Stanford_2；仅各自source-train与source-validation，优化种子42、2024，五臂A00/A10/A01/A11/A_native_anchor，共20次。完整矩阵按fold、seed、arm固定排列，四个核心臂同参数及同seed初值。独立CPU采样生成器保证共同epoch数据顺序。每个单元独立从头训练，不使用44次P1调试权重。

保留旧L corpus和实际split成员。训练/验证均K=1..100，输出5000原坐标；只有合法VIQ、SOH、观测mask、K进入forward。Y、未来mask、record_end、域身份只进入损失/计分/合法角色检查。当前任务outer数值不解码；压缩容器为定位source行可能遍历其他字节，这不等于零outer字节接触。另一个fold可依法把前一fold的outer域作为自身source，这不等于评估前一任务outer。

全source读取前锁定原corpus、split、P0/P1验收、实际读取程序与资格验证源文件哈希。读取后保存私有source缓存、角色、fingerprint、finalization_folds.json，并验证所有source的既有encoded SOH前100项与目标前100项逐值相同、完整输入mask和连续有效目标支持；不重新清洗、改标签、排除不利域或修正不一致。任何失败立即停止。

## 固定训练合同

原正式CPTransformer有效结构是6个intra-cycle MLP块和1层history attention，d128、FF256、heads4、dropout .2。全部使用相同SOH融合；桥接保留原flatten head，不能将其与query路径差异归为单因素反馈效应。

AdamW，LR=5e-5、WD=.01，上限250epoch、patience50，原全K有效点pooled native MAPE选择checkpoint，等分数亦保存；epoch>1后累计未改善次数。核实旧执行代码没有实际调用配置中可选梯度裁剪，本轮同样不裁剪。microbatch256、effective batch512、query chunk1000、activation checkpointing、FP16 autocast；参数、q、anchor、q差、G末层与累加保持FP32。全effective batch损失支持作分母，梯度累计不再除累计次数，尾批保留。所有臂相同设置，无自动降配、重启或追加拟合。

核心层数3，signed delta与用户公式一致；中间监督只含q1/q2，权重.1。多尺度s=1/10/50/100/500，只计连续有效未来闭区间[t,t+s]，不跨洞；Huber(delta=.1)，非SmoothL1；活跃尺度等权，无pair时0。有delta臂lambda=.1；桥接只有原point MSE。位置是存储记录位置，不解释为已核实物理循环或时间导数。

初始化CPU state_dict哈希使用train.state_fingerprint固定配方，核心四臂相同；桥接共同history哈希相同，头和有效计算不同。核心914435参数，桥接64650504参数。报告实际step/epoch/walltime/VRAM；analytic matrix MAC仅为显式线性/attention矩阵下界，不含checkpoint重算、归一化、激活、softmax、损失和优化器，不能称实际等算力。

记录实际optimizer.step完成调用数、尝试数及AMP跳步，不把一次GradScaler.step调用直接等同真实更新。每epoch首effective batch只读观察state projection梯度，scaled梯度除当前GradScaler尺度，不改梯度。NaN/Inf实现失败即停止；保留失败/跳步并在最终稳定性闸门中披露。

## 选择、导出、运行顺序

每单元完整保存selected model/Adam/scaler/Python NumPy CPU CUDA和采样RNG、epoch历史、完整source-validation全K数组。用selected checkpoint独立forward复算与选择值一致，再保存原生SOH预测/目标/mask、battery/domain身份、K和absolute_index。每个worker由父进程观察真实returncode，DONE和checkpoint哈希不能替代进程成功证据。选中checkpoint由父进程保留并验证opaque哈希，不上传。

每单元成功后推送匿名运行记录与全K选模汇总，实际remote SHA核实后才进入下一单元。推送失败立即停止并保留本地结果；不换仓库/路径规避。全部20成功且分别推送后，先发布完成屏障，再统一K100计分。训练中不根据K100结果修改剩余模型。失败不自动重启；任何预算外修复/重跑需要单独说明，不能暗中超20次。

## 主指标与推进门槛

同电池同seed同有效点配对。K100每电池未来有效点计算MAPE百分数、native MAE/RMSE；MAPE仅truth>.01。主表先在同电池同seed内对其出现的fold等权，再跨seed等权、域内等电池、最后等source域，避免重叠fold把同一电池额外当独立个体。另完整报告四个fold×seed任务，各自域内等电池再等域；闸门按这四任务相对改善的均值判定，不用均值之比替换。

H1=A10/A00，H2=A11/A10：四任务相对改善均值>=.02、至少3/4改善、每seed跨fold平均>0、每fold跨seed平均>=-.05；近端tau1..100的四任务macro native MAE均值恶化不得同时超过5% baseline和.002。逐任务近端亦报告。无NaN、错误mask或不稳定预测。其他三个比较完整保留，不能以组合结果替代独立模块验证。

预声明“接近门槛”为相对均值[.015,.02)，仅H1/H2在其余数量/seed/fold/近端/稳定性闸门均满足时标为INCONCLUSIVE；不改变PASS仍需>=.02。两个seed均值严格异号也为INCONCLUSIVE；0不是异号，也不满足seed改善。此带宽是结果出现前的工程判定约定，不是显著性或事后阈值调节。

若A00与A11各自四任务MAPE均值都比桥接恶化>5%，整体架构告警优先，停止扩张并保留可能通过的局部组件证据。通过/不通过/接近门槛均按冻结analysis.py全规则输出；不自动新增seed或搜索。

## 固定诊断与不确定性

在20次训练全部完成后统一评分：full未来，以及tau1..100、101..500、501..1000、1001..2500、2501..4999；K100数组最大tau4900，末窗口按实际支持，不虚构4999支持。报告每窗口支持电池/点数、MAPE/MAE/RMSE、bias=mean(pred-truth)、centered RMSE=sqrt(mean((error-bias)^2))。centered仅事后诊断，不将真值bias校准用作部署预测。

各s报告signed增量误差、MAE/RMSE/支持。回升定义事前固定为连续未来支持区间truth[t+s]-truth[t]>0，不平滑或根据结果设阈值，不用将其解释为可逆机制证据。逐层q以同一支持计分；G原样分布、同层固定h/a/context仅将q加.002*b的hidden RMS差作为数值反馈敏感性，静态应0，动态功能敏感不能替代重新训练消融。

固定选中模型仅扰动输入native SOH100的-.002/+.002；VIQ、其他SOH、K和mask不变，不拟合阈值、不加入主指标。capture按主导出相同的全K样本队列和microbatch形状重放，只保留K100行；两次noise也保持相同队列形状，仅扰动K100行，以避免FP16矩阵算法因batch形状变化而混入敏感性。它额外使用最多三遍全K validation forward、零更新，仍只保存私有K100干预数组，后续统一评分。capture原预测与主导出的K100参考差容差预先固定native1e-6；不得替换主导出以消除差异。G由实际next_hidden与同权重FP32末层重算，并明确标记replay；实际q和delta用hook捕获。反馈反事实的baseline/shift使用相同K100切片形状分别重算hidden，相对同形状baseline比较，避免把批形状舍入误差当反馈敏感性。桥接没有内部q层，不伪造层指标。

bootstrap固定seed20261023、2000次、按域分层抽唯一物理电池cluster，携带该电池全部fold和两个seed配对记录，域等权；95%百分位CI为描述，不用于改变工程闸门。seed不作独立电池、时间点不作独立样本；重复使用的source-val和重叠fold不构成独立外推证明。给每seed/域、逐电池配对改善、seed方差、最差域、leave-one-domain-out影响。

## 交付与停止

私有保存完整数组/权重/身份/训练历史/哈希和独立复算，公开仅代码、配置、匿名执行记录、聚合结果与中文RESULT/FAILURES。本轮完成即STOP，无论通过与否不启动P3、CPMLP、Mamba、outer或参考一致性训练。最高层研究目标是可归因机制证据，不承诺论文接收或预设HCR有效。
