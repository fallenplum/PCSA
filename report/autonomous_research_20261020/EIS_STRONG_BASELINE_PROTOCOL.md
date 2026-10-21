# EIS条件信息与强直接基线资格：108次拟合锁前协议

2026-10-21；初稿在全source产品数值读取及任何真实拟合/OOF评分之前登记。本轮不提出新架构，检验当前EIS在完整固定容量前缀、过去操作及同样的实测未来电流代理条件之外是否有可保留预测增量。

锁前数据合同修订：原`EIS_SOURCE_PRODUCT_PROTOCOL.md`的strict-clock V1真实构建STOP，正式拟合仍0。仅在另立`EIS_SOURCE_PRODUCT_CLOCK_TIE_PROTOCOL.md`的V2实际通过后训练；V2允许无时间积分GCPL摘要的非递减时间，保留所有原行、仍拒绝回退，不填两份空文件，不降低all24/48或改输入/目标/拆分/预算/选模/门槛。此修订在看过V1数据之后，不能宣称原V1通过或没有数据适应性；V2仍不合格即不启动，不删电池、改时距或继续放宽合同。

## 输入、目标及强控制

H：Q0..20及mask、普通前20槽位的[c1,c2,d]及mask、仅到本query的未来操作、固定query偏移和共同锚定。HEIS：在完全相同输入上增加cycle21充电前57点原测量Re/-Im。不加入未来Q/EIS、实际时长、寿命/有效长度、cell/channel/数据集身份。全部24块电池保留；当前EIS资格失败则停止整体训练资格，不按臂删例。每query的预测可构造性仅取决于规定action前缀，标签是否存在仅决定监督/评分。

固定683维：21容量+21mask；60过去操作+60mask；8容量历史摘要；288未来操作槽+96由h唯一决定的active槽；12个由≤h操作得出的摘要；3个h坐标；114 EIS槽。8历史摘要为anchor、首有效普通容量、均值、总体标准差、对原cycle索引OLS斜率×20、范围、anchor减首值、普通槽有效比例。12操作摘要为目标周期三项、≤h三项均值/总体标准差、末减首。h坐标为h/96、其平方、log(1+h)/log97；不是实际寿命归一化。所有定义固定，不能按结果变窗/频段。

容量及电流先除以固定名义35作数值单位；容量每槽mean/std、过去操作每通道mean/std、历史摘要mean/std、当前EIS每坐标mean/std均只用当前fit cell的合法前缀/当前测量。缺位置归一化后置0并附过去mask；零方差/空坐标scale=1。未来操作只复用fit-prefix同通道尺度，>h槽归一化后置0；其active mask只编码h，不编码缺件/未来长度。H的114诊断槽在变换后全零；HEIS实测值标准化。两臂网络总宽度相同，不称有效容量严格相同。

标签为(Qfuture−本电池≤20最后有效Q)/35，输出仅加一次该anchor。无硬单调、目标裁剪或额外校准。零容量保留主MAE，MAPE只在真实Q>0支持另计。附加零人口拟合参考：anchor持久预测；固定普通前20槽的OLS斜率外推，从最后有效anchor的真实程序cycle坐标起算（不偷设为20），不裁负预测。二者无超参搜索/训练，不能代替H强共享预测器。

## 源内拆分与108账本

只在24个variable源电池内做开发OOF。按私有固定名册、channel排序及numpy default_rng(2024)将每channel三块随机分至三个fold；每fold整块8留出/16fit。该16内其余两个fold分别作为8fit/8validation的两次内层比较。无query/cell跨fit/val，无留出标签早停，未见channel/协议或最终outer泛化不在本轮结论内。

|模型|固定训练与选择|拟合数|
|---|---|---:|
|Ridge|alpha .1/10/1000；fit_intercept=True，solver=cholesky；内层macro MAE最小，tie取先列alpha|42|
|ExtraTrees|300 trees，max_features=1.0浮点，criterion=squared_error，bootstrap=False，max_depth=None，min_samples_split=2，min_samples_leaf 1/3；seed2024，n_jobs=1；内层macro MAE最小，tie先列leaf|30|
|MLP|683→128→64→1、GELU、无dropout、末层weight/bias零；AdamW lr=.001、weight_decay=.0001，batch256、MSE，最多100epoch、patience10；seed42/3407|36|
|合计|84 inner + 24 final|**108**|

内层指标为每cell各自支持上的MAE先平均、再cell等权（与mAh风险只差固定35）。Ridge/ET的row权重N/(C*n_cell)；MLP uniform shuffled row minibatch以同样全局row权重乘MSE再batch mean，不能按batch自身权重和归一。MLP每seed两内层各选macro MAE严格下降的最早epoch；最终refit epoch=ceil(median(e1,e2))，不看OOF标签；同seed两臂相同结构/初始化，所有其他输入和行顺序可比。无自动重启、救援、追加seed或新family。

只各family一次人工tiny fit验证持久化；MLP最多3个优化更新，与正式108分账。其余测试仅纯函数/人工边界，不调用fit。人工模型不用于正式。准备锁后固定产品/划分/输入/scaler/参数/初始化hash、108任务清单、环境及调试消耗。执行单位为24个family×信息臂×fold×必要seed的最终模型单元，每单元包括预定inner拟合与一次final refit；全部108个fit分别保存checkpoint/scaler/历史/任务身份/完成标志，每个最终模型单元完成即发布安全计数/hash回执。源验证指标只能用于既定内层选择。**完成全部108拟合与24个final选择后才统一生成留出OOF预测和评分**，不边看OOF调整剩余任务。fit/val使用监督行；留出推理另用不访问targets/target_mask的prediction_rows，所有输入可构造query均保存预测。

## 指标、预注册主比较及停止门

主风险：每cell在h1..96共同支持的平均MAE(mAh)，24 cell等权。报告RMSE、正目标MAPE及分母、各fold/channel、MLP各种子、逐h支持、近1..32/中33..64/远65..96、逐cell改善比例和水平/去均值残余MSE。MSE分解只能作代数描述，不能把MAE/MAPE改写成可加机制或物理因果。MLP两seed先在同cell内平均**风险**，不先平均预测当新ensemble，不将seed当独立cell。

若某个固定窗有电池完全无支持，24块名册仍保留，该窗主配对CI/晋级项记INCONCLUSIVE，不换队列或改窗；某个h无支持时风险记null而非NaN或0。OOF前须逐一核24公共单元回执到私有DONE绑定，以及108个fit的scaler/checkpoint/metadata hash，无效即停止，不先生成留出预测。产品可在内存中含留出标签；这里保证函数选择/归一化/训练输入边界，不声称物理磁盘隔离或抹去历史开发暴露。

唯一晋级主pair事先固定为**ET_HEIS vs ET_H**，不事后选获胜family。所有Ridge/MLP结果完整报告，但不会用它们替换失败主pair。配对bootstrap取8个channel为cluster、每次有放回抽8组保留各组三cell及seed配对，20,000次、seed2024、百分位95%CI；只是有限8组开发不确定性，不是独立外部确认。

仅以下合取门全部通过，才可把EIS条件信息列为后续结构研究资格：

1. ET主pair在full1..96和far65..96的配对MAE减小量，cluster CI下界均>0。
2. 远期至少13/24 cell严格改善；ET_HEIS的full/far点风险均优于各H强family（MLP按两seed cell风险均值），不是仅胜某弱控制。
3. 远期按目标放电|I|/35三预定层`<2`、`[2,3)`、`>=3`，各层至少8cell/4channel有支持，且ET主pair各层MAE增量点值均不为负；不足则INCONCLUSIVE，不借机换层或放宽窗口。

不人为要求任意2%/5%门槛，也不把统计通过当可发表机制。未全部通过则记录具体FAIL/INCONCLUSIVE并停止本矩阵复杂化，不自动改筛选/网络/损失/数据或接触sealed。通过也只支持该离线actual-proxy合同的有限条件预测价值；EIS/历史/未来操作多步组合已有Jones2022先例，不因此构成新颖性或不可逆损伤解释。

## 交付与边界

运行前通过数据/特征未来扰动、训练权重、内外隔离、零头、有效梯度及恢复验收，锁和主要实现先推PCSA。实际运行后本地保留全部权重、scaler、逐cell预测/标签/mask和独立复算；公共只匿名聚合、协议、配置、测试、hash与执行计数。每个正式单元完成即保存并推送安全运行回执；不上传私人绝对路径/身份。优势是完整历史、同未来预算的强直接控制及长固定记录偏移；风险是24cell/8channel、实测代理条件、容量与倍率耦合、固定前缀及模型族依赖。最终报告明确实际/失败/未启动数量，不把资格或正在执行写成完成。
