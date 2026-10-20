# EIS官方代码：输入、预测起点与数据资格边界

2026-10-21。固定官方版本`b5c865e25c4a08991e2826d928b30d6d808bf858`，只读五个指定源码。**代码确实支持不同于旧充放电RAW的EIS观测和直接下一步/多步容量预测；但当前源码不能单独认证输入电流就是事前下发命令，也不能认证多步按物理连续cycle对齐。可以据此进入有限数据资格，尚不能直接启动拟合或称已具备部署合同。**

## 读取身份与范围

每文件恰好一次官方raw请求，5/5成功、0重试；总106,724B，最大49,918B，小于每文件128KiB、总512KiB上限。五份字节长度及Git blob SHA1均与预先取得的官方tree相符。先登记私有范围，再请求；不读取第六个源码、notebook、实验结果、数据或权重，不执行/导入作者代码，新增fit/context/forward/优化及Git写操作均0。以下不是论文性能复现。

|固定官方源码|字节|SHA256|
|---|---:|---|
|[utils/exp_util.py](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/utils/exp_util.py)|35,037|`8da253cb61d04265379d9ad1a017873937d76ced253092ff5ea8b1040be2deac`|
|[utils/exp_util_new.py](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/utils/exp_util_new.py)|49,918|`d76e7add207048bd04021a9831be1c17e8a386249ca527f2e3485e9959c59c2b`|
|[utils/models.py](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/utils/models.py)|16,855|`c60e025d142bbf1b2468651c691dfafdf9aa43a1e31d7e38f459a84f4397bc18`|
|[experiments/next-cycle-capacity.py](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/experiments/next-cycle-capacity.py)|2,003|`ec469c333d2b3bf87da0456bc244477efe4fd9ce8462198c84c92ee5c4fc32c8`|
|[experiments/n-step-lookahead.py](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/experiments/n-step-lookahead.py)|2,911|`bc9899ba34bb935ebe4b74fabb34dda802506e7253e3a675c367ef99e79d0d63`|

私有获取清单为独立`eis_primary_code_qualification_v1/READING_MANIFEST.json`，SHA256为`9e17ddc3efa2a7c8888dbc41a6f21234a7c6ffdef5633c7bdc8d4c55e3bc3e84`；其范围SHA256为`e0c6fc14c78dc9ed21524240d7a25d395741ba0e0acf86624047bbc57cb43add`。清单登记数据、权重请求及模型调用均0；缓存源码不公开转载。

## 1. 两个实际实验入口使用旧exp_util，不能混接新loader

两个指定实验都从`utils.exp_util`导入，而不是`exp_util_new`。下一步入口固定`variable-discharge`、8个整数channel，目标直接取`cap_ds`；当前启用的三个输入分别为Randles、extended-Randles或原EIS，加共同过去容量曲线特征、过去累计通量、前次容量及actions。它不是仅EIS对容量，也不是未来曲线生成网络。定位：下一步入口L6–37，旧`extract_input` L593–606及669–681。

旧loader声明的变量放电映射为8channel×3cell，固定放电为8×2；这是源码名单，不是已验证数据可用数。原始相对目录按实验/cell组织；下一步loader用`data/raw-data/<experiment>/`，n-step loader却用`data/<experiment>/`，不能在未核目录时直接认定两者都能原样运行。常规文件按cell、三位block、两位事件编号、GCPL/GEIS和channel区分；初始formation另有`000a`形式。定位：旧L118–143、172–185、720–763、798–843。

`exp_util_new`另有15分钟充电、type2及35°C命名分组，使用A/B字母channel；15分钟分支每block5步，type2分支4步，文件后缀也不同。不能用旧整数channel脚本直接套新分组或把不同分组当制造商独立留出。新loader额外有自己的静态不一致：其`charge_features`返回5项，而新`extract_n_step_data` L1236仍按7项解包并在异常后跳过；指定n-step入口导入旧loader，故这不是该入口已经失败的实测证据。定位：新L403–410、1050–1144、846–903、1234–1254。本轮不修作者代码。

## 2. 实际X/y字段与观测时点

|对象|实际构造|可认证与待确认|
|---|---|---|
|原始GCPL|tab分隔，要求7列，重命名为`time/ewe/i/capacity/power/ox/red/unnamed`。|只是loader假定schema；尚未打开任何实际header来确认原单位或导出版本。|
|原始GEIS|tab分隔，5列`freq/re_z/-im_z/time/unnamed`；实部、负虚部在log频率上立方插值到固定100点，拼成200维。|无阻抗单位倍率转换；不能仅凭列名判断Ω或mΩ。固定插值网格为log10频率−1.66至3.9，不代表本轮已核全部原谱覆盖。|
|EIS状态|常规步骤用事件`1+4s`的放电后EIS，后接`2+4s`充电、`3+4s`充后EIS及`4+4s`目标放电；主输入没有取充后EIS。|源码文件顺序支持“已放电状态、下一次充放电前”的解释；实际SOC、温度、静置时长与跨文件时间先后仍需原文/数据元信息，不能仅靠注释认证。|
|目标容量|未来目标放电日志中`i<0`且`ox/red==0`的最后一条`capacity`，不除nominal、不按全寿命最大值归一化。|这是实际该次放电的容量，不是独立标准RPT健康、EOL或未来曲线生成目标。源码本身不声明mAh/Ah，须结合正式原文和导出header。|
|过去状态|`last_caps/cvfs/cap_throughputs`按[:-1]移位；初始容量/曲线作第一条过去输入。SOH另由过去容量除初始`cap0`。|main启用的是前次容量，不是整段100点历史；未来当前放电容量和曲线不会作为同一行的这些过去状态。移位基于保留记录，不自动保证物理相邻。|
|CVF与累计通量|CVF包括已完成放电的sigmoid与电压/相对初始曲线统计；通量加每步充入+放出容量并在输出前移位。|不是未来观测或全数据z-score；若中间步被跳过，通量也只累计保留步，不自动等于完整运行总通量。|

上述定位为旧loader L57–60、136–143、180–234、254–273、347–409、548–570。过去CVF依赖放电后的rest电压采样（旧L394–397），因此合法预测起点应晚于所需过去rest和当前EIS的完成；不能只按某个容量标称时刻宣称所有特征已可得。

## 3. actions不是代码证明的命令表；实际终止结果须隔离

旧`extract_input` L596明确只拼接三个电流量：目标放电`d_rate`与两段充电`c1_rate/c2_rate`。其中两段电流是实际充电日志正电流段的均值（旧L467–468），放电量取目标放电日志倒数第10个负电流采样的相反数（旧L400）。**它们可以是程序电流的日志代理，但源码没有读取独立的事前setpoint/命令时间表，也没有逐行证明代理与命令等价。** 不能因名字actions就当成已认证未来计划，也不能仅因来自日志就断言作者任务必然泄漏：还需原文程序分配规则与可得性证据。

实际充电时长、充入电荷由完整充电日志求得；旧loader虽计算这些量，但当前三个下一步输入和n-step actions没有直接拼入这些时长或当前充入容量。不能把“计算了未来量”一概写成“未来量进入预测”。新15分钟分支还返回`charge_cap×3600/t_actual`这个结果派生量，但该分支`extract_input(suffix='15m')`只取静态vmax及前段电流；不能把未用的第二返回电流槽说成该默认输入泄漏。非15分钟分支的两电流仍为实测均值。定位：旧L449–478；新L867–925。

若实验存在电压阈值提前停止，**实际完成时长/实际充入电荷不是仅凭程序上限就事前已知**；未来合同必须区分命令电流、程序上限、阈值规则与运行后实现值。本轮没有读取独立控制器/计划生成器或仪器发布日志，不能补完这条边界。

## 4. 多步是直接预测，不消费真实中间EIS/Q，但默认只取终点actions

指定`n-step-lookahead.py`把起点的EIS状态保留，将标签移到后续保留记录；每个horizon重新建立XGB直接预测，不递推真实中间EIS或容量，也不把真实寿命作为输入。**默认`input_name='eis-final-actions'`只取目标那一步的三个actions。** 全区间actions展平的分支`eis-actions`也存在，但该固定入口没有选用它。故不能把论文的全未来条件叙述当成默认脚本已经启用的同一信息预算。定位：[n-step入口L22–69](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/experiments/n-step-lookahead.py#L22)。

还有具体坐标限制：旧`extract_n_step_data` L871–889遇缺文件/特征失败会跳过，虽返回物理cycle索引，实验脚本未用该索引校验跨度，而按压缩后的数组位置偏移。因此固定horizon首先是“第h个保留有效记录”，**在未核所有中间步连续之前不能认证为恰好h个真实cycle**；也不能强行补插值后仍称原协议。多步末端actions来自更晚日志的可得性问题继续存在，但不存在靠中间真实EIS更新起点状态的代码路径。

## 5. scaler、cell切分和评分

这五文件的上述实际XGB路径没有活跃的全数据StandardScaler/PCA：`models.py`中的相关import处在三引号注释内；原EIS只做每谱固定频率插值，ECM每谱独立拟合，过去曲线相对初始曲线变换不是从测试全寿命估计统计。不能从未调用scaler推断未来任何新神经基线也可用全队列统计。若另建基线，需要对应训练cell拟合统计并冻结，而非声称复现原路径。

`models.py` L114–137按cell排除完整记录；在声明的24个变量放电cell均有支持时，12折每次两个测试cell，剩余cell全部作为训练。集成每次抽取训练记录的90%（置乱后截取，非有放回bootstrap），10个XGB、depth100、500estimators来自指定入口；未见这一路径内另设独立validation或early-stopping。统计为各测试cell R²的median及合并测试记录绝对百分比误差的median，**不是本项目逐电池/等域平均MAPE**。定位：[models.py L114](https://github.com/PenelopeJones/battery-forecasting/blob/b5c865e25c4a08991e2826d928b30d6d808bf858/utils/models.py#L114)、L142–158、276–310。

新`analysis_vd2`有32-cell的四折/每折八cell映射，但指定两个入口没有调用它；35°C命名存在也不能认证本轮已经做跨温度外部测试。五文件没有足够证据核重建所有制造商/温度分组、作者全局超参数选择或其他脚本选择过程，不作“无泄漏”或“已证明泄漏”的整体裁定。

## 下一有限数据资格能做什么，尚不能做什么

**可执行的最小资格对象**是旧`variable-discharge`的下一次实际放电容量：按cell/block/事件保留原索引，起点限所需过去容量曲线/rest及当前放电后EIS均已完成；目标文件仅用于独立监督/评分。先核ZIP目录与少量预登记header/事件身份，单位、形成周期和实际时间顺序不靠重命名补全；任何数值pilot或拟合须另立范围，本文不授权。

待核的具体缺口是：①原始header单位与EIS频率覆盖；②EIS/过去rest/下一充放电在仪器时钟上的对齐；③随机程序电流的分配时刻与命令来源，是否可用命令替代日志代理；④遗漏步及horizon实际cycle间距；⑤新旧loader与实际目录/型号角色的对应。若命令资料不足，仍可明确选择“离线给定实际电流代理”的描述性任务或不给未来电流的边际任务，**但二者都不能重命名为已知未来命令条件下的预测**。缺现场发布记录不妨碍有限数据可用性核查，也不应变成所有容量预测不可能的循环门槛。

后续同信息强控制应同时获得相同已观察容量/曲线历史、past工况和同一合法future条件，再比较直接函数/树模型/MLP与EIS增量；不能仅让EIS组获得更多容量历史或计划。原作者已覆盖EIS/ECM、过去曲线/容量/累计通量、actions及直接XGB，多步中间观测缺席也已覆盖；这些组合本身不能称新机制。本文件不产生训练矩阵或性能门槛。

**优势：**目标是实际下一放电容量，有可追踪事件编号、逐cell留出及显式EIS观测，可避免把新任务自动等同旧L。**风险：**命令代理、事件可得性、单位及压缩索引仍待有限数据核验，历史原文效果与本项目指标不同。对上述已读代码的数据流判断置信度高；对原始数据可用性、计划可得性、外部泛化和新结构有效性的判断尚未建立。本阶段到此停止，不开数据成员、权重或作者模型。
