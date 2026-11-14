# 最终报告、数值与诊断图独立QA

## 状态与范围

审阅时间为2026-11-14T04:08:53.673421+00:00。

**PASS_WITH_RETAINED_SCIENTIFIC_LIMITATIONS。最终数值、局部路径与本次要求的图形布局核验通过。初审发现的图题、跨pane颜色和最终研究判定措辞问题已修订并复核。主候选不晋级，继续保留原SR111-Flow（R0）。**

本轮读取P1_RESULTS、P2_MECHANISM、P3_DYNAMICS、RESEARCH_DECISION和完整FINAL_RESEARCH_REPORT，以及实际FINAL_SUMMARY、PLOTDATA聚合、SAME_CELL_NEAR_TAIL及显示修订回执。已经实际查看P0资格、P1全程/近尾及P3三种动力学PNG。外部URL没有重新做HTTP可达性检查。

本QA没有新增训练、预测、标签数组访问、统计检验、阈值或模型选择。初始授权为只读审阅。发现显示错误后，父代理明确授权修绘图文字、颜色、marker与legend。随后发现P2补充绑定原reporting.py字节，最终显示代码已分离为独立reporting_display.py，canonical reporting完整恢复。父代理重渲染PNG并登记post-scoring修订，风险、数据选择、聚合与统计均保持原身份。

## 实际完成数与工程字段

| 项目 | 实际汇总 |
|---|---:|
| 新增训练完成 | 108/108 |
| 目标评分完成 | 90/90 |
| 未启动/未完成/结束时失败单元 | 0/0/0 |
| 新增成功更新 | 386900 |
| 失败进程尝试及保留失败文件 | 9/9 |
| 调试更新 | 8 |
| 认证复用R0模型 | 30 |
| 登记完整初值归档 | 39 |
| 实际成功训练中恢复登记完整初值 | 104 |
| 初始化失败时成功更新 | 0 |
| R0 source query最大绝对差 | 0 |

108次完成训练与104次完整初值恢复属于不同字段，报告保留各自实际含义，没有将后者填成108。失败尝试和调试更新没有被省略。

## 主要预测数值与研究判定

| 配置 | 十域等权MAPE % | native MAE | native RMSE |
|---|---:|---:|---:|
| R0 原SR111-Flow | 5.5477677774 | 0.0507343497 | 0.0545604415 |
| R2 新特征职责路由+Flow | 6.1555978655 | 0.0564961827 | 0.0602616243 |
| F5 普通融合+受限sqrt | 6.0878177372 | 0.0553869034 | 0.0589540400 |

收益统一为control减candidate，MAPE差的单位为百分点。

| 比较 | MAPE收益pp | 条件95%区间 | 两项主要比较条件97.5%区间 |
|---|---:|---|---|
| R2对R0 | −0.6078300881 | [−0.7766195962, −0.4406993962] | [−0.7982017890, −0.4233801236] |
| F5对F0=R2 | +0.0677801283 | [−0.1839605535, +0.3175744018] | [−0.2179081950, +0.3540613910] |
| F5对R0，描述性 | −0.5400499597 | [−0.9219666972, −0.1672869245] | 未纳入该两项主要比较家族 |

R2相对R0的三个种子宏MAPE差依次为31415 −0.7278516333pp、2024 −0.6545878284pp、1234 −0.4410508025pp，方向均为恶化。F5相对R2的均值微正，两种条件区间均跨零。F5相对原R0仍恶化0.540050pp，主模型替换和晋级条件不满足。

最新P3_DYNAMICS、RESEARCH_DECISION和完整报告已显式写明R2与F5不晋级，机器字段SUPPORTED_CONDITIONAL_MEAN_IMPROVEMENT只解释为点估计方向。该字段没有被改写成显著收益或方法晋级。

## 编码器、head及物理归因

F5使用普通融合编码器和正系数平方根有效动力学头。十域F5对R2同时改变编码器与head，完整十域缺少同普通融合编码器的R1-Flow对照。最新正式报告已经补明该边界，纯head贡献和SRSR特定路由成功均缺该项确认。

source开发中R1优于R2的宏均值方向已经保留。R2对R0的source正差与十域负差分别写明，特定职责路由的独立增量没有借R2对R0代替。当前矩阵没有新增匹配NORM，旧NORM与72因素研究继续保留历史开发身份。

F2/F4/F5被限定为固定前缀条件下正系数sqrt增长族，F4历史反馈没有被改写成任意未来时间依赖速度网络。真实SOC、物理时间和电化学状态辨识继续标physical_claim_blocked。20份旧锁原始字节缺失、严格物理前100圈及原16次比较未完成的边界仍在正式报告。

## 显示数值的机器逐项核对

- 核对风险/比较表9328行，检查17996个显示数值，对实际FINAL_SUMMARY一致，差异0项。
- 另核对P2固定干预、行为关联、梯度重复性及同电池近尾表1620个字段，对summary和聚合CSV一致，差异0项。
- 显示精度按格式化小数核对。该检查用于报告转录一致性，没有生成新的统计检验或CI。
- 以上机器覆盖不等于重新执行训练、全原始数据预处理或全部私有预测数组复算。原独立复算身份仍由原执行回执负责。

## 无支持项与近远端解释

同电池近尾表的CALCE、MICH、RWTH、Tongji和UL_PUR在三种比较中均保留NO_COMMON_NEAR_TAIL_SUPPORT和cells=0，未将缺失风险写为零。

P1近/尾图分别使用各自合法评分支持，属于域内窗口描述。近端宏支持576块，尾段宏支持117块，图形没有代替同电池共同支持统计。F5相对R0的近端MAE为0.0593860673对0.0522734346，尾段MAE为0.0841135885对0.0734045755，均为代价，正式结论已保留。

完整报告中部分逐种子CI、未测推理/通信成本和无共同支持字段显示待提供，其对应数据本来没有计算或不适用。这些空项不能读成新增训练仍在等待，也没有被补成虚构数值。

## PNG初审发现与已完成显示修订

### P0资格图

已经实际查看。十域标签、六行资格、色标和格内文字完整，无明显裁切。图中Q/Curve/processed-time的100%表示B级资格覆盖，不等同于150点全可用、真实物理校准或原始时钟认证。温度有值/已抽检缺失/未抽检三类保持分开。

### P1全程及近尾图

初审发现全程图实际使用test确认数据，但标题仍写development。近尾两pane原先各自以有支持域建立颜色，尾段域缺失后颜色重排，导致右侧点色与左侧legend错配。另外DOMAIN_MACRO与真实来源混排、10域颜色重复及seed marker说明不足。

父代理授权后的显示修订采用固定十域颜色索引和tab20，DOMAIN_MACRO使用黑色并标equal-domain aggregate。实际test confirmation标题、seed/seed_mean双行说明已显示。文件名P1_development_domain_seed.png保留历史名称，PNG实际标题与输入split现在一致。

重渲染后已再次实际查看全程和近尾PNG。标题、legend、marker说明与坐标完整可读，近/尾相同来源颜色一致。没有可见裁切或图层遮盖关键数据。未支持尾段的来源不出点。

### P3三类动力学图

三个重渲染PNG均已实际查看。标题明确source-validation，SOURCE_CONTEXT_HUST标为outer-fold context label，图注注明8块source-validation电池和固定query网格。它们来自source-val上下文，不是HUST target电池平均。

横轴为record offset/1000的有效保留记录坐标。sqrt累计量与Flow latent坐标使用learned_dimensionless，预测曲线使用SOH_fraction。负的latent坐标没有被命名为负物理损伤。F0/F1线重合属于实际数值相近，未将其判为漏绘。

曲线、标题、长轴标签、右侧legend与底部图注在重渲染图中完整。它们只展示所登记source子集的模型曲线与latent诊断，不构成带未来真实曲线的准确率证据。

## 显示修订的数值不变性

最终独立reporting_display.py的SHA256为`a95455633ff2a022415317f7d2493366fc356b488b140a79f513c3110087b1cc`。implementation、runtime及公开scripts中的canonical reporting.py均已逐字节核为`7e4eeab8859451aaa06f064d2371ab2cf196536807fb8f32a2048125c2abcb72`。

中间显示版本曾使用38f235b20db32d236be58692b540ffe21e73b98fb55d775cf7b496bd628b4b20。发现P2_PROTOCOL_SUPPLEMENT同时绑定canonical reporting后，该中间改法已撤回。独立显示模块只复用原数学/筛选/存图helper，保留修订图形函数，没有复制完整formatter或改写P2原补充。

对固定FINAL_SUMMARY和PLOTDATA输入，6张修改图的所有numerical artist offsets/x/y数组哈希与原runtime逐张一致。近/尾6个共同legend标签的RGBA一致，10个真实来源使用10种不同颜色。该测试以截获绘图对象方式完成，没有重写数值文件或生成模型输出。

父代理已更新DISPLAY_ONLY_REPAIR.json，登记canonical 7e4与独立display a954。其9份immutable数值/封存回执、6份最终PNG和3份更新报告SHA已逐项与现存文件核对通过。独立display在临时目录从固定两份JSON实际重渲染的6份PNG，与最终公开PNG逐字节相同，临时输出随后销毁。父代理报告inspect_public已通过92个snapshot和20个new modules，本QA独立核验了canonical/public display代码字节身份，没有重新运行该完整检查，也没有独立检查回执声明保留的旧完整archive。

以下5份数值输入在显示修订前后SHA相同。

| 工件 | SHA256 |
|---|---|
| FINAL_SUMMARY.json | `599f3c5fe9015005a66f4f4a3519788c05f224f40081769388d71a14a9d60af3` |
| NATIVE_RISKS.csv | `56dec2d21c94c772012439113078ee41fd93874da0831df26a177782343c4e1c` |
| PAIRED_COMPARISONS.csv | `e5aeefb9f7e009f56c334857610a29a748e8f5c09e06fbd84b1f0624ffba8ccf` |
| SAME_CELL_NEAR_TAIL.csv | `a0d353cddbc7cfcde6aa31fe2c9d82aee6db76307326f4144961b4255e7d9a16` |
| PLOTDATA_AGGREGATE.json | `97460e5e893a7801aec5620fef174db139c03bec0ba822f1279cbb8286cd4cf0` |

## 实际查看PNG的当前身份

| 文件 | 字节数 | SHA256 |
|---|---:|---|
| P0_eligibility.png | 117841 | `b7a49c74a695e54a6d785101dfa1736a02e27364eefc977bfb7b251dd9bb649a` |
| P1_development_domain_seed.png | 89031 | `438cba08ead2b30155f26df21a6dd3cf3d97ee365564b4f0daa26adf35e5e5d0` |
| P1_near_far.png | 121238 | `2ff0ec5a4ac752a813c66a9c81c57c28c2f62154ae158743ef18be905779548f` |
| P3_dynamics_01_effective_cumulative_increment_SOURCE_CONTEXT_HUST.png | 113463 | `f2cd0db9bf77177f338acdfed68315c0e18def47c22d29596d61a2b596b66086` |
| P3_dynamics_02_latent_state_coordinate_mean_SOURCE_CONTEXT_HUST.png | 84710 | `508471017965d57fdf81713ded39b1f9bde0419b3120db60352aaba1733fcaab` |
| P3_dynamics_03_predicted_SOH_SOURCE_CONTEXT_HUST.png | 125788 | `1268aa74a836d2e033ed02e3c2e6d2510678b5dc96c6faaaacbfa967d5e82b74` |

## 路径、缺图与公开范围

四分报告、完整总报告及新增FINAL_EXECUTIVE_SUMMARY中共检查67条本地Markdown文件/图片链接，全部存在。未检出其中含私人绝对路径的链接。P0、P1及P3所要求图类均存在。公开报告保留聚合诊断，逐电池trajectory输出仅在私有目的地，公开图文没有新增逐电池标签或ID。

外部论文链接仅检查文档中的引用身份，未重新验证HTTP可达性。PNG属于常规诊断图，本QA没有执行投稿排版或期刊出版精修认证。

## 最终分离后再次实看与执行摘要核验

父代理从独立display模块最终重渲染后，本QA再次实际查看P1_near_far和P3_predicted_SOH。test confirmation标题、跨pane固定颜色、黑色macro、seed说明、source-validation上下文与8块电池图注均完整，未发现新增布局错误。文件名中的development仅为历史文件名，PNG图题现在准确标test。

新增FINAL_EXECUTIVE_SUMMARY明确不晋级、F5普通融合+sqrt组合身份以及缺完整十域R1-Flow控制。主风险、区间、逐域代价和近尾支持与实际summary一致。其成功更新386900、K100样本访问11875202和fit时间22.853965小时已经按summary.cost独立求和相符。R1到R2的四种operator—收益关联各为2个source上下文正向、2个负向，与mechanism_evidence一致。

初值恢复104次与108份selected source恢复前向属于不同事件。前者在工程字段中保留104，后者在最终执行摘要中单独记录，本QA未混为一个恢复计数。没有读取这些私有模型或数组来重做前向。

## 优势、剩余限制与置信度

优势是报告转录能逐项对实际聚合核对，来源/种子/合法支持和负结果被保留，显示修订有单独身份并经数值artist等价验证。

剩余限制来自历史研发曝光、固定已拟合种子条件区间、旧锁字节和真实物理轴缺口，以及完整十域缺同编码器R1-Flow控制。它们继续约束归因，当前修订没有通过显示或措辞消除这些限制。

本次数值转录、路径和已查看图形布局核验置信度高。未知来源泛化、纯head贡献及真实电化学状态识别继续受证据范围限制。最终研究决定为本轮候选不晋级，保留原R0及全部负结果。
