# FDG优化器归因与路由四格的最终目标证据独立审阅

## 审阅范围与认证

本审阅读取本轮本地同步的聚合指标、source选模receipt、封存记录与历史协议参照。采用research-rigor的实验与证据审阅规则。全部数值来自现有工件，本审阅没有读取target原始数组，没有重新加载模型或重跑神经训练。

SOURCE_SELECTIONS_SEALED记录36份formal receipt、封存前target读取次数0、target_used_for_selection为false。36份本地formal receipt的SHA逐项与封存记录相符，FINAL_RESULTS引用的source seal SHA与本地文件一致。

FINAL_RESULTS记录54个proxy与36个formal训练，共90次成功、90条worker attempt、0次失败。两条source选择track共72次source复算、72次target评价，144次前向均成功，独立数组复算最大绝对差为0。该数组复算数字来自登记评价器的完成工件，本审阅独立完成的是聚合表间的一致性复算。

TARGET_FOLD_SEED_WINDOW_METRICS共432行，对其逐域逐种子指标直接重建72行MACRO表，六类指标最大数值差为7.105427357601002e-15。四个主比较与四格差中差从MACRO表重新计算一致。

主评价包含UL_PUR的2块、RWTH的48块、ISU_ILCC的142块，共192块目标电池。先平均同一电池两个已拟合种子的风险，再域内平均，最后三个固定域等权。原576块队列与LODO合同继续保留，本轮正式研究范围是这三个已暴露的筛查折。

## 主要结论

**本轮主track的集中SGD优于集中AdamW0，FedAvg相对集中SGD产生0.507271个百分点的域等权MAPE代价，FedAdam进一步增加2.557152个百分点。四格均值的SRSR减罚为0.026458个百分点，实际FedAvg中的SRSR收益为0.000632个百分点，且主track交互方向在两个种子之间反转。现有结果支持保留协议与选模敏感性的证据，F1选择性联邦聚合仍未达到准入条件。**

以上观察对这批固定模型与目标电池的置信度评级为高。跨训练种子、未知来源与算法机制的外推置信度为低。

## 主评价与并列source选模track

MAPE以百分比表示，差值单位为百分点。MAE与RMSE使用native SOH单位。

| source选模track | 模型 | MAPE | MAE | RMSE |
|---|---|---:|---:|---:|
| proxy round主track | CENT_SGD SR-111 | 5.986098 | 0.051534 | 0.053510 |
| proxy round主track | CENT_ADAM0 SR-111 | 7.907745 | 0.068014 | 0.070676 |
| proxy round主track | FEDAVG SR-111 | 6.493369 | 0.055823 | 0.057644 |
| proxy round主track | FEDADAM SR-111 | 9.050521 | 0.077559 | 0.079990 |
| proxy round主track | CENT_SGD SR-000 | 5.960272 | 0.051323 | 0.053290 |
| proxy round主track | FEDAVG SR-000 | 6.494001 | 0.055829 | 0.057649 |
| seen validation并列track | CENT_SGD SR-111 | 5.911747 | 0.050977 | 0.053409 |
| seen validation并列track | CENT_ADAM0 SR-111 | 6.597017 | 0.057467 | 0.062475 |
| seen validation并列track | FEDAVG SR-111 | 6.009941 | 0.051791 | 0.053922 |
| seen validation并列track | FEDADAM SR-111 | 6.299355 | 0.054746 | 0.059667 |
| seen validation并列track | CENT_SGD SR-000 | 5.890432 | 0.050796 | 0.053231 |
| seen validation并列track | FEDAVG SR-000 | 6.101963 | 0.052569 | 0.054658 |

### 预登记主比较

| 比较定义 | 主track估计 | 条件95%区间 | 四比较校正98.75%区间 |
|---|---:|---|---|
| SGD111 − Adam0 111 | −1.921647 | [−2.134138, −1.714090] | [−2.183071, −1.664058] |
| FedAvg111 − SGD111 | +0.507271 | [+0.379712, +0.637307] | [+0.343861, +0.675435] |
| FedAvg111 − FedAdam111 | −2.557152 | [−2.717383, −2.400471] | [−2.754902, −2.363409] |
| 联邦代价000 − 联邦代价111 | +0.026458 | [+0.020254, +0.032666] | [+0.020214, +0.032705] |

区间按三个固定域内配对电池bootstrap，10000次，随机种子20261113。每块电池先平均两个已拟合seed，seed没有作为独立电池重采样。区间条件于已拟合模型、固定三个域和现有电池，不覆盖完整训练随机性、历史研究搜索或新来源风险。

并列track对应四个估计依次为−0.685270、+0.098195、−0.289413、+0.113336。其联邦代价95%区间为[−0.033660, +0.232313]，本轮没有登记等效界，因而该结果尚未建立联邦与集中训练的统计等效性。并列track和其它时距的区间均为描述性结果。

## 优化器与联邦化分别造成多少差异

在相同客户端损失目标、source统计、每客户端样本访问和登记选择规则下，主track的Adam0相对SGD在六个fold×seed单元全部更差。逐种子的域等权结果保留如下。

| SR-111模型 | 主track 2024 | 主track 3407 | 并列track 2024 | 并列track 3407 |
|---|---:|---:|---:|---:|
| CENT_SGD | 6.327824 | 5.644372 | 5.764601 | 6.058892 |
| CENT_ADAM0 | 9.184263 | 6.631227 | 6.640033 | 6.554001 |
| FEDAVG | 6.450418 | 6.536320 | 5.689350 | 6.330533 |
| FEDADAM | 8.645043 | 9.456000 | 4.929640 | 7.669070 |

主track中FedAvg相对Adam0低1.414376个百分点，其代数分解为优化器参照差−1.921647加上联邦化代价+0.507271。把FedAvg与Adam0直接比较得到的优势不能单独归给联邦化。

这里的优化器归因覆盖预登记的优化器、有限学习率候选与source选择所构成的实验处理。不同优化器会改变最佳source round，因此还存在优化器与选模轨迹的交互。它不足以给出跨任务通用的SGD优越性结论。

集中方法每单元4000次optimizer update，每次汇总全部客户端梯度。正式联邦方法为200轮、每客户端每轮20次本地update，九客户端共36000次本地update。二者正式样本访问与梯度batch总量匹配，参数更新次数和优化轨迹则应按各自含义报告。

FedAdam客户端沿用SGD，新增的是服务器自适应聚合。主track中FedAdam在UL_PUR相对FedAvg改善0.711573个百分点，在RWTH与ISU分别恶化6.776866与1.606165个百分点。当前结果同时保留局部正向来源与总体负向结果。

## SRSR四格是否实际减少了联邦化损失

记联邦代价为FedAvg风险减集中SGD风险。

| track | 联邦代价SR-000 | 联邦代价SR-111 | 减罚交互 | 集中SR-000减SR-111 | FedAvg SR-000减SR-111 |
|---|---:|---:|---:|---:|---:|
| 主track | 0.533729 | 0.507271 | +0.026458 | −0.025826 | +0.000632 |
| 并列track | 0.211531 | 0.098195 | +0.113336 | −0.021314 | +0.092022 |

主track正交互主要由集中训练中SR-111的风险增加形成，FedAvg中的实际路由收益接近零。该均值交互的条件区间排除0，但逐seed分别为2024的+0.060832与3407的−0.007916。UL_PUR、RWTH、ISU三个域的交互也在2024均为正、3407均为负。

并列track的交互在两个seed均为正，分别为+0.076491和+0.150182。它主要集中在RWTH，逐域交互为UL_PUR −0.003404、RWTH +0.343108、ISU +0.000306。描述性删去RWTH后交互变为−0.001549。该结果保留了一个来源与选模规则相关的信号，跨来源机制主张仍缺少支持。

主track中FedAvg SR-111相对SR-000仅在101/192块电池上改善，改善比例52.6042%。集中SR-111改善53/192块。正交互比例142/192属于差中差方向，不能作为主模型逐电池预测改善比例。

因此可写入本轮固定模型的微小均值减罚观察。SRSR形成可重复联邦共享优势、显著缓解Non-IID冲突等更强表述仍缺少跨seed与跨来源证据。

## 来源差异、RWTH历史差距与ISU代价

### 两seed平均的逐域MAPE

| track | SR-111模型 | UL_PUR，2块 | RWTH，48块 | ISU，142块 |
|---|---|---:|---:|---:|
| 主track | CENT_SGD | 3.559536 | 6.364449 | 8.034309 |
| 主track | CENT_ADAM0 | 4.449108 | 10.141475 | 9.132651 |
| 主track | FEDAVG | 5.348539 | 6.750239 | 7.381328 |
| 主track | FEDADAM | 4.636966 | 13.527105 | 8.987493 |
| 并列track | CENT_SGD | 3.969423 | 5.633021 | 8.132796 |
| 并列track | CENT_ADAM0 | 3.860049 | 4.390358 | 11.540645 |
| 并列track | FEDAVG | 5.019170 | 5.675183 | 7.335471 |
| 并列track | FEDADAM | 3.786747 | 5.397363 | 9.713954 |

主track联邦代价逐域为+1.789003、+0.385790、−0.652981。删去只有2块电池的UL_PUR后，另两个固定域的平均联邦代价变为−0.133595。UL_PUR按预登记承担一个域的等权，无法据此建立来源普遍同向的结论。

电池等权全队列MAPE中，主track FedAvg为7.202381，集中SGD为7.570232，排序与域等权相反。点等权则分别为8.979018与8.106825。上述聚合差异与ISU数量较多、尾段支持不均匀一致。主结论继续使用预登记域等权口径。

### 与历史2024的同seed描述性对照

HISTORICAL_PROTOCOL_REFERENCE只认证旧中央AdamW SR-111 seed2024。旧新协议同时存在optimizer/weight decay、客户端loss ratio聚合、batch与访问预算、source选模等差异。

| 2024结果 | RWTH full | ISU full |
|---|---:|---:|
| 历史中央AdamW | 2.344839 | 9.841566 |
| 主track SGD | 7.690014 | 8.244223 |
| 主track Adam0 | 13.114084 | 9.896343 |
| 主track FedAvg | 7.041779 | 7.639421 |
| 主track FedAdam | 12.793132 | 8.487260 |
| 并列track SGD | 5.647448 | 8.431088 |
| 并列track Adam0 | 4.189234 | 11.831424 |
| 并列track FedAvg | 5.103796 | 7.638733 |
| 并列track FedAdam | 2.669103 | 9.650608 |

主track尚未缩小RWTH相对历史强结果的差距。并列track的2024 FedAdam在RWTH距历史仅+0.324264个百分点，ISU全轨迹同时比历史低0.190958个百分点。这是重要正向反例。但其3407 RWTH达到8.125624%，两seed均值5.397363%，仍缺少恢复历史水平的稳定证据。

该2024并列FedAdam的ISU近端为6.663368%，tail为15.069794%，均高于历史6.388269%与14.605079%。因此ISU全轨迹均值与不同预测时段需要分别陈述。

### ISU近远端交换与共同电池核验

窗口为provided-record坐标的101–200、201–500、501–800、501–1000及1001–5000，最后两个far窗口存在重叠。UL_PUR和RWTH在tail没有有效电池，tail结果只覆盖ISU的46块电池。

| 主track SR-111模型 | ISU near | ISU mid | ISU 501–800 | ISU 501–1000 | ISU tail |
|---|---:|---:|---:|---:|---:|
| CENT_SGD | 7.003642 | 7.166447 | 7.728661 | 7.986514 | 7.486610 |
| CENT_ADAM0 | 6.637010 | 7.154695 | 7.674236 | 8.132995 | 13.165248 |
| FEDAVG | 5.533857 | 6.263812 | 7.170620 | 7.444530 | 9.190930 |
| FEDADAM | 6.221279 | 6.747171 | 7.312032 | 7.856411 | 14.748224 |

在同时支持near与tail的同46块ISU电池上，主track FedAvg减SGD的near MAPE为−1.070578个百分点，tail为+1.704320个百分点。native MAE分别为−0.009629与+0.015618。20/46块的MAPE方向相反，21/46块的MAE方向相反。该交换在并列track仍存在，配对near/tail MAPE分别为−1.151462与+1.666719。

主track同46块上SGD减Adam0的near MAPE为+0.142151，tail为−5.678638。并列track的tail差进一步达到−16.532407。这些结果支持保留早期改善与长尾恶化的共同存在，整段均值无法替代时距分析。

## 两条source选模track为何不同

两条track使用同一份完整200轮训练和同一组source选择的超参，改变的是checkpoint选择。主track从五客户端训练的source模拟留域proxy迁移最佳round，再在九客户端正式轨迹上取该round。并列track在同一九客户端正式训练中按原source-validation native point-weighted MAPE选checkpoint。

两种选择同时涉及验证来源、风险聚合和proxy训练上下文的差异。36个formal的两条selected checkpoint SHA全部不同。因此本轮可直接检查选模轨迹的影响，相关变化没有额外神经训练成本。

RWTH的2024 Adam0主track取round28，target为13.114084%。并列track取round168，target为4.189234%。同折FedAdam分别取round22与200，target为12.793132%与2.669103%。3407中FedAdam为round53与198，target为14.261078%与8.125624%。这些结果支持源模拟留域round在当前正式训练上下文中的迁移局限。

源proxy的六单元均值排序为FedAdam 5.356142%、Adam0 5.592362%、SGD 6.064517%、FedAvg 6.270305%，与主target排序反转。该反转保留了真实source-to-target迁移失败的证据，不能通过target榜单重选学习率、server LR或track。

checkpoint选择也具有来源代价。ISU Adam0在2024从proxy round66转为seen-validation round198后，full由9.896343%升至11.831424%，tail由13.469304%升至24.734798%。当前数据没有建立任何source选择规则普遍优于另一规则的结论。

## 已排除的简单解释与仍未识别的问题

本轮匹配比较已控制输入、source统计、客户端目标、每客户端样本访问与source-only选择信息，削弱了把历史全部差距直接归于联邦化的解释。完整四格进一步表明，主track微小正交互与FedAvg本身获得明显SRSR收益之间仍有距离。相同完整训练上的两条source选择轨迹证明，单看优化器名称不足以解释所有target差异。

当前仍未识别的因素包括proxy与full训练上下文差异、source选择指标偏好、预登记有限学习率网格的局限、每客户端数据数量差异、两种seed下的优化波动，以及历史协议多项同时变化。局部梯度路由统计与目标预测收益的因果联系仍缺少支持。此前的选择核数学性质也无法直接保证本轮联邦预测风险下降。

主track水平MSE中SGD为0.00356684、Adam0为0.00625471、FedAdam为0.00805157，centered MSE也分别增至0.00027624、0.00049391、0.00049761。误差增加同时包含水平与残余形状，单凭这些聚合分量尚不能定位为anchor或Flow某一模块的故障。

当前实现属于单机跨客户端联邦模拟，逻辑通信字节不能提供WAN通信或真实分布式部署效率结论。严格物理循环映射仍未认证，部署前100条provided record和上游静态容量phase mask披露继续保留。

## 下一阶段研究判定

F1_FINAL_SOURCE_GATE在target访问前已判定F1_SOURCE_GATE_NOT_MET。两seed路由组方向未重复，源模拟未见域的误差关联未达门槛，合理强source基线下的重复联邦性能缺口也未成立。该轮收敛登记检查为resolved，但这只覆盖预登记的有限检查。

FedProx和SCAFFOLD在本协议下未触发新增训练，generic完成数为0。当前证据没有建立这些通用方法无效的结论。

**主要后续决定为本轮F1不准入，保留source-to-target选模迁移失配、极小来源等权敏感性和ISU近远端交换的证据。当前结果支持收束协议与选模问题，尚不足以进入以路由组冲突为依据的新选择性联邦聚合算法训练。**

本审阅没有新增模型、阈值或训练授权。若未来重新立项，应将source选择可迁移性作为待解决问题，先定义新的source-only验证合同，已有target结果继续按研发曝光处理。

## 关键输入身份

| 工件 | SHA256 |
|---|---|
| TARGET_FOLD_SEED_WINDOW_METRICS.csv | 6eed92dc25e4876c997b810e954abe879fa608330816fccff9ae777d2c8c4431 |
| TARGET_MACRO_SEED_AVERAGED.csv | 0627a7f603e44e9c83612bf949d5e8e4048586c5e6e6e49b1320314fb6df5ce0 |
| TARGET_MACRO_BY_SEED.csv | c1aba9ba634163aac674c03cad1a075807ee1f084633b0b6367c3951f1fd69c5 |
| TARGET_PRIMARY.csv | 579924893000cd82986c11cf5322e61668ea1d198d600f7f336711afbc3884bd |
| TARGET_PER_DOMAIN.csv | 661e652aebff97eea8c13546d54cbe8e851a1dbf96c6e3f7b023df1e508180e7 |
| TARGET_PER_SEED.csv | 63c30014143425a281558ffadce9e4d2e0037ff33f89a5669455da1471d053e7 |
| TARGET_NEAR_TAIL.csv | 5f52bb5aa2f0714a74aefc6725d8b0fb6b32c590373f9d76eed1c3d0b1c445f7 |
| HISTORICAL_PROTOCOL_REFERENCE.json | c148657b6aa82fc4ca72d740f92dabc8a15eed589ae9934e9e4f2629b0f0bb41 |
| PRIMARY_SOURCE_CHOICES.json | 0fd651dbea5a8fac3b22a91048918b5952976d4d0e4ceff4bc34d3c208f7dd13 |
| FINAL_RESULTS.json | 9f6be556ff33560f40bb9bcdf829c160d70faa2d035dc05031a9f170efa05e96 |
| F1_FINAL_SOURCE_GATE.json | 1aabc77ea75f6735d0d46a4145a2a14c402a11f300985f7011bc39e46687f2af |
