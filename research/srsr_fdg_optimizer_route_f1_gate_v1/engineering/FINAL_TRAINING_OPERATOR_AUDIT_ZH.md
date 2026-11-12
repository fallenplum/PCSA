# 训练算子与控制器独立审阅

## 审阅结论

**当前审阅的源码未发现阻止正式启动的硬故障。** 本次执行静态阅读与既有合成验收身份复核，未运行真实训练、模型预测或源／目标数据读取。完整科学结论仍须由本轮实际工件确认。

本审阅覆盖common、train、controller、optimizers、prepare、data以及与其对应的旧初始化和SRSR构建代码。没有修改这些源码。

## 认证初始化与输入

`common.build`先构造原PM16，再通过原两种子initializer入口验证归档SHA，读取声明为untrained、对应PM16和当前seed的权重，严格加载后比较完整state hash。随后切换SelfReferenceFlow并指定SR-000或SR-111，参数量100,525保持一致。该关键路径与旧routing.build一致，同时允许原认证registry中的3407。两个架构采用相同参数与buffer初值，输入路由不同仍可导致初始前向不同。

data的proxy context只使用五个实际训练客户端拟合原始／自参考scaler。MICH、HUST、SNL、Stanford_2的原source train和val电池仅进入proxy validation，统计汇总与训练排除了这些来源。full context恢复九源原train和val角色。部署输入接口只传raw、reference、point_mask。所读代码的target入口要求新source seal。

## 目标与梯度

- 每个client的32个有放回样本先计算完整future、anchor和辅助anchor合法分母，microbatch仅分解求和。
- 主K100与辅助K40／60／80保持原BOTH的1和0.25权重，辅助顺序按成功round及local step计算。
- 集中SGD和AdamW在同一模型参数点得到各client梯度，按实际train电池数加权，再更新一次。
- AdamW明确weight decay为0、β为0.9／0.999、eps为1e-8。普通SGD没有momentum、weight decay或clip。
- FedAvg与FedAdam共用客户端SGD及样本序列。FedAdam仅改变服务器聚合后的更新，delta符号为local减global，采用β为0.9／0.99、τ为0.001、v初值τ²、无偏差校正。
- 梯度和参数都有非有限检查。FedAdam保留未参与参数更新的原buffer。

## 恢复状态与幂等边界

集中Adam保存完整optimizer状态，并在恢复时load_state_dict。模型Parameter对象没有被替换，读取global_model不会断开optimizer绑定。原有CPU合成回归已覆盖一次更新后恢复的参数、矩、计数与选中权重一致性。

联邦客户端在每个成功本地更新后保存active状态和step。若中断发生在最后local step后、client结算前，恢复后跳过已完成步骤并仅结算一次delta。client计数、通信量及加权delta在同次快照持久化。服务器在全部client结算后统一更新；服务器更新及当轮验证完成才写新的round快照。此前快照仍保留未更新global和完整delta，恢复后重新完成该轮，不会在已持久化global上重复加入同一delta。

FedAdam的m、v、step保存于独立CPU state，旧state及weighted delta均不被其函数原地修改。全局更新完成后才能清零weighted delta。原始参数tensor与moment状态没有共享可变存储。

## 两条source选模路径

proxy每轮计算四个完全留出source的电池等权MAPE，再四域等权。checkpoint在1e-12容差下保留更早轮次，update0不参与。

formal主checkpoint轮次从同一方法、架构、fold和seed的proxy结果转移。formal的seen-source point-weighted MAPE持续记录，主selected只有达到预先登记轮次才写入。第二条seen_validation_selected独立采用完整200轮中的原point-weighted source-validation规则，两条路径各有独立权重和预测归档。

两个track共用同一次训练。它们增加选模与评价队列，不增加模型训练数量，不能根据target二选一。formal主checkpoint当轮的seen-source分数仅用于日志，该字段与proxy四源分数的含义应在汇总表区分。

## 控制器等待及完整性

controller先等待全部八个SGD四格候选与两个Adam候选terminal，再决定公共SGD学习率和Adam学习率。公共SGD按四格候选best proxy分数平均比较。FedAdam两个server学习率候选全部terminal后才选server学习率。

pending列表排除所有已经attempted的单元，包含仍active的worker，避免同一unit重复启动。失败候选进入已失败状态，只有成功且身份一致的回执参与best candidate。一个四格组合必须全部成功才能参与公共学习率竞争。source choices只依赖source回执。

3407保持2024选定超参数，独立运行其proxy来确定自己的选模轮次。每个成功proxy生成一个formal身份，记录proxy receipt SHA。控制器仅在36个formal全部完成后产生完整主source选择文件。失败或未完成任务对应STOPPED_WITH_FAILURES，数量不足不被当作完成。

## 预算核算

三折双种子的36个formal含18个集中单元与18个联邦单元。54个proxy含27个集中与27个联邦单元。

| 类别 | optimizer更新上限 | client-batch梯度上限 |
| --- | ---: | ---: |
| 36个formal | 720,000 | 1,296,000 |
| 36个tuning proxy及18个confirm proxy | 648,000 | 1,080,000 |
| 主矩阵合计 | 1,368,000 | 2,376,000 |

主矩阵样本呈现上限为76,032,000。FedAvg与FedAdam另记每轮server update，不能把server update与本地optimizer update混加后仍用同一含义。conditional generic controls最多18个proxy，其额外360,000个本地更新和梯度batch单列。

## 成本口径与证据限制

发现一项需在最终报告保留的计时边界。`snapshot`在`atomic_torch`返回后重新设置计时起点，因此receipt中的training_seconds排除了checkpoint序列化与写入时间。该值适合记录计算／验证区间累计。端到端实际worker墙钟应另从controller的started_unix和completed_unix计算，并披露15秒轮询粒度。这个差异影响效率解释，当前没有要求改变训练计算或推迟启动。

本审阅没有独立执行CUDA恢复故障注入。全模型真实selected前向重放、源评分数组复算、全部90个单元和双track完整性必须在结束前检查。只读静态审阅对公式和状态机判断的置信度为高，对将来真实工程完成和预测改善不作保证。

## 审阅源码身份

| 文件 | SHA256 |
| --- | --- |
| common.py | f7c8ba898783477d3449b3ad574bac7542eebbafffb9ded49ea70359ec89856c |
| train.py | d4261fb4abf0785a04daa636e34c6cf02e046dcbfe63e6183c3bbeb745ece5cc |
| controller.py | 6b15b512ec14b847205c18f0589f1a96a4e05917d80efa7543677eee3545e9ce |
| optimizers.py | 0da734dc0f00b27c38de3041405f0710c56afd9dfe45d4d4d4d5aec04f775297 |
| prepare.py | 8eb5560af7e6ab897e2a02dc1a65270739f1c934f775dcb4d618a4dca6bbd5f6 |
| test_train.py | 8cfe60ab2a39bbd13c7ae29d56d18de0a39caec2c1c5cdb0e71ebc9bb1138db1 |

本地`TRAIN_SYNTHETIC_ACCEPTANCE.json`记录5项PASS、错误与失败均为0，绑定的train、common和test_train三个SHA与上表逐项一致。该回执的真实训练及source／target读取数量均为0。
