# VIQ响应特征、双视图与职责路由的分阶段协议

## 状态与边界

本文件固定候选集合、顺序、预算、选型规则和解释范围。它属于执行前协议，实际完成数量和性能由后续工件证明。
原始任务依据为`research/srsr_viq_physics_design_v1/RESEARCH_AND_EXPERIMENT_PLAN_ZH.md`。
新代码与所有新产物使用`viq_physics_response`独立目录。

V2原锁、运行、权重、报告及评价顺序保持各自封存身份。用户最新授权允许本轮准备与增量CPU验收并行推进。
旧V2目标成绩不参与本轮选型。历史F0仅在source身份匹配后作为开发参照。

输入为冻结576块电池的前100条retained provided records，两个phase index保持0/1。
严格物理100圈、全队列充放电角色、SOC、真实日历时间及化学损伤状态均缺相应认证。
真实SOH、SOH100、dataset ID、温度、材料、协议和未来有效长度均不进入部署输入。

## 增量特征与视图

复用已经认证的原VIQ/point mask、LODO及合法标签支持。增量P0只读取现有前缀缓存，原始供应PKL重新审计次数为0。

固定bank为26个值与26个availability。

| 列 | 内容 | 资格和来源 |
|---|---|---|
| 0–11 | 两相位各六维响应描述子 | 现有连续近恒流、方向、跨度和mask资格 |
| 12–13 | 两相位二阶signature signed area | 相对电荷进度坐标，保留单位与代数冗余审计 |
| 14–19 | 原ICA六值 | 复用已认证V2原值与availability，不重调峰值规则 |
| 20–25 | 原DVA六值 | 稀疏可选组，保留缺失、支持和反例 |

F1为core12，F2为core12+area2，F3为core12+ICA6，F4为core12+ICA6+DVA6。
每个source context只用source-train拟合统一26列robust scaler，再由模型切入指定family。
永久不可观测G3不进入新bank或常驻参数分支。单域DVA缺失保留为缺失状态，整轮与F4候选继续按登记执行。

level保留当前值，reference取允许前缀内该特征首个有效记录。
innovation使用previous-valid retained-record observation差，记录两次有效观测的间隔，数值不除以间隔。
second difference要求三个相邻retained records均有效。这些量的坐标是记录轴。

阶段FEATURES使用原R与旧自参考N，并普通融合新响应描述子。
阶段VIEWS及以后使用原R与新charge-progress shape_N，后者为归一化V响应、片段电流尺度归一化和相对Q进度。
资格失败时shape数组的mask为0。路由遇到无shape支持的patch时使用ordinary R-selector计算分支，此项fallback明确记录。
R保留原storage/grid_time的150个位置，shape_N重采样为统一xi150点。
网络按15个patch序号进行条件化，两视图同序号patch对应相同物理片段或SOC的关系尚未认证。
该视图用于可观测条件化，重采样方案按登记保持固定。

`N_ONLY`保留shape token及所有配置共有的观测描述子。
共同描述子的level仍可能提供绝对电荷/能量尺度，因此该对照隔离的是token输入视图，绝对尺度全部移除的解释尚未成立。
新选择路径可读取absolute response descriptors，旧SR111的共同缩放局部核不变性在本轮没有直接继承。

## 有限训练矩阵

所有开发单元使用seed2024及四个冻结source-internal contexts。
固定顺序为FEATURES、VIEWS、ROUTING、LOCAL、CROSS、DECODER。

| 阶段 | 有限候选 | 逻辑评价单元 | 已登记严格复用 | 新训练上限 |
|---|---|---:|---:|---:|
| FEATURES | F1、F2、F3、F4，旧R/N普通特征融合 | 16 | 0 | 16 |
| VIEWS | R_ONLY、N_ONLY、FUSION、ROUTE | 16 | 0 | 16 |
| ROUTING | 000、100、010、001、110、101、011、111 | 32 | 111复用上一阶段ROUTE的4个单元 | 28 |
| LOCAL | MAMBA、TCN、TCN_MAMBA | 12 | MAMBA复用已选路由的4个单元 | 8 |
| CROSS | MAMBA、GRU、TRANSFORMER、MLP | 16 | MAMBA复用已选local的4个单元 | 12 |
| DECODER | FLOW、QUERY_MLP、ODE | 12 | FLOW复用已选cross的4个单元 | 8 |
| 开发合计 | 26个阶段候选角色 | 104 | 至少16 | **88** |
| 十域确认 | 最多3个distinct config，10fold×3seed | 最多90 | config身份重复时合并 | **90** |
| 新训练总计 |  |  |  | **178** |

单job最多4000次成功更新，总新增成功更新上限712000。
科学负结果和跨零区间保留，CI不单独作为取消后续登记阶段的门控。
增量P0发现真实工程失败、泄漏或所称物理特征不成立时先修复并保留失败证据。
固定资格下的缺失由mask表达，普通统计proxy不能填入后继续沿用物理名称。

FEATURES使用的legacy_N与VIEWS的新shape_N是不同计算图，因此各自16个训练单元具有明确身份。
ROUTING的000固定R内容，普通selector读取R与joint descriptors。
VIEWS的FUSION让内容与selector都读取普通融合，000与FUSION具有不同计算依赖。
ROUTING的111与VIEWS的ROUTE只有在完整执行身份相同后复用。

TCN-only删除局部SSM，使用活跃的raw+shape+joint ordinary fusion和真实TCN。
其canonical config为FUSION/000，属于local-encoder family整体对照。
TCN_MAMBA对两个视图共享TCN预编码后保留局部Mamba职责路由。
各家族参数数量、活跃梯度、成本与输出支持分别实测，闲置参数补偿数量为0。

## Source-only选型与动态锁

每阶段全部候选在四个context完成source训练及source-validation checkpoint选择后统一选型。
度量为K100 source-validation native point-weighted MAPE。
先得到每个context的风险，再对四个context算等权算术均值。
同context不同候选的评分支持哈希和合法评分点数必须一致。

所有候选、所有context的记录必须齐全。风险容差为1e-12，落入最小风险容差的候选按事前顺序选择。
顺序使用上表候选排列。ROUTING的000也有获选资格，保留其可能显示职责路由尚无收益的结果。
VIEWS完整成绩保留，其winner具有开发阶段含义，最终控制模型另行固定。

inner标签只在所有source配置选择、最终确认配置、checkpoint及必要source诊断封存后统一评价。
source-inner context名称中的inner只标识冻结任务，其inner评分不进入阶段选型。
target同样延后到本轮完整source封存后统一访问，历史研发曝光继续披露。

canonical config只有六个字段。

```json
{
  "feature_set": "F1",
  "view": "ROUTE",
  "route_bits": "111",
  "local": "MAMBA",
  "cross": "MAMBA",
  "decoder": "FLOW"
}
```

config SHA使用字段排序、紧凑JSON及末尾换行的UTF-8字节。
arm为`CFG_<SHA前12位>`，seed是独立字段。
复用还要求context、seed、source合同、scaler、完整未训练初值、训练算子、模型语义身份全部相同。
相同配置名或参数量本身尚不足以复用。

每stage独立spec/binding/execution lock，保持`spec_sha256/code_sha256/initializations[arm/seed]/data_manifest_sha256`字段。
后stage的候选配置根据已封存的前stage source选择生成，这种有界条件式展开已事前登记。
stage manifest分别列出新训练单元、逻辑单元和复用指针，复用保留原unit和原权重身份。

## 十域确认与主要比较

最终最多三个候选角色如下。

1. `PHYSICAL_FEATURE_CONTROL`固定为阶段VIEWS中的FUSION，使用已经选出的feature family及新shape_N。
2. `RESPONSIBILITY_ROUTE`为完整八因素矩阵的source-only winner。
3. `ENCODER_DECODER_PIPELINE`为顺序local/cross/decoder比较后的source-only winner。

第一个控制模型的固定选择保证与路由模型的观测信息和shape视图可比。
阶段FEATURES的legacy fusion只用于特征筛选及四context开发报告。
最终角色按完整canonical config SHA去重，重复角色引用同一配置和确认结果。
确认采用原十域LODO及31415、2024、1234三个种子，seed2024的开发训练仍不能替代不同source数据合同下的确认训练。

唯一主要比较是十域等权MAPE的`R(route)-R(fusion)`，负值有利于路由模型。
encoder/decoder pipeline比较属于预先登记的层级次要与描述性证据。
原SR111/R0的30个认证模型作为强历史参照复用，训练新增0次。
两阶段筛选产生的最优配置仍需报告来源、seed和近远端代价。

## 训练与报告

复用原AdamW、3e-4学习率、0.01 weight decay、FP32、effective batch32/microbatch8及原BOTH合法监督分母。
主前缀K100与K40/60/80辅助前缀轮换保持原合同。
update0不参与从头训练的选模。每100成功更新验证，沿用1500步后的耐心规则和最早2500步停止。
query仍为原128点与dense合法评分，坐标称retained-record/query offset。
新损失、第三组开发seed、时钟边界搜索和按目标域选择网络均不在登记范围内。

必须保留MAE/RMSE/MAPE、逐域逐种子、六窗口与同电池近尾结果，以及参数量、训练成功更新、样本访问、时间和GPU显存。
效率分别报告CPU特征提取、GPU模型前向及端到端成本。
局部核、Δ/B/C、梯度及缺失支持的诊断使用冻结source-validation样本，真实化学状态辨识仍需独立证据。

优势是有限阶段预算、同信息路由控制、严格身份复用及独立source选择。
风险是顺序筛选可能遗漏交互最优解、单开发seed的选择噪声、观测资格的来源差异，以及十域与三个种子的历史曝光。
这些边界与负结果随最终报告保留。
