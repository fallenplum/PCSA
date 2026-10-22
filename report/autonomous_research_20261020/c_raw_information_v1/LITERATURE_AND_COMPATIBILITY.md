# C原生RAW条件增量资格：文献与实现相容边界

2026-10-23。本轮新增有界原文/静态源码核对和旧报告对齐，没有读取真实电池数组、权重，未执行作者代码、拟合或优化。本文件不是NCF立项、执行锁或性能结果，也不是2026年领域全面检索。

## 本轮确实核到的NCF

Nzoyem、Barton、Deakin，ICLR 2025正式论文 *Neural Context Flows for Meta-Learning of Dynamical Systems*。[正式入口](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f3398b76d17792893ce6d4f660546353-Abstract-Conference.html)、[正式40页PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/f3398b76d17792893ce6d4f660546353-Paper-Conference.pdf)。实际读取§3、Alg.1–2和Appendix A.5相关正文/公式；未逐页精读全部附录或独立核论文数值。

原文把相关环境的轨迹组织为共享向量场和环境context；训练用context方向Taylor展开交换环境信息。适应时固定共享网络，只用新环境的支持轨迹优化context，并关闭跨context Taylor展开。它需要合法支持轨迹及相关环境结构；不是仅凭网络名字保证单条电池前100记录可识别物理退化。其优化收敛论证也不是电池长程误差或跨体系泛化保证。[§3及A.5](https://proceedings.iclr.cc/paper_files/paper/2025/file/f3398b76d17792893ce6d4f660546353-Paper-Conference.pdf)

官方访问日`main`的[learner.py](https://raw.githubusercontent.com/ddrous/ncflow/main/ncf/learner.py)已核共享NODE/context容器、`SelfModulatedVectorField`的0/1/2阶JVP分支、关闭self-modulation及环境loss聚合；[trainer.py](https://raw.githubusercontent.com/ddrous/ncflow/main/ncf/trainer.py)已核交替更新与`adapt_bulk`只更新context的路径。没有固定论文实验提交、运行依赖或复现训练，因此不能写“官方实验已复现”。

可借的思想是**跨context约束共享函数如何变化**；它与给token乘一个条件向量不相同。但电池年龄演化、未知后续负载及不完整观测，不自动等同于原文保持环境参数的状态轨迹。context既可能代表测量/协议，也可能包含预测相关个体差异；当前不将其命名为LLI/LAM/温度，不承诺唯一物理辨识。缺少机理真值不禁止观测分布下的条件预测，只限制可写的机理结论。

DCL当前—下一状态对比约束已在旧[输入—响应方法审查](../INPUT_RESPONSE_DYNAMICS_METHOD_REVIEW.md)中讨论；本轮未重读其原文/代码，不将它或跨context概念写成新发现。SAED3的latent rollout、N46的前缀辅助及N36的参考交互同样保留已有覆盖和停止决定。

## 为什么先做RAW给定容量历史的资格

当前问题是给定完整容量历史H和共同支持描述M后，早期数值参考R及自身变化D能否增加未来容量预测价值。若D在同监督、预算、源验证选模及强函数控制下没有稳定收益，不能以NCF更先进为由直接解释成“需要更复杂动力学”。负结果只限制本轮摘要和直接函数类，不证明完整RAW无信息；阳性也不证明必须递推、必须context元学习或已经形成新颖性。

R/D比较仍包括表示尺度、缺失支持和优化条件：M仅是支持摘要，不是完整point/record mask。D按有支持record等权，而部分M按点coverage平均，故不能声称M完全消除了所有协议/支持解释。派生z-score和常数列删除仅使用对应source-train，H保留原数值；它们必须在真实训练前落盘并冻结，不能按val或结果调整。

## 与旧HCLD的实际差别

已只读旧`report/hcld_v1/RESEARCH_REPORT.md`：旧轮七组×四任务×两种子完成56个source fit，最大300 epoch，以MAPE选模，曾统一评分已暴露inner。B_R只有RAW和anchor，B_CAT/H系列才共享完整S+RAW；旧B_R/B_S差值不能单独回答RAW给定完整历史的条件增量。旧主候选不晋级及其负结果保留。

本阶段使用同一C-v1原生RAW、容量代理和划分，不嫁接旧L：四信息组、两种子、四source任务，共32次直接MLP拟合，上限40 epoch，按source-validation主MAE选模，另绑定已完成强H/Ridge参照。参数仅约匹配，全部结构/初值不宣称相同；不是旧HCLD逐位复现，也不是第一次研究RAW。已有开发暴露不会因另开任务或split消失。

C是`max(Qd)/(prefix-static nominal×DoD)`提供容量比例，可能受运行窗口与协议影响，不是统一RPT或不可逆健康真值。仅在这一明确目标下检验条件预测，不要求额外机理真值才允许探索；也不以两组共享风险声称上游风险抵消。

## 静态工程复核范围

本代理已读新features/model/common/prepare及协议，未运行真实prepare：source文件与旧锁/manifest/provenance/scaler绑定；只加载train/val；派生统计仅取train；四组嵌套列、共同head初值和参数预算有检查；每组训练加载派生NPZ时核文件hash。未见新的数据角色或scaler来源阻断问题。

prepare登记两份scaler制品hash；最终静态回读确认，common的`load_unit_data`已在每个单元加载前核`derived_scaler.npz`及`original_C_scaler.json`副本，再核派生train/val NPZ。公开发布限本阶段聚合路径；原始值、标签、权重、scaler数值和身份仍私有。实际prepare、训练和远端SHA不属于本次静态验收。

runner完成后又作一次有界静态回读：32个注册单元与source角色、40epoch/10patience预算、固定seed随机排列、有效query分母、主MAE严格选模、checkpoint/RNG/逐批消耗及完整预测保存、重建恢复和逐单元发布后推进均有明确路径；失败/部分单元与发布失败不自动重试。空query批跳过并登记，不虚计优化更新。复用旧C的dense/评分帮助函数只读了接口及state hash适配，没有开展全栈重审；同实现checkpoint恢复不替代独立指标复算。未发现新增阻断问题，也未将静态可达路径写成已执行的成功证据。

优势是把高级机制前的同信息证据缺口具体化；风险是摘要损失、函数类和优化差异、容量代理语义以及历史开发暴露。对已读公式和静态信息路径置信度高；对NCF迁移的收益与论文新颖性没有确认。
