# source标签与预测头范围兼容性结果

**SambaMixer的[0,1]输出闭包与这套source合法SOH标签存在真实冲突。全部20个source上下文的query、anchor及dense评分支持均包含高于1的标签，低于0的数量为0。**

## 原始证据

已完成十折train与val共20个固定上下文。调用target、模型forward、反向与optimizer的次数均为0。按原FP32执行0.8加0.2乘encoded后用FP64累加，沿用原source合法mask。

SOURCE_HEAD_RANGE_AUDIT.json的SHA为`1d56971cee54a27d552527398f8a8064b2c87df4042fbeaa1305d41aa0baee2a`。范围下界依据末端Sigmoid的闭包[0,1]计算，保留每个监督点最优取值的乐观假设。

## 十折上下文汇总

下表把各fold的source上下文累加。点数与电池数均为出现次数，重叠source数据继续按其上下文记录。

| 角色 | 支持 | 合法点出现次数 | 高于1的比例 | MAE下界 | point-MAPE下界 | cell-MAPE下界 |
|---|---|---:|---:|---:|---:|---:|
| train | query | 93,051 | 16.7811% | 0.00672048 | 0.633676% | 0.314249% |
| train | anchor | 4,590 | 28.6275% | 0.01097506 | 1.024393% | 1.024393% |
| train | dense_score | 3,494,214 | 16.5526% | 0.00662786 | 0.625201% | 0.299220% |
| val | query | 9,036 | 15.5378% | 0.00526210 | 0.498856% | 0.332711% |
| val | anchor | 486 | 31.4815% | 0.01203720 | 1.125966% | 1.125966% |
| val | dense_score | 337,689 | 15.1089% | 0.00509198 | 0.483183% | 0.314922% |

source验证dense评分的逐fold point-MAPE下界为0.110079%–0.689272%，native MAE下界为0.00113970–0.00726778。各折名称表示其LODO任务身份，统计对象为该折source池。

## source验证中的来源差异

重复出现的同来源统计逐项相等。下表每来源只列一次，覆盖该来源仍处于source池的折。

| source来源 | 电池数 | 合法dense点 | 高于1的点 | point-MAE下界 | point-MAPE下界 | cell-MAPE下界 |
|---|---:|---:|---:|---:|---:|---:|
| HUST | 4 | 6,025 | 3,367 | 0.02575271 | 2.433601% | 2.383811% |
| ISU_ILCC | 14 | 14,291 | 790 | 0.00155521 | 0.148186% | 0.413823% |
| MATR | 10 | 4,780 | 0 | 0.00000000 | 0.000000% | 0.000000% |
| MICH | 3 | 708 | 0 | 0.00000000 | 0.000000% | 0.000000% |
| RWTH | 5 | 2,825 | 0 | 0.00000000 | 0.000000% | 0.000000% |
| SNL | 3 | 1,227 | 6 | 0.00000676 | 0.000675% | 0.000372% |
| Stanford_2 | 10 | 6,027 | 1,506 | 0.00226683 | 0.223744% | 0.230572% |
| Tongji | 7 | 1,638 | 0 | 0.00000000 | 0.000000% | 0.000000% |

HUST source验证集4块电池的有效anchor均高于1，anchor MAE下界为0.07849866、MAPE下界为7.258525%。Stanford_2 source验证集10块电池的anchor均高于1，对应下界为0.01491590和1.465872%。其余来源与每折query、anchor、dense明细保存在CSV。

## 结论与限制

- 该上界约束是SambaMixer在当前native SOH任务中的实质表达限制，训练query和anchor都受到影响。原source选模point-MAPE也具有正的不可达下界。
- 这些数值为仅由范围约束推出的保守下界。实际模型还受表征、优化、轨迹耦合和迁移误差影响，当前未计算它们在观测误差中的占比。
- RUL-Mamba的SOH末端为Linear，内部SE的Sigmoid仅参与门控。当前范围结论不能用于解释RUL的跨域误差。
- MambaSL官方源码SHA已核验，所有返回路径都返回线性logit或其池化结果；gating的Softmax只加权token logits，末端无固定[0,1]限制。完整静态证据另见HEAD_RANGE_STATIC_AUDIT。
- 本次复用冻结source合同，保留原标签、网络和训练结果。没有据此修改头、删除标签或追加训练。

## 证据强度

source范围冲突与保守下界的置信度高，依据认证source数据及独立原评分算术验收。其对未知来源风险的定量解释仍待对应模型误差证据。

## 交付

SOURCE_HEAD_RANGE_BY_CONTEXT.csv含60行，逐fold、role及query/anchor/dense保留支持与三种聚合。SOURCE_HEAD_RANGE_BY_SOURCE_DOMAIN.csv保留相同上下文的来源分层。SOURCE_HEAD_RANGE_CONTEXT_POOL.csv为上述六行上下文加权汇总。
