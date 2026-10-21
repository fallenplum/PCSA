# EIS产品V2同刻裁决人工验收

2026-10-21。仅人工数据验收；真实prepare、缓存数值解析、PRODUCT数组加载均未执行。新ZIP成员读取、模型fit、scaler fit、context、forward、优化更新及Git写操作均0。原V1 STOP及其工件没有修改。

## 实际测试与范围

最终实现执行`python -m pytest tests/test_qualify_eis_clock_ties.py -q --basetemp .cache/autonomous_research_20261020/eis_clock_tie_synthetic_tests_final`，**16/16 PASS，0.57秒**。此前草稿同16项曾通过0.79秒；随后补充对实际返回缓存body的长度/SHA检查，再运行本最终验收。两次均仅人工数据、0fit，不是两次真实资格执行。

测试包含：原行原时刻不变且等时刻仍各参与样本中位数；恰一同刻允许、任意回退/无同刻/多同刻拒绝；单连续负电流且ox/red=0 run；缺字段/非有限/负容量/歧义run拒绝；零容量有效；只有固定周期四个primitive条目允许变化；前缀/当前EIS及其余primitive字节保持不变；两份原末周期无观测位置仍缺失；整体24块及原48query门槛不变；不改源V1工件；prepare禁止数组加载；锁定source身份漂移停止；解析失败保留阶段、异常及CLAIM且不加载PRODUCT；单次执行；公共LF和隐私边界。

人工完整流程由现场生成的1,988行缓存和人工24块产品组成，只重新解析一个缓存角色，11,928个float标量；随后一次人工PRODUCT加载及冻结builder支持重算。此数字属于测试，不是已经发生的真实V2读取。最终源资格、支持数及后续108次拟合是否启动，仍等待主代理审查、锁发布及单次真实run，不用测试结果替代。

## 实现身份

| 文件 | 本地原始字节SHA256 |
|---|---|
| `scripts/autonomous_research_20261020/qualify_eis_clock_ties.py` | `988c7d7450429e3d70b5e2ffff660a230cfd4ee4fe96ce2d0e47a5a56778bb22` |
| `tests/test_qualify_eis_clock_ties.py` | `fbc9aa2f8bcf08b2c81de670e26f21dc6b66caef6bbf9aec9a1462f2c55e5f4e` |
| `report/autonomous_research_20261020/EIS_SOURCE_PRODUCT_CLOCK_TIE_PROTOCOL.md` | `4df77e322925c693e3370a385aeba61b8299d9b6423ad47cacede6553977e0cb` |

prepare绑定协议列出的六份原V1制品SHA、固定角色和冻结builder/parser，再保存新`PRIVATE_LOCK.json`及公共`PRODUCT_PREPARE.json`。run从原角色账本确认cell/block/step/cycle，独占CLAIM；缓存体在解析前再次校验长度和SHA。新私有`ADJUDICATION.json`解释唯一覆盖，不改写V1失败账本；该账本及CELL_METADATA按原字节复制。新产品回执明确`source_v1_status=STOP_FIXED_SOURCE_DATA_PRODUCT_QUALIFICATION`和新`assumption_version`；旧CRC/数值解析计数单列`source_v1_*`，不能算作V2新增检查。

## 结论边界

优势是只重新解释已锁定的一个时间无积分摘要角色，并验证其它primitive信息不变；没有扩大样本或未来输入。风险是修订发生在已观察支持失败之后，以及等时刻多行仍具有逐行采样权重。仅允许本项目已声明的中位数/末提供容量规则；不声称作者所有操作特征均不依赖时间，不认证物理时钟、积分暴露、标准SOH或线上未来计划。即使实际V2通过，也不能倒称strict-clock V1通过或声称EIS预测增量成立。
