# 人工资格实际结果

2026-10-21。固定锁在PCSA commit `982d49dafb55e63968dc4b525dd6d59633c2564b` 发布并核远端后，单次执行完成，无模型失败或重试。结果为**PASS_ARTIFICIAL_QUALIFICATION**，不是电池误差结果。

- 4/4人工context完成；17/17predict、136/136根模型forward完成；0优化更新、0禁用网络/学习尝试，4次实际参数冻结。
- 单行、480行批、逆序、固定同伴历史/合法计划压力的受检query最大Ah差`5.69969413888316e-8`；HO整批落盘重放最大差`3.8743019015186064e-8`，均低于事前`1e-5`。
- 实际参数及浮点输入FP32，autocast/grad关闭，加载/拟合/预测/恢复的参数哈希不变。实际config为features_per_group2、训练侧归一化True、used-feature缩放True。
- 78.6059秒；峰值allocated1,178,094,592 bytes、reserved2,304,770,048 bytes。这是本机有限人工调用成本，不是正式预测成本或外部预训练成本。
- 真实电池产品、目标标签、正式context、额外8例和outer读取均0。原qualification首次prepare锁仍未执行，不回写为PASS。

有限人工实例通过不能证明所有输入的query独立。静态发现的used-feature全行计数路径仍存在；正式协议另用只读hook核实际训练/full计数一致，不修改官方输出。Windows Torch实际提示未编译flash attention，保留告警，没有更换计算后端或精度。

优势是固定默认权重在现有GPU可执行、数值和持久化边界获得实证。风险是人工支持范围有限，资源与电池效果尚不可混同；正式12-context开始前仍需冻结其代码、输入角色与完整执行锁。本结果不构成模型创新、泛化或因果证据。
