# C-v1 L1 sidecar：独立静态审查

2026-10-21。只读新旧源码、测试定义和协议；没有导入runner、构造优化器、执行人工suite、prepare、读取训练数组、训练或Git写操作。**本次未发现阻止执行的实质性偏差。** 这不是新增测试通过、真实训练完成或结果复算。

对照旧`train_unit`逐段核实：

- 新8单元严格来自原四任务×42/3407的BS_MLP；旧8个MSE的source完成/复算、公开receipt及完整私有工件SHA绑定，不能换旧最好seed或重新训练MSE。
- 同一旧数据加载、query索引、mask、encoded目标、S100/z100、factory、初值hash及anchor；Python/NumPy/Torch种子和独立shuffle generator保持一致，共有epoch逐项核旧shuffle hash。新增文件复制、哈希与记账不消费训练随机流。
- 有效query点分母、空batch跳过、FP32 CPU单线程、batch32、AdamW(.0003/.0001)、clip1、40epoch上限、patience10、dense source-validation MAE严格改善选模相同。科学改动为`error.square()`变`abs(error)`及相应训练日志。不是直接优化dense/逐电池/等域MAE；梯度、权重及停止epoch可因新loss改变。
- 锁绑定新代码/测试/协议、原锁与工件、数据相对路径/哈希、scaler及初值；环境漂移停止。单次CLAIM、非完成receipt/残留尝试拒绝重入；只有已完成且全部工件hash通过才跳过，未发现自动训练重试路径。
- 选中checkpoint重新创建模型恢复、验证query/mask一致；其算法仍复用原forward/评分器，不是第二套独立数值实现。source训练入口不读取inner/outer，协议另允许全部source完成后的已暴露inner描述评估，不能误写本文件已经实现或执行了该步骤。
- 公共锁/receipt仅相对task路径、SHA和聚合风险；`data_root`、scaler实值、逐电池标签/预测和权重均为私有工件，失败异常正文也仅私有。没有从新代码发现私人绝对路径或个体身份写入公共结果的路径。

优势是固定同信息直接模型的单一损失敏感性对照，复用旧MSE而不重做搜索。限制是source-validation已反复开发、query/dense目标不同、两种子及代理标签风险；本审查没有验证实际8单元身份或运行后的数值。结论置信度：静态控制流程高，实际运行一致性须由新锁、账本及后续复算证明。

| 已审文件 | 本地原字节SHA256 |
|---|---|
| 新runner | `685e78feb25d1d818176567367177b08ef12037ef6944a22fed7416cef923fee` |
| 新测试定义（未执行） | `61ced80c7ffe7f2efbd5785e19ccea44512fbdf7661967bee598610f76865c89` |
| 新协议 | `1189e784a55d95bc378c5dab57421b0a9cabdf8e473174361850772fd8d492db` |
| 原MSE runner | `2cc23b9b15325c7cd6f1e796807c454c2bf878851ce21a6a2cd0c68217761de3` |
