# N2R deformation 分支报告

## 比较对象

R1 与 R2 只改变第二分支输入：R1 使用相同的绝对曲线，R2 使用前 1–5 个观测周期均值构造的前三个 raw 通道差分，坐标通道原样复制。共享 GlobalConv 和 morphology projection，后续 history、decoder、loss、optimizer 与数据协议相同。

## 结果

- R1 平均 macro MAPE：1.9665571143%。
- R2 平均 macro MAPE：1.9039031186%。
- 平均 R1→R2 增益：+0.0626539956 pp。
- 正向折数：1/4；HUST +0.3486943 pp，ISU_ILCC -0.0101499 pp，RWTH -0.0263947 pp，MATR -0.0615337 pp。

## 判断

平均值为正不足以通过预注册 Gate D，因为要求至少 3/4 折为正。因此不能声称 deformation 信息在当前协议下具有跨折稳定的预测增益。R2 表示分支本身是非同一的：四折 absolute/second cosine 约为 0.621–0.745，而 R1 约为 0.99967。这证明实现产生了不同表示，但不证明表示对应某个物理状态或电化学机制。

## 风险

当前为单种子开发筛选，R2 的折间方向冲突明显。raw deformation 分层是验证集内的后验描述，不能替代预注册全局门槛，也没有用于训练或调参。
