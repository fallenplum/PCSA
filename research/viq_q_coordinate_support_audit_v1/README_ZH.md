# 现有VIQ的Q坐标与观测支持审计

冻结576块、10来源、前100条provided records。输入仅VIQ及原point mask，标签解码、模型前向、优化器更新、scaler重拟合均为0。相位命名来自现有C生产代码，仪器极性、物理循环和SOC认证的边界见中文报告。

主坐标为原Q、每记录相位首个有效Q平移、每记录相位观测极差归一化。首末净跨度另作敏感性。支持采用原mask相邻有效点的正长度Q区间，不填缺口。完整记录、80%记录、全电池与80%电池分母均可追溯。

主审计22项合成测试通过，全115200条记录完成独立复算。严格覆盖补表在主审计后登记为描述性汇总，复用主几何定义，后处理代码与完成回执单独认证。

结果入口为report/Q_COORDINATE_SUPPORT_AUDIT_ZH.md。私有逐电池、逐记录与支持集合保存在本地E盘。公开包包含代码、规格、聚合与认证摘要。

## 复算

输入使用授权的PREFIX_INPUTS.npz，SHA256为6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767。创建独立空工作目录，按本包相对位置复制scripts、report/PROTOCOL.json和report/EXECUTION_LOCK.json，保留原文件字节。原results与补表规格作为历史证据保存于当前公开包。

在新目录中运行NumPy环境的Python，执行scripts/run_audit.py，传入--input、--private-output、--workers 4和--expected-lock。锁SHA为f571a005853cb61326f5ba0f121cf7915925a304c6a343e24fd4a7dab7b4cb10。各后处理工具的参数由--help给出，运行回执包含实际耗时和输入身份。

该审计提供现有缓存的描述性证据。逐记录归一化的包络宽度1属于构造性质，SOC和真实电化学状态的物理标定仍需独立证据。
