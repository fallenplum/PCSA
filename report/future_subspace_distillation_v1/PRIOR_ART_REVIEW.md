近邻核对采用原论文和官方页面，核对日期2026-11-06。本轮不扩大冻结架构或训练矩阵。

- [Karlsson等，AISTATS 2022](https://proceedings.mlr.press/v151/k-a-karlsson22a.html)：训练时特权时间序列、测试仅基线信息；其样本效率推导有特定线性高斯动态与固定时距假设。[全文§2–3](https://arxiv.org/html/2110.14993v2)不能直接推导本轮电池跨域收益。故未来特权监督不是首次提出。
- [TimeKD](https://arxiv.org/html/2505.02138v1)：IV-B教师使用ground-truth prompts；IV-D通过attention相关和特征Smooth-L1监督学生。FSD-ISO是简单统计代码模仿控制，不是完整复现TimeKD。本轮没有LLM或prompt，方向矩阵来自每电池实际合法未来支持。
- [LatentTSF，ICML 2026官方收录](https://proceedings.mlr.press/v306/yang26y.html)：[§3.3–3.5](https://arxiv.org/html/2602.00297v1)采用逐时刻autoencoder与冻结latent空间预测。本轮保留原SOH主监督和Flow，不把逐点latent预测更名为创新，而研究曲线级部分观测8维代码辅助监督。
- [Probabilistic Conformal Distillation，NeurIPS 2024官方摘要](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3fb97beb678a1c46bf25f40b3a8c6f98-Abstract-Conference.html)：指出完整/缺失模态之间信息不对称时强制精确对齐的限制。本轮未实现其多模态概率/关系蒸馏，不声称是PCD复现；本次只核验其官方摘要，未把其PDF方法§3.2称为已精读实现。

PPCA、线性高斯后验与masked EM为经典统计工具，公式本身不主张原创。本轮候选差异在source-only合法部分曲线教师、按模型内观测信息矩阵监督、预测代码实际参与原Flow参数生成的具体组合。尚无完整新颖性证明，不写首次、真实物理状态恢复或普适泛化保证。

对比旧CT：没有patch对应、区域状态搬运或位移分支。对比旧PG：没有student输出Jacobian、隐式优化或预测几何投影。对比旧observer：不恢复measurement/gain/generator_h。教师不进入部署state_dict，新增code只由合法前缀预测。以上是实现差别，不意味着本轮已获得收益。
