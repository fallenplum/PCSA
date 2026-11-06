本轮仅更换FSD-SUB的目标函数，网络图、105941个参数、旧私有初始化key、各seed全部未训练张量、原BOTH损失和40个旧selected身份原样保留。8个折/seed身份实际只涉及两个独特初始化归档，并按折重复绑定，不伪称8个不同随机初值。旧SUB忠实于旧方案，本轮不是修复已确认实现错误。

新目标(u^T C u−2u^T mu)/8是冻结工作模型z|X~N(u,I8)、Y_O|z~N(m_O+B_Oz,sigma2 I)的边际Mahalanobis二次项减去label-only常数后按8缩放。通过观测空间R=B_OB_O^T+sigma2 I的FP64对称求解检查自然参数，没有求C逆、伪逆、裁特征值或重新拟合teacher。C与mu沿旧模型规范，均只在loss或source诊断中使用，部署仍是预测u经原Flow读出，不是Bu+m。

相同代码坐标Hessian不代表相同网络Hessian、梯度范数或优化轨迹。实际梯度作用量用固定步1、2及每100步的两个只读VJP获得，复用已经执行的主/辅助forward图，不增加随机前向、调试更新或优化器更新。每个VJP也记入额外反向开销；不声称与旧SUB精确等计算量。负证据项是常数约定，未clamp或取绝对值，不与旧SUB训练总loss作优劣比较，source选模仍只按K100 native点MAPE。

source证据诊断在全部新source选模封存后、target评分前固定执行。两种支持均预先登记：source-val全部合法且teacher eligible query，以及上轮pilot哈希固定隐藏的20%内部query。后者保留相同旧mask，不根据误差选点；不利用其余可见未来值来条件化预测u。均以m+B u及固定R的边际Gaussian NLL评分，同时报告encoded query重建MSE/MAE与||Cu−mu||。不将其当部署曲线预测或校准的不确定性。

共同代码控制为u=0、旧source-train全部posterior code的算术均值（含零观测行的原0值），均为缓存统计，不增加模型/teacher拟合；不求最优常数C逆解。CAP的code有自由坐标规范，固定teacher坐标诊断只描述其相容性，不能证明CAP没有未来信息。旧24个FSD源代码和预测直接复用已认证缓存，不重复神经前向；新8个只执行注册诊断。PM16/A-Q没有同一8维code，不虚构其代码分数。

源context会跨外折重复，必须报告实际source context和独立提供ID计数，不按191次出现当191块独立电池。主统计固定337块target提供ID与288块近远共同支持；近101–200、远501–1000均是provided records，未经认证为物理循环。phase mask仍有上游静态容量阈值加工的历史限制；共同处理不保证风险抵消。

文献边界：[PPCA官方页面](https://www.microsoft.com/en-us/research/publication/probabilistic-principal-component-analysis/)说明经典概率因子分析和EM来源，本次代数用明确工作模型和直接数值恒等式独立核验，不把官方摘要页当作完整代码审计。[Karlsson等AISTATS 2022](https://proceedings.mlr.press/v151/k-a-karlsson22a.html)的特权时间序列效率保证依赖其高斯线性系统等假设，不能变成电池跨域保证。[Menon等ICML 2021](https://proceedings.mlr.press/v139/menon21a.html)在分类语境讨论teacher偏差与方差，不能直接引用为本回归模块的定理。条件Gaussian、Woodbury、自然参数和PPCA不是本轮原创数学。

优势是科学改动单一、代码坐标语义明确、旧负结果不改写。风险包括更少收缩带来的方差、非随机未来支持、字典/条件均值错配、与Flow读出的不匹配和跨来源变化。实际根因没有被先验确认。任何改善仍须通过SUB/CAP/PM16、两个seed、来源和时距共同判断；无收益则结束当前固定teacher家族，不追加rank/noise/gamma或种子。
