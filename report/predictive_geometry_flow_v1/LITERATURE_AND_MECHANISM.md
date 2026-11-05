**本轮检验的是一个具体的网络层，没有预设它有效，也没有将其当成物理状态辨识。**

OptNet将优化问题嵌入可训练网络，并讨论层参数的微分。本轮只用一个48维正定二次问题，通过16维Woodbury/Cholesky计算，局部度量在反向中固定，区别于完整优化层参数的精确隐式微分。没有复现其通用QP求解器，也不声称首次提出优化层。[原论文官方入口](https://proceedings.mlr.press/v70/amos17a.html)

Martens讨论Fisher、广义Gauss–Newton、阻尼和自然梯度。本轮借用输出变化度量扰动的思想，J来自当前SOH预测残差，未经测量噪声标定，所作用的是每样本潜在坐标修正，并非模型权重优化器，不构成自然梯度实现或完整重参数化不变性。[JMLR官方论文](https://www.jmlr.org/papers/v21/17-678.html)

相对本项目PM16，唯一新位置是历史summary已经生成原始状态与未来参数之后、未来Flow之前。三个新模型均增加128→32→48的5712参数proposal；它们分别使用原建议、同范数保持方向的收缩、预测几何方向收缩。共同基座、loss、输入、source选模和初始化保持认证身份。相对A-Q，A-Q是独立竞争参考，不能替代方向机制的ISO/RAW对照。

**坐标、anchor和梯度。**

使用q=(u_s,u_mu,log lambda)，而不是对tanh状态做clamp和atanh反推。metric保持当前a0不变，J_s含(d_z exp(-lambda tau)−d_s)(1−s²)，J_mu含d_z(1−exp(-lambda tau))(1−mu²)，J_loglambda含−d_z tau lambda exp(-lambda tau)(s−mu)。原anchor仍由s0,c生成并正常训练。

每个cutoff均用原128query的固定16索引。metric不读取请求query子集、future mask、标签或未来长度。J乘0.2/sqrt16后用sqrt(||J||²+1e−12)归一化。radius=0.25、beta=4、rank上限16和stop-gradient都是固定具体选择，不是电池理论常数。

**补充的局部代数结论。**

令H=JbarᵀJbar=V diag(d_i)Vᵀ，d_i≥0，t_i=1/(1+4d_i)，alpha=Vᵀv。T=(I+4H)⁻¹正定，特征值属于[1/5,1]，故||Tv||≤||v||，条件数不超过5。

给定同一Jbar和v≠0，ISO的rho²=Σ alpha_i² t_i² / Σ alpha_i²。设w_i=alpha_i²/Σ alpha_i²，则

\[
\|\bar J(\rho v)\|^2-\|\bar JTv\|^2
=\|v\|^2\{\mathbb E_w[d]\mathbb E_w[t^2]-\mathbb E_w[dt^2]\}\geq0.
\]

最后一步来自d与递减函数t²的非正协方差。因此同点同建议下GEOM的线性输出变化也不超过同范数ISO；可能相等，不能保证严格小于。对未归一化J同样成立，因为两者只差非负标量。v=0或J=0时结论按零/恒等情形成立。

此性质比仅与原建议v比较更强，但仍没有给非线性预测误差、跨域泛化或物理参数可辨识性提供保证，也不能取代本轮训练对照。全局半径限制的是新增修正，原生成器与编码器仍能绕开该约束。SVD零空间仍存在。

**优势和风险。**

优势是仅替换一个明确运算，并用同参数及同范数对照区分容量、幅度与方向作用，避免仅凭相对PM16的得分归因。风险包括压掉有用修正、模型自定义metric失配、编码器绕行、有限步Taylor余项、端到端优化差异，以及固定probe超出部分电池可评分支持。

以上属于待检验候选，不是已经证明的新算法或论文级原创性。已有四格结果只支持研究编码器和预测头的条件依赖，不证明当前约束针对了唯一错误根因。历史开发曝光和上游容量阈值参与phase mask的限制均保留。
