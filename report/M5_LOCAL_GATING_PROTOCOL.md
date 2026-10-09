# M5.0 Local Gating Necessity Audit — 训前冻结协议

本轮检验跨循环局部混合与输入依赖 z 门控的独立、条件及交互收益，不预设门控有效。基于 M4 完成提交 `05a26be9f4fa93ee41ed026da6e4dbbf788f1e46`。

|组|局部混合|门控/归一化|容量补偿|
|---|---|---|---|
|A|k4|RMSNorm(y·SiLU(z))|无|
|B|k1|RMSNorm(y·SiLU(z))|token MLP 128→4→128|
|C|k4|RMSNorm(y)，官方同 kernel 的 z=None|token MLP 128→128→128|
|D|k1|RMSNorm(y)，官方同 kernel 的 z=None|上述两种 token MLP|

MLP 均无 bias、SiLU、加在 mixer 输出后，参数实际参与优化。C/D 删除 256×128 的 z 投影，以每层 32768 参数的 MLP 精确补偿。B/D 继承 M4 的固定局部补偿，较对应 k4 组每层少128参数；容量误差512/631424=0.0811%。不利用标签选择容量。

四组保留动态 B/C 乘积、softplus Δ、D skip；官方 SSD scan 每周期重置 seq_idx，不包含跨周期 SSM carry；冻结无作用的 A_log。保持 K100 RAW+SOH、原 cycle encoder、位置编码、masked mean pooling、SOH100 anchor 一次、原 Direct Head 与128查询/5000插值。

## 预算与判定

四个原 source-validation 配置 HUST/ISU_ILCC/RWTH/MATR、seed 2024/42/3407，全部48次从头训练；GPU串行，DataLoader workers=0；AdamW lr3e-4、wd1e-4、B32、clip1、40epochs/patience10；AMP FP16 前向，FP32 loss/验证。按 source-validation domain macro future-only MAPE 选 epoch。相同模型选择规则允许早停 epoch 不同。

训练前通过共享初始化、CPU/CUDA RNG、实际梯度、参数数、局部依赖、门控顺序、padding/mask、数据谱系检查。每个完整 epoch 保存优化器、scaler、数据顺序 generator 与全部 RNG；数值溢出只降scale重试同batch，最多8次，禁止跳batch。完成标记与全部证据 SHA 验证后推送；部分 fit 不作为结果。重启保留已完成结果。

四个条件对照：Local|Gate on=B−A；Local|Gate off=D−C；Gate|Local on=C−A；Gate|Local off=D−B。主效应分别平均两种上下文；交互为 B+C−A−D，正值表示协同误差降低。七项对照分别报告，不能用主效应替代条件结果。

保持 M4 冻结研发门槛：平均gain≥0.03pp、4/4配置均值正、≥9/12配对正、≥2/3种子均值正、去重物理电池改善率≥50%、最大配置均值回退≤0、最大source域均值回退≤0.15pp。逐电池先平均种子，再平均包含该电池的配置。所有门槛同时通过才记PASS；这不是显著性检验、等效性检验或普遍必要性证明。

## 第一性原理与审计视角

在本轮 reset 公式中，y=x·[D+Δ(B·C)]，再经 z 门控、RMSNorm、out_proj。k4在每层跨相邻周期提供信息；z 是当前token生成的通道门控；归一化会近似消除共同正幅度，而保留相对通道权重和符号。四层局部最大感受野为13周期，k1为1；最终 pooling 仍使用100周期。

模型视角：验证运算、信息范围、有效参数。统计视角：配置/种子配对、source域风险、时距及56物理电池覆盖；191次配置出现并非191个独立电池。工程视角：官方kernel、哈希、选模复算、完整权重重放和恢复状态。

## 优势、风险与边界

优势：从头训练的小型全因子、容量匹配、同输入/头/预算、多种子、透明负结果。风险：补偿 MLP 改变函数类与初始化幅度；等参数不等表示能力。RMSNorm 仍存在于所有组，因此不能单独判断归一化必要性或其他门控位置优劣。门控与普通 token 非线性比较仅限此补偿形式。

反复使用原开发配置有选择偏差风险；本轮不根据结果改容量、损失、窗口、门槛或增加候选，不读取 outer test。Na/Zn、独立测试、source-train OOF、本轮电池专属新结构均 NOT_RUN。通过门槛只允许提出下一轮可冻结假设。执行核验置信度待实际结果；物理归因和外部泛化未检验。

图表沿用既有 Python 证据绘图流程：以七项配对及交互、逐电池覆盖、四组MAPE/时距建立证据链；原始CSV为数据源，点代表12配对/4配置而非置信区间；导出PNG、可编辑文本SVG/PDF，绘图前读取最终完成标记，禁止用模拟数据。

官方实现参考：[Mamba2](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)。以本机实际安装版本和记录SHA为执行依据，当前GitHub主分支不是运行环境锁。
