# Mamba 电池方法的模块与信息依赖核查

核查截止 2026-10-29。本文是作者公开实现的静态入口核查，不是复现论文分数、完整数据处理审计或第三方运行验收。通过 GitHub 连接器读取作者仓库、固定 commit 与 blob；没有执行下载的训练程序，也没有安装其依赖。原文件快照及 SHA256 只保留在本地私有缓存，远端仅发布本核查和来源链接。行号以固定版本原文件为准。分类 F=合法固定前缀到未观测未来轨迹，T=已观测片段的 SOH/容量估计或多步预测，R=寿命/RUL；分类针对已检查路径，不能推及作者全部实验。

## 1. 实际检查的源码与固定版本

| 方法 | 固定 commit | 实际读取范围 | 证据强度与未完成部分 |
| --- | --- | --- | --- |
| MambaLithium | `8f83b38b3f1fba02ce2e1be34950c898189eea77`（2024-03-11） | `main.py`、`mamba.py` | 样例模型、全文件输入/缩放/RUL 标签与选择性更新可直接定位；CSV 每个字段的物理来源及论文所有设置未完成审计。 |
| RUL-Mamba | `54d21ba8fc22dadbee9e709e6065f36214f02918`（2026-04-14） | `Models/RULMamba.py`、`Models/MambaSimple.py`、NASA 单变量训练入口 | 确认当前 `x_dec=None` 路径、解码层连接与滑窗入口；没有据此断言所有论文数值都使用同一版本，也没有完整检查 VAN 变体和所有数据预处理。 |
| SambaMixer | `c4859fb8e2d079b31efe9a60e73d009ebafa071d`（2025-01-08） | model、NASA dataset、SambaMixer backbone、linear head | 确认每条样本是单个观测 cycle 的信号→单个标量；没有完成所有配置和替代 head 的运行复现。 |
| BatteryMFormer | `febe174032ad4861fa057b9af23f5bcee8a8fb77`（2026-06-19） | `models/BatteryMFormer.py`、`data_provider/data_loader_soh_optimized.py` | 确认条件编码、双视图、轨迹记忆、训练专用未来监督与推理依赖；未完整复现预处理/SOC 对齐及其全部 aging-condition embedding 数据生成。 |
| Li2025 empirical early prediction | `6709a7ca155b1e1c91aac9e36edb7b6c733d09f5`（2025-03-20） | `Main_study/end_to_end.ipynb` | 确认经验函数、三参数输出及在真实 test Ah-throughput 坐标上评价；没有把其标签/坐标合同改称当前 V1.1 重现。 |

上述是截至核查日实际可访问的作者仓库版本，不保证等同发表时训练权重或原始实验脚本版本。

## 2. MambaLithium：选择性 SSM 可复用，样例评估不能直接搬入 K100

- `main.py` 的 `Net` 是线性嵌入→Mamba→线性标量→Sigmoid，forward 将所有 token 输出展平；`PredictWithData` 把完整 `trainX/testX` 加 batch 维后一次送入模型，预测的是 test 序列各行对应标量，而非只编码固定前 100 条后生成未来。见[固定源码](https://github.com/zshicode/MambaLithium/blob/8f83b38b3f1fba02ce2e1be34950c898189eea77/main.py#L50-L91)。
- `ReadData` 用 `tf=len(data)`，RUL 分支除以 `tf`，并对当前文件的全部特征调用 `sklearn.preprocessing.scale(x)`；test 文件单独读取也走此路径。后面 RUL 输出再乘 test 长度。因此 K100 的严格合同不能照搬此输入处理；这不是对其 SOH/RUL 估计任务的普遍作弊判定。见[ReadData 与调用](https://github.com/zshicode/MambaLithium/blob/8f83b38b3f1fba02ce2e1be34950c898189eea77/main.py#L93-L127)。
- `mamba.py` 明确 `x_proj` 产生 Δ/B/C，`dt_proj+softplus` 产生正步长，`A=-exp(A_log)`；扫描遵循输入驱动的状态更新，并加 D 跳连、z 门控。未来没有真实 VIQ 时，不能把“继续调用 step”自动解释为物理未来控制。见[模块](https://github.com/zshicode/MambaLithium/blob/8f83b38b3f1fba02ce2e1be34950c898189eea77/mamba.py#L119-L288)。

结论：它提供普通观测序列 Mamba 实现先例。严格前缀的本地 baseline 必须使用各任务 train-only scaler、显式 mask、自身 SOH100 anchor 和固定未来查询；这些是公平协议适配，不是模型创新。其公开样例未被核实为本任务 F。

## 3. RUL-Mamba：解码器名称不等于未来闭环传播

`VarEncoder` 分变量线性嵌入；SE 模块沿隐藏通道加权；变量维求和后输入 `MambaBlock`，最后一条 encoder token 成为 context。`RULMambaNetModel.forward` 从 `encoder_cont` 去掉末列得到 encoder 特征，调用 `network(x_enc, x_dec=None)`。见[固定源码](https://github.com/USTC-AI4EEE/RUL-Mamba/blob/54d21ba8fc22dadbee9e709e6065f36214f02918/Models/RULMamba.py#L54-L170)。

需要单独保留的实现事实：

1. `DecoderBlock.forward(x=None,c)` 只扫描 `c`，而不是消费尚未观察的未来 VIQ。
2. 外层 `for i in range(len(self.dec))` 每次执行 `self.dec[i](x_dec, context)`，并没有把上一次 `dec_out` 赋给下一层输入；最终只投影最后一次输出。若 `n_dec_layer>1`，这段路径不是级联深解码器，早期 decoder 参数没有到最终 prediction 的可微路径。它们仍可能消耗 dropout RNG；不能因输出未用就声称整段计算没被执行。见[decoder 与外层循环](https://github.com/USTC-AI4EEE/RUL-Mamba/blob/54d21ba8fc22dadbee9e709e6065f36214f02918/Models/RULMamba.py#L68-L143)。
3. 文件中的 `future_info True` 注释本身不是未来输入泄漏证据；当前 wrapper 传 `None`，不能从参数名称推断使用未来观测。
4. NASA 训练入口用 `TimeSeriesDataSet` 构造固定 encoder/prediction 窗口、`EncoderNormalizer` 与 start-point 评估，不是本任务固定 K100 的未来整段合同。见[窗口与 normalizer](https://github.com/USTC-AI4EEE/RUL-Mamba/blob/54d21ba8fc22dadbee9e709e6065f36214f02918/Scripts/NASA_Univariable_RUL_Prediction/Train_NASA_Univariable.py#L305-L340)及[训练/评价入口](https://github.com/USTC-AI4EEE/RUL-Mamba/blob/54d21ba8fc22dadbee9e709e6065f36214f02918/Scripts/NASA_Univariable_RUL_Prediction/Train_NASA_Univariable.py#L633-L686)。全部特征来源、rolling test 具体采样与 VAN 分支仍为未完成核查。

结论：可以借鉴变量嵌入和观测压缩，但不能据“encoder–decoder”名称声称其实现了本任务的无未来观测状态外推；也不能把当前一条实现问题当成论文全部结果失效的证明。

## 4. SambaMixer：单循环内 token/channel mixing，与跨循环预测层级不同

NASA dataset 的 `__getitem__` 返回某个 cycle 的信号矩阵及一个 label；`_get_sequences_with_label` 对每个 cycle 单独加载、重采样，再绑定当圈标量。见[样本入口](https://github.com/sascha-kirch/samba-mixer/blob/c4859fb8e2d079b31efe9a60e73d009ebafa071d/samba_mixer/dataset/nasa_battery_dataset.py#L77-L95)和[构造循环](https://github.com/sascha-kirch/samba-mixer/blob/c4859fb8e2d079b31efe9a60e73d009ebafa071d/samba_mixer/dataset/nasa_battery_dataset.py#L247-L277)。

模型先做 input projection/可选时间信息，再使用 token/channel mixer；其 backbone 将历层 token/channel 路径保存并交给下一层组合。linear head 对 token 池化或取 CLS 后输出一个标量。见[backbone](https://github.com/sascha-kirch/samba-mixer/blob/c4859fb8e2d079b31efe9a60e73d009ebafa071d/samba_mixer/model/backbones/samba_mixer.py#L40-L120)和[head](https://github.com/sascha-kirch/samba-mixer/blob/c4859fb8e2d079b31efe9a60e73d009ebafa071d/samba_mixer/model/heads/linear_head.py#L42-L60)。

其重采样的参考/锚点不等于 PCSA 在输出加一次 SOH100 的锚定。单循环局部混合、时间编码和通道选择已有先例；本任务若增加“观测 cycle 内→跨 cycle”两级编码，仍须与平铺、局部 CNN 和旧 M4–M8 结果区分。当前已读路径属于 T，不能直接给出 F 分数。

## 5. BatteryMFormer：必须正面区分的同类全轨迹先例

[论文](https://arxiv.org/html/2605.27044v1)及[官方模型固定版本](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py#L381-L476)确认：SOH/曲线局部与 cycle 双视图、条件嵌入生成查询、条件 cross-attention 和跨电池轨迹记忆均已有实现。模型 forward 接受 SOC、SOH 与 cycle features，不等同只有未经 SOC 核实的 VIQ 存储坐标。

未来轨迹在 `if self.training` 中用于轨迹编码、恢复/寿命等监督，不应因为训练函数接收未来标签就自动叫推理泄漏；推理输出路径在此分支前已经产生。真正需要检查的是训练/推理调用、数据构造及条件 embedding 的来源。官方 loader 当前使用不同 EOL 归一化、mask 和元数据嵌入合同，见[数据入口](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/data_provider/data_loader_soh_optimized.py#L752-L889)。

本轮若对齐 V1.1、原有 SOH100 anchor、仅两项已知倍率或无 M，必须将其标成适配实现，不能照抄其发表分数。也不能把 Mamba 替换 Transformer、局部两级编码、条件查询或轨迹记忆称作未有人尝试的空白。

## 6. 其他作者代码的可得性边界

| 方法 | 本次公开证据 | 作者实现状态 | 可以／不能写 |
| --- | --- | --- | --- |
| iMamba | [出版社条目](https://www.sciencedirect.com/science/article/pii/S0378775325029222)明确 offline SOH、双向残差、CC 充电时间坐标和 BO | 有限精确标题/DOI/GitHub 检索未定位可认证作者仓库，UNKNOWN | 可写公开结构定位；不能编 `dt_proj` 的具体修改或严格 K100 可用性。 |
| DCM-Net（电池） | [出版社条目](https://www.sciencedirect.com/science/article/pii/S0957417426003830)描述 HF 分离、可学习小波、Mamba 编解码与跨尺度引导 | 本次未定位可认证电池作者实现，UNKNOWN | 不把同名医学图像分割 DCM-Net 仓库误认成电池作者代码。 |
| MambaSOH | DOI `10.1016/j.est.2025.119023`；直接 DOI 打开失败，有限代码检索未定位作者仓库 | UNKNOWN | 附件的双流/融合细节需与主文献矩阵全文证据等级一致，不能写成源码核实。 |
| SGRU＋DualMamba | DOI `10.1016/j.est.2025.116136`；有限代码检索未定位作者仓库 | UNKNOWN | 不能推断 STL 是否使用全部 test 序列或声称其因果性已经失败。 |
| PhyMamba，2026-08-28 预印本 | [官方全文](https://arxiv.org/html/2608.27978v1) §III–IV/Algorithm 1 可读；当前 c 的前100条滑窗预测 H=10/20/30，另有 H=50 | 正文未给作者仓库，本次精确检索未认证代码，UNKNOWN | 两阶段 Mamba、六维 aging 表征、Δ 的 aging bias 已明确；不是已核实的固定 BoL100→完整未来 F，不能以短多步分数同本轮排名。 |

UNKNOWN 指本次访问范围内未证实，不是断言不存在源码。没有作者实现或全文的条目不被伪装成完成模块级审计；不凭摘要图示判断未来泄漏。

PhyMamba 是必须保留的近邻：Algorithm 1 将 aging 表征投影后在 Δ 路径加 `α|u|`，再以固定 H 输出头预测；这与本轮冻结 A,b 的任意查询闭式流不相同，但已覆盖“前缀→隐退化表征→调制 Mamba 内部更新”的一般叙事。其物理量命名也不能当作已完成可辨识性证明。

## 7. 对本轮实现的直接约束

- 所有 scaler/常量列 guard 只来自对应 train，test 全文件标准化禁止直接迁移。
- 真实第 101 条以后的 VIQ 不进入 encoder、状态条件或 query；未来标签只可作 source-train/val 监督。
- 编码器对整个已观察前缀做双向建模本身不构成未来泄漏；若声明逐记录因果扫描，仍要通过前缀扰动测试。
- 参数量必须同时报注册量和实际梯度路径；采用 RUL-Mamba 风格多解码层时必须检查前层是否进入最终计算。
- 若有限 P2 使用稳定状态头，应把“无未来传感器”与“物理状态可辨识”分开，后者没有由这些结构自动保证。

**置信度：**固定源码上的函数依赖结论高；作者原论文全部实验的复现与未定位实现低／UNKNOWN。优势是入口和版本可追踪；风险是静态核查没有覆盖所有数据/配置、作者仓库可能晚于论文更新、不同任务分数不能直接比较。
