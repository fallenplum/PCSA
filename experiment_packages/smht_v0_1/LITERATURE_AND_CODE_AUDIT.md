# SMHT 文献与代码阅读记录

日期：2026-10-17。只讨论本轮实际查阅范围，不声称穷尽领域或独立复现论文benchmark。

## 1. 核心设计来源

| 工作 | 核验身份与读取范围 | 原问题/可用模块 | 迁移到PCSA时的区别 |
|---|---|---|---|
| FreDF | ICLR2025；重点读取作者v2 §3、Theorem3.1/3.3、Eq3/4；核对官方训练文件 | 关注未来标签结构，time+frequency loss | 不向未观测尾部补零做FFT；只借结构监督思想，保留局部FFT直接对照 |
| WaveletMixer | AAAI2025正式PDF；正文多分辨率部分与§3.1–3.2，PDF页3/4（印刷22743/22744）截图核对 | Haar分解、多层预测、局部/全局误差传递 | 不复制多模型ensemble/三阶段训练；用有效物理时间块的均值差辅助监督；不是完整复现 |
| N-HiTS | AAAI2023；作者v6 §3，官方IdentityBasis/_NHITSBlock | 多采样率输入、多分辨率插值、双残差堆叠 | 主模型只迁移局部插值/分辨率组织；输入不做N-HiTS全堆叠，作者原生适配作为直接基线 |
| BatteryLife | KDD2025；作者v4摘要、任务/预处理和benchmark说明 | 异质电池来源、比较协议、通用模型适用边界 | 原文主要是life标量预测，PCSA是完整SOH轨迹；数据量/分数不能直接混用 |
| BatteryMFormer | KDD2026；作者v1方法、任务/信息描述；本项目完整模型身份已有N44/N46审计 | 多层次规律、RAW多视角、条件解码、memory | 本轮不引入额外工况；完整原生训练参考与同损失机制消融分表 |
| iMOE | Nature Communications2026；PubMed作者摘要、图1文字说明和期刊身份。出版社/PMC全文本轮访问遇到挑战 | 二次寿命轨迹、松弛信号、退化模式与使用条件 | 存在不同物理信号及future-operational条件；不能把其低误差当作当前零样本前缀协议的直接排名 |

### 参考入口

- FreDF正式身份：https://openreview.net/forum?id=4A9IdSa1ul
- 本轮FreDF方法版本：https://arxiv.org/html/2402.02399v2 （2025-05-06）
- FreDF索引页目前还有2026-10-06的v3；本轮未将v3新内容混入v2结论。
- WaveletMixer正式页面：https://ojs.aaai.org/index.php/AAAI/article/view/34434
- WaveletMixer正式PDF：https://ojs.aaai.org/index.php/AAAI/article/view/34434/36589
- N-HiTS身份：https://arxiv.org/abs/2201.12886 （作者页面注明AAAI-23）
- N-HiTS方法版本：https://arxiv.org/html/2201.12886v6
- BatteryLife：https://arxiv.org/html/2502.18807v4
- BatteryLife DOI：10.1145/3711896.3737372
- BatteryMFormer：https://arxiv.org/html/2605.27044v1
- BatteryMFormer DOI：10.1145/3770855.3818948
- iMOE：https://pubmed.ncbi.nlm.nih.gov/41663415/
- iMOE DOI：10.1038/s41467-026-69369-1

## 2. 重点代码核对

### 2.1 FreDF

仓库：`Master-PLC/FreDF`

- 快照commit：`ff7c571b247e714ecfcd3d4f8457af58bd1a858d`
- 文件：`exp/exp_long_term_forecasting.py`
- blob：`e9783bf553ece425815437ddd8048bed1324d145`
- 固定链接：https://github.com/Master-PLC/FreDF/blob/ff7c571b247e714ecfcd3d4f8457af58bd1a858d/exp/exp_long_term_forecasting.py

读取该文件1–260行，并在固定commit复核166–207行。活动代码按时间dim=1做fft/rfft；complex difference可用abs.mean或平方形式，配置决定真实loss。论文Eq3的核心是complex L1，不可误写为无差别的频域L2。

**不能直接复制runner：**

1. 每个epoch执行test_loss计算；这不符合PCSA的封存外层评估要求。
2. 所读版本`use_amp`分支调用`scaler.step(model_optim)`后，分支外还有无条件`model_optim.step()`；如果这一路径被启用且scaler没有跳过，可能出现二次更新。没有证据由此推断所有原论文实验均受影响，也不对作者实验做未经重放的指控。
3. 本轮只迁移损失思想，由独立FP32 runner保证每batch一次更新、source-val选模和不访问outer；代码中有synthetic Parseval与mask安全测试。
4. 本轮local-FreDF是完整128点合法块上的`fft(norm='ortho')` complex-L1。原完整预测序列transform与本地块不同，论文性能和理论不能直接继承。

### 2.2 N-HiTS

仓库：`cchallu/n-hits`

- 快照commit：`d882ee60b34c0ab6b67b31001f735b181a9efb93`
- 文件：`src/models/nhits/nhits.py`
- blob：`dd1a9e6ac0f8b4941dcd7576f3010595ce24c9e9`
- 固定链接：https://github.com/cchallu/n-hits/blob/d882ee60b34c0ab6b67b31001f735b181a9efb93/src/models/nhits/nhits.py

重点读`IdentityBasis.forward`、`_NHITSBlock.__init__/forward`。代码从theta切分backcast与forecast knots，利用F.interpolate做输出重建；输入端max/average pooling使用ceil_mode；启用n_x时会读取outsample外生信息。

迁移差异：PCSA使用固定物理cycle网格，不能忽略align_corners/坐标语义直接套F.interpolate。主参考采用显式searchsorted物理距离插值。未来外生变量默认禁用。我们的网络没有N-HiTS全部双残差stack，不称完整复现；S1中的N-HiTS任务适配要另行注明架构设置。

### 2.3 WaveletMixer

正式PDF核对了Haar滤波、DWT/IDWT关系、多层学习器、局部/全局训练阶段和融合公式。**本轮未定位并审读完整官方代码**，不能声称实现逐行等价。独立实现只使用可直接定义和测试的局部均值差，不复制论文整个模型。

### 2.4 私有PCSA最低依赖

快照：`fallenplum/PCSA@01439623d7a1065cfbcce8bb04c6bf8fcff9fe63`。

- `scripts/n46_common.py`，blob `9944a64a3695b31eb6df66fdaec2af1bd7e3c1b9`：核对SOHMLP、load_task、标准化、query_grid、metric_rows。
- `report/n46/SCREEN_AGGREGATE.csv`，blob `a90d5345facb078176b2b86be70ecaa5ffc2328e`：当前同协议强SOH-only依据。
- `report/N34_REPAIRED_DECISION.md`，blob `8f1163070cfd97a398966f2494706a15b7976d99`：已有spline/平滑/ODE控制，避免误判所有平滑表示都是新问题。
- `report/n46/RESEARCH_DECISION_20261017.md`：当前停止范围与新立项需满足的证据标准。
- 后续真实runner需按实际import递归锁定N14/N32/N35等依赖及源统计，不只锁一个新model.py。

## 3. 其它检索到但不当作“已精读”的相关工作

### DeepRRTime

官方仓库与作者机构标为**TMLR2025**，不是ICLR2025。研究INR basis与正则的时序预测，可用作相关方法讨论。此前对话读过其部分代码，但本轮没有重做完整固定commit审计，因此不把它作为本轮新完成的全方法精读。

- https://github.com/BorealisAI/DeepRRTime
- https://rbcborealis.com/publications/deeprrtime-robust-time-series-forecasting-with-a-regularized-inr-basis/

### 能源/电池问题参考

- EES2025，`Non-destructive degradation pattern decoupling for early battery trajectory prediction via physics-informed learning`，DOI10.1039/D4EE03839H：本轮核验出版社/作者记录与摘要，全文访问受限。不能从其退化模式动机推出当前SOH-only模型具备真实机理解释。
- Applied Energy2025，`Coupling a capacity fade model with machine learning for early prediction of the battery capacity trajectory`，DOI10.1016/j.apenergy.2025.125703：本轮题名/摘要层，非逐式精读。
- Batteries & Supercaps2026，`An Ultra-Early Prediction Framework for Battery Capacity Degradation Trajectories Using Visualized Single-Cycle Data`，DOI10.1002/batt.70427：检索摘要已经出现节点预测+PCHIP，单循环视觉输入与PCSA不同。它不否定模块迁移，但提醒“节点插值预测轨迹”不能独立称为首创。

这些记录用来拓宽问题与先例边界，不以论文数量充当方法已验证的证据。

## 4. 数学适用性审核

### 4.1 相关标签与平方误差

对完整观测随机向量Y，在平方误差下：

`E[||Y-g(X)||²|X] = tr Cov(Y|X) + ||E[Y|X]-g(X)||²`。

所以标签相关并不改变无限制总体最优条件均值。FreDF的Theorem3.1讨论相对于特定相关NLL的目标差异；不能等同于“直接MSE必然估计有偏”。有限样本、模型容量与优化下的结构监督收益仍然可以成立。

FreDF Theorem3.3的频率渐近去相关要求零均值、广义平稳和长度趋于无穷。当前非平稳退化曲线、短窗口与变长mask不能直接套这些条件。

### 4.2 缺失/删失不由平滑自动修复

若M依赖未观测Y，则观测损失的总体目标可能对应`E[MY|X]/E[M|X]`，不一定是所有未来Y的条件均值。本提案不声称修复MNAR/censoring，只在继承的合法评价目标下验证泛化。不要在没有假设/数据支持时自动添加IPCW或把记录终止当寿命事件。

### 4.3 层次可逆与归纳偏置

固定T可逆，因此full128层次与flat128共享函数空间。显式细节正则改变优化目标；dense+multiscale监督改变经验风险权重，但都不是额外未来信息。是否有效，需要对照fullspan、等价flat penalty、uniform penalty和正确mask支持关系。

### 4.4 为什么组件复用仍可能是创新

本研究可贡献的是一种在**异质源域、变长真实标签支持与有限前缀信息共同条件**下的完整学习策略与实验发现；其价值来自解决问题和可归因证据，而不是独占MLP或插值算子。

若最终只是普通dense监督更好，也应保留这一有效发现，重新界定论文贡献；但不能把support/层次未成立的主张保留在标题和摘要中。

## 5. 阅读/复现范围声明

本轮完成原文重点方法阅读、部分正式图示截图核对、两个公开官方关键代码文件与私有模型接口的实际核对；未从头训练任何论文benchmark，没有新的真实电池性能结果，没有穷尽式新颖性搜索。

检索使用当前可用web工具和官方来源，不将未使用的专用Google接口冒称为已执行。公开源码未在交付包中复制；只打包独立撰写的参考实现及引用记录。
