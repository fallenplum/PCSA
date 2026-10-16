# N46 文献与源码独立核验

**日期：2026-10-17。范围：复核实验包指定来源；未训练预测模型，未复现原文完整 benchmark，也未进行穷尽式新颖性检索。**

## 结论

**没有发现阻止按 v0.1 开展首轮实验的文献事实问题。** 四份指定官方源码的 blob 均与包中记录一致，并补锁到可复核 commit。需要修正的是一处论文与源码的梯度表述，以及两处阅读范围。文献支持“值得检验”，不支持提前认定新颖性、性能提升或论文录用潜力。

## 逐项复核

| 方法 | 已核验的主张 | 对 N46 的边界 |
|---|---|---|
| Function Encoders，ICML 2025 | 正式出版信息、§3 最小二乘、Appendix E 的共享均值与残差 | 是最接近算法先例；仿射函数族和解析个体更新均不是新概念 |
| DynaInfer，NeurIPS 2025 | 预测误差驱动环境分配；普通 train/infer 源码逐环境 argmin；infer 先截观察窗口 | N46 借鉴响应识别动机，没有复现其完整动力学模型及定理 |
| NCF，ICLR 2025 | context Taylor、自调制、适配时冻结共享权重并关闭跨 context 展开 | N46 的仿射系数模型不因此获得 NCF 的可辨识性或优化保证 |
| UniCA，ICLR 2026 | 正式题名；协变量映射与融合；构造器冻结主干；future 融合只回取 past token 部分 | 前提是协变量真实可用；冻结参数不保证预测不劣 |
| ALPaCA，WAFR 2018 | 神经特征、学习先验与 Bayesian 线性末层在线推断 | N46 只是带工作相关矩阵的 ridge 点估计，不能输出未经验证的后验置信区间 |
| LANP，RESS 2025 | 2024 预印本 §3.2 的前缀 context 采样和 §5.2 电池案例；作者接收记录及 DOI | 是电池个体化预测先例；其 23 块 CALCE 电池的留一电池实验不是 BatteryLife 跨数据集 LODO |

正式来源：
[Function Encoders](https://proceedings.mlr.press/v267/ingebrand25a.html)；
[DynaInfer](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f00649987484cba88e5a3699249df65c-Abstract-Conference.html)；
[NCF v6](https://arxiv.org/html/2405.02154v6)；
[UniCA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0b5eb45a22ff33956c043dd271f244ea-Abstract-Conference.html)；
[ALPaCA v2](https://arxiv.org/html/1807.08912v2)；
[LANP v1](https://arxiv.org/html/2403.16377v1)及[作者发表记录](https://seokhyun-chung.github.io/)。

## 必须区分的三点

### 1. FE 论文的均值梯度隔离不等于所审源码的完整梯度路径

[论文 Appendix E](https://arxiv.org/html/2501.18373v2) 的 Eq.36 明确把残差预测损失用于 basis 训练。但指定官方文件中：

- `compute_representation` 形成 support residual 时对平均函数使用 `no_grad`。
- `predict` 第 307–309 行直接把可微的 query average 加回预测。
- `train_model` 第 424–439 行把该 prediction loss 与 average-function loss 相加。

因此这份代码的 query mean 仍能接收 prediction loss 梯度。**准确表述应为：N46 参考论文的残差分离思想，并用双优化器和 detach 实施更严格的图分离；不能宣称逐项复刻此官方文件。** 这不要求修改已冻结 N46 设计。

### 2. NCF 的 PyTorch 示例不代表最强 NCF-t2

核验示例设 `taylor_order=1`，并只返回 `loss_val=term1`；context 正则项虽计算但未加入损失。论文的二阶、近端交替版本需要另外实现。包中“官方示例”的措辞可保留，但不能泛化成“全部 NCF 原实验都未启用正则”。

### 3. LANP 的版本和任务需要保留来源边界

最终发表题名来自作者接收记录；预印本与 arXiv DOI 元数据可核验。最终排版全文未取得，不能写成已逐字核对。LANP 利用了 qualification 类别信息；PCSA 不能用 dataset ID 代替该标签，也不能把其性能当作当前同协议 Baseline。

## 源码固定身份

下列 commit 为本轮实时读取的 branch tip；每个路径又按该 commit 重新获取，blob 与包清单匹配。**blob 是文件内容身份，commit 是仓库快照身份，两者不混用。**

| 官方仓库 / 路径 | 固定 commit | 已核验 blob |
|---|---|---|
| [tyler-ingebrand/FunctionEncoder / FunctionEncoder/Model/FunctionEncoder.py](https://github.com/tyler-ingebrand/FunctionEncoder/blob/12ca3b5f313da71c6a2907944b9c8d38fc932780/FunctionEncoder/Model/FunctionEncoder.py) | `12ca3b5f313da71c6a2907944b9c8d38fc932780` | `3fab84441253def894524e5a7e231913486c53cd` |
| [shixuanliu-andy/DynaInfer / ei.py](https://github.com/shixuanliu-andy/DynaInfer/blob/714f2462f76b87c8c7b21377bb5486306f96965d/ei.py) | `714f2462f76b87c8c7b21377bb5486306f96965d` | `22974be69fb34281b9d15945454997350deaa48f` |
| [ddrous/ncflow-torch / examples/lotka/main.py](https://github.com/ddrous/ncflow-torch/blob/453e1f2c963d64e5d3859d6baf2a5690fe04b6d9/examples/lotka/main.py) | `453e1f2c963d64e5d3859d6baf2a5690fe04b6d9` | `6836e3542f350e4f2e8dbf1bc7ee170ecc33336b` |
| [hanlu-nju/UniCA / models/adapter/unica/module.py](https://github.com/hanlu-nju/UniCA/blob/727d3670e9b7993472b19f47e42ac0d75142b127/models/adapter/unica/module.py) | `727d3670e9b7993472b19f47e42ac0d75142b127` | `2b272f784fa1b3ac4910170e31d64ace587a4453` |

UniCA 另核验同 commit 的 `models/wrapper/fm/base.py`，blob 为 `fcbd79ce80241eac3f33c1df4f35c0604eb2316d`，其 `freeze_model` 将主干参数设为不可训练。未落盘第三方源码或全文。

## 优势、风险与允许的 Claim

**优势：** 最近先例明确；P_IID、普通响应 MLP、FE-ANCHOR 和错配控制都已预注册，能区分一般函数适配、输入响应信息和工作 GLS 的增量。零启动等式及 ridge 唯一解是可检验数学性质。

**风险：** 支持响应只覆盖两个短回合；12 个数并非 12 次独立试验，支持插值的秩上限不等于真实可辨识秩。固定 R 只反映锚点 incidence 的工作假设，遗漏模型偏差和其他相关性；GLS 作为统计工具本身不能构成独立创新。

只有未来主指标优于 B0/B1、普通响应与 FE 控制，并通过 IID/ISO/SHUFFLE 特异性检验，才可以进一步讨论“历史预测响应约束的个体轨迹适配”。若只改善前缀拟合、或普通 C_RESP/P_IID 同样有效，应按冻结 gate 停止对应机制 Claim。

## 访问与置信度

Google Search 没有专用可调用接口；尝试直接打开 Google 查询 URL 也被工具判为不可访问。本轮使用可用 web 搜索、官方页面和 GitHub 连接器，**不把这些结果描述为 Google 检索结果**。OpenReview 返回浏览器挑战，使用作者 arXiv v6；LANP 出版商 DOI 入口不可访问，以作者记录与 arXiv 元数据为边界。

**置信度：高（已核验题名、会议信息、精确源码身份和上述行为）；尚无 N46 实证成功结论。** 可执行实验不依赖补取最终排版全文。完整机器记录见 `SOURCES_VERIFICATION.json`。

