# RLinear 官方身份与 VIQ-only 任务适配审计

核验日期为 2026-11-12。本文包括原件核验、任务适配与零优化器更新的合成 CPU 验收。正式训练尚未启动，没有读取电池数组或预测结果，没有执行 Git 修改。主任务已固定统一 FAIR BOTH 训练合同。

## 1. 原论文与官方版本

官方代码为作者仓库 `plumprc/RTSF`。本次固定提交为 `0fec00104f754f4fbf795b9b4da5fa2459b32e76`，提交日期为 2023-09-13。论文初版发表于 arXiv 的时间为 2023-05-18。当前 arXiv 页面另记载 2026-05-17 的 v2 及 Academia AI and Applications 的 2026 期刊版本。原始 RLinear 代码身份可由 2023 提交复核。[官方仓库](https://github.com/plumprc/RTSF)、[固定提交](https://github.com/plumprc/RTSF/commit/0fec00104f754f4fbf795b9b4da5fa2459b32e76)、[原论文](https://arxiv.org/abs/2305.10721)

该模型使用可逆实例归一化与时间仿射映射。DLinear 的季节项／趋势项分解不属于此处 RLinear 的网络。报告应将官方实现与本次 VIQ-to-SOH 任务包装一起披露。[RLinear 模型文件](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/models/RLinear.py)

## 2. 官方网络运算

官方输入为 `B × seq_len × channel`。运算顺序为 RevIN 归一化、dropout、时间 Linear、RevIN 逆变换。时间 Linear 将 `seq_len` 映射到 `pred_len`。`individual=False` 时各通道共享同一时间 Linear。`individual=True` 时每通道拥有独立时间 Linear。默认 `individual=False`，dropout 为 0.1。`rev` 在命令行中须显式启用。[模型实现](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/models/RLinear.py)、[运行参数](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/run.py)

RevIN 按实例、按特征计算历史维均值及 `unbiased=False` 方差，统计量 detach。默认 `eps=1e-5`，仿射参数为每通道一个 scale 和 bias，初值为 1 与 0。逆变换的仿射除数在原实现中为 `affine_weight + eps * eps`。原实现没有 mask-aware 统计。[RevIN 实现](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/layers/Invertible.py)

原接口为 `forward(x, y)`，返回预测与其 MSE。共享时间 Linear 的预测计算不读取 y，但内部损失读取 y。移植时可以提取原预测运算，或提供完全不含真实未来信息的形状占位数组，任务监督应由外部训练器计算。部署接口只接收 VIQ、mask、cutoff 与已知查询。

## 3. 官方训练默认与文档差异

| 项目 | 核实后的默认值 |
|---|---|
| 优化器 | Adam |
| 学习率 | 0.001 |
| Weight decay | Adam 默认 0 |
| 主损失 | MSE |
| Epoch 上限 | 15 |
| Batch | 16 |
| Early stopping patience | 10 |
| Scheduler | type1，每个 epoch 后按 `base_lr * 0.5 ** (epoch - 1)` 设置 |
| 精度 | 默认 FP32，AMP 默认关闭 |
| 原 checkpoint 选择 | validation MSE |
| 示例输入／输出长度 | 96／96 |

这些值来自 runner、训练器及工具函数。仓库示例 shell 对若干数据集另用学习率 0.005、batch 128 或 256，因而不存在一个统一的原论文电池训练预算。[runner](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/run.py)、[训练器](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/exp/exp_main.py)、[调度与早停](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/utils/tools.py)、[示例配置](https://github.com/plumprc/RTSF/blob/0fec00104f754f4fbf795b9b4da5fa2459b32e76/script.md)

`script.md` 示例使用 `--model Linear`，当前 `exp_main.py` 注册名称为 `RLinear`、`RMLP`、`STD`。执行包装应采用经过核实的 `RLinear` 类。原训练器每个 epoch 会计算 test loss。PCSA 包装须使用现有 source-only 驱动，target 预测安排在全体 source 选模封存之后。

## 4. 最小 VIQ-only 适配建议

保留冻结的 576 电池、10LODO、种子 31415／2024／1234、原 source scaler、合法标签和 128 固定 future query。当前任务坐标沿用 provided-record 口径。

已有基线入口 `prefix_features` 将每记录 `2 × 150 × 3 = 900` 个标准化 VIQ 数值与 `2 × 150 = 300` 个 point mask 拼接，得到 `B × 100 × 1200`。无效点及 cutoff 后位置先用 `torch.where` 置零，再进入网络。该入口已在本地既有 `viq10lodo_baseline_repair/official_models/models.py` 核验。

建议仅增加必要的 SOH 任务读出。

1. 将上述 1200 维记录特征输入原 RLinear 运算，设 `seq_len=100`、`pred_len=129`、`channel=1200`、`individual=False`、`rev=True`、`drop=0.1`。
2. 保留官方 RevIN、共享时间 Linear 和逆变换，产生 `B × 129 × 1200`。
3. 对每个输出槽使用同一 `Linear(1200, 1)`，得到 encoded SOH 的 129 个值，再由原评分器转换为 native SOH。
4. 第 0 槽预测当前 cutoff 的 anchor，其余 128 槽对应冻结 query。保持原合法 query mask 及 dense 评分流程。
5. 标签只进入训练监督和评分，部署前向没有历史 SOH、真实 anchor、RUL 或未来 VIQ。

RLinear 原任务预测相同变量的连续未来。这里的 VIQ-to-SOH 映射及固定非均匀 query 是显式任务适配。建议名称为 **RLinear-VIQ**，公开报告须写清 SOH 读出。VIQ 的均值与方差只用于恢复中间特征，SOH 读出自行学习单位映射。

| 部分 | 参数量 |
|---|---:|
| 共享时间 Linear，100→129 | 13,029 |
| RevIN affine，1200 通道 | 2,400 |
| SOH 读出，1200→1 | 1,201 |
| 合计 | **16,630** |

该数量按上述建议结构推导，正式实现须实际枚举 trainable parameters 并验证梯度。`individual=True` 会变为 15,638,401 参数，属于另一项模型配置，本轮没有提出额外训练该项。

## 5. 已固定的任务训练协议

原网络没有 SOH anchor 监督或多前缀 BOTH。主任务已决定采用 PCSA 统一监督与 source native point-weighted MAPE 选模，并登记 optimizer、预算与原作者默认的差异。

本轮固定 BOTH encoded MSE、K40/60/80 辅助项 0.25、完整有效 batch 分母、AdamW 3e-4、weight decay 0.01、batch32／micro8、FP32、4000 成功更新上限及既有早停。该设置表述为原 RLinear 运算在 PCSA 任务上的统一训练。

上表的 Adam、15 epoch、batch16 和 type1 scheduler 仅保留为原作者默认的来源记录。正式执行使用本节已固定训练合同。官方 `Exp_Main` 没有接入本轮训练路径。

## 6. 优势与风险

**优势**

- 原 RevIN 与共享时间 Linear 保留清楚，跨特征读出只承担 VIQ 特征到 SOH 的任务转换。
- 全部 1200 维合法输入保留，没有引入任意中间瓶颈宽度。
- 参数量和通道、时间计算依赖可直接核验，适合效率比较。

**风险与验收**

- 原 RevIN 没有 mask-aware 均值方差，缺失位置与辅助 cutoff 的填零会进入统计。显式 mask 与严格 cutoff 仍应保留，该行为须如实披露。
- 原 affine 逆变换在 scale 接近零时存在数值敏感性。正式训练不能静默增加 clipping 或改变归一化公式。
- 每个 query 对应独立时间 Linear 行。若某些行在 source 中没有合法监督，必须保留该支持事实，并按既有统一评分规则报告。
- 同变量周期预测的原理论没有提供 VIQ-to-SOH 跨域保证。RLinear 在本任务上的表现需要实际训练验证。
- 推理测试应覆盖 anchor、128 query、dense 插值和 preprocessing，并同时报告模型参数及完整路径成本。

实施前建议验收预测不依赖 target 标签、未来记录置 NaN 不改变前缀、无效点先清理、全部预测输出为冻结 SOH 单位、原共享 Linear／RevIN 与包装前参考数组复算一致。结论置信度对官方网络身份为高，对此任务适配的预测效果尚无实证。

## 7. 本次工程记录

原论文、固定提交和源码先通过浏览工具读取。直接 `git ls-remote` 遇到本地代理连接失败，单次公开源码下载在 30 秒 timeout 后终止。随后改用 GitHub connector 的固定提交 Contents API，取得真实 base64 字节并核验 Git blob SHA1 和 SHA256。七个官方文件已保存到本任务 `official_sources/RLinear`，认证详见 `SOURCE_MANIFEST.json`。上述失败尝试保留为执行记录。

完整递归 Git tree 的 `truncated=false`，其中没有独立 LICENSE、COPYING 或 NOTICE 文件。原树和这项事实已保存在 `PINNED_TREE.json` 与 `LICENSE_STATUS.md`，没有自行给原作者源码指定开源许可证。

## 8. 合成工程验收

模型文件为 `scripts/viq10lodo_srsr_head_anchor_v1/rlinear_model.py`。`build(seed)` 用独立固定键构建 CPU 初值，恢复调用者 CPU RNG，不操作 CUDA RNG。返回 `queries` 为 encoded SOH 的 128 个值，`anchor` 为 encoded SOH 标量。

CPU 验收已通过，未使用电池数据，未构建 optimizer，成功更新数为 0，合成 backward 为 1 次。实测参数为 16,630。与原作者前向的特征预测完全一致，四个 cutoff 的无效点／未来 NaN 干预完全一致，所有参数张量得到有限非零梯度。查询排列、重复查询、全缺失输入和独立 state_dict 恢复检查通过。分批计算最大绝对差为 6.854534149169922e-7，来自 FP32 矩阵运算路径。完整结果见 `acceptance/RLINEAR_SYNTHETIC.json`。
