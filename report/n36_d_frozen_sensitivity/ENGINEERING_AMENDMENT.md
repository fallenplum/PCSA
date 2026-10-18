# D 冻结诊断的工程修订与执行身份

本修订只处理原始预测的严格复算差异，不更改四项干预、近邻规则、评分支持、指标、阈值或研究假设。未分析部分干预收益后选择修复。

## 第一次执行及保留内容

第一次执行绑定提交 `47a96e65` 中的原清单，SHA256 为 `2e5b27ddcfb0ab6185c59e8c82b30d6293cdb85fd775b4e337fc195bb50d5fda`。该清单逐字节另存为 `MANIFEST_ATTEMPT_1.json`，原 `RUN_STATE.json` 另存为 `RUN_STATE_ATTEMPT_1.json`，原私有目录与已保存预测原地保留。

第一次执行完成 D / outer_HUST / inner_ISU_ILCC / seed42 的 source-validation 和 inner 两个模型—队列单元；下一模型 seed3407 的 source-validation 在原始预测复算的 MAPE 容差检查处停止。未完成全矩阵，不报告其研究结论。

实际四干预前向批次为 **36**：seed42/source-validation 共 8 批，seed42/inner 共 20 批，seed3407/source-validation 共 8 批。旧状态仅记录已完成单元的 28 批，因此不能把它当作全部尝试消耗。正式训练、优化器更新和 outer 评分均为 0。

## 仅原始路径的工程定位

只对失败模型及其 source-validation 队列检查原始参考，不重复均值参考、错配参考或关闭残差干预。

1. 原 `prior.evaluate`，4 线程和 1 线程：均与旧保存预测逐位相等。
2. 第一版 wrapper，`no_grad` 与 `inference_mode`、4 线程与 1 线程：四种组合均产生相同的最大 encoded 预测差 `4.76837158203125e-7`，独立 float64 MAPE 差为 `-1.0275679618310107e-7` 个百分点。预测差通过 `1e-6` 容差，MAPE 差略超 `1e-7` 容差，按锁停止。
3. 在原 D 上仅设置所有参数 `requires_grad=False`，再以原 `prior.evaluate/no_grad/4线程` 复算：复现完全相同的预测差和 MAPE 差。这定位了参数梯度标志导致的 GPU 数值路径变化；不是线程数或 `no_grad/inference_mode` 的解释。

以上工程定位共 **14 个仅原始参考的前向批次**，0 个优化器更新。细节见 `ENGINEERING_REPLAY_AUDIT.json`。没有放宽任何复算阈值。

## 第二次执行的工程修复

- 保留原 D 参数的 `requires_grad` 标志；诊断前向统一位于 `torch.no_grad()` 中，不创建优化器，不反向传播，并校验整个模型 state 的哈希在干预前后相同。这里的“冻结”是权重不更新，避免通过修改梯度标志改变数值核。
- 原始参考直接调用原 D 的 `forward`。其余干预也完全调用同一个 `forward`，通过临时 hook 精确修改两个位置：`condition_mlp` 的输入前 45 维，或 `interaction_up` 的输出。
- 均值参考只把前 45 个标准化参考特征置零；匹配参考只替换这 45 维；8 项 SOH 条件保留。关闭残差仅将 `interaction_up` 输出置零。hook 在成功和异常时均移除。
- 不再重复实现 D 的 history、pooling 或预测头。D 的 delta、physical、anchor、所有已训练参数及原图保持一致；关闭残差仍不等于 A。
- 第二次执行所有私有结果写入独立 `attempt2/`，不覆盖第一次结果。第二次将完整执行 16 个模型—队列单元，因此第一次完成的 2 个单元会因工程修复重复，必须在最终消耗中如实列出。

新清单保留旧清单哈希，另以 `ATTEMPT_LINK.json` 同时绑定新旧清单。旧清单不可追加字段，否则将失去其原哈希；这是双向查找记录，而非循环哈希。第二次执行须在修订代码、人工验收和新清单提交后才启动。

以上只修复复算工程身份，不增加或删除科学比较，不对部分干预结果作解释。人工验收只使用合成输入，优化器更新为 0。
