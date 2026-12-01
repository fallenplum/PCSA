# EO-DDSSM 最终验证架构冻结

## 冻结对象

- 仓库：`fallenplum/PCSA`
- 工作树分支：`codex/eo-ddssm-p1b4-final`
- 当前基线提交：`06e1aa9f2c9f96981630e6bcdf8474de2b82345b`
- 唯一主模型：原始 `Route-10`
- 主模型可训练参数：`101459`
- `lambda_V = 0`
- 输入：前 100 条 VIQ 与 point-level mask，前 20 条构建个体参考
- 训练配方：沿用 P1-B1 完整监督合同

P1-B4 已完成原始 Route-10、NoSin 与 KRH-NoKnee 的两域双种子架构门控。当前阶段不再进行结构搜索、损失项调整、超参数搜索或 P1-B5。

## FreeSpectrum 边界

FreeSpectrum 只改变五维扩散谱的参数化。保留 `fick_r` buffer 以支持旧 checkpoint 和状态键审计，新增四个共享全局 `spectrum_delta` 参数。特征根按正增量排序，`mu[0]` 固定，充放电两相共享谱，其他模型结构、个体 `tau`、反馈增益、训练规则均保持不变。

该消融只能检验固定 Fick 模态比例对预测的独立贡献，不能证明隐变量具有真实电化学状态含义。

## 当前状态

本地已完成 FreeSpectrum 参数量、初始等价、正值有序性和公共状态键一致性 preflight。正式训练尚未启动，因为服务器 GPU 的 SSH 身份认证当前不可用。目标域未读取，未产生正式目标评价结果。
