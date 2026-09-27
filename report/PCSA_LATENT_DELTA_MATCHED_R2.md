# PCSA Latent Delta Matched R2

状态：**NOT_EXECUTED**。

R4 的 36-cell Stage×Decoder 与 current-SOH anchor matched control 已完成，但 prompt 要求的 R5 仍未运行：

- `D11`: cumulative=true, local=true
- `D10`: cumulative=true, local=train_mean
- `D01`: cumulative=train_mean, local=true
- `D00`: cumulative=train_mean, local=train_mean

因此当前不能回答 cumulative delta、local delta 或二者 interaction 是否提供超出训练噪声的独立信息。旧 F9 的 width-varying 结果继续保持 `HYPOTHESIS_ONLY`，不作为 R5 替代品。
