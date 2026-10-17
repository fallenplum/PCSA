# SMHT 新研究提案包

**用途：** 在PCSA的N46负结果之后，开展SOH-first、支持匹配的分层轨迹预测研究。文件为用户转交Codex的设计和工程参考，不是已经运行的新实验。

## 文件

- `RESEARCH_AND_LAYER_SPEC.md`：问题、逐层网络、数学、loss、八组核心消融、分阶段预算、失败场景。
- `LITERATURE_AND_CODE_AUDIT.md`：2025/2026与经典原论文、重点章节、代码固定身份、访问限制和迁移边界。
- `CODEX_TASK.md`：本机接入、P0、S0和后续执行限制。
- `protocol_proposal.json`：可机读提案；`status=PROPOSAL_NOT_EXECUTED`。
- `smht_reference.py`：独立撰写的网络、basis、源支持先验、mask-safe loss及局部FreDF控制。
- `test_smht_reference.py`：合成工程测试。
- `SYNTHETIC_TEST_RESULTS.txt`、`ENGINEERING_RECEIPT.json`：当前容器实测，不代表用户GPU或真实数据通过。
- `MANIFEST.json`：交付文件SHA256。

## 合成测试

在提供PyTorch与pytest的环境中，从此目录执行：

```bash
python -m pytest -q test_smht_reference.py
```

本包没有安装第三方官方仓库、下载权重或读取BatteryLife；没有完整的真实数据runner。Codex需要参照任务文件独立完成本机集成和真实source审计。

## 边界

新网络的任何性能收益都尚待验证。总参数与强SOH-only基线相同；层次输出是同函数空间的重新参数化，任务贡献需要支持匹配正则和多尺度目标的必要对照。已有组件不否定问题驱动的方法创新，但必须如实区分先例、迁移假设与实际证据。

未修改PCSA仓库、未启动训练任务、未建立定时任务。原N46保存/停止决定保持不变。
