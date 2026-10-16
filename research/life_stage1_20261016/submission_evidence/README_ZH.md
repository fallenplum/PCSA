# 投稿证据包：既有对照复核与合成合同

先读[就绪决定](READINESS_DECISION_ZH.md)，再查[主张矩阵](CLAIM_EVIDENCE_MATRIX_ZH.md)、[创新边界](NOVELTY_BOUNDARY_ZH.md)和[最小控制](MINIMAL_MISSING_CONTROLS_ZH.md)。当前版本v2；[修订记录](REVISION_LOG_ZH.md)保留四份v1逐字节原件。此包不声称新颖性或录用已成立。

源证据固定于`cdc1ac55c24130ebe00010accba214e34f58ea0b`，未改旧脚本或结果。N24只证明一个具体变换失败；TH1已有168格且当前V4屏蔽CE/EE；独立CP为seed42 24/24；N43已有强SOH-only基线。具体限制见四文档。

## 仅复现合成合同

依赖Python和NumPy，不需要电池数据、PyTorch、GPU、模型或权重。进入本目录后运行：

```text
python test_synthetic_contracts.py --output TEST_RESULTS.json
```

14项测试只使用代码内虚构数组，验证N24混合通道的轴语义与单位耦合、逐通道参照差异、SOH-only居中保持V/I/Q与CE/EE不变、加回可逆、TH1 V4的CE/EE屏蔽。PASS包含“确认N24存在跨单位耦合”，不是模型成功。输出执行时间随环境变化；没有电池评分、CI或p值。

`synthetic_contracts.py`是当前公开公式的最小转写和单位隔离参照，不导入或执行旧runner，不认证历史训练身份；正确逐通道参照没有真实实验结果。禁止将SOH标量从异单位V/I/Q统一相减。

发布范围仅限此目录的公开文档、v1快照、合成源码和结果。`PUBLICATION_INDEX.json`只列本包公开工件的完整性信息，不是私有输入清单。逐文件发布回执在本地独立保存。所有旧STOP决定持续有效。
