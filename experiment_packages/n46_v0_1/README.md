# PCSA N46：前缀预测响应识别与轨迹适配（v0.1）

**交付日期：2026-10-17。状态：研究设计＋参考实现；尚未开展 BatteryLife 实验。**

本包用于交给 Codex 在 `fallenplum/PCSA` 中实施，不是已验证的新模型。已完成的自动检查仅为本容器内 20 项合成工程测试，不涉及原始电池数据、真实权重、准确率或 GPU 训练。

## 阅读入口

- `N46_MODEL_AND_EXPERIMENT_SPEC.md`：完整问题、逐层结构、公式、损失、实验矩阵、判定规则、统计与风险。
- `LITERATURE_CODE_AUDIT.md`：本轮论文—代码对应，以及哪些模块不采用、为什么。
- `CODEX_TASK.md`：可直接作为 Codex 任务输入的执行说明。
- `N46_DESIGN_v0.1.json`：拟冻结设计。它不是已经在远端登记的实验锁；Codex 必须加入环境、依赖、split、数据及代码哈希后，先提交执行锁再训练。
- `reference/n46_model.py`：主模型适配器与可微 GLS；依赖原仓库的 N1 C0 core。
- `reference/control_heads.py`：两个有实际活动参数的普通修正对照。
- `reference/time_fe_baseline.py`：明确披露改动的 SOH-only Function Encoder 任务适配基线。
- `reference/private_core_smoke.py`：供Codex本机使用的真实core＋合成输入集成检查；本容器未执行该私有core检查。
- `tests/test_contracts.py`、`synthetic_tests.log`、`synthetic_tests.xml`：合成测试及真实运行记录。
- `SOURCES.json`：阅读来源、正文版本、实际核对的 Git blob SHA。

在解压目录运行工程测试：

```bash
PYTHONPATH=. python -m pytest -q
```

Windows 可先在 PowerShell 设置 `$env:PYTHONPATH='.'` 再运行 pytest。

## 当前边界

本包不包含 PCSA 私有仓库副本、原始 BatteryLife、缓存、预训练权重、旧实验权重或第三方论文全文。真实数据、基线构造、query target 规则、GPU 行为和现有仓库测试需要 Codex 本机核对。不要把本包合成测试当作 PCSA 的独立复现。

新方案仅拟命名为 N46 / PRFA（Prefix-Response Function Adapter），未核实该缩写的全球唯一性。Function Encoder、共享均值＋残差、最小二乘、Bayesian last layer 都是已有思想。本轮可检验的增量是：**时间截断合法的预测响应、共享锚点相关结构的工作预条件、以及受控的短响应到长轨迹映射**。

默认不改 `main`，不启动最终 outer / Na / Zn，不删除旧结果。不允许读入第 101 圈后的真实目标来计算任何测试电池上下文。
