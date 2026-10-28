# 元数据来源与本轮范围

本轮使用作者固定版本的倍率表核实 ISU_ILCC 的规定充电、放电倍率，并以倍率 pair 捆绑作者不同 G 组。作者 README 的 3.1、3.3–3.5 节用于核实静态规格、充电方式及电池身份语义。原文件快照、字节 SHA256 和 Git blob 身份保留在本地来源索引；公开 schema 仅包含来源链接和哈希。

- [作者固定版本倍率表](https://github.com/tingkai-li/early-prediction-varying-usage-data/blob/d1f55356b4bb56b92c81b92d623d76de70345257/feature_extraction/cycling_conditions_wo_DoD.csv)
- [作者数据 README V2.0](https://ndownloader.figshare.com/files/43754898)
- [固定版本 BatteryLife ISU 处理器](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/process_scripts/preprocess_ISU_ILCC.py)

DoD、测量温度、数据集身份、作者 G 编号和未来目标均不进入 M。ISU 单来源下其余核实规格是常量，最终只保留充、放电倍率两列。未声称相同倍率 pair 的电池具有完全相同的物理条件。

MATR 的本地归档及处理后对象缺少原始 `policy_readable` / `charge_policy` 字符串。官方论文与加载代码说明了原始策略的来源，但本轮未取得可逐电池对应的小型原策略表，也未重新下载原始大体积批次二进制数据。不从混写 SOC 的旧 JSON 反推原策略。按事前合同排除 72 个缺原字符串的记录与 31 个 2019/不兼容家族记录。

- [Severson 等官方论文](https://web.mit.edu/braatzgroup/Severson_NatureEnergy_2019.pdf)
- [作者加载仓库](https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation)
- [BatteryML 官方 MATR 加载器](https://github.com/microsoft/BatteryML/blob/main/batteryml/preprocess/preprocess_MATR.py)

该排除描述本轮可核实资料的边界，并非证明 MATR 不能开展该研究。因而即使本轮达到数值门槛，也只支持 ISU 已知来源内、已核实因素逐维范围内的回顾性协议组预测；不支持跨来源、跨材料或完整真实工况泛化。
