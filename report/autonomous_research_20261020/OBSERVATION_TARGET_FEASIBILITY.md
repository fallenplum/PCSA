# 观测状态与预测目标：只读可行性记录

日期：2026-10-20，Asia/Shanghai。范围：既有源码、说明文件、下载凭据、文件名计数、Parquet footer schema、XLSX 首行表头与小文件哈希。**本次未查看新电池的容量、温度、电流等数据行或寿命标签，未训练，未生成划分、清洗或派生数据，未访问最终 outer 模型、标签或结果。** XLSX 元数据检查解析过工作表 XML 字节，只提取首行；不声称操作系统没有读取后续序列化字节。

路径使用别名：`BATTERYLIFE_SOURCE_ROOT` 指现存 BatteryLife checkout，`HCLD_WORKTREE` 指既有 HCLD worktree。私人绝对路径不写入本报告。

## 1. 当前 C-v1 的观测量与缺失状态

现有 C-v1 可以支持“给定提供数据产品前缀，预测后续记录容量比例”的研究。它尚未认证为跨数据域统一、低倍率完全放电的 RPT 健康目标。

| 证据 | 实际含义 | 不能推出 |
|---|---|---|
| `HCLD_WORKTREE/scripts/hcld_data.py:19–24` | 前缀记录只允许 cycle number、time、VIQ；静态元数据只保留 nominal Ah 与 SOC interval | C 输入含温度、RPT 类型或完整实验计划 |
| 同文件 `:295–304、365–380` | 每条提供记录 `max(Qd)/(nominal Ah×静态DoD)`，记录局部构造；无效前缀不插补 | 每条 Qd 都是在同一标准化测量状态下获得的最大健康容量 |
| 同文件 `:386–412` | 未来标签来自每条实际接受记录，不按旧 EOL 截尾、不补尾 | 终点是认证 EOL；低容量点均代表不可逆退化 |
| `BATTERYLIFE_SOURCE_ROOT/assets/Data_structure_description.md:7–35` | 通用对象有温度、材料、静态 charge/discharge protocol 等可选字段；没有登记统一逐记录 RPT/test-type 字段 | 通用对象的所有温度和协议字段都实际完整，或完整未来计划已知 |
| `BATTERYLIFE_SOURCE_ROOT/data_provider/data_loader.py:683–699` | 存在把外部 RPT mask 写成文字的辅助函数 | 当前 loader 已生成并传递 RPT mask；本次搜索只找到函数及接口注释，未找到实际数组构造/调用 |

记录容量受健康状态、实际 SOC 窗口、倍率、温度、截止条件及恢复/测量状态共同影响。静态 DoD 归一化和前缀因果变换不能自动消除这些影响。缺少统一测量状态时，容量曲线中的变化不能全部命名为不可逆退化。

这不是“已证明所有 C 标签错误”。可确认的缺口是：**当前缓存不提供足够测量状态字段，将统一健康退化与运行/测量引起的容量变化分离。** 当前 source-only 资格试验保持原 C、mask、scaler 不变，不据本次发现回改标签。

## 2. 现有域并不采用相同记录语义

以下是实际本地预处理源码的性质，不冒充原实验记录的逐电池回放：

- **ISU_ILCC**：`process_scripts/preprocess_ISU_ILCC.py:95–121` 从 `Cycling_json` 的 QV charge/discharge 构建统一记录。`:190–209` 使用 RPT 起始时间删除 RPT 后的部分 cycling 记录并重编号；`:245–262` 读取的 RPT 对象另有 `QV_*_C_2`、`QV_*_C_5`。目前统一记录不能直接等同这两套 RPT 容量。
- **MICH**：`process_scripts/preprocess_MICH.py:96–115` 按记录首电流位于 `2.37±.01 A` 的条件保留记录并重编号。这是当前处理器的 RPT 选择启发式，不是跨域通用认证。
- **MATR**：`process_scripts/preprocess_MATR.py:208–236` 的静态 discharge protocol 为4C；charge protocol 解析 `charge_policy`。它可以描述规定测试方案，不能据此声称每条未来实测电流/温度轨迹已在预测时已知。
- **Stanford**：`process_scripts/preprocess_Stanford.py:87–105` 保留记录 VIQ/温度，静态协议被写为 charge1C/discharge.75C；本轮没有证明该常量穷尽每条记录的实际测量状态。
- **Tongji**：`process_scripts/preprocess_Tongji.py:60–81` 的 temperature 为 None，charge/discharge rate 为空值；不能用数据集名称替代未提供的真实条件。

因此，若后续研究需要“同温度/倍率/SOC 窗口下的个体退化增量”，必须先定义可观测条件的实际字段和缺失处理。当前 C 不能凭域标签完成这个限定。

## 3. Farasis / Discovery Learning 本地副本确实存在

这批数据与 2026 Nature 论文 [Discovery Learning predicts battery cycle life from minimal experiments](https://www.nature.com/articles/s41586-025-09951-7) 对应。官方数据来源为 [Zenodo v1](https://zenodo.org/records/17654407)，页面明确存在更新版本。本次没有下载任何新数据。

现有位置及实际文件计数：

| 本地别名路径 | 本次确认 |
|---|---|
| `BATTERYLIFE_SOURCE_ROOT/dataset/external/farasis_discovery_v1/` | v1 官方 readme、number relationship、RPT zip 与2026-10-17下载凭据；不含大型 raw zip |
| `BATTERYLIFE_SOURCE_ROOT/dataset/DATA/parquet_data/` | 123份 Parquet 文件 |
| `BATTERYLIFE_SOURCE_ROOT/dataset/DATA/rpt_data/` | 123份 RPT XLSX 文件 |
| `BATTERYLIFE_SOURCE_ROOT/dataset/DATA/updated_data/` | 1份官方已说明个例的更新 Parquet；不公开电池标识 |
| `BATTERYLIFE_SOURCE_ROOT/data/processed/` 与现有 dataset 根目录的定向名称检查 | 未找到本地 Farasis 统一 PKL；不把网页上的123 processed PKL描述冒充本机已有 |

官方 [v1 readme](https://zenodo.org/records/17654407/files/readme.txt?download=1) 区分 RPT 汇总表与一秒分辨率的运行数据，说明123电池属于37个近似同条件组。它还明确：7个 mission-profile/driving 电池的 aging 段因专有信息被移除，只保留 RPT 相关原始数据。因此文件存在不等于全部123电池具备同样的前100条 aging RAW 预算。

本次只读 Parquet footer schema 的代表文件字段为：`time_stamp, del_time, current (A), voltage (V), step_no, temp, source, rpt, soc, cv_hold, net_thrgh_ah, total_chg_thrgh_ah_rounded, total_dischg_thrgh_ah_rounded, total_energy_thrgh_kwh_rounded`。这是字段可用性证据，没有核验任何数值行、列完整率、`rpt` 各取值的语义或所有文件 schema 一致性。

RPT XLSX 只提取首行字段：`RPT Number, time_stamp, discharge_cap, dcr_pulse, dcr_post_pulse, time_stamp_dcr, capacity loss (%), dcr increase (%)`。映射表首行是 `cell index, group index, efc life, Cell Type`；没有查看映射的数据行或任何寿命值。

## 4. 两个本地版本必须区分

`dataset/external/farasis_discovery_v1/DOWNLOAD_RECEIPT.json:2–43` 的三个小文件，本次实际 MD5/SHA256 均匹配凭据及官方 v1 页面：

| v1 文件 | MD5 | SHA256 |
|---|---|---|
| `readme.txt` | `c67999faaf8772c209d75c2743941645` | `b515699ac44e3b5bc81b9b60a6b78ed4b2afc8811f5a1dc4f2a7362097867ef7` |
| `number_relationship.xlsx` | `cc279001e5df87a3df33fcb8208e2946` | `3274c77e71ef5dd42436e9d09ac08108154b3b87ace6059b7ff985f320cb3086` |
| `rpt_data.zip` | `653fc850fa8ea97b4d5f78c2a7e89228` | `fe688b126846715f493a8141b19c233487754bbcc3836270e566076be1842f3f` |

`dataset/DATA/` 的映射表与 v1 完全同 hash，但 readme 和 RPT zip 不同：

- readme SHA256：`85f7d6d896307d7f1118888be88c103f734b728b14645ca9e9632dad8ea3eb03`。
- RPT zip SHA256：`6999fb8dbb08d16fa1503fce0fad7381bf17b9a0d04d08ece7ff1820e7e670a5`。

不能把 `DATA/` 整批文件声称为已逐文件认证的 v1 或最新官方包。本次没有为123个大型 Parquet 做整批内容比对或解码。

本地 `dataset/DATA/readme.txt:11–18` 含2026-06-05修订，具体限制为：

1. `:12` 指定 RPT 表为标准参考。
2. `:13–14` 说明一个个例的 Parquet 合并曾有 RPT17顺序问题，需按 RPT 对齐并处理 EFC throughput；已有更新 Parquet。电池标识不在本报告复述。不能把现存文件名或时间排序直接视为全部正确。
3. `:15–16` 说明重复 RPT 可能覆盖 capacity 和 DCR 测试，建议以容量表和时间戳定位，必要时用 step number 辅助。不能仅凭 `rpt` 非空就把所有片段都作 capacity RPT。
4. `:17–18` 说明部分 active-learning operating-condition 特征使用跨近似条件组的统计人口平均。它不是逐电池未来操作计划，也没有证明只由预测时前缀计算。

## 5. 固定未来计划：当前能确认到什么程度

静态测试方案与未来实际轨迹必须分开。MATR 的 `charge_policy` 及各域静态 C-rate 元数据可作为待核验的预设试验方案描述，但当前 C 输入没有它们，本轮也没有将其加入基线。

Farasis 的37个近似同条件组为分组核查提供线索；本次已读 readme、表头和 schema **没有给出每条未来记录的完整、预测时预先已知的电流/温度/RPT 调度计划**。从整个未来 Parquet 计算的工况平均不能直接变成部署可见的计划特征；文件名中的 MP、driving、CCCV 也不能代替缺失的专有操作序列。

若未来以 RPT capacity 作为目标，仍须明确：capacity 与 DCR 测试分离、参考倍率与完整放电边界、时间/EFC 对齐版本、前缀截止规则、哪些运行条件在截止时真正已知，以及无 aging RAW 的7电池的信息预算。仅有 RPT 列名不能认证低率或完全放电。

## 6. 本轮决策与证据强度

**当前只推进 C-v1 source-only 强容量历史基准资格试验。Farasis 是下一阶段候选数据，不与 C-v1 混算、不自动建立新 split、不自动提取标签或训练。**

优势：本地已有明确分开的 RPT 汇总与细粒度运行记录，可避免把全部普通循环容量都当作同一测量条件下的健康标签；小文件官方身份可核验。

风险：版本修订、capacity/DCR 混合、7电池数据删减、未认证低倍率/完整放电、未知未来运行计划和原始谱系均仍需具体合同。不能根据本次元数据发现宣称新任务已经准备完成、已有新机制成立，或新的划分抹去历史曝光。

置信度：本地文件存在、计数、小文件哈希、实际代码和说明字段为高；123电池逐点测量语义一致性、未来计划可见性和可用预测收益未建立。

源码身份（本次读取的实际本地 SHA256）：

| 别名文件 | SHA256 |
|---|---|
| `HCLD_WORKTREE/scripts/hcld_data.py` | `da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817` |
| `BATTERYLIFE_SOURCE_ROOT/process_scripts/preprocess_ISU_ILCC.py` | `cc87257941753f43a63a07408ed0a27e66efb1b638066322bdb1baacc778aac9` |
| `BATTERYLIFE_SOURCE_ROOT/process_scripts/preprocess_MICH.py` | `84d887794dcb8c519333f064e2fc78c1f1ce938db9560ef0524ad3968bec4cba` |
| `BATTERYLIFE_SOURCE_ROOT/process_scripts/preprocess_MATR.py` | `1834c209312f8b63e6f09c87ad2671e23befe3ec0d90afcafb4b417e462970ea` |
| `BATTERYLIFE_SOURCE_ROOT/process_scripts/preprocess_Stanford.py` | `e8969b29ffded9f9443b05e4e30e6add65af57c06657a9c95bd215e743e7c056` |
| `BATTERYLIFE_SOURCE_ROOT/process_scripts/preprocess_Tongji.py` | `8ea751a2eaa7d5c78e3b73e620616af48c54d5bde513e55146286f82fd02d5d7` |
| `BATTERYLIFE_SOURCE_ROOT/data_provider/data_loader.py` | `8a54cf0f9a3c13011fd73d89bdd035a6b91ff5a31d67d59d0708caa1b0274755` |
| `BATTERYLIFE_SOURCE_ROOT/assets/Data_structure_description.md` | `edba506ecef6fa197ab12773198d455a50349f85269048f14e26e922082c94aa` |
