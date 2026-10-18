# HCLD C01：P0 通过，准备登记 P1

日期：2026-10-18，Asia/Shanghai。分支 `codex/hcld-observation-dynamics-v1`；研究父提交 `4693f62003df1e5febeaa036e16e584580de3ae0`，先期工程提交 `b547f8bb5f4a78ca3c9656c765537099741ccace`。

**真实 C 数据合同、工程测试、source-only 八电池学习性及资源检查通过；本报告形成时正式 fit 为0。** 首次只有四文件导致的缺包阻塞已经解除。原阶段报告另存 `RESEARCH_REPORT_ENGINEERING_PARTIAL.md`，原包与负结果不覆盖。

## 包与实现身份

完整 ZIP SHA256 为 `c7e19f0c92cfd154773139b608c3a3dcc55ff0104709f38729e585073208113b`。10 文件完整，MANIFEST 核验其余9文件；先前四规格逐字节相同。没有独立 TEST_MATRIX 文件，工程要求位于 CODEX_TASK/03/04，不再用猜测文件名阻止执行。

六组新结构和完整 B_BMF 已可运行。共同模块按同 seed 逐张量匹配初始化；H_FIXED 活跃补偿比被替换 attention 多6参数。B_BMF 保留官方固定版本双视图、四层 decoder、memory、gate 和合法辅助监督；metadata zero、固定 phase 位置、SOH 派生特征、128节点和 missing 适配明确记录，不能称论文原任务完整复现。

## 数据合同与真实检查

主合同 `DATA_CONTRACT.json` SHA256：`6da44daf7e69e29298fb8a66f4a7c62dcaca2e68ae6c40b470da11daef717048`。

| 历史固定 task | source-train | source-val | inner-prefix | 排除 |
|---|---:|---:|---:|---:|
| outer HUST / inner ISU_ILCC | 352 | 38 | 142 | 0 |
| outer ISU_ILCC / inner MATR | 299 | 32 | 103 | 0 |
| outer RWTH / inner Stanford_2 | 386 | 41 | 101 | 0 |
| outer MATR / inner Tongji | 365 | 39 | 69 | 0 |

去重576电池全部通过“完整提供对象先切”与“删除后缀对象”的 C 前缀一致检查。每个可用 source 域最多2条、合计20条固定真实样本，未来扰动保持一致，修改前缀容量与 RAW 确实改变相应输入。逐点重采样左右来源/权重、容量最大值来源、记录序号/原循环号/原时间及明确的标签支持已保存本机；private provenance manifest SHA 为 `8a8fee8c493c135d3bf195cf9140e8bd5f6ae9bc5c41cd07b4b882434c4b2e1b`。

SOH 使用该记录 Qd 最大值 / 静态额定 Ah / DoD；完整 SOH100 是 prefix cohort 要求。VIQ 保留 V/A/Ah，采用已登记0.01C电流阈值、记录内时间150点及不跨缺测/rest/倒序/大gap的插值。point_valid 广播到共同三通道 mask，不能把0填充值当观测。详见 `C_DATA_RULES.md`。所有 source 域均有合法未来与 query 监督，未来0支持个体规则为保留并披露，不按预测误差删样本。

标准化仅由每 task 的 source-train 前缀拟合。1552次合法 source 角色实例（train1402、val150）逐 task 登记。415条 inner 身份会在其他既定 task 合法作为 source；这不允许本 task 提前评分。完整 pickle 反序列化确实读取未来字节，计算依赖边界由先截断后变换保证，不能声称操作系统从未读过后缀。

本轮认证仅限提供数据产品上的 C 变换；未知上游仪器处理、历史 cohort 选择和历史开发暴露没有被消除。保留记录序号不自动等于等效全循环，最后标签支持不是认证 EOL。旧 L 标签/分数只作历史背景，新主表所有模型重训。

source-train 有效 key 内 coverage 变化比例依次为0.162358、0.057843、0.147798、0.047575，因此保留默认 H_FULL。coverage 来源和程度随数据域变化；它仅为可用性先验，不是校准不确定性，尚无 H4 性能证据。

## 可学习性、数值与资源

工程主测试：**138 passed，0 failed，0 skipped**，含 CUDA dropout+Adam+RNG 精确恢复、真实模型预热状态、有效批归约、完整56 source seal/64 toy inner汇总、防错模型复制与数据漂移检查。独立复核及修复记录保留，不声称是原包自带模型测试。

固定第一 task 的八个 source-train 电池，来自字典序前四个 source 域各首2 ID；没有按目标表现替换样本。使用独立八源 scaler、关闭 dropout。七组均在80次更新达到已定的训练误差下降检查，总7个真实 source debug fit、560次更新；全部调试权重丢弃，正式重新初始化。它们只说明可执行学习性，不是外推收益或模型排名。

RTX4060 Laptop 8GiB，FP32、TF32 off。全部七组真实 batch1/32 推理和 effective32 更新通过。根据实际 profile，将正式 physical batch 登记为32、effective32、accumulation1；保持有效更新数、query分母和全部样本。原 micro8/accum4 路径与数值测试保留。

运行时 matrix/conv MAC 计数包含 attention 乘法，以一次点积乘加为1MAC，排除 bias/激活/softmax/norm/逐点门控；不是所有算子的总 FLOP。batch1：B_S 29,184；B_R 211,792,384；B_CAT 211,837,952；H_FIXED 210,605,056；H_ALIGN/H_FULL 215,892,992；B_BMF 174,287,360。原 PyTorch 支持算子下界保留，不混称完整 MAC。

## P1 执行与边界

接下来先推送 execution lock，并核验远端实际包含同字节锁；远端登记 receipt 另提交推送，之后才正式 fit。七组 × 四 task × seeds42/2024，共56新 fit，单配置，不复用历史分数或权重。上限300/min80/patience40，H_FULL预热30且joint从31选模；baseline原生优化明示，所有其它默认训练合同不变。

先完成56个 source 选择与独立选中权重 replay。B_ENS 使用 source-val 五候选 task级权重，两种子共同选，计20次权重比较、0个新神经 fit、2模型推理成本。所有源证据与权重封存后，才统一打开本批 inner 目标并评分。per-battery/seed/四时段、来源风险和改善比例配对报告。

优势：输入、标签、共同 cohort、优化与执行身份现在可核验，可据同信息比较研究假设。

风险：只有历史开发域，尚无新外推效应；数据产品与继承 cohort 不代表仪器级因果认证。P0正确性置信度高，依据实测检查；性能收益仍未知。P2/P3、第三正式 seed、outer/Na/Zn 与新增骨干不自动执行。
