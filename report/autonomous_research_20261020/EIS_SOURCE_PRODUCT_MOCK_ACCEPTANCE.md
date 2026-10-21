# EIS固定source产品构建器人工验收

2026-10-21。这里只验收自有构建器，不是实际24块电池的资格结果。本阶段未运行真实prepare/run、未打开真实ZIP成员或参考NPZ数值；未拟合scaler或模型，context、forward及optimizer更新均0。旧V1格式失败与V2缓存格式重放的代码、回执和协议均未修改。

## 实际验证

执行`python -m pytest tests/test_build_eis_source_product.py -q --basetemp .cache/autonomous_research_20261020/eis_source_product_synthetic_tests`，**23/23 PASS，4.88秒**。数据、ZIP及参考网格均由测试现场人工生成；没有作者代码执行。测试中的完整流程使用人工24块、8个channel各3块、5,616个固定角色，完成prepare、单次run、完整成员CRC及私有产品/匿名公共收据核验。这些是人工数据读取，不计真实源数据读取。

边界覆盖：两正电流run的样本均值、单负电流run的中位电流和末容量；零容量保留；不修复相等或回退时钟；不从多个run中择优；57个正唯一频率、固定顺序和容差；普通前缀缺槽不压缩及最后有效anchor；Q0可缺失；每块12个普通前缀/48个条件query的整体资格；未来容量和query之后操作变动不影响合法前缀；缺操作的支持沿query前缀传播；非授权EIS/域、成员歧义、预算和固定24名册拒绝；CRC失败没有虚报通过；prepare不加载数值且整ZIP新哈希一次；run不重复整ZIP哈希；锁漂移在成员打开前停止；CLAIM禁止自动重跑；公共JSON为LF且无人工原身份、路径或数组。

## 冻结前实现身份

以下为本地原始字节SHA256；不声称跨Git换行转换仍字节相同。

| 文件 | SHA256 |
|---|---|
| `scripts/autonomous_research_20261020/build_eis_source_product.py` | `29e089fcb5bf7ee6fe1a6e86af8d1a92a1f34b2dfa94503737e5faf0ec4e21a0` |
| `tests/test_build_eis_source_product.py` | `d4d25c5ad19944141d21e366005406787e9c3b9bb161f134c07eeb02ebe42143` |
| `report/autonomous_research_20261020/EIS_SOURCE_PRODUCT_PROTOCOL.md` | `69e305111f166fd209d0b61ea011a37a4fae25da851c6fccb7e153229cbb6045` |

构建器运行时绑定冻结V1/V2自有实现和原V2参考制品的SHA；prepare只验证参考字节身份，run才新增一次参考数值加载，作为旧网格坐标，不计新源数值解析。每个实际存在角色一次读取；缺件保留，失败返回字节及逐角色凭据私存，不自动更换成员或解析规则。无异常支持不代表原物理测量被认证。

## 产品接口与解释限制

私有`PRODUCT.npz`保存`prefix_q`及mask（24×21，Q0..20）、`past_actions`及mask（24×20×3）、`eis`及mask（24×57×2）、`eis_freq`、`future_actions`及mask（24×96×3）、`targets`及`target_mask`，以及固定cycle键、anchor、条件query支持与每块资格。缺失值的零是存储占位，不是观测或插值。`CELL_METADATA.json`保持同一24块顺序；真实身份仅私有。

`PRIVATE_PRODUCT_RECEIPT.json`和匿名`SOURCE_PRODUCT_QUALIFICATION.json`分别登记固定队列、角色/CRC/解析计数、支持数、产物/锁hash。仅当`status=PASS_FIXED_SOURCE_DATA_PRODUCT`且`all_source_cells_qualified=true`、24块全部达原门槛，才有后续匹配基线资格。每个query只允许读取自身之前的未来操作；容量标签不进入前缀。运行结束仍可能整体STOP，当前没有实际资格数字。

优势是固定名册和事件规则下可追溯地检验EIS的条件增量。限制是24块小源队列、实际未来电流代理、提供放电容量与倍率耦合，及未重建跨程序物理时间。人工验收不能认证真实数据支持、在线未来命令、标准SOH、因果健康机制或预测增益。真实prepare/run须由主代理审查、冻结并发布后另行执行；本验收没有Git写操作。
