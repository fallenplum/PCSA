# 产品资格门禁：独立只读验收

日期：2026-10-21。**PASS，限人工工程验收；尚未运行真实资格阶段，不能据此宣布32例产品无冲突。**

|审查文件|SHA256|
|---|---|
|`qualify_farasis_provided_capacity_product.py`|`7fcd6e5e69afda9ebf500b2600cd51340697d1092a9568d3092a43883e61d610`|
|`test_farasis_provided_capacity_product.py`|`dbeb19b3f0fdb88c9688f52333557e58112665e63265d561994928aa65fdc816`|
|`PRODUCT_CONTRACT_QUALIFICATION_PROTOCOL.md`|`98a3166833869264da41f6a5727360ce639082546e0fe4fe3ff14a0966013be4`|
|`PRODUCT_CONTRACT_QUALIFICATION_ACCEPTANCE.json`|`0fbe402c736122195ec74837fba7b4c0c22c6116cf4619d42b5d1277ece09d34`|

最终身份版独立执行既有人工测试：**11/11 PASS，6.05秒**。仅合成JSON及不打开的人工Arrow占位文件；真实prepare/run、真实TARGETS读取、raw/RPT/Arrow观测解码及fit均为0。此前b4c2版本11项通过仅作为历史；本次重新核对新增public verifier的完整identity绑定与stale tests SHA拒绝，结论绑定上表最终版本。

静态核查确认：全部32例存在屏障和源身份/哈希先于任何TARGETS JSON解码；prepare仅冻结身份；run以单次claim执行显式qualification-only目标解析。它从保存的identifier.original重新规范化、重算全部canonical重复和每行unique_ID，检查初始0唯一、表完整、时间可解析/时区可比及原有限正mask一致性。任意一例冲突使整个后续门禁STOP，不删除冲突行、电池或修改INPUT。

公开证书只含匿名计数和SHA。下游public verifier不打开TARGETS、raw或Arrow，PASS证书与全部32源公开收据/完成身份绑定，并要求资格公开锁中的identity与当前代码、协议、人工测试及验收SHA完整一致。Arrow内容本阶段没有复算SHA，只依赖原DONE及公开收据中一致的既有SHA；协议与输出明确说明此范围，不冒充内容复验。

优势是补上“未来重复先被query_support屏蔽却仍能启动学习”的资格空洞，并保持运行单元heldout标签隔离。风险与限制是：只审查提供产品结构，不认证单位/测试条件、在线发布时间、可预测性或机制；真实证书可能STOP。实现逻辑置信度高，真实产品资格目前未判断。
