# N35 父提交与证据审计

实际远端父提交：`4c2ca2627df59fca59137451c520ed88a579e173`。SSH/代理失败后通过禁用代理的 HTTPS fetch 获得。

N34 父分支部分文本被 Base64 文本传输，本分支只恢复原始字节，不修改数值；逐文件对比在 P0/N34_TEXT_TRANSPORT_REPAIR.json。N34 v3 与旧 P2 不纳入本轮。

历史 N30：ABS 3.529104%、SADT 2.763750%，仅历史背景。N34 修复版未证明 ODE 必要性；本轮只改 encoder。N0 原始合同曾禁止 anchor，后续 N30/N31 明确锁定 anchor，N35 服从后者，不能把 N0 的历史限制默认为当前限制。

所有必读文件 hash 见 P0/EVIDENCE_FILE_HASHES.json。BatteryMFormer 论文：PAPER_ARTIFACT_NOT_LOCAL；没有声称阅读全文。额外四任务在任何 probe/训练前锁定，仍为 development。
