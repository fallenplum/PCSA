# 物理坐标边界

canonical float16，四通道 V/I/Q/normalized coordinate。没有可信 timestamp、电流积分、初始 SOC/容量与 phase 元数据合同；300位置不是验证SOC。float32 cast不恢复量化前信息。A组 BLOCKED_UNVERIFIED_PHYSICAL_COORDINATE，P3物理轴比较 UNTESTABLE_IN_CANONICAL。
