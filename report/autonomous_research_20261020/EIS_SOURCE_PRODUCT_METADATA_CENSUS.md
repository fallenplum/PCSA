# EIS全source名册与产品角色：目录元数据普查

2026-10-21。**全部24个variable-discharge相邻电池目录均保留，确认8个channel各3个cell；本次没有按文件完整性筛电池。** 只读既有`PRIVATE_DIRECTORY.json`及完成获取回执，没有打开ZIP或成员，没有数值解析、联网、模型、fit、scaler或Git写操作。下列大小和事件存在性均为目录声明，不是数据CRC/数值资格。

## 全事件普查：固定block2–30，提供记录cycle1–116

名册先从全部紧邻目录固定，再检查每cell formation000a03-GCPL/04-GEIS及普通block2–30的steps1–16。显式相邻目录与从后代条目恢复的父目录集合一致；同层另有1个非目录文件，不计成第25块电池。Mac资源条目不作source，未因缺件选后block或换cell。

|项目|目录计数/声明字节|
|---|---:|
|预期事件|24×466＝11,184|
|唯一存在事件|11,118|
|缺失事件|66（GEIS32、GCPL34）|
|重复/歧义事件键|0|
|任何所需事件缺失的cell数|6，全部仍保留|
|所需存在成员声明总字节|774,861,427|
|单成员最大声明字节|455,207|

其中64件缺失位于4个cell的cycle1–4：每cycle四个事件均缺。其余2件均为cycle116的充电GCPL，即block30 step14；没有缺未来放电目标GCPL。正常老化block起点为2的20个cell、起点为3的4个cell；各cell目录声明末block为30–38。初始化命名block0/1与普通老化起点分开，完整起止列表只私有保存，**末block/未来支持长度不得进入模型输入**。

## 后继最小产品角色：不读取其他未来EIS

另按主执行者的新范围，只列formation03-GCPL、cycle1–116的charge/discharge-GCPL及cycle21的precharge-GEIS；不修改上面的完整事件普查，不构造数据样本或解析器。

|项目|目录计数/声明字节|
|---|---:|
|预期产品角色|24×234＝5,616|
|唯一存在成员|5,582|
|缺失角色|34：charge18、discharge16|
|重复/歧义角色|0|
|声明总字节|752,908,984|
|单成员最大声明字节|455,207|
|每cell声明字节范围|24,311,644–41,065,255|
|formation03-GCPL唯一存在|24/24|
|cycle20放电GCPL唯一存在|24/24|
|cycle21预充EIS唯一存在|24/24|
|future21–116充电GCPL|预期2,304、缺2（均cycle116）|
|future21–116放电GCPL|预期2,304、缺0|

原候选“20个完整cycle”不能覆盖全部24例：4例缺cycle1–4。主执行者已明确后继应保留固定cycle1–20槽位和mask、anchor从≤20最后有效容量取，不删这4例、不压缩记录坐标；本次没有据此生成输入或确认任一容量值有效。即使cycle20文件存在，有限/非负容量及事件规则仍须后继数值合同核验。两处未来充电缺件亦保留，不能靠放电目标或邻cycle补成未来电流输入。

大小声明位于后继拟议的512KiB/成员、800MiB总读取上限内，但这不代替执行前锁定，也不自动授权读取。未来电流将如另立合同，仅能称离线给定实际日志代理条件，目录存在性不认证事前命令或现场发布时间。正式模型预算仍未登记。

## 保存与身份

私有命名空间为`.cache/autonomous_research_20261020/eis_source_product_v1_metadata`：`SOURCE_COHORT_METADATA.json`保留全24名册、channel映射、全部固定角色/缺件/重复及每cell声明大小；`PROPOSED_PRODUCT_ROLE_METADATA.json`另保留5,616产品角色，不公开原cell映射。未发布的初稿曾将非formation命名block0/1也计入起点描述，已单独在私有实现说明记账并明确修为正常老化block≥2，未改变名册、所需角色、字节或缺件计数。

|对象|SHA256|
|---|---|
|既有中央目录元数据|`d7fda98cf92c891f0ca2d08cbf68489349b6d3bef9232f3a94c24c61b358f3bd`|
|私有全名册元数据|`9f844267040f7417697b70b93ae6d313e207b949b77444295ba6da0942b66f95`|
|私有产品角色元数据|`10c2e5f2f3c0d1e91e440fed0b2c02729219b01bef24aacd3522b0fd9a8be1d9`|
|匿名`SOURCE_COHORT_METADATA_SUMMARY.json`|`02c44b603b36a77fabe507e6a94823e4f2e4c29baa60dfa467ea41021ea5d210`|
|匿名`PRODUCT_ROLE_METADATA_SUMMARY.json`|`26d844c990d3a47609a6a510f4870b3d446d88a5f6ac7870446626a5a9cf939b`|

两个匿名JSON位于`results/autonomous_research_20261020/eis_source_product_v1_metadata`，仅含聚合计数、声明字节及哈希，采用LF；不含原cell名、容量值或私人绝对路径。

优势是全名册先固定、缺件和坐标透明，能在数值读取前限制后继工作。风险是文件存在不代表schema、有效容量、双充电run、EIS网格或时钟规则通过；本次也没有为未来操作建立命令来源。对本次目录计数的置信度高，对实际数值支持尚不作判断。下一步只等待独立数据协议及其实现审查，不把本次元数据普查说成模型实验完成。
