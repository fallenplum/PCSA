# Source内部OOF：prepare元数据独立核验

**PASS，仅限prepare静态元数据与opaque原字节身份。** 本次39项检查族全部通过；没有重新解析容量、响应、目标或网格数组，没有重算scaler均值/std或模型初值，没有加载权重、fit/forward/optimizer、网络请求或Git操作。真实训练及最终误差验收须另等全部产物，不由本报告提前宣告。

执行公锁为`05535ae819451b6230aea3d4617bf06566509e302cad04d5284d61ddc63c60be`；14份代码/测试/协议原字节SHA、公私锁共同字段、前缀NPZ的opaque SHA和折分配SHA一致。root报告锁已在`91096c50c615d2059bacdfe27bdba66b9373fae8`推送并核对远端；本审计只核本地原字节，没有再次查询remote。

## 队列、折与统计来源

原259名册及140 train/46 val/46 test/27 pending角色保持；只有120个旧合格train前缀进入本阶段。按静态UID及条件salt独立重算五折，恰好每例held一次，且FOLDS文件保持旧registry顺序。原1个无future监督前缀未被排除：恰好一次held、四次参与训练前缀统计；20个短source不补位，val/test/pending不进入新字段数值读取。

|fold|完整训练补集|held|训练前缀条件数|static维数|
|---|---:|---:|---:|---:|
|0|97|23|36|95|
|1|97|23|35|94|
|2|95|25|36|95|
|3|96|24|36|95|
|4|95|25|37|96|

每份scaler的fitted_uids等于该折完整补集，含无future者；与held集合不交。type词表和条件one-hot词表与静态训练补集完全一致，20个response_support均为该折训练前缀数（资格中mask全真）。只选择性解码scaler的UID/fold/词表/支持等元数据，**没有解码其base mean/std或response mean/std数值**，不能称这些数值已独立重算正确。

公锁中五折×两seed共10组MLP H/HR初值签名字典完全相同，实际初始化/乱序seed公式、静态/输入维数和参数数与合同一致；5组Ridge H/HR签名相同。这里是锁内初值身份检查，不是重新构造模型，也不证明正式fit后的实际初始化；后者需逐单元config/state收据核验。

## 来源及访问账本

- 新字段资格245件工件全部opaque SHA不变，严格对应原120个train的SELECTED_SLOTS/LEDGER及五个根元数据文件；原资格公锁/结果、73项独立核验、私有DONE/manifest哈希链一致。
- 原提供产品744件payload及186份单元ledger opaque SHA不变，原21项核验/公私元数据仍绑定。所有test/pending产品目录仍不存在。未重新解码任何RAW/四列产品/SELECTED_SLOTS数值或TARGETS。
- prepare ACCESS_LOG恰240条：120 INPUT及120个仅responses对象读取，每UID每类一次；记录的responses物化槽数2400。TARGETS、raw Ah和val/test/pending数值读取记录均0。该计数来自冻结实现与已保存日志的交叉核对，不是独立运行时追踪或再次执行parser。
- 固定清单P0 30＋条件P1 10＝最多40共享fits，调试/人工optimizer0、自动fit retry0；固定100epoch末checkpoint、无held/val选模、固定7306日格。这里只核准备合同和清单，**不核当前已完成训练数量**。

根报告过发布失败及pre-CLAIM TLS问题，并在保留日志后调整进程内Git TLS传输；本次不重跑传输、不查看模型参数，也不把网络尝试算作正式fit尝试。后续训练审计应以CLAIM/CONSUMPTION/完整回执核实真实拟合数及重试，不以PID、网络日志或prepare锁推断。

公开核验JSON为`PREPARATION_METADATA_VERIFICATION.json`，原字节SHA256 `594e8da3bcbca0935869ab5268585640c6fcdc761f3ae7c60700e98940fa4741`；完整私有元数据核验表SHA256 `f1d4275fc07eba4b3770d27c972b86c441783013ccb8c0aedb2607da743161cc`。公开内容只有检查项、聚合fold/支持/维数、计数与hash，不含实际UID、均值/scale、容量/响应、预测或权重。

优势是固定折与来源身份可在不重新读数值的条件下追溯；限制是opaque身份不能替代独立数值重算或实际fit恢复。当前39项元数据/哈希检查的证据置信度高；预测增量、物理机制或泛化表现没有由本次核验新增证据。
