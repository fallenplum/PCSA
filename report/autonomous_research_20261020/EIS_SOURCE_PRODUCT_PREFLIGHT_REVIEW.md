# EIS 24源电池数据产品：独立静态审查

2026-10-21。**builder与事前数据产品协议在所核路径一致，未发现执行前静态阻断。** 这支持按已登记prepare/发布/单次run顺序执行，不表示实际24例已通过、模型训练获准或信息增量成立。

## 固定范围与读取门禁

先绑定已冻结的24-cell census和角色metadata，核8channel各3cell，原顺序和别名只留私有。预期角色精确为每cell formation03-GCPL、block2..30的116cycle各充/放电GCPL、cycle21前充电GEIS（block7step01）：24×234=**5,616 roles**。缺件保留原槽位，不换cell、cycle或block；目录重复/角色/channel冲突拒绝。成员路径须属指定`variable-discharge/cell`且与冻结目录条目一致，无fixed-discharge/别化学域成员解码路径。

prepare在payload前核所有声明成员单512KiB/总800MiB预算，做一次完整ZIP字节SHA；不加载参考NPZ数值或解析新成员。run先核实现/协议/tests/依赖、metadata/选择、ZIP size/mtime和中央目录，之后每存在角色仅一次有界完整遍历。实际逻辑返回继续受512KiB/800MiB限制；CRC/EOF无异常后才计通过。失败保留已返回字节与错误，继续原固定集合，没有重试或改格式。完整ZIP hash复核属于压缩字节读取，不等于别域成员解码；逻辑返回限制也不冒称内部ZIP物理IO测量。

## 数值、角色与前缀边界

- 只导入哈希绑定的冻结自有V2严格parser和V1连续run函数，不执行作者源码。GCPL必需6值/GEIS4值加可选单末空，finite/header规则不放宽。GCPL时间不严格递增即该角色不支持；无时钟修复、排序或删行，异常原字节私存。
- 充电须恰好两个连续正电流run；放电须恰好一个`I<0且ox/red=0`连续run。action固定为两正run样本均值及负run电流中位数的相反数，不消费实际时长或未来充入Ah；这是已声明的实测代理，不是作者倒数第10点的严格复现或事前命令认证。末Capacity≥0才支持提供容量，**0保留目标支持**；容量不支持与电流支持分别记录。
- EIS仅当前cycle21，不读取其它普通GEIS或充后EIS。须57行、finite、正且不重复频率、文件内严格时间递增，并与冻结V2参考网格按原顺序及固定容差一致。保留Re和原−Im，不插值、翻符号或按效果选谱。旧参考NPZ在run中哈希验证后只用于固定频率坐标；其数值加载单列计账，prepare不加载。
- Q0可选，Q1..20和过去action保持固定槽与mask；未来容量进入单独targets，anchor仅由Q0..20最后valid产生。未来电流进入单独future_actions。`prefix_inputs`白名单无targets、future mask、资格结果或未来长度；`query_action_prefix`仅复制≤h条件，并不检查目标值或>h尾部。
- `conditional_query_mask`联合了target支持及截至h全部action支持，**只能用于监督/评分/已登记产品资格，不能作为模型X或scaler输入**。后继仍须先在输入可构造query保存预测，再按标签支持评分，不能把未来mask混作已观察状态。保存整个PRODUCT并不等于其中所有字段都获准进入模型。

所有24cell全登记，前缀有效普通Q≥12、当前EIS/anchor有效、至少48个共同条件query是已登记的资格门。未达标则整体STOP，不删失败cell或压缩cycle；这些阈值不证明24例具有足够统计功效。跨程序时钟未重建，文件/cycle角色提供记录顺序，不认证现场发布时间。

## 发布、验收范围和局限

逐角色日志、数组、容量/电流、原名及错误全文均私有；公开仅总支持、逐h支持、状态/异常类别、hash及限制，无逐cell身份/Q。fit/context/forward/scaler/优化路径不存在。优势是原队列、角色与未来条件边界明确；风险是小队列、实际未来电流代理、固定频率和运行规则的支持可能不足；只有真实run才能判定。信息预算合法的离线条件任务不因尚无命令发布记录而一概无效，但不得升级为在线、标准健康或因果预测。

实现者报告23/23纯人工测试通过，本代理**未重复运行**，也未逐项另做人工实验；此次独立范围为完整builder/协议静态读取和tests文件身份绑定。本代理没有打开真实ZIP/缓存NPZ/成员/数组/标签，没有执行prepare/run/作者代码、联网、模型、fit或Git操作。只新增此报告，未修改被审文件。静态路径判断置信度高，实际产品资格未认证。

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/build_eis_source_product.py`|`29e089fcb5bf7ee6fe1a6e86af8d1a92a1f34b2dfa94503737e5faf0ec4e21a0`|
|`tests/test_build_eis_source_product.py`|`d4d25c5ad19944141d21e366005406787e9c3b9bb161f134c07eeb02ebe42143`|
|`EIS_SOURCE_PRODUCT_PROTOCOL.md`|`69e305111f166fd209d0b61ea011a37a4fae25da851c6fccb7e153229cbb6045`|
