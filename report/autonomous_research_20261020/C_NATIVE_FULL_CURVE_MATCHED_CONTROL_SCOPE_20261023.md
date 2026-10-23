# C-native完整曲线与强H匹配控制：有限资格核对

2026-10-23。**已完成完整RAW比较；尚未在本次所核路径中找到“当前同一强H路径、同结构参数及梯度合同下，将摘要改为native完整150点可学习编码”的已完成匹配比较。** 前一句必须保留，后一句是有限覆盖结论，不是全历史不存在的证明，更不是新表示有效或新机制成立的证据。

本次只读现存协议、报告、执行锁及恰好四个核心源码；没有打开电池数组、预测、标签或权重，没有运行模型、测试、训练、评分或Git，没有重审上游数据。`HCLD_SOURCE`下文表示原C-v1生产仓库的逻辑别名，不列本机路径。

## 1. 后续强H试验实际压缩到了什么

native输入是前100提供记录，每记录charge/discharge两phase、每phase三通道、150个重采样点，即 `[100,2,3,150]`。重采样前保留V/A/Ah幅值；模型接收source统计标准化后的无量纲值，不能把标准化I数值直接解释成A。VIQ共用 `point_valid[100,2,150]`，`observed`沿三通道广播；`coverage[100,2,15]`为每10点有效比例。150点是record-local时间重采样存储坐标，不是共同SOC或相同物理状态。

|接口|精确维度（保留列筛选前）|保留/压缩的信息|
|---|---:|---|
|H|100|同电池容量历史S100；anchor仍是独立保留的encoded记录99状态。|
|M|210|七个30维块：coverage的全100均值、早5均值、末10均值、记录序号OLS slope；早期reference点支持；可比较delta支持的全100/末10平均。没有数值VIQ，但也不是完整逐点/逐记录mask。|
|R|90|先在最早五个固定槽逐point带mask做25/75 winsorized参考，再按两phase×三通道×15个10点区间求均值。|
|D|270|逐point当前−reference、仅两者有支持处有效，再得到每记录90个区间均值；跨记录的全均值、末10均值、OLS slope各90维。|
|HM / HMR / HMRD|310 / 400 / 670|H与上述固定统计直接拼接；其后的网络没有见到完整150点的局部形状。|

该尺寸不是所有阶段实际活跃列数的声明：32-fit信息阶段按source-train统计去掉近常数派生列；32fold产品则保留400槽并用fold-fit `keep`遮零，H/HM/HMR同400输入图分别开放100/310/400槽。其H_STRONG/Ridge仍为H100。

最近192-fit路由试验的base为原H_STRONG `100→335→128→128`、93,355参数；aux输入只有300维：I_H为三份H100，I_MR/J_MR为M210＋R90。它没有使用D270，也没有在forward中从native150点重新学习VIQ编码。三臂同结构/初值与明确路由已经执行，但不能把它的阴性升级成完整RAW阴性。

早期C的 `SOH_TCN`、`SOH_TRANSFORMER`与FITS强基线也明确只读S100，不是完整VIQ的TCN控制。HCLD的RAW局部时间编码是另一条路径，不能混淆名称。

## 2. 原HCLD完整RAW控制确实执行过

HCLD C01已完成七组×四task×seeds42/2024＝56次新source fit，选中权重保存与source重放后统一执行旧已暴露inner描述；主候选不晋级。其实际控制包括：

- **B_S：**完整S100的SOH分支，29,440参数。
- **B_R：**完整native RAW＋本电池anchor，经过可学习patch→区域读取→`LocalTemporalEncoder`→RAW预测头，133,120参数；没有完整S100历史，因而单独B_R/B_S不是RAW给定H后的条件信息控制。
- **B_CAT：**同时用完整S100及完整RAW，拼接SOH状态与RAW时间token，203,776参数。
- **H_FIXED/H_ALIGN/H_FULL：**同一完整RAW编码路径，加固定/内容区域读取、质量或融合控制；`model.py:72–73`本来就实现 `qS+correction`。它不是保护当前93k H_STRONG训练路径的实验，不能因有残差相加就说与本轮ISOLATED相同。
- **B_BMF：**完整BatteryMFormer同信息适配：native双视图、decoder、memory、gate及合法recovery/alignment；输入完整S和native RAW/mask，额外metadata为常量、life loss为0。总参数2,712,434，属于性能基线，不是同参数或相同梯度控制；不称原论文原任务复现。
- **B_ENS：**旧已训B_S/B_R的source选定固定混合，0新增神经fit，亦不能当同图可学习编码消融。

旧实现已经覆盖“用卷积/局部时间编码从完整曲线学表示”“H与RAW拼接”“保留H输出再加RAW修正”和完整BatteryMFormer。下一次仅重新命名这些操作，不能作为结构创新。

## 3. 为何它没有等价覆盖当前精确问题

|合同项|原HCLD C01|后续强H/摘要与路由|
|---|---|---|
|H参照|B_S 29,440参数；联合臂及RAW骨架不同|H_STRONG 93,355参数及强H/Ridge；路由图base与旧强H初始化、顺序及端点绑定|
|基础监督|128-query masked encoded MSE|同样的128-query masked encoded MSE，**这一基础项没有换掉**|
|额外目标/梯度|B_CAT及H联合臂为 `joint+.1·soh+.1·raw`；H_FULL前30轮仅两分支目标。单AdamW、整体clip。B_BMF另有recovery100/alignment10，原生lr1.5e−4、wd0|摘要直接模型没有这些RAW分支辅助目标；路由图base/aux独立AdamW和clip，ISOLATED/JOINT梯度明确分开；所有辅助hidden detach|
|预算/选择|max300、min80、patience40；source-validation全轨迹等域MAPE；GPU FP32/dropout|信息/域留出max40、patience10、source-MAE选择；路由固定对应旧强H实际T并另存共同tH；CPU FP32、确定性模型|
|种子与角色|42/2024、原四task train/val；已暴露inner后描述|42/3407；后继整域留出采用fold-fit统计及held隔离；原曝光保留|

所以，“旧完整RAW从没在同C上比较过”是错的；“旧loss完全不同”也不精确，因为基础query MSE相同。真正未等价的是**强H函数路径、RAW表示、额外监督与梯度、参数图、时长和选模规则的联合合同**。不能拿两轮均值差证明摘要压缩导致失败，也不能假设更长的旧300epoch预算必然使结果可替代当前匹配控制。

在这四个必要源码、已有C阶段协议和HCLD实际完成报告范围内，未查到同时具备以下身份的已完成比较：保留当前强H及其训练规则；对照间统一可审的结构/参数/初始化与梯度语义；仅把已登记的摘要输入改成完整native150点及显式mask的可学习编码。此处没有全仓库、所有旧分支或全部旧L实现的穷尽证明。

## 4. 这个缺口属于什么，不属于什么

**可以是一项新的有界“表示保留/条件信息资格”对象，不能直接称新网络机制。** 同一批已有前缀从固定统计变为完整曲线，没有增加新的测量模态或获得未来信息；它改变保留的信息和学习参数化。旧HCLD的完整RAW结果不能自动填补当前强H合同，但已足以否定“首次可学习编码完整VIQ”的新颖性说法。

“完整150点”还须事前明确：若指全部100记录，则原始数值槽为90,000，point支持槽30,000；若仍只用早期五槽形成的完整reference，则参考为900个数值槽、300个point支持槽。后者仍丢掉后续记录动态，不能写成前100完整RAW；二者不是同一问题。此处只澄清尺寸，不选择其中一种或建立训练矩阵。

优势是可以检查固定patch/record统计是否过早压缩了当前函数类可利用的关系。风险是较细坐标仍可能主要编码窗口/协议/缺失；可学习encoder也改变归纳偏置、活跃容量、尺度和优化，不能因总参数接近就称纯信息效应。同结构/参数匹配需要实际图和活跃路径证据，不能以闲置补偿参数或继承旧性能假定成立。

即使将来资格阳性，也只支持该固定合同下的表示/信息增量；不会证明潜状态推进必要、差分/物理机制正确、跨域因果或CCF创新成立。阴性也只限制该学习器/预算，不是完整RAW信息论无用。现有STOP和封存outer均保持；本报告不恢复HCLD、摘要、整域或路由旧矩阵。

## 可复核身份与本次范围

恰好四个核心源码：

|逻辑来源及文件|当前SHA256|
|---|---|
|当前工作树 `scripts/autonomous_research_20261020/c_raw_information_features.py`|`decd8be452e7ac2d10d47f457329b3971d29bbc1c83ca7f980ce350d502a13e0`|
|HCLD_SOURCE `scripts/hcld_factory.py`|`1dd5fa499ed6fd844a5345f29dffe7849e1117c98dd7b909b25edf4c84c18de7`|
|HCLD_SOURCE `src/models/hcld/model.py`|`67bee6f1476c0757a1e646422cb883a926658c3f493eb741c5266ac31c52a39f`|
|HCLD_SOURCE `scripts/run_hcld.py`|`5f8c9a756925010f31278e57dea6804ee673c4cd3d0216194ddc9a7ea3ac58b3`|

原HCLD执行锁SHA `7f22505424b8bc16f84fcf281e01bc54140998f3e6039b59863c4a623b7e96f7`；实际完成报告 `report/hcld_v1/RESEARCH_REPORT.md` SHA `14da20e9c9d91987d319658800fec7663a9f6a363045af8b3165659a5f99e412`。B_BMF范围沿用同仓库 `BMF_INTEGRATION_AUDIT.md`（SHA `90f1abcf6878e109d21f0e17aea981027a6573ba681bcf47422c768edd833a75`）及后继完成报告；其早期“尚未实际P1”是当时的工程审计时间点，不能覆盖后来56次完成事实。本次没有另开第五个BMF/TCN内部源码或运行其模型。

当前摘要协议SHA `a4bb67f6bfeed9c292db03923060fa0138f2228508442053db8d1ad0bf5e351a`；整域协议SHA `7aa2f3c9991ee33c0834a1264aa4ad21140f87afeecbfd5706a12eab78db1aa4`；路由协议SHA `3585b6e849c4050a929540a2e84767164fbb3f1cafafeeda5ff64466020dd7be`。维度、输入/梯度和训练合同的核对置信度高；全历史绝对不存在该对照及未来表示的效果，未获本次证明。
