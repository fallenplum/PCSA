# N45 预注册协议

父提交：b78ebc6f35ae15e69ecc1e3e6c133fb56826ce3a。任务、RAW+SOH输入、K100、SOH100 Anchor、原real-SOH MAPE、四个source-internal划分和seed2024均不变。旧结果只读。没有outer域选模。

## Gate A（新架构训练之前）

只以每任务source-train建立bank。key是合法SOH1:100；value是源电池未来真实SOH相对其SOH100的残差，mask同步保存。不使用验证/内部域未来、未来mask或寿命选key、权重、候选或支持门。

固定top-m=5、temperature=0.1、alpha=0.25。组合相似度固定为三部分等权：终点水平标准化平方距离、变化幅度/线性斜率标准化平方距离的均值、1−prefix Pearson。水平为SOH100，幅度为SOH100−前5圈均值，斜率为SOH对linspace(0,1,100)的最小二乘斜率。每项尺度只用source-train拟合，标准差下限1e-6。Pearson零范数时取0，不按内部结果调整。A5用单窗口Pearson；它和组合版均非RAFT完整多周期模型。

每个horizon至少2条合法候选标签且softmax权重合法质量≥0.20才允许检索；权重在合法候选内重新归一化。没有标签的位置不补全。锚点强制等于真实可观测SOH100；无支持位置的混合回退M4。仅检索版本在无支持位置标NA，不把此风险当完整任务可比结果。

每任务先对source-train作排除自身/等价组的LOO检索，计算每块源电池真实future标签范围内的支持覆盖。Gate覆盖阈值固定为max(0.80,源LOO覆盖的10%分位数)。阈值在读取内部评估指标之前写入任务回执，不回调。Gate要求各内部域有效future覆盖均达到本任务阈值；同时完整保留分段/逐horizon支持数。覆盖只作门槛，不能删掉内部域的无支持目标改善MAPE。

身份规则：规范化文件名（basename、大小写、扩展名和-#别名），并将完全相同RAW+SOH前缀/观测mask连接为等价组。bank每组仅保留按ID排序的第一项，不以未来长度/标签决定代表；所有查询排除自身组。没有独立物理序列号的文件无法凭空证明无隐蔽别名，回执明确此元数据边界。身份分组只使用前缀和文件名，不读取未来。

- A0：新拟合固定alpha=10的SOH-only Ridge；复用N44的M0、M4、S1，明确训练差异。Ridge对每个未来坐标仅用合法source-train目标拟合，不制造EOL后标签；少于2个源目标的输出为锚点先验，不当作真实标签。
- A1：组合key纯检索，仅报告有支持子集风险和覆盖。
- A2：M4+0.25真实检索，未支持坐标精确回退M4，全任务评价。
- A3：同key规则、source future残差与mask一起固定错配（seed4501无固定点置换），同时报告纯检索和0.25混合。主Gate对比混合版；另报共同支持坐标的敏感性比较，不改主Gate。
- A4：source-train未来残差均值，按坐标合法mask平均；其混合使用A2相同支持门，避免扩大覆盖造成混淆，同时报告独立全源均值覆盖。
- A5：单窗口Pearson检索及0.25混合，固定参数，不依据其结果替换A2。

Gate A：A2较M4四域宏MAPE平均改善≥0.03pp、≥3/4域正向、最坏单域损失≤0.20pp；A2分别优于A3混合和A4混合至少3/4域；各域支持覆盖通过源统计阈值。任一失败STOP，不训练Gate B、不更换key/alpha，不运行PCGrad/CAGrad/RKD/VICReg。

## 复现与分析

M4重放严格恢复原selected epoch、初始化、AdamW、AMP、DataLoader顺序及source-validation调用；selected SHA不符立即停止。M0/S1历史指标不是新独立重复。重放不选新epoch。权重及所有轨迹只驻RAM，不存checkpoint或原始数组。

每域报告MAPE/MAE/bias、配对电池增益、source候选域构成、bank/候选IDs与mask哈希、原型覆盖、候选相似度与真实共同支持未来误差相关（仅事后诊断）、101–200/201–500/501–1000/1001+及逐future坐标支持。real SOH=0.8+0.2*encoded，不在encoded值上算MAPE。无标签分段标NA。

梯度连通图和计数复用N44M实测文件，并复核源文件hash；Teacher的rec–align冲突和预测Encoder的pred–align方向分开。局部FP32/dropout-off source批次不是训练全程梯度。全局clip可能耦合两个参数集合，不据此实施梯度手术。

## Gate B（仅A通过后）

按用户prompt，唯一候选B4为真正无Teacher/MDPM的M8预测结构+零起步电池级scalar gate的forecast-space adapter，完整SOC/Temporal/ACDecoder/native5000输出不变。必须完成B0–B9和匹配普通修正、错配value、均值value等控制，达到prompt全部门槛再晋级。A失败不实现/训练此架构。
