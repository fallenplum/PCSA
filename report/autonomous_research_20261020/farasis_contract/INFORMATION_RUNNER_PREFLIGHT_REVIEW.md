# 信息资格外壳：独立只读与mock验收

日期：2026-10-21。**PASS，限实现/人工验收；真实支持、产品证书、独立执行锁与发布均须另外满足，尚未授权或执行真实拟合。** 本次没有打开真实TARGETS、RAW或Arrow，没有运行真实prepare、模型拟合或全局评分，没有git操作。

|文件|本次审查SHA256|
|---|---|
|`scripts/run_farasis_capacity_information.py`|`ac81a143650385a4e5a30543a53a54da924a26f00da07024b128982ea654d28b`|
|`tests/test_farasis_capacity_information_runner.py`|`a03bc9bc00852593e78de763e9849cfef4321f016469a5deeb3e8ad5f706f963`|
|`PROVIDED_CAPACITY_INFORMATION_PROTOCOL.md`|`3141837f720e9bad4261789952ffb08b460888eafa492cd9996c807fb2557bdd`|
|`INFORMATION_RUNNER_SYNTHETIC_ACCEPTANCE.json`|`066237aa1aa11dfad6b7a17e7285e3ab9b34b914caf43777cb4dfa7e161d4abd`|

独立执行最终人工文件：**14/14 PASS，1.263秒；实际sklearn fits=0，每套16次mock fit调用。** fake estimator用于完整单元的16模型/网格保存恢复检查，不是真实训练模型。先前12项候选测试通过后，增加了零对照风险和窗口独立去均值两项纯测试；本最终结论绑定上述14项版本。

## 已解决的实质问题

- 原prepare只用DONE支持计数，不能证明未来重复ID未被query_support静默屏蔽。现要求独立产品资格PASS证书，并核全32源公私锁/完成身份、每例TARGETS及DONE的SHA映射；STOP在任何输入或拟合前阻断。资格角色先前显式解析保存产品，而信息prepare不解码TARGETS。后续run只核冻结证书/锁/资格代码与协议SHA，不重做资格或让heldout标签进入模型。
- 内层组分配先用完整18注册组中非当前OOF fold的全部原组固定digest rank mod3，再映射可预测电池；缺失组不删除重排。无拟合/验证支持就停止，不救援分组。
- 合成fit账本引用历史core验收的2次真实合成fit，runner实际0，阶段总计2/16；mock调用另列。历史core协议726哈希保留，新runner协议314哈希和当前源码/人工验收分别绑定，没有重写旧凭据。

## 输入、拟合与评分核查

1. `PrefixStore.targets`在JSON打开前检查unit注册与显式allowed集合。每个正式单元的allowed只有其拟合侧，heldout特征只有prefix x和过去anchor，没有h、q、未来计数。某source标签在别的fold作为训练标签是合法OOF，不声称全局从未解析source标签。
2. 所有32例角色、字段、版本、来源收据和支持保留。可预测需合法历史，资格门槛另要求不同严格未来时间及固定fold支持；不以RAW缺失或表现删除可预测电池。H/IT/ITV及两函数最后同队列同标签评分。
3. 每单元严格5候选×3inner fold加1refit，共16次，12单元最多192次。每次`core.fit`仅接受其拟合subset的每电池prefix，因此scaler不接收验证prefix或按未来点重复估计统计。内层MAE合并所有验证电池后按原组等权，候选精确相同按登记顺序。
4. 16份估计器、16份网格、scaler、选择/训练/重放账本形成精确工件清单；DONE恢复先核身份、SHA与计数，不重新fit。失败保存attempted/completed后停链，不自动重试。
5. 全部12 heldout网格及两个直接函数先固定并建立barrier；score检查12份完整收据、工件及根发布commit/barrier/公锁SHA凭据后才开始全局TARGETS解码。scorer仅插值冻结366日网格，不调用估计器或再选模型。
6. 全程/窗口MAE、MAPE、RMSE遵循电池点平均→组内电池平均→原组等权；CI按组配对重采样固定OOF预测。level/residual按每个电池在当前窗口重新去均值，不复用full bias，窗口分解不可相加。至少两不同未来时间才给shape支持。
7. 最强对照MAE为0时相对降幅无定义，decision明确未决。2%主增益、3/4fold、55%电池、5%fold风险、正区间及近端24电池/12组均固定；没有通过也不追加模型、窗口或种子。

不透明SHA验证会读取既存TARGETS/Arrow的字节；这不同于JSON目标数值解码或Arrow列解码。审计Arrow不作为特征，数值摘要只读已保存的rpt缺失候选缓存。上述“heldout标签未读”专指该单元fit/select/predict没有解码或使用其目标值，不表示文件字节从未参与身份哈希。

CellType仅用于分层报告，不是部署特征；H的静态输入只有nominal，并未条件化全部设计信息。V可能是类型、批次、SOC窗口或测量过程的代理。正增量仅相对当前有限H/IT比较族，不能改写成给定完整设计信息后识别了健康；该限制不要求本阶段偷偷增加静态设计分支或fit，必要时应另立有新证据的匹配控制合同。

优势是产品资格、分组、训练计数和评分角色分别有硬门禁，并保留阴性结果的明确停止位置。风险仍是18组的有限source开发研究、H/激励的摘要损失及提供容量语义；人工PASS不能证明真实支持或增益，更不能证明创新/因果/论文等级。工程逻辑置信度高，真实科学结论尚无。
