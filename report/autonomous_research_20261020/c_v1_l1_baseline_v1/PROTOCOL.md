# C-v1容量历史MLP：单点损失敏感性与强基线补充

2026-10-21，真实新训练之前登记。**本轮补一个已识别的强基线缺口，不是新模型或创新模块试验。** 原C-v1所有NN用128-query masked MSE训练，却按dense容量比例MAE选模/评价；这不足以证明损失错配造成已有差异，值得一次固定比较。没有因此恢复旧RAW、参考修正、EIS或其它STOP主张。

## 固定问题及唯一改动

只比较原`BS_MLP`的MSE与L1训练。原100→128→128、GELU/Dropout(.1)、本电池record99 anchor和128固定query不变。新臂把有效query上的`sum(error**2)/n_valid`改成`sum(abs(error))/n_valid`，日志名称相应改为MAE。**不改变监督支持、query采样、分母、数据顺序、模型、scaler、优化器或checkpoint选择规则。** 这是query点损失，不声称等价优化完整dense、逐电池或等域MAE。

仍是原C-v1提供记录容量代理：max discharge-Ah / (prefix-static nominal-Ah × DoD)，encoded=(ratio−.8)/.2；不是已认证RPT SOH、真实物理循环间距或标准化健康。输入同一容量历史S100/z100，不给RAW、未来工况、身份或未来长度。源数据/标签/mask/划分与已有缓存锁逐字节核对，不重新清洗/切标签/改样本。旧L及当前EIS摘要合同均不参与。

四任务完全保留：outer_HUST/inner_ISU_ILCC、outer_ISU_ILCC/inner_MATR、outer_RWTH/inner_Stanford_2、outer_MATR/inner_Tongji；outer字样只作已有任务标识，**不打开实际outer数据**。本轮允许同样已暴露inner的固定描述性评估，无inner选模、路由、阈值或事后设计。

## 预算、身份与训练

正式新训练最多**8次**＝四任务×seed42/3407，只有L1 BS_MLP；旧8个MSE checkpoint/源验证预测/已保存inner预测核身份后复用，不重训、不挑最好seed，不增新architecture/超参/救援fit。人工仅forward/backward和纯函数验收，optimizer.step=0；真实调试更新0。checkpoint/进程失败保存实际消耗并停，不自动重试。

旧源锁`configs/AUTONOMOUS_CAPACITY_BASELINES_LOCK.json`、原代码/模型、8个MSE完整工件、四task train/val/scaler以及新协议/代码/测试绑定进新执行锁。四任务两臂初始结构/参数hash相同；新L1实际共有epoch的shuffle hash对照旧MSE。损失改变后的梯度、权重、验证风险、早停/选中epoch可以不同，不能伪称训练轨迹完全一样。旧源锁/旧代码/旧receipt不覆盖。

优化严格沿旧合同：CPU FP32、torch/BLAS threads1、AdamW lr3e-4、weight_decay1e-4、batch32、max40epoch、patience10、gradient clip1、workers0、每seed同torch generator shuffle。每epoch source-validation完整未来的等电池/等域真实容量比例MAE严格改善才选checkpoint；平局保留早期。128-query监督索引、完整5000记录插值、历史排除、mask及真实target>.01评分支持完全不变。source-validation为旧开发集，不叫独立验证或OOF。

所有8个source训练/选模完成后才能统一生成8份L1已暴露inner预测。prefix-only推理先保存全部预测/hash，再统一读取inner评分标签；旧MSE pack仅身份复用。完整监督数组可存在于source训练进程，不能称磁盘物理标签盲。inner不影响后续任务、选择或本轮设计，不新增outer/sealed/Na/Zn。

## 指标与解释

主比较为**L1 BS_MLP vs原MSE BS_MLP**，源验证与已暴露inner分别报告，不合并成一个证据。保持原主指标：先逐电池，再域等权，再种子/任务等权的容量比例MAE；RMSE/MAPE、固定τ50/100/200/400、近端[100,150)、其它原窗口、水平/去均值残余MSE、负预测和逐电池改善比例均保留。τ仍是记录偏移。Source选择MAE和RMSE平均规则沿旧评估器，不用新代码重新定义旧排名。

MSE与L1支持必须逐点一致、id对应不改变，种子风险先同任务内平均；同时保留各种子/域及计数。不同任务含重复电池，源验证也已反复开发，**本次不计算把任务/种子/重复电池当独立单位的显著性或CI**。与原Ridge/Transformer的上下文排名只作完整描述，不取代预注册主pair、不当新架构胜利。

若L1改善，只能说明该固定预算下这个直接模型对训练损失敏感；不能据此说已解释RAW模型增益、MSE物理错误或L1必然最优。若L1无改善，也不证明容量历史无信息、不可预测、点损失等价或需要更复杂网络。不以任一结果启动新loss/search/网络。主模块消融、跨域确认和论文新颖性仍未完成。

## 保存与停止

每正式单元保存完整selected/last、优化器/RNG、history、mask/标签/预测、scaler与数据hash和独立恢复结果；本地保存逐电池指标。每单元完成即推代码/匿名运行回执与聚合，完整权重和数据不远传。全部结果用独立NumPy复算核对；该复算不是独立标签生成或额外泛化验证。

完成最多8fit及固定描述性评估即停；不追加seed、epoch、loss、骨干、raw/absolute分支或复活旧候选。新日历老化问题的文献/数据资格为独立工作，不用本试验包装其机制已成立。优势是复用已核缓存而实际补齐强基线；风险是代理标签、开发曝光、有限seed、query/dense目标差异与单一模型族，不能把改loss当CCF创新。
