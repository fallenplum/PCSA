# 给Codex：SMHT v0.1新立项与首轮验证

请先完整阅读本目录`RESEARCH_AND_LAYER_SPEC.md`、`LITERATURE_AND_CODE_AUDIT.md`和`protocol_proposal.json`。

这是用户后续转交时使用的任务说明，不表示本对话已经启动训练。SMHT是新提案，不重开N46。默认交付范围是**P0与S0**；S1、第三seed补充及outer/Na/Zn按文档条件和新增登记执行，不自动开展大规模架构搜索。

## A. 仓库与保存

1. 检查当前私有仓库、工作树和所有未提交改动；保留用户内容，不reset或覆盖。
2. 以`01439623d7a1065cfbcce8bb04c6bf8fcff9fe63`为审阅基准，若远端变化，先读差异，不能默默换数据/父实现。
3. 建议创建新研究分支`codex/smht-support-matched-trajectory`，实际名称写入manifest。不要在N46分支覆盖已有结果。
4. 只读取既有fold corpora；沿用N46显式缓存定位与N14角色剔除。缺少cache时报告BLOCKED，不自动重建数据、不下载其他原始数据。
5. 新源码、配置、P0与轻量结果推送到新分支。selected/budget40权重保留本地独立`.cache/smht/`，写入hash；不要把权重hash说成远程二进制备份。

## B. P0之前的文献/实现审核

逐项核对SMHT与旧N5/N6、SAED、N34、N43、N45、N46的实质差异。确认其是直接SOH监督，而不是又一个短响应到长期残差求解。

不要整段复制FreDF训练脚本。所审版本有每epoch test计算和AMP分支外额外step；本runner必须全FP32、每batch单次更新、source-validation选模、不构造outer预测loader。

我们的代码是独立参考，不是完整已接通项目的runner。核对每个公式与实现后再集成。

## C. 推荐文件布局

- `src/models/smht/model.py`：FlatSOHMLP、SMHT、固定basis；禁止未来标签接口。
- `src/models/smht/losses.py`：masked MSE、有效块增量、detail penalty。
- `scripts/smht_common.py`：显式数据加载、role audit、源统计、原指标。
- `scripts/prepare_smht.py`：P0/支持权重/锁，不自动启动训练。
- `scripts/run_smht.py`：阶段S0，显式variants/tasks/seeds及resume。
- `scripts/finalize_smht.py`：从逐电池CSV复算，不手填分数。
- `scripts/verify_smht.py`：哈希、身份、计数、选择轨迹、mask/梯度/坐标。
- `configs/SMHT_DESIGN_LOCK.json`、`SMHT_EXECUTION_LOCK.json`。
- `report/smht/`、`results/smht/`，不写回旧目录。

实际CLI可以按工程需要命名，但必须在REPRODUCE中记录全部命令。不要把本任务里的示例文件路径冒称已存在。

## D. 必须先通过的P0

- 运行本包37项合成测试，记录本地版本和输出；不要沿用提供环境的PASS当本地实测。
- 检查四个task的train/val/inner ID互不重叠、outer整域已剔除。检查全100圈SOH可见，否则停下而非静默删样本。
- source scaler必须与原N46统计一致；source_prior只用source-train原mask，保存每层支持覆盖、域分布、权重及mask哈希。
- 正式标签范围：[100:5000]，训练mask不增补SOH>.01阈值，eval保持原阈值。
- 逐项核对父模型参数29,440及F_WIDE参数58,752；basis是buffer不是trainable计数。
- 在真实source小批上确认相同parent初始化下，flat/hierarchy的FP32输出一致；相同dropout RNG训练模式一致。
- 初始化转换应保留CPU/CUDA RNG，不额外改变dataset order。复制的是同seed随机初始模型，不是旧selected权重。
- 不含target/EOL/future mask/dataset ID的forward签名；干扰future数据和EOL不影响输出。
- 无效target改NaN/极大值时loss和梯度不变；valid NaN报错；欠支持aux窗口不计零误差。
- 对每项loss分别记录source梯度norm和非有限检查。确有源数据级失配时，按spec有限开发修订，不在inner后调参。
- 允许source-only目标逼近oracle分析固定网格表示上限，明确不是部署模型性能。
- 保存依赖全部Python/JSON hash、Torch/CUDA/硬件版本、工作树dirty patch；检查时间身份与远端登记。

P0全部完成后先保存并推送执行锁，再开始真实fit。工程修订有数值变化时必须新版本；无数值变化也保存修订和等价证据。

## E. S0矩阵

四个既有任务：

- outer_HUST / inner_ISU_ILCC
- outer_ISU_ILCC / inner_MATR
- outer_RWTH / inner_Stanford_2
- outer_MATR / inner_Tongji

seed42、2024；variants=`F_QUERY,F_DENSE,H0,H_FULL,F_WIDE_DENSE`，合计40个组合。

N46的seed2024 SOH_MLP仅可复用为F_QUERY：必须数据、统计、信息、原query loss、初始化、optimizer、更新次数、source选择、指标均符合，记录原manifest与hash。否则重跑，不能复制分数冒称新fit。

训练：AdamW3e-4/1e-4，batch32，dropout0.1，全FP32，max300/min执行40/patience30，单次step，clip1，source-validation等域全未来MAPE。epoch1即可参与checkpoint选择。保存budget40，但不能在inner上选择40或300主分数。

H_FULL：dense MSE + .1*局部块均值差 + .001*support detail penalty；其余精确按spec。没有额外前缀aux，无RAW，无测试时优化。

训练前冻结全部S0设定，所有模型都完成source选择后才正式inner评价。保存真实epoch、更新次数、train/val曲线、selected state hash、逐cell分数、完整source统计，合成测试与真实训练分开计数。

## F. 必须汇报

1. H_FULL相对强SOH-only、dense控制、宽MLP的逐域/逐seed差值；总改善是否仅由dense监督解释？
2. 128节点完整表示与层次表示是否同函数空间？实际差异是否主要来自优化？
3. 低支持区段的细节幅度是否减小，同时是否牺牲真实拐点/恢复段？不作因果机理命名。
4. 全未来、101–200、201–500、501–1000、1001+相同支持集指标及cell数；没有标签的段写NA。
5. source梯度、weight decay和loss尺度；是否欠训练？是否有域/seed集中效应？
6. 参数/训练时长/真实一次forward时延/峰值显存；不要用参数量推定加速比。
7. mask和source-only支持统计的无泄漏证据；全部复用项真实身份。
8. 按GO/PROMISING_UNCERTAIN/STOP/ENGINEERING_BLOCK给建议，不单靠阈值包装显著性。

所有表由原始CSV程序生成，禁止挑选有利域、结果行、种子或超参。CI必须说明域/电池/种子重采样结构以及历史开发暴露。

## G. 后续边界与应对

S0完成后先提交报告。出现PROMISING_UNCERTAIN，可提出spec预定义的20个第三seed补充，但不自行改alpha/lambda/grid。

进入S1时按spec补齐2×2和uniform/permuted/F_EQ、局部FreDF、N-HiTS与FE强参考。若简化模型优于完整模型，保留有效结果并建议修订主张；不能把原机制判成功，也不能以“组件已存在”自动否定有效任务贡献。

未经新增锁定不运行outer、Na/Zn、全baseline重训、RAW新支路、新数据下载或更多骨干。报告失败原因时区分事实、可证伪解释与纯推测。
