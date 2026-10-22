# ICML2026随机模态配对：迁移资格与不能省略的条件

2026-10-23。仅阅读原论文、官方固定源码及已发布PCSA报告；没有读取电池数组、预测/标签、权重或新的风险值，没有执行作者代码、模型、拟合、优化、诊断或outer。本文不改变任何旧STOP，不登记训练矩阵。

**决定：DML不是当前电池任务可直接采用的配对规则，也不提供保护强H风险的保证。** 可以保留它对联合分布和训练路径的提醒；当前没有据此建立先进电池网络的资格。

## 正式身份与实际阅读

Lee、Yoon，*Understanding Multimodal Learning: A Loss Landscape Smoothness Perspective*，ICML2026，PMLR306:65206–65230。[正式记录](https://proceedings.mlr.press/v306/lee26bk.html)及其指定[正式PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bk/lee26bk.pdf)。已取得25页，核读正文§3–4、§5.4、§6–7相关内容，以Poppler渲染并目视核页3–4的公式；未逐页精读全部附录或复现作者数值。

PDF为1184006字节，SHA256 `b33a01d5a9a47184436e3167a92ae6f5a8f6478803c3a48d20ba1bc763a34384`。正式会议软件链接指向作者仓库，本次只读`ls-remote`固定main为 **`40ec12d917e1c39b7abd941c388ed49bcca1a481`**。实际取得README、main、AVMNIST loader/task/runner、ResNet及其block、config共8个源码/说明文件；核读前向、配对和训练/选模关键路径，不称审完所有数据集实现。

Google公开检索URL在网页工具不可访问；实际采用可用网页检索及正式PMLR/作者仓库，没有声称搜索后端一定为Google。OpenReview遇浏览器验证页，没有绕过；正式PDF的网页解析器不支持其octet-stream，于是通过正常TLS请求取得PMLR指定原字节。首次提取文本成功后，控制台输出因GBK无法表示字符中断；随后读取已保存UTF-8文本，没有重新下载或重新提取论文。

## 原方法的关键条件

论文§3.3假定给定共同目标语义后，两个模态可按条件边缘独立采样：

\[
p(x_i,x_j\mid y)=p(x_i\mid y)p(x_j\mid y).
\]

结合局部线性融合假设，作者将多模态期望损失解释为单模态损失的卷积平滑，并分析相应Hessian上界。DML在共享目标语义内随机配对，主要实验为分类；§5.4另用预训练表示聚类构造检索伪类别。这些有条件的平滑结论，不等于未知电池域上风险不劣于强H的定理。[原文§3–4、5.4、7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lee26bk/lee26bk.pdf)

## 官方实现核到的事实

|固定文件|实际路径事实与边界|
|---|---|
|[AVMNIST loader](https://github.com/johnjaejunlee95/multimodal-flatness-perspective/blob/40ec12d917e1c39b7abd941c388ed49bcca1a481/dataloader/AVMNIST_loader.py)|训练集内按类别建索引；仅在`shuffling`且train时，为image抽取同类audio；validation/test保留原配对。不是部署时使用测试标签选donor。|
|[ResNet前向](https://github.com/johnjaejunlee95/multimodal-flatness-perspective/blob/40ec12d917e1c39b7abd941c388ed49bcca1a481/model/ResNet.py)|两个ResNet编码器各自池化，拼接表示后接线性分类头；没有保留一份冻结强单模态预测器。padding参数不是风险保证。|
|[task](https://github.com/johnjaejunlee95/multimodal-flatness-perspective/blob/40ec12d917e1c39b7abd941c388ed49bcca1a481/tasks/AVMNIST_task.py)与[runner](https://github.com/johnjaejunlee95/multimodal-flatness-perspective/blob/40ec12d917e1c39b7abd941c388ed49bcca1a481/run/AVMNIST_main.py)|optimizer更新整个模型，目标为分类交叉熵；按validation accuracy选checkpoint，但每epoch也计算test指标。本项目不能复制这种test监控顺序。|

完整固定tree未列出runner导入的`utils/checkpoint_tools.py`。这是所查版本提供文件的静态缺口，不是实测运行失败，也不能据此否定论文结果。本次没有补文件或执行仓库。作者脚本的训练入口会清空既有运行目录，本项目亦没有调用它。

## 对电池问题的推断

1. **连续轨迹没有认证的可交换类别。** 相同前缀SOH、相同source域或相近斜率，均不蕴含完整未来容量相同；不能把同类随机配对直接改成这些条件，再称沿用了原假设。H、R在给定未来轨迹后是否条件独立，本轮没有验证。
2. **合法监督与部署输入须分开。** source训练时使用source未来标签构造目标或增强，不因包含未来监督就自动泄漏；但角色必须限定为本折fit，不能用held未来、未来长度或寿命定义部署配对。若训练用近似轨迹类别，还须证明它保持本任务目标，不能把这是实现细节。
3. **平滑不识别个体信息。** 随机交换可能减少偶然对应，也可能删除本电池状态线索；论文类别语义不能为电池可交换性作担保。当前416拟合的域/电池/near失败没有测Hessian或该假设，不能归因为损失面尖锐。
4. **不是新的电化学反演。** 该方法未提供体系、OCV标定或未知未来动作。仅前缀相同而未来操作不同的两个系统，可能有不同未来容量；网络可估计所观测分布下的条件预测，不能由架构保证唯一物理轨迹。

与旧PCSA的区别是训练时配对分布，而不是参考读出、零初始化、前缀误差GLS或latent rollout；这种差别仍不足以构成新的电池贡献。N36、N46与当前C均保留其原信息合同，不能借新方法名撤回停止决定。更完整的已有功能见[八组旧机制图谱](OLD_MECHANISM_DIFFERENCE_MAP_20261023.md)。

**优势：**原文与实际loader一致地暴露了标签条件及配对职责，能避免把任意参考错配包装成有效增强。**风险：**未复现原论文，当前条件独立/可交换性未知；强制交换可能移除合法的个体与背景信息。正式身份、已读代码和信息边界的置信度高；电池效果与新颖性未经验证。此轮新增训练、模型调用、真实数据/预测读取均0。

## 固定源码原字节身份

以下只列关键已读文件，全部8份的URL/字节/SHA以及官方tree元数据保存在本地私有文献manifest；外部原文/源码不上传仓库。

|文件|SHA256|
|---|---|
|`main.py`|`4ae7ad4047e7b082f85c7a2aae7f7409db06c3609c69ae68acb2d3d85827109c`|
|正式PDF|`b33a01d5a9a47184436e3167a92ae6f5a8f6478803c3a48d20ba1bc763a34384`|

本报告只登记方法资格，没有新参数预算、模型选择或新门槛；不会把未开展的条件检验、消融或外推说成已完成。
