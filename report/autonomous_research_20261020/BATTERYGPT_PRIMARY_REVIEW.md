# BatteryGPT：原文、官方实现与信息边界精读

2026-10-21。对象为 *Early prediction of lithium-ion battery degradation with a generative pre-trained transformer*，Nature Communications **17:126（2026）**，online 2025-12-05，DOI `10.1038/s41467-025-66819-0`。**“生成未来充电曲线，再估计未来SOH”已是明确先例，不能把这条链或GPT命名本身作为我们的创新。** 本轮仅文献/源码读取，新增电池数据/权重读取、forward、fit、优化更新及Git写操作均0；本地旧实现另有只读Git版本查询，Kim各阶段STOP不变。

## 1. 实际读到什么

- [正式主文](https://www.nature.com/articles/s41467-025-66819-0)网页此前跳转IDP，PMC网页此次返回检查页。已实际取得[EuropePMC正式全文XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12775150/fullTextXML)，159,501字节，阅读全部主文段落、式(1)–(11)、Table 1及图注；不是把搜索索引当全文。
- [正式SI PDF](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41467-025-66819-0/MediaObjects/41467_2025_66819_MOESM1_ESM.pdf)实际取得1,030,966字节、12页，读S.N1–6及图注，并目视核p6的KIT合同、p11的S5。最初Springer CDN SSL失败、PMC返回200非PDF均保留；不读取Source Data XLSX或透明审稿文件。
- [作者归档](https://zenodo.org/records/17420675)元数据确认概念DOI17420674解析为版本17420675、2025-10-23的`Test`；只获取元数据，**未下载包含数据/权重的ZIP**。其[固定GitHub版本](https://github.com/ReparkHjc/BatteryGPT/tree/7a125495cc8bcaa60ba74073e630e02094b06285)为`7a125495cc8bcaa60ba74073e630e02094b06285`，仅下载下表5个核心源码及README。五文件字节均与GitHub目录的blob身份相符，未执行作者代码。

|已读核心路径|SHA256|
|---|---|
|`model.py`|`c3b35a1e165e9c352a106addc5ad8dabc30775547c893c141e15988938ad772a`|
|`sample.py`|`1433a710bd5a371150a9497ac2af5ecea5e81861fc57301cd2d6c6802549871f`|
|`Models/MIT_MODEL/CNN_LSTM.py`|`d47193bcd8147e4f389adf8b6cfc2630cea03269f44c0f535c3ef7d682c1d133`|
|`Models/MIT_MODEL/auto_train1.py`|`aea06969a28c8a5b213a5f70e57c2f7b279587d5f62ee430248b590f453ed37b`|
|`config/train_bat.py`|`16eeb6ef941dcd0711e02ddde454149ef31aa800c94f36157b2a398d7fc56b8e`|

主文XML SHA256：`b4ea44e8197bc1cf6e31e1daaa138b8dcde522d86bdf3c3605b71fa4b68f8839`；SI PDF：`0bb8e7181939f938796718f06447db77a7c6cabe269c5ab9c5ece3b3cfbc2c66`。私有读取清单`READING_MANIFEST.json` SHA256：`bac03d22e95fc1de33ef60d8ac23c30faf5516da9d019608f3208c117c85733b`。缓存只供复核，不公开转载论文、源码、原始数据或权重。

## 2. 真实算法与训练/部署先后

论文式(1)–(3)先把充电**电压、电流、温度V/I/T**离散化：每通道按边界与步长η=0.025分箱，再组成token流。主文给743词表；SI S.N6另外说明KIT采用通道互不重叠的固定offset、仅训练split估计数值范围和安全余量。**不可把KIT这一描述自动当作MIT预处理已逐行认证**；本次未取得实际tokenizer/标签生成程序。

式(4)–(9)是带位置embedding的因果next-token模型。文中给24层、384维、约42M参数、256上下文及平均交叉熵；源码`model.py:37`起可核下三角/`is_causal=True`，`:177`起可核token+位置embedding及CE，`:344`起从最后block采样、反馈生成结果，持续自由运行。它不是把真实未来V/I/T作为部署输入，也不是把未来曲线只用于一个训练辅助loss。

第二阶段用曲线窗口监督估计**该窗口对应当前SOH**，论文/SI给CNN、LSTM及CNN-LSTM等。部署时先生成未来V/I/T，再把**生成**曲线交给SOH估计器，最后从SOH轨迹取最大曲率膝点和80%初始容量阈值EOL。因此可概括为

\[
\widehat S_{>c}=G_\phi(S_{\le c}),\qquad
\widehat q_{>c}=F_\theta(\widehat S_{>c}).
\]

源训练电池的完整曲线与SOH用于学习生成器/估计器本身可以合法；不能将“源训练包含未来监督”直接叫部署泄漏。反过来，因果attention也不能自动认证预处理、选模与测试隔离。上述组合没有获得新的未来观测，可能的优势是归纳偏置、监督组织与曲线表征，而不是凭生成增加了真实可观测信息。

## 3. 起点、标签、工况与切分的可核边界

|事项|原文/代码已确认|仍不能升级的结论|
|---|---|---|
|早期窗口|主文EPSO是完整寿命比例；SI p11/S5明确600圈示例在第60/180圈起始取256 tokens，对应10%/30%。`generate`还会裁成最后block。|不等于“完整最早10%/30%均被模型记住”，更不等于固定前100条。寿命比例选点是回顾性坐标，不能免费用真实寿命决定部署截止。|
|KIT窗口|SI p6–7又将BatteryGPT(5)/(30)定义成已观察5/30个cycles，并另列寿命比例offset实验。|不能把MIT百分比和KIT周期数合并成同一“5/30%”合同。|
|容量与标签|SOH定义为当前容量/初始容量，EOL为跌破80%；SI p1说明MIT LFP/石墨、30°C试验箱、二阶快充及CC-CV后续流程。|未读标签生成、容量选择/异常处理、插值和初始容量取值代码；不认证具体charge/discharge字段、mask或归一化统计来源。|
|未来操作|输入及生成链未提供已知未来操作计划的独立接口；模型连I/T一起外推。|结果依赖未来运行延续可由训练分布/当前曲线预测的假设，不证明对任意计划干预、温度变更或未知未来工况鲁棒。|
|MIT划分|主文结果写42训练+4测试；Methods与SI S.N3–4又把后4称validation，并据其损失/误差停止和选择参数。|这份材料尚不能认证与选模独立的4-cell最终测试；主文提k-fold但未给可重建组表，不能自行补成严格外部泛化，也不据措辞直接裁定泄漏。|
|KIT外部评估|SI p6说chronological split、训练范围分箱，并报告另一数据集结果。|未提供这5源码可执行的KIT划分/训练入口，不能称MIT权重零适配跨化学复现。|

Table 1的回归基线用最近三圈预测下一圈，与BatteryGPT早期自由运行到后期的信息流不同；论文也有共用SOH估计器的LSTM/Transformer生成基线。**本次未找到给定相同SOH历史、相同截止/计划及预算的强直接全轨迹头，故不能从表1推出两阶段生成优于本项目的同信息direct标准。** 这是一项比较边界，不是否定其全部实验。

## 4. 官方归档的可执行性：已发现差异，不作作者行为推断

- `sample.py:86–95,166–176`读取外部处理数据、截取前缀，调用`generate`并保存结果；该入口**没有接通SOH估计及完整评分链**。其所需`data.battery.batteryData`在固定目录树未出现；这不排除未访问的Drive资料含依赖。
- `auto_train1.py:1–5,67–70`依赖未出现于固定树的`train_SOH`、`VITNNi`，参数含若干训练比例和shuffle；缺实际loader不能判断比例的抽样单位。CNN/融合源码及该入口实际使用两条输入槽，而SI S.N4描述单圈输入，需明确用于哪项实验。
- `config/train_bat.py:20,29`给block1024、5,000,000 iterations，与主文256、500,000上限不完全一致；无GPT训练主入口和已核权重配置，不能凭此config代替正式运行身份。
- [2026-06-15 main README](https://github.com/ReparkHjc/BatteryGPT/blob/90fcf2c78bccdbeb52916e1ab5b25274a0b281f6/README.md)新增更正早期同步数据/代码、整理预训练模型和完善预处理训练文档的待办；该main的五核心blob与Test相同。它支持**归档说明尚不充分**，不支持推断作者未执行或论文效果已被证伪。

因此本轮完成的是原文与有限核心静态精读，不是完整复现或独立性能验证；不再通过下载数据/权重突破本轮范围。

## 5. 与旧PCSA及当前强基线的实质差别

旧方法实施身份由独立的[旧代码边界复核](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)核实；下表只引用其已读范围，不声称穷尽仓库。旧RAW主要是V/I/Q及存储坐标，不能把Q当作BatteryGPT的温度T。

|方法范围|实际中间量与作用|与BatteryGPT的关系|
|---|---|---|
|N5/N6|N5/R/P含未来标签几何、oracle重构及冻结特征因子探针；N6才以历史预测log-life、SOH形状和首未来level，通过PCA与预测寿命坐标生成未来**SOH**，再融合。|N5诊断特权不能作部署输入；N6不是未来V/I/T生成→独立SOH读出。“先有可解释中间目标”不能据此重新包装为全新范式。|
|SAED0/SAED3|前者prefix自参考；后者实际有未来latent递推、非负rate积分和SOH anchor轨迹。|已有状态推进/曲线结构化；不能说SAED完全没执行未来operator，但其执行不等于未来充电RAW rollout。|
|N43/N45|N43 prefix→SOH probes；N45源训练未来SOH残差bank检索与anchor/blend，RAW用于身份指纹。|不是预测未来RAW；不能把检索监督或身份核对当生成曲线。|
|N46|K100内真实前缀支持上的响应、prefix辅助，外推共享预测器残差。|辅助训练/残差外推已有，未生成futureRAW；弱方向信号及STOP仍保留。|
|当前Kim强直接/GRU、PFN|给相同容量历史、合法可见计划前缀直接预测容量残差；PFN固定外部预训练。|标签、信号和未来计划预算不同，不能跨表比较误差证明BatteryGPT更好，也不能用新GPT名称救既有阴性结果。|

## 6. 研究判断与停止

**优势：** 两阶段明确提供可检查的中间预测对象，原文报告了长程生成和SOH读出；对“未来RAW先生成”这一先例的判断置信度高。**风险：** 自由运行误差会经SOH读出传播；早期分数、计划分布及生成/真实曲线的分布差异都影响迁移，但本轮没有我们的匹配误差证据来确定哪项是实际主瓶颈。对其已发表数值的可复现性、严格部署和跨协议有效性的判断置信度低，原因是上述身份/访问范围，而非猜测结果真假。

可保留的问题仅是：**在固定可用历史和未来计划预算下，生成中间曲线能否比强直接预测提供可复核的独立收益，以及曲线误差的哪些部分实际影响健康读出？** 这仍是待验证比较问题，已有BatteryGPT、旧SOH形状/latent/辅助方法显著压缩其创新空间；不是现成的新机制。本轮尚未证明一个具体、稳定、必须靠高级结构解决的失败模式，因此**不提出新架构、不生成拟合矩阵、不宣称新颖性或CCF B/A目标已达成**。阅读结束，现有STOP与外部测试封存保持。
