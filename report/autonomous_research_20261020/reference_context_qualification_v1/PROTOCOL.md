# 可观测早期参考的source域留出：前缀输入资格

2026-10-23，任何本阶段真实前缀数值读取前登记。本阶段只生成可用于后续证伪的输入产品，**神经训练、预测器参数拟合、未来标签数组解码、模型调用均为0**；只计算登记的归一化统计，不是先进网络立项，也不更改已完成C RAW 32fit的STOP。

## 已有证据与本阶段必要性

C RAW既有直接函数中，H/M/R三个信息层次的全程风险相继改善；R给定H/M后改善13.7552%，近端风险相对HM恶化0.1362%。其val每任务6域均见于train的8域，不能由此声称跨未见域迁移。HMRD虽全程更好，却未过近端资源门；不追加D修复、损失、门控或骨干。旧HCLD有相关inner域比较，旧L也有参考/差分研究，本阶段不是宣称首次研究RAW或静态条件。

新增ICLR2024 ICRM的可借之处是条件风险与环境观测，而非给单电池强加多电池context；新增Joule2025 formation研究把协议条件与同协议个体差异区分，其后续老化条件固定。均不能提供未知未来运行下的唯一物理状态保证。GREAT ICML2025的耦合图及静动态分离假设另作有限核查，不直接移植其图、因果术语或损失。

后续可证伪的问题为：无目标域标签、其他电池部署context及域ID输入时，同电池R是否在H/M之后仍能降低source内部整域留出风险。回答它之前，须证明每折统计真正排除了该域。本阶段只完成该输入资格，不注册预测训练矩阵、选模/效果门槛或宣称OOD收益。

## 冻结范围与32个输入折

原任务保持：outer_HUST__inner_ISU_ILCC、outer_ISU_ILCC__inner_MATR、outer_RWTH__inner_Stanford_2、outer_MATR__inner_Tongji。任务名沿用旧划分身份，不读取inner/outer数组，不把旧inner聚合报告暴露说成不存在。

每任务原source-train的8个已有数据来源域依次完整留出，共32个前缀输入折。域顺序按冻结原metadata的域名排序；不得根据效果、未来长度或标签支持筛域。保留CALCE的5条及UL_PUR的2条小域，支持弱不是事后删除依据。数据来源域不等于已认证体系、温度或运行策略。

- fit：原source-train中不属于held域的全部电池。
- selection：原source-validation中不属于held域的全部电池。
- held：原source-train中属于held域的全部电池。

三角色逐ID互斥，fit/selection不含held域。任务间及折间重复支持完整保留，不加总称独立样本；新的角色分配不会消除既有开发、训练及数据暴露。本阶段不设新随机split、未来支持阈值、bootstrap或模型选择。

## 原数据与身份链

绑定原C执行锁、四任务原文件/manifest、provenance总表、既有生成源码及C RAW已完成证据。plan仅解码原source train/val NPZ的ids/domains，登记角色；不读取其中S、RAW、target、mask或未来长度。prefix/receipt/targettrace逐文件可作不透明SHA核验，核字节哈希不等于解码未来标签。私有READ_MANIFEST保存ID、来源与32折精确列表，公开READ_LOCK只保存域/计数、不透明hash及代码/协议身份。

prefix入口从provenance.entries唯一ID映射，须核精确task与原train/val角色。路径resolve后必须等于生成源码构造的private_cells/<sha256(ID)>/prefix.npz，且留在该原C缓存根内；receipt/targettrace按实际生成路径同样验证，不能将来自JSON的字符串直接当作安全路径。重复ID的域、路径、内容hash若冲突则停止，不借另一任务的checkpoint/scaler进入该折。

只使用已登记、标准化之前的prefix.npz，不重读原pickle，不重洗数据、不重生标签、不嫁接L。prepare显式只解码RAW、point_valid、coverage、soh_real、soh_encoded；均为前100记录，按schema/mask核验。可对照原source缓存的soh_encoded/z100已观测历史，不解码任何未来target/mask。沿用原C数值定义：记录max(Qd)/(prefix-static nominal×DoD)是提供运行容量代理，不是统一RPT SOH、不可逆健康或认证EOL。

## 每折统计及固定表示

先以fit角色的未标准化前缀调用已绑定hcld_data.fit_source_scaler；仅这些电池的100记录参与容量历史及RAW各phase/channel统计。再以同一fold scaler应用到fit/selection/held。不得沿用原task-full S、RAW或scaler，不做旧标准化数据逆变换后宣称恢复原精度。

保留既有H100/M210/R90定义及计算顺序：先fold-local标准化RAW，最早五固定槽逐point带mask作25/75 winsor均值，再汇总phase/channel的15个固定存储区间；区间不是共通SOC。M只为既有支持摘要，不声称完全控制缺失机制。共享旧extract_features内部仍计算D，但仅取其HMR前400列，D在任何新统计、输出或后续输入前丢弃，不作为本阶段新信息。

派生400列的均值、总体std、常数列keep只由fit形成，阈值std>1e-8。H仍使用上游本折S值，不再次逐列zscore；其keep同样只由fit决定。selection/held变化不得影响统计、keep或fit输入。保存完整400列及HM/HMR保留列清单，以便后续独立冻结预测对照；本阶段不训练或选择预测器。anchor为本电池soh_encoded[99]，不做source z-score、不由其他电池替代。

## 工程与执行次序

1. 纯合成验收先完成：来源/角色/路径/hash守卫；白名单schema与缺失；参考顺序；旧HMR表示对照；anchor与H不变；held/selection扰动不改变fit统计/keep/输入；输出不含未来目标/mask/长度。合成optimizer更新0，不读取真实数组作调试。
2. plan生成READ_MANIFEST/READ_LOCK并冻结code、协议、文献范围与验收；公开推送并核SHA后，root写私有READ_LOCK_PUBLICATION回执。没有该回执不得prepare。
3. prepare独占CLAIM，核全部绑定后只读取登记前缀/已观测历史，生成32折fit/selection/held输入。失败保留账本与已生成文件，不覆盖或自动重试，不修改旧C锁/制品。
4. 每折保存仅含S、features400、soh_encoded、z100、ids、domains的输入NPZ；source_scaler数值、派生mean/std/keep均私有。目标及未来有效长度不进入产品。公开INPUTS_READY列折/角色计数、维数、列清单与不透明hash、实际读取/统计消耗及0训练/0未来标签解码。

旧576前缀及20次固定干预验收仅作为已绑定上游证据，不重复开展；本阶段不冒称重新认证原始仪器或现场可用性。合成扰动不等于真实未来数据修改实验。后续模型训练、预测封存、评分及晋级标准需要另一份正式训练锁；本资格完成不能替代效果、机制或新颖性验证。

## 停止、保存与解释

身份/角色/hash不匹配、额外域泄入fit、schema或NaN支持错误即停止，不临时修数据或切换目标。小域/源域数量、提供容量代理、旧开发暴露和原处理链限制均保留。资格PASS仅说明输入构造接口符合本次边界，不说明静态R有域外收益，更不说明物理因果或CCF B/A创新已成立。

本地保存完整私有输入、scaler、角色清单、读取账本和哈希；远端仅代码、测试、协议、文献评审、匿名计数及不透明回执。禁止原始曲线、ID、标签、权重、scaler数值、凭证与私人绝对路径上传。每阶段完成后推PCSA原独立研究分支，不改旧分支、不强推。优势是把跨域条件预测与统计泄入分开；风险是R仍可编码尺度/协议，域标签粗、源组重复且小域支持弱，不能用资格工程代替机制论证。
