# EIS 有界获取：独立静态审查

2026-10-21。**本次所读代码未发现成员解码、作者代码执行或偷换旧数据合同的路径；没有静态阻断。** 这是源代码与范围文档审查，不是下载完成、数据健康或研究资格的实际验收。

## 审查范围与判断

只读四份 EIS 范围/结果文档及下表三个本项目获取/验证脚本。未执行这些脚本、作者代码或镜像实现测试；未联网、打开 ZIP、读取成员/数组/标签/权重、调用模型或操作 Git。三个脚本不属于 EIS 作者的五个核心源码额度。

|检查|所见路径及结论|
|---|---|
|元数据预算|固定三个公开 JSON 端点，各仅一次 `urlopen` 调用；每份最多读 1MiB+1 个哨兵字节，超限/非对象/身份不符即记失败并退出，无程序内重试。结果文档所报 3请求/21,653B、目录对象8/8是已有阶段回执的引用，**本轮没有重跑或独立复算**。|
|归档字节预算|唯一 `raw-data.zip` URL；流式最多声明 576,709,232B+1，额外字节触发失败；通过精确长度和提供方 MD5 后才改为完成文件名。SHA256同时记录，但它是本机新增指纹，不是事前已知的独立提供方校验值。|
|零成员解码|下载/哈希必然读取归档原始字节；之后仅 `ZipFile` 构造与 `infolist()` 读取目录元数据。无 `ZipFile.open/read`、解压、`testzip`、CSV/NumPy/pickle、作者代码导入或模型执行。这里的“0”是**零成员内容解码/解压**，不是零原始文件字节读取。|
|失败与私有记录|新输出目录 `exist_ok=False`，不覆盖既有执行；`.part` 与可捕获异常的 `FAILED_NO_RETRY`/错误说明保留。若目录阶段失败，已下载归档亦保留，无删档、重试、其他资源回退。进程被强制终止时只能保证已有账本/部分文件留存，不能保证最终失败回执已写完。|
|发布与合同|成员名仅写私有 `PRIVATE_DIRECTORY.json`；终端汇总不输出成员身份。文档明确不上传归档、逐电池数据，不改变 L/C/Kim/Farasis、不恢复 STOP、不访问旧 outer/sealed。资源原文/五源码资格与当前下载阶段分别登记，没有产生训练授权。|

**唯一需澄清的计数口径：**`http_requests=1` 实际表示一次应用层 `urllib.request.urlopen` 尝试。urllib 可能自动跟随 HTTP 重定向，脚本没有拦截/逐跳计数，因此不能声称网络层总 HTTP 交易严格只有一次。元数据同理。它不构成自动重试或第二资产获取的证据；无需因此重下载或改写旧回执，将此边界随最终报告保留即可。

## 证据强度与未认证事项

优势是固定资源、明确上限、完整字节指纹、成员内容禁读路径和失败不覆盖，足以支持当前有限获取。风险是目录可解析不保证成员 CRC、解压/数值健康；提供方声明88例、单位、标签含义、预测前可得、未来操作和分组仍须独立资格合同核定。目录核验脚本只认证保存元数据及 Git tree 关联，不执行源码 blob 或验证数据内容。

本轮**不读取运行中下载进度或完整性结果**，不判断 session 是否结束；也不认证新颖性、训练有效性或作者流程正确。元数据阶段“0 ZIP请求”是该阶段的历史范围，不与随后另立的归档获取混成一个累计零请求主张。静态路径判断置信度高；实际下载完成、CRC/成员解码健康和预测任务资格均未认证。

## 所读快照身份

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/acquire_eis_resource_metadata.py`|`45bf6ecd887d4532695b6db683fe4becc51bf605941ac0f28addff31db521940`|
|`scripts/autonomous_research_20261020/verify_eis_resource_metadata.py`|`0bf6249280b6eae7c5c7090b3c2135799b0a9a5b870c0f51350fabe0f04d23f9`|
|`scripts/autonomous_research_20261020/acquire_eis_raw_archive.py`|`92aa762d44c1cf707ea7de4ad413bcbc524d32e12c2bed803f5d605a0c64f8d4`|
|`EIS_RESOURCE_METADATA_SCOPE.md`|`02bf84fc4f86c1c647f474dbecf6f5705defaf37ce49fc160bf8663008526e1b`|
|`EIS_RESOURCE_METADATA_RESULT.md`|`e8ca1f7062bdedc887c1026f10213b56f2dc5d0eb7c982ec2c4710cca6f177b2`|
|`EIS_PRIMARY_CODE_QUALIFICATION_SCOPE.md`|`dbc8bd7be92974eca060f1844640eeeb2fd56b88ece7812c96a2258d33c08944`|
|`EIS_ARCHIVE_ACQUISITION_SCOPE.md`|`39d19e829119e75de7b90f7bee12434ea18d52aba71f9cd2a6934797db99dda8`|

本审查仅新增此报告；未修改范围、获取脚本、旧凭据或锁。
