# F07三容量字段结构空白技术归因v2

登记日期2026-10-21。首版真实执行失败并保留CLAIM/FAILURE及ENGINEERING_FAILURE公开凭据；具体触发unknown，不能将静态发现的A/B/C假设错误写成已证实的失败因果。本阶段是独立、有限、至多一次的v2技术执行，先只实现与人工验收。根独立审查PASS后才metadata-only prepare，代码与新锁推送核远端后才运行；代理不得先读真实XLSX。

旧资格STOP及首版失败字节不改；旧32电池、所有TARGETS行、INPUT和mask保持原样。原192次拟合全部未启动。本阶段不设计或授权后继拟合。

## 固定对象与定位

唯一对象是旧source F07已锁的RPT XLSX，opaque SHA/字节数精确匹配；绑定旧公私前缀锁、旧STOP、首版公开失败及私有CLAIM/FAILURE/LOCK SHA。不打开Parquet或其他工作簿。source元数据schema只保存header名称列表，不能推出列字母。v2在注册首工作表中扫描首行至多64个header格，保留明确单元格地址并解码这些header元数据，精确匹配三个注册原名各唯一一次，不strip/casefold/扩别名。第65格、公式header、重复/未知地址、字段不唯一均停止；不得截断后宣称唯一。

第二pass仅对worksheet_row15中上述三个动态定位列收集原内容/样式/公式标志；不是A/B/C。其他行/列值不收集/转换。目标行cell必须有规范A1式地址且行号一致，重复目标地址/重复目标row/未知引用停止，不推断其位置。首行header pass到首行结束即停，后续pass不再次解码header值。

## 固定空判据与预算

仅目标格原值严格None或空字符串且无任何公式才空；空格、零、nan/None字面、错误/坏日期、非空共享字符串均NONEMPTY_STOP；公式即使缓存为空也STOP。共享字符串按目标实际引用解析，不能用解析后null代替原值。absent/style-only可以明确登记。只认证三个容量字段，不称整行未读列全空。

允许最多再一次工作簿技术尝试，连首版累计2次；无自动重试。两pass worksheet读取累计16MiB，workbook.xml/关系XML/每次SST读取累计1MiB。每个member打开前预检剩余额度，stream本身也不超读；重复pass和SST重复读取都计账。最多64header元数据和3目标格，不解析容量数值/日期。opaque SHA的文件字节读取与XML语义预算分开登记；内部ZIP解压I/O不伪称可见的XML读取量。

## 凭据与输出

准备不打开XLSX。真实run排他CLAIM，先核身份，任何阶段错误均finally保存部分READ_LEDGER，私有FAILURE保存stage、error_class及str(error)；公开只脱敏错误码/阶段/计数，不公开原值/身份/私人路径。失败不重试，不把失败写成EMPTY。

新pub/private namespace均structural_empty_adjudication_v2。公EXECUTION_LOCK绑定私LOCK、代码/协议/测试/验收和原失败/STOP身份。公ADJUDICATION在成功解析时status为STRUCTURAL_EMPTY_NON_OBSERVATION或NONEMPTY_STOP，包含header_columns三个语义键到真实列、对应target_cells地址及空/公式/样式标志、ledger和私有证据SHA；fit_authorized恒false。原值/完整头部元数据只私有RAW_CELL_EVIDENCE。若解析失败公ENGINEERING_FAILURE仅记录失败，不构造ADJUDICATION。

优势是修正有明确静态证据的定位缺陷并保留原始空判据；限制是至多一次定点技术证据，不是完整数据认证或科学晋级。
