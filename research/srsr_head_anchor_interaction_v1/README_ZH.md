# SRSR 编码器、预测头与 Anchor 短路径配对实验

完整矩阵及 target 评价已由 MATRIX_COMPLETE 认证。本包复用94单元，新增176单元，主评价共270单元。

## 交付内容

原执行锁 SHA256 为 `2a1a1a9dab31b084baf8aad81f0e40808323ba796c3b7da67c4b756af9c4ac0a`。`code` 中的新包保持执行快照的字节身份。`DEPENDENCY_MANIFEST.json` 覆盖全部140个锁定Python文件，历史源通过同SHA的仓库路径或随附代码定位。使用 `materialize_code.py --destination <派生目录>` 可恢复锁内源码包路径，脚本逐文件验证SHA。

物理数据与原未训练初始化属于私有复现依赖，需按锁中身份单独提供。该源码集合的物化不构成完成私有数据环境的证明。

## 官方 RLinear 身份

官方版本固定于 `plumprc/RTSF` 的 `0fec00104f754f4fbf795b9b4da5fa2459b32e76`。本包提供SOURCE_MANIFEST、固定Git tree和许可状态。官方七个文件需按manifest单独获取并通过SHA校验，路径可通过 `PCSA_RLINEAR_SOURCE_ROOT` 配置。部署接口的VIQ-to-SOH适配与统一BOTH训练见协议和文献审计。文献审计文档写于正式训练启动前，其历史阶段说明保留。

## 初始执行身份

工程验收已完成。三份RLinear最初0更新入口失败及兼容修复另有脱敏摘要。`compat` 下两份launcher设置原FAIR驱动所需的非参数FP32标记，绑定原锁的兼容认证同时提供。运行launcher时将物化源码根加入PYTHONPATH。

当前种子31415/2024/1234存在历史target筛选，十域已有研发曝光。输入坐标沿用前100条provided records，物理循环映射仍未认证。完整结果与否以本页首段和明确的完成认证为准。
