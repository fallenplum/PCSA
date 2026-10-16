# 实验文件入口

当前研究入口为 [N46 PRFA 首轮报告](report/n46/N46_RESEARCH_REPORT.md)，完成状态以报告和逐 run 的 DONE 回执为准。

文件整理入口为 [清理报告](report/cleanup/CLEANUP_REPORT.md)，包含有效结果、归档标签、独有本地资料位置和恢复方法。

| 内容 | 入口 |
|---|---|
| N45当前结论（Gate A STOP） | [报告](report/n45/N45_RETRIEVAL_REPORT.md) |
| N44完整BatteryMFormer | [报告](report/n44_bmf_core/N44_BMF_RESEARCH_REPORT.md) |
| N44检索/梯度/双视角机制 | [报告](report/n44_mechanism/N44_MECHANISM_REPORT.md) |
| 被修正替代的错误文件 | [移除及替代清单](report/cleanup/REMOVED_INVALID_ARTIFACTS.csv) |
| 独有本地资料迁移位置 | [路径/hash索引](report/cleanup/LOCAL_ASSET_INDEX.csv) |

有效负结果保留；旧分支已归档为标签。当前清理树删去了明确错误/临时产物，历史交付manifest不再等同当前目录完整性声明；当前核验脚本为 `scripts/verify_cleaned_experiments.py`。
