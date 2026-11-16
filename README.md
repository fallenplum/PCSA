# PCSA 电池寿命研究仓库

本仓库按固定实验协议保存电池轨迹预测研究。主分支提供目录和历史PCSA代码，各阶段完整代码、执行锁及正式结果位于对应保留分支。

## 查找入口

- [关键文件与保留分支](docs/repository/KEY_FILES_ZH.md)
- [全部原分支与固定提交对应表](docs/repository/REF_INDEX.json)
- [2026-11-16整理报告](docs/repository/CLEANUP_REPORT_ZH.md)
- [历史工件恢复](docs/repository/RECOVERY_ZH.md)

## 协议与结果

早期PCSA、VIQ-only SRSR及物理响应研究使用各自的数据合同。VIQ-only主线使用前100条provided-record，物理循环坐标审计另有记录。不同版本的标签、种子、选模及评分支持由各自执行锁定义。

近期物理响应研究的最终结论保留原SR-111参照，候选方案未晋级。基线修复后的结果与旧混合排名分开保存，NORM/FUSE的60条已核验记录保留原数值。

原始数据、模型权重及逐电池预测保存在授权私有工件中。各阶段代码和结果以索引中的固定提交定位。当前研究实验处于用户要求的暂停状态。

## 轻量获取

只获取当前主分支快照可使用以下命令。

```bash
git clone --depth 1 --single-branch --branch main https://github.com/fallenplum/PCSA.git
```

运行某一阶段时，在关键文件索引中选择对应研究分支，并按该阶段的数据合同准备私有工件。
