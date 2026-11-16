# 历史工件恢复

本轮保留原Git提交及45个既有归档标签。`REF_INDEX.json`记录72个原分支头、覆盖它们的保留分支及原提交链接。

## 按固定提交定位

```bash
git fetch origin
git show <原提交SHA>:<原路径>
```

逐电池预测、模型权重和控制台日志保留在整理前提交及授权离线镜像中。需要恢复整个历史快照时，可从离线镜像克隆独立工作目录，再切换到原提交。

```bash
git clone <离线镜像路径> PCSA-history
git -C PCSA-history switch --detach <原提交SHA>
```

## 补充baseline旧报告

旧混合表中80个新增native单元存在已审计的有效性问题。更正说明、源码、配置锁和复用身份仍可查阅。60条NORM/FUSE记录从原CSV逐字段提取，CSV与JSON的原字段已交叉核对。

旧预算的聚合指标继续用于source适配前后比较，旧版两份大型平均轨迹导出可通过原提交恢复。最终图表使用对应 `final_visualization/` 的完整候选结果。

## 历史体积

普通删除提交和祖先分支精简保留既有历史对象。当前目录的缩减量和Git历史体积分项记录在整理报告中。

来源依据为[GitHub大文件与历史说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)和[Git浅克隆文档](https://git-scm.com/docs/git-clone)。
