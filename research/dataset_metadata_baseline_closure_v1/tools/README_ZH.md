# 公共研究工件发布器

`publish.py`生成审阅目录，随后按明确清单将文件应用到仓库的`research/dataset_metadata_baseline_closure_v1`。脚本不执行Git、SSH或训练。

## 生成审阅工件

```powershell
python publication/publish.py --server-snapshot private/server_public --visual-public visualization/existing_validated --dry-run --output publication/review/review_NAME
```

以上命令从本轮工作根执行。输出目录须为publication内的新目录。多份已取回的服务器元数据快照可以重复传入`--server-snapshot`，后传入的同名单元覆盖此前的快照记录。计数仅描述传入快照。

公共工件采用固定的code、metadata、results、report、figures和tools目录。130行字段来源矩阵、域级元数据、聚合指标和脱敏运行认证进入公开工件。源代码包含原件SHA与公开SHA，保留字节一致的执行代码。包含私有literal的源文件记录在issues中。

## 验收与应用

```powershell
python publication/test_publish.py
python publication/publish.py --apply publication/review/review_NAME --repo REPOSITORY_ROOT
```

应用前核验每份公开文件的SHA和隐私规则。更新仅覆盖先前PUBLISH_MANIFEST登记且当前SHA一致的文件。外来同名文件或用户修改触发拒绝，预检通过后才写入。其他仓库文件保持在其原位置。中断写入可以用同一工件重新执行应用，事务登记位于发布器自己的transactions目录。

`PUBLISH_MANIFEST.json`记录原件与公开文件身份。`PRIVACY_CHECK.json`记录脱敏和扫描结果。`SYNTHETIC_PUBLICATION_ACCEPTANCE.json`记录有限合成验收。发布器保留`sourceper_battery_values_published`等取值为false的安全声明。

## 研究状态

既有数组复算与新训练进度分别记录在公开进度JSON中。历史图保留候选范围及历史曝光说明，新训练的完整source封存与target评分由对应实验入口执行。发布器只读取已取回的运行元数据及允许公开的聚合成果。
