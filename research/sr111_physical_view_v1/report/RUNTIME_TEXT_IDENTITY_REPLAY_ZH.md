# 公开文本原字节身份复算

本轮 Git 中的 JSON 等文本采用 LF。原运行中的 Windows 文本含 CRLF，部分 Linux 工件使用 LF。认证执行锁记录原运行文件的 SHA256，换行转换会改变该身份。

## 生成最终清单

全部报告和公开结果写完后，在认证运行目录执行以下命令。

```powershell
python scripts/sr111_physical_view_v1/runtime_text_identity.py generate
python scripts/sr111_physical_view_v1/runtime_text_identity.py check
```

生成文件为 `research/sr111_physical_view_v1/report/RUNTIME_TEXT_BYTE_MANIFEST.json`。清单以 LF 原字节写入，自身排除在文件条目之外。后续增加或修改公开文本后，原运行维护者需要重新生成最终清单。

## 从 Git 文本恢复运行身份

将 Git 文件和认证清单放入独立的运行目录，先检查。

```powershell
python scripts/sr111_physical_view_v1/runtime_text_identity.py check --root "运行目录"
```

默认命令也执行只读检查。退出码 0 表示原运行身份全部匹配，退出码 1 表示存在已认证 LF 文本需要恢复，退出码 2 表示路径、覆盖范围或字节身份存在错误。只有原运行字节或清单登记的 LF 字节被接受。

需要恢复时显式执行以下命令。

```powershell
python scripts/sr111_physical_view_v1/runtime_text_identity.py restore --root "运行目录"
python scripts/sr111_physical_view_v1/runtime_text_identity.py check --root "运行目录"
```

恢复先预检全部条目，再按逐文件规则写入并核对原 SHA256。LF、CRLF 和混合换行分别处理。各文件写入使用同目录临时文件和原子替换。中途失败后，已经恢复的文件仍具有认证原字节身份，可修复阻塞后重试。

## 覆盖范围与限制

覆盖四个公开目录 `scripts/sr111_physical_view_v1`、`configs/sr111_physical_view_v1`、`research/sr111_physical_view_v1`、`results/sr111_physical_view_v1` 中的 JSON、CSV、MD、TXT、PY、SVG，以及根目录 `.gitignore`。Matplotlib生成的SVG按文本原字节登记，CRLF经Git转为LF后，可按单文件登记恢复图文件的原SHA256。路径逐项解析并限制在指定运行根目录内，私有目录、Git 管理目录、越界路径和符号链接会被拒绝。

私有数据包、模型权重及原运行私有工件通过认证 raw-byte bundle 提供。该文本工具处理公开文件的换行身份。原117份代码和36份锁工件的历史身份记录保留在 `GIT_RUNTIME_CODE_AND_LOCK_TEXT_IDENTITY.json`。

清单应由持有认证原运行字节的一方生成。对刚克隆的 LF 文件直接重新生成清单，会把克隆字节登记成新的运行身份。因此复算方使用随公开交付提供的清单，按原 SHA256 验证恢复结果。

合成文本验收可独立执行。

```powershell
python -m unittest scripts.sr111_physical_view_v1.test_runtime_text_identity -v
```
