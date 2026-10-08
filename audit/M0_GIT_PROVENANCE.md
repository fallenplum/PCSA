# M0 Git 与环境 provenance

## checkout 选择

GitHub connector 的 read-only branch GET 在2026-10-08确认：

- main SHA：`0d7ced3792f555cec10cda69c512bce9ad008246`。
- codex/n6-baseline-preserving-lifetime-shape-decoder SHA：`a2b06ff5e68b6c86ff5c6ed632c98459b6bb30e9`。
- 后者包含更新的合法 source-validation 研究，main 为其祖先。
- 新 worktree：`_m0_anchored_mamba2_worktree`，分支 `codex/m0-anchored-mamba2-fair-revalidation`。

原 `PCSA` checkout 为较旧 main `eb6c896...`，有5个结果修改与2个结果删除，保持原样。
原 codex worktree 的未追踪 n13_outer_lodo 目录保持原样，未读取其 target 产物。
创建新 worktree 没有覆盖、清理或重置任何旧工作树。

完整 `git remote -v`、`git branch -a`、`git rev-parse HEAD`、`git status --short`、
任务书来源代码 SHA256 保存在 `M0_GIT_PROVENANCE.json`。
新 M0 源码由 P0 与各 fit 的 `source_sha256` 独立锁定。
实现commit为 `73840cd`；P0 PASS证据commit为 `ca8de0290770587d5aa0880126558da5d74a8c61`，
全部正式fit启动于后一commit之后。后续交付脚本不更改冻结训练源码。

## 环境与修复

Windows tslib：PyTorch2.4.1+cu121，CUDA可用，但没有官方mamba_ssm/Triton。
沿用历史WSL Ubuntu2环境 `/home/polaris/.venvs/tirex2/bin/python`：
PyTorch2.8.0+cu126、mamba-ssm2.3.2.post1、causal-conv1d1.7.0、RTX4060 Laptop8GiB。
实际包版本及官方 Mamba2/Block/_init_weights 文件SHA保存在P0与fit manifest。

WSL缺pytest：仅将pytest8.4.2与测试依赖装到M0自己的 `cache/m0_test_dependencies`，
没有升级或替换历史torch/mamba/causal-conv1d。
真实首次完整测试18PASS/5FAIL，5个FAIL均为官方Triton反向路径找不到C compiler。
完整失败证据保存在 `M0_TEST_RESULTS_ATTEMPT1_COMPILER_FAIL.log/xml`。
安装gcc及C开发头文件前，apt旧索引的libc-dev/linux-libc-dev下载404；
刷新索引后仅安装gcc及其必需依赖：22个新包、0个升级，未升级系统libc/Python运行时。
开发头文件通过deb解包到本地用户cache，不安装开发包；NTFS链接路径和临时头目录
先后触发失败，原日志分别保存在ATTEMPT2_LINKER_FAIL与ATTEMPT3_EPHEMERAL_HEADERS_FAIL。
最终使用持久WSL原生文件系统的头文件目录与显式compiler wrapper，编译probe PASS。
曾在pytest全部通过后的环境元数据收集发现局部import作用域错误；修复后完整P0重新运行。
最终pytest为23PASS、0FAIL、0SKIP、0ERROR；以最终log/xml与P0 JSON为准。

## 数据与缓存

沿用原canonical corpus与原split，打开方式只读，不写fold cache。
数据hash、统计拟合来源与split身份hash保存在 `M0_DATA_LINEAGE.json`。
新测试缓存和M0 resume/selected权重仅在本worktree且被Git忽略。
历史 results/、baseline配置、原始数据均不改动。
