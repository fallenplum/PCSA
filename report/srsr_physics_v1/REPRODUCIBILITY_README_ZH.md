# SRSR Physics V1 运行重建与复算

## 公开工件与私有依赖

公开仓库提供模型、训练、诊断、评分代码，固定规格、执行锁、工程修订及脱敏聚合结果。逐电池VIQ、SOH标签、身份、完整初值、selected checkpoint和逐电池预测存放于私有位置。

本轮部署输入为前100条保留记录的VIQ和point mask。物理100圈、真实SOC、实测温度及物理老化时间的认证范围见P0报告。原SOH输入禁用，原合法标签支持和上游phase mask披露继续有效。

完整复算需要以下私有工件。

- `existing-root`含原十域LODO缓存、合法标签、scaler、三个认证PM16未训练初值，以及30份历史SR111-Flow selected/source工件。
- `prefix-features`为本轮冻结的前缀特征NPZ，`nested-contracts`为冻结source内部合同。
- `flow-bindings`为30条FLOW历史复用绑定，包含原工件SHA。
- `initialization-archives`含39份已登记完整初值。可以使用`registered_initializations/`相对布局，或包含39个同名文件的平铺目录。
- `prepared-data-root`为原本轮完整`private/data/`归档。须包含14个context的原始`MANIFEST.json`，以及四个nested context下`train/val/inner`的全部登记NPY。最终私有数据归档应保存整个`private/data/`目录。
- `private-root`用于新训练、缓存、checkpoint和逐电池结果。`destination`用于独立运行代码和脱敏结果。

公开快照无法单独重现私有电池上的性能。合成验收检验工程和数学接口，实际数据、完整训练、source选模及统一评分仍须完成。

## 重建认证运行目录

根目录旧`scripts/`可能来自其他研究版本。重建器从`research/srsr_physics_v1/source_snapshot/`恢复92个认证依赖文件，并复制`scripts/srsr_physics_v1/`的本轮实现。它逐字节复制SPEC、执行锁、初值恢复修订、P2补充及分析补充。

**完整运行须使用归档的prepared-data。** 原nested manifest的`source_archives`包含当时`existing-root`的绝对路径，主执行锁绑定其完整字节SHA。异地重新生成manifest会改变路径文本及文件SHA。重建器逐字节恢复原manifest和NPY，保留历史路径文本。运行时根据新的私有绑定读取`private-root/data/`中的缓存。

先将下列环境变量设为自己实际拥有的路径，再执行命令。

```bash
python "$PCSA_PUBLIC_CHECKOUT/scripts/srsr_physics_v1/reconstruct_runtime.py" \
  --existing-root "$PCSA_EXISTING_ROOT" \
  --private-root "$PCSA_PRIVATE_ROOT" \
  --prefix-features "$PCSA_PREFIX_FEATURES" \
  --nested-contracts "$PCSA_NESTED_CONTRACTS" \
  --flow-bindings "$PCSA_FLOW_BINDINGS" \
  --initialization-archives "$PCSA_INITIALIZATION_ARCHIVES" \
  --prepared-data-root "$PCSA_PREPARED_DATA_ROOT" \
  --destination "$PCSA_RUNTIME_DESTINATION"
```

运行目录应独立于公开源码目录。重建器先检查全部来源SHA与目标冲突，再复制文件。已有同字节文件可以复用，已有不同字节文件会使重建停止，原文件保留。

验收包括SPEC实际字节SHA、执行锁、runtime工程修订的覆盖SHA、39份完整初值与原PM16三个初值的SHA。原PM16初值继续从`existing-root`中已认证的旧相对路径读取。额外分析模块与重建器记录到附加代码清单，核心锁之外的合法新增模块可以保留。

复制前还会遍历14个context，验证每份manifest与原执行锁的SHA一致。四个nested context的三个source角色逐个核验所有登记NPY的SHA。其余十个LODO context恢复原manifest及其中的feature scaler，原R/N、标签和评分支持继续来自`existing-root`中的认证工件。核验通过后按原字节复制到`private-root/data/`，目标存在不同字节时停止并保留原文件。

成功后生成`RECONSTRUCTION_RECEIPT.json`及`BINDING_PRIVATE.json`。后者包含使用者输入的私有绝对路径，应与数据和权重一起保留在私有位置。重建过程不反序列化电池数组或checkpoint，不构建网络，不进行训练、预测或服务器连接。

若省略`--prepared-data-root`，回执的`reconstruction_mode`为`identity_only_prepared_data_missing`，`training_preparation_commands_available`为false，`next_commands`为空。此时还缺冻结prepared-data归档。取得归档后应使用新的`destination`重新执行包含该参数的完整重建命令。已有identity-only目录中的回执遵循目标冲突检查。

## 显式启动准备和完整实验

使用训练工件记录的Linux、Python、PyTorch和CUDA环境，并安装NumPy、SciPy、psutil、matplotlib等实际依赖。GPU型号、驱动、库版本和数值差异须随复算记录。

先核对重建回执的`prepared_data.restored`为true、`verified_contexts`为14，且`training_preparation_commands_available`为true。切换至新目录，显式准备source数据。该命令会读取前缀工件，并复用已经恢复的14份冻结manifest。

```bash
cd "$PCSA_RUNTIME_DESTINATION"
python -m scripts.srsr_physics_v1.runtime prepare \
  --binding BINDING_PRIVATE.json --spec SPEC.json
```

下列命令启动登记的训练与后续评价。`--initial-queue-pid 0`适用于新建独立运行，避免等待其他运行的旧PID。按可用资源选择1–8个worker。

```bash
python -u -m scripts.srsr_physics_v1.study \
  --binding BINDING_PRIVATE.json --spec SPEC.json \
  --initial-queue-pid 0 --maximum-workers 8 --diagnostic-device cuda
```

SPEC登记48个开发单元、30个固定R2确认单元及30个source选出的动力学确认单元，正式训练最多108次、432000次成功更新。30个历史R0只在认证通过后复用。最终target评价为60个新模型和30个复用模型。原有限调试成本另行报告。

study依次完成source训练与选模、P2固定权重诊断、source候选选择、30份R0认证及source封存，再统一执行target评价与最终分析。阶段负结果保留，性能门的解释按用户授权记录。物理变量的命名继续受可观测证据约束。

## 复算验收与共享

至少核对以下内容。

- `RECONSTRUCTION_RECEIPT.json`中的代码、规格和初始化身份，与实际运行目录逐字节一致。
- 正式完成、失败、恢复、未启动数量与成功更新计数，连同调试、样本访问、时间和显存成本。
- 所有source-selected权重、source封存记录和R0复用认证，确认target未参与选择。
- 独立数组重算、逐域逐种子、合法支持、近远端和同电池比较，保留负效应及缺失诊断。
- 合成验收与真实性能复算分别标明，历史曝光域继续披露研发暴露。

共享时仅提交经过脱敏验收的代码、规格、哈希摘要和聚合报告。私有绑定、原始数组、标签、身份、checkpoint、初值归档及逐电池预测留在私有目录。

## 完成后的独立显示修订

原实际执行的`reporting.py`保留7e4开头的SHA，P2补充锁继续绑定该原文件。`reporting_display.py`提供独立的图题、固定来源配色、种子图例及source上下文说明修订，读取已完成的聚合JSON并重新渲染六张PNG。

```bash
python -m scripts.srsr_physics_v1.reporting_display \
  --summary-json results/FINAL_SUMMARY.json \
  --plotdata-json results/PLOTDATA_AGGREGATE.json \
  --figdir results/report/figures
```

该步骤的模型前向、逐电池标签读取、新统计检验和优化器更新均为0。原风险、比较、封存及复算文件的SHA保留在`DISPLAY_ONLY_REPAIR.json`。原完整私有归档保存实际完成时的代码与图像，最终显示修订另随交付补充保留。
