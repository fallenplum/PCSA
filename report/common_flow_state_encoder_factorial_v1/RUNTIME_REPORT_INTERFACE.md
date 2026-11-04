# 迁移执行平台的补充报告接口

此接口供24个source选择封存、32个核心评价完成后调用。输入为执行来源和成本元数据，输出为匿名平台清单及报告文字补充。

## 调用

`execution_manifest.prepare_evaluation()`在24份source完成收据及selected、last、history、source-validation归档SHA全部通过后，按原driver字段生成本轮source seal。它依据冻结的source迁移计划构建私有pending manifest，并返回和保存`MIGRATION_EVALUATION_PLAN.json`。

返回计划的`local_evaluation_units`与`remote_evaluation_units`分别提供两条评价队列。RWTH_OA16_seed3407的selected若为update100，必须同时匹配迁移边界登记的selected及source归档SHA，随后路由本机。其余selected必须至少为update200，随后路由服务器。两种情况分别对应11/21或10/22个本机/服务器评价单元。

`execution_manifest.complete_manifest()`在32份评价收据齐全后，绑定selected SHA、source seal、恢复差异及服务器runtime收据，并将私有manifest状态设为COMPLETE。该函数与prepare均支持相同身份的幂等调用。pending manifest、source seal或已冻结评价计划的身份出现变化时执行失败。

顺序为`prepare_evaluation()`、按返回队列运行原评价入口、`complete_manifest()`、原`report.generate()`、`runtime_report.postprocess()`、publication。两个新模块的SHA在评价计划中作为supplemental代码身份绑定。

初值来源分别记录observer canonical构造、未训练Windows CPU pooled projection的四张量归档及认证runtime恢复。完整八项初值hash以原科学锁为准。

服务器worker收据的`runtime.torch`来自`importlib.metadata.version`，接受本次包元数据的`2.9.1`及对应带标记版本`2.9.1+cu128`。清单环境的`torch`来自平台验收的framework build，须为`2.9.1+cu128`且`cuda_build`为`12.8`。这两种版本语义分别核对，并绑定已冻结平台验收SHA、worker SHA及runtime_entry SHA。初始化哈希和`1e-10`复算容差沿原合同。

`python -m scripts.common_flow_state_encoder_factorial.runtime_report --manifest PRIVATE/RUNTIME_EXECUTION_MANIFEST.json`

Python接口为`postprocess(manifest_path=None, source_bindings=None)`。缺省清单位于本stage私有目录的`RUNTIME_EXECUTION_MANIFEST.json`。`source_bindings`可为`{unit_name: [{host_alias, path}, ...]}`，其中path仅用于读取私有source step与恢复记录。

`selected_origin_for_update(unit_record, selected_update)`从精确的source validation origin表返回匿名host。它按实际验证update匹配，供评价路由使用。

`read_source_costs(unit_name, fit_roots=None)`可在source阶段调用，读取step JSON、完成收据和RECOVERY_ACCOUNTING，返回去重的已提交成本、收据计数与恢复记录。路径保留在调用参数中，返回值只含匿名host、哈希和计数。未知partial backward次数与耗时使用null。

## 最终清单字段

```json
{
  "schema": "execution_platform_v1",
  "status": "COMPLETE",
  "scientific_lock_sha256": "原EXPERIMENT_LOCK的SHA256",
  "hosts": {
    "local_01": {"environment_id": "windows_4060_cu126"},
    "server_01": {"environment_id": "linux_a6000_cu128"},
    "historical_server_01": {"environment_id": "historical_linux_a6000_cu128"}
  },
  "environments": {
    "windows_4060_cu126": {"os": "Windows", "device": "RTX4060", "torch": "2.9.1+cu126", "cuda_runtime": "12.6"},
    "linux_a6000_cu128": {"os": "Linux", "device": "A6000", "torch": "2.9.1+cu128", "cuda_runtime": "12.8"},
    "historical_linux_a6000_cu128": {"os": "Linux", "device": "A6000", "torch": "填写原收据版本", "cuda_runtime": "12.8"}
  },
  "units": [
    {
      "name": "RWTH_OA16_seed3407",
      "action": "new_train",
      "initial_state_sha256": "实际初值hash，须匹配原锁arm/seed",
      "successful_updates": 4000,
      "training_segments": [
        {"host_alias": "local_01", "first_successful_update": 1, "last_successful_update": 100, "origin_kind": "normal"},
        {"host_alias": "server_01", "first_successful_update": 101, "last_successful_update": 101, "origin_kind": "materialized_local_INTENT"},
        {"host_alias": "server_01", "first_successful_update": 102, "last_successful_update": 4000, "origin_kind": "normal"}
      ],
      "validation_origins": {"100": "local_01", "200": "server_01", "4000": "server_01"},
      "selected_update": 100,
      "selected_validation_origin_host": "local_01",
      "selected_checkpoint_sha256": "实际selected SHA256",
      "evaluation": {
        "mode": "selected_checkpoint_forward",
        "host_alias": "local_01",
        "restore_status": "PASS",
        "max_abs_difference": 0.0,
        "tolerance": 1e-10
      }
    }
  ],
  "recovery_events": [
    {"unit": "RWTH_OA16_seed3407", "full_checkpoint_update": 100, "pending_intent_update": 101, "source_host_alias": "local_01", "destination_host_alias": "server_01", "materialized_intents": 1, "physical_pending_step_state": "UNKNOWN"}
  ]
}
```

例子中的updates与selected仅展示字段关系。实际清单须有32行，validation_origins精确覆盖每次已完成验证的100倍数。旧OM16使用`origin_kind=historical_training`、`action=reuse`，evaluation使用`mode=archive_reuse`、`restore_status=BYTE_IDENTICAL_ARCHIVE_REUSE`、`max_abs_difference=null`。原1e-10容差作为记录字段保留。历史环境版本由原收据填写。

host使用匿名alias，清单中只放公开元数据。HUST_PM16_seed3407的既有36次materialization、原pending未知状态，以及seed2024早期未知partial backward成本应在实际恢复记录中保留。

## 后处理产物与范围

后处理写入`results/.../EXECUTION_PLATFORM_MANIFEST.json`与`report/.../EXECUTION_RUNTIME_REVIEW.md`，并补充`FINAL_RESEARCH_ANSWER.md`的平台事实和四个问题的执行范围。三段原模板平台文字按精确字符串替换，原表格行逐字核对，其他原文字通过可逆替换核对。

COMPLETE中的主报告SHA随文字补充更新，并加入新平台清单和runtime review的SHA。科学锁及原统计表沿原哈希验证。私有事务文件记录预期文本、原SHA与完成状态，支持中断后的幂等继续。

D_M一直包含旧服务器OM16与本机PM16的平台差异。D_A的HUST为本机OA16对服务器PA16，RWTH3407还包含本机前段。BACKBONE_O的HUST跨平台，其余三域保留服务器历史与续训路径。BACKBONE_P四域均为本机对服务器，I亦在该执行背景下解释。
