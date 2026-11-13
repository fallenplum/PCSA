# Q坐标实际数组独立复算

**独立复算通过。**

逐一读取115200条相位记录，复核首末Q、有效范围、方向、mask和相邻合法边的连续Q支持。另按每域ID哈希固定选取2块电池，共20块，对两相位及三主坐标的120单元复算共同覆盖与早晚比较。

使用独立NumPy端点事件累积算法，主审计函数导入数为0。源或目标SOH解码、预测和优化器更新均为0。NA在比较时保持NA。输入容器SHA在计算前后与既有身份完全一致。

```json
{
  "status": "PASS_INDEPENDENT_ARRAY_REPLAY",
  "input_archive_sha256": "6bc4cac9d11ff91cc829f8a3f155db9f498730b7db702552cc596b8c21eb6767",
  "input_SHA_rechecked_after_replay": true,
  "primary_completion_sha256": "b7b76eb7c7408c8f56eb4f3953cfac13c919f127c47613268c46f248a09c7426",
  "verifier_sha256": "5d6c1f7de3f24bb28c7c356348949580d044c6dce9bfd15fa727aa6efeffcf93",
  "imported_primary_metric_functions": 0,
  "method": "independent_numpy_endpoint_event_cumsum",
  "cohort_batteries": 576,
  "phase_records_checked": 115200,
  "battery_phases_checked": 1152,
  "selected_batteries": 20,
  "selected_coordinate_units": 120,
  "selection_rule": "within_each_domain_first2_sorted_by_SHA256_cell_id",
  "selection_digest": "b97271d07282f9fa39a6fa9abeaabc72ea29d03fd0312dfa991264d6e5618a5c",
  "comparisons": {
    "all_record_basics_and_raw_support": 2649600,
    "all_battery_phase_aggregates": 12672,
    "hash_selected_coordinate_coverage": 1440,
    "domain_phase_aggregates": 300
  },
  "NA_comparisons_preserved": {
    "all_record_basics_and_raw_support": 1
  },
  "maximum_abs_differences": {
    "all_record_basics_and_raw_support": 2.220446049250313e-16,
    "all_battery_phase_aggregates": 0.0,
    "hash_selected_coordinate_coverage": 1.1102230246251565e-16,
    "domain_phase_aggregates": 0.0
  },
  "tolerance_absolute": 1e-10,
  "mismatch_count": 0,
  "mismatch_fields": {},
  "input_members_decoded": [
    "ids",
    "domains",
    "physical_viq",
    "point_mask"
  ],
  "source_or_target_labels_decoded": 0,
  "model_forwards": 0,
  "optimizer_updates": 0,
  "original_inputs_modified": false,
  "synthetic_checks_passed": 4,
  "wall_seconds": 71.96899999998277
}
```
