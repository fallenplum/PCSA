# N35 负结果及不可归因

- vs SADT mean 0.014814 pp < 0.05
- vs SADT positive seed means 2/3 < 3/3
- worst task-seed gain -1.168174 pp < -0.15
- vs L3_PATCH_DILATED_TCN: worst gain -0.349650 pp
- vs L4_PATCH_TEMP_MLP: positive seed means 2/3
- vs L4_PATCH_TEMP_MLP: worst gain -0.607815 pp

P1 F2/F8/F7/B4缺完整同结构容量/输入/static控制，冻结门禁强制不可归因，不能把这类门禁失败混同实测效应为零。F1的null branch正向仅2/4；L3和delta/multiscale对照数值见NECESSARY_GATE_FAILURE_REASONS.json。

P2未训练P1不晋级候选是合法门禁；gate_status.json中pairs=0不是实验崩溃。A组物理坐标不可测，PDF缺失；F9实际四任务都有合法donor、0阻塞，不能在报告中误写其已经阻塞。

R²极端负值和constant-label undefined correlations原样保存NaN，未填0或删除失败。物理轴与新域科学结论保留条件性。
