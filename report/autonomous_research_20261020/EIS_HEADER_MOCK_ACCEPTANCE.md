# EIS header选择：人工验收与修正记录

2026-10-21，真实header读取前。首次6个纯目录测试通过，但静态复核发现覆盖缺口：原选择器在确定前两cell前过滤文件名，可能跳过仅目录或全不匹配文件的首选cell。此时尚未读取真实成员payload，不能用6 PASS认证规则完整。

已改为先从中央目录固定前两source cell，再为它们验证预定成员；缺失则失败，不改选第三cell或更晚block。新增首cell只有README、首cell为空目录的两个反例。修正后**8/8测试PASS，0失败，0真实成员读取、模型或训练更新**。

当前覆盖固定放电隔离、缺首选step不换cell、目录枚举顺序不敏感、重复事件键拒绝、缺首block不选后block、路径穿越拒绝，以及上述两个完整cell缺口。测试使用人工目录，不包含真实标签或数值；证明选择防护，不认证真实文件头、物理时序、scaler、预测或泛化。

运行入口：`python -m pytest tests/test_eis_header_selection.py -q`；两次mock使用不同的新workspace临时目录，未触发旧运行清理或真实数据重试。
