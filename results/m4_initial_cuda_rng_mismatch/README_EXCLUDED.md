# V1 M4 evidence excluded from matched scientific comparisons

**EXCLUDED_SHARED_CUDA_RNG_MISMATCH。** 此处记录执行完成/部分训练，不属于最终M4正式证据。

V1补偿MLP初始化使用全局torch.manual_seed；CPU RNG被恢复，但CUDA dropout RNG被重设，导致不同对照训练随机流不匹配。该问题由代码/RNG审计发现，未根据性能选择修复。已推送的早期11个COMPLETE也在本目录保留并排除；未重写原始manifest/marker字节。COMPLETE只证明执行结束，不证明训练公平性。

见audit/M4_INITIAL_CUDA_RNG_AUDIT.json和保存的V1源码、lock、preflight、日志。V2采用独立CPU Generator，补测CPU/CUDA RNG；CPU初始权重、架构、门槛和预算不变，全部120个正式cell从头运行，不复用V1。
