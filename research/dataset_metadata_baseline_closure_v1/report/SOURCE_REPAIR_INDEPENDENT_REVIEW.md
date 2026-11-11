# Source训练修订独立审查

**结论为有限工程验收通过，未发现阻塞实现问题。**本审查覆盖90个V1与30个TimeV2的真实执行入口、loss、选模及评价门禁。正式120个训练和后续target评价是否完成，需要另行验收。

## 实际核查

- **PASS_CODE_AND_SYNTHETIC**。source_arrays将原encoded标签FP32解码为native，仅训练native输出。repair/io.predict在模型前向后仅一次转为encoded。native._score再按历史FP32规则解码native进行评分。没有调用旧viq10lodo.io.predict造成二次转换。

- **PASS_CODE**。部署inputs仅raw与point_mask，100×2×150×3；anchor监督固定记录100且capacity_state==1，query固定128坐标101–5000，query训练用loss_mask，dense评分用score_mask与native_y>.01。没有把future支持送入forward。此处仍是provided-record合同，不是严格物理循环合同。

- **PASS_CODE_AND_SYNTHETIC**。query与anchor各自在完整effective32样本上计算合法支持分母，micro循环只累加分子，最后一次optimizer.step。合成32、16、8、1分块的loss与gradient差异在FP32累加容差内。最后不足32保留并按实际合法支持计数。

- **PASS_CODE_AND_SYNTHETIC**。原native point-weighted dense MAPE选模，非域等权MAPE。update只在正100倍数验证，update0不入选，差值严格小于best−1e−12才更新，1500后累计stale，最早2500且10次无改善才停，最多4000。独立复演重算全部候选与早停路径。

- **PASS_CODE_AND_EXISTING_GPU_RECEIPT**。TimeV2训练将8块电池一次进入同一官方backbone，FFT frequency_score明确先沿batch取mean；每effective32为4个micro8。eval沿旧representations对每cell单独调用backbone，推理分批不改变周期选择。它不等价于训练batch32统一选周期，此区别已在config登记。

- **PASS_CODE_AND_EXISTING_GPU_RECEIPT**。重建原初始化并与原fit initial_state_sha256逐单元比较，没有加载selected。Time只MethodType替换representations且前后state_dict hash与参数量相同；原模型权重及head初值保持。该共同初始化指同模型的新旧执行，不表示不同架构之间相同权重。

- **PASS_CODE_AND_SYNTHETIC**。merged120注册唯一90V1+30TimeV2，先验全部fit与独立source replay、selected state和源数组SHA后封存。target eval入口在target loader前检查gate，source恢复后再次检查封存与state。V1旧120成功gate保持，merged目标入口用私有namespace换用新90+30gate。

- **PASS_CODE_AND_SYNTHETIC**。Time训练私有加载V1train并重新绑定c与initializer。评价私有加载V1evaluate并重新绑定c、training、initializer、gate。共享V1evaluator SHA表示复用执行体，Time execution_adapter_sha256另行绑定实际wrapper，model_adapter_sha256也绑定构造修订。Time common包含old=base.old，target loader属性已具备。

- **PASS_CODE**。thin是同一个source-selected fullcheckpoint的model/state/坐标字段副本，绑定原full SHA、thin文件SHA与model_state SHA，unit、lock、init、config、epoch/update复核。封存source复算严格load并与原source数组差<=1e−10，target state必须等于source封存state。thin不能用于恢复optimizer训练，fullselected/last在E校验fsync后保留。

## 本地与既有验收证据

- 实际运行5项TimeV2隔离测试全部通过。另以真实函数AST执行6项独立合成检查，0真实电池数组、0 optimizer step。query分母1795、anchor分母21，effective32对micro16/8/1的loss最大差7.451×10⁻⁹，gradient最大差5.960×10⁻⁸。

- 首轮合成测试的state键误写为best，改为实现中的best_score后通过。该测试脚本问题没有影响训练、代码或数据。

- 已保存Time GPU source-only probe记录32块source电池、micro8、1次弃用调试更新、0次正式更新、62,462,025参数。其query合法支持582、anchor支持32，eval batch1与batch2预测完全一致。独立重核model/probe源码SHA与回执一致。

## 优势

- 训练与评价单位边界明确，全effective合法支持分母可重演。
- source候选全历史、thin/full状态与merged封存形成可核验身份链。
- Time训练batchmean周期选择与单电池部署行为显式分开。

## 劣势与风险

- 本审查未SSH且未复跑真实GPU模型，GPU事实来自已保存source probe；只验证其hash和内部口径。
- 这不是120个正式训练完成验收，仍需全部fit/source replay/merged seal及target独立数组复算。
- Time训练microbatch8的周期由同micro的其他电池共同决定，eval单cell，这是已登记执行差异。
- K100为提供记录；576电池标签与历史target/seed选择研发曝光保留。
- V1 prepare的训练code锁未列acceptance.py，debug回执自带acceptance代码SHA，但validate_receipt不比较当前acceptance.py SHA；当前merged的Time锁绑定V1评价体，source seal绑定debug回执字节。此项为认证覆盖局限，未发现实际篡改。
- 断点恢复可重算未持久化区间，物理执行成本需要与逻辑成功更新分列；当前代码保留discarded_intervals及physical_work。

## 证据与置信度

逐文件SHA和函数行号、source probe SHA、本地验收数值均保存在同名JSON。静态实现与合成算术结论置信度高，真实GPU接入仅查保存回执，置信度中。未评价模型准确率或新增训练完成状态。
