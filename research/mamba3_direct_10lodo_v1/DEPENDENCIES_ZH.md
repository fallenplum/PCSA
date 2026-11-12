# 依赖与源代码还原

本包补充75个仓库内Python文件的只读导入依赖闭包，并加入执行锁额外认证的7个历史文件，共82个Python源文件。新适配代码位于code目录，其余历史代码保留原字节放在source_snapshot目录。DEPENDENCIES.json登记各原文件的相对路径与SHA256。静态闭包包含被公共评价工具导入的其他适配器定义，不表示本轮训练调用了那些模型。

初次公开重建包仅覆盖静态导入闭包，遗漏了执行锁额外检查的7个官方Mamba适配辅助文件。本次补齐原字节，并新增执行锁代码路径集合与SHA核验。原科学执行树一直具备这些文件，训练与执行锁保持原身份。

## 还原代码

在本包根目录运行下列命令，在一个独立工作目录中按原相对路径还原代码及公开身份文件。

```text
python reconstruct_source_tree.py --output RESTORED_PROJECT
```

工具逐文件核对SHA，遇到目标目录已有不同字节时停止，原有文件保留。该步骤还原源代码与公开身份记录。

官方Mamba3固定为state-spaces/mamba的提交e9594ce1c732d97440f0332fdc43170a2294dbfa。原认证源清单也涵盖MambaSL仓库，因此原verify_sources函数同时要求其固定提交3b319dce2f03df0356301d2aa524bc7857518981。须将对应仓库放在还原工作树的以下相对位置，并按OFFICIAL_SOURCES.json核验文件SHA。

```text
.cache/official_mamba_sources_v1/mamba/
.cache/official_mamba_sources_v1/MambaSL/
```

官方来源分别为https://github.com/state-spaces/mamba与https://github.com/yoom618/MambaSL。公开清单保留官方源码及license文件的身份。模型实际运行原官方Mamba3 SISO运算，输入、mask、池化与回归头由PCSA任务适配层提供。

运行环境登记为Linux，PyTorch2.9.1、NumPy1.26.4、einops0.8.0、psutil5.9.8、pandas2.2.2、Triton3.5.1。Mamba源码通过固定本地源码树加载，mamba-ssm与causal-conv1d没有可读取的pip发行版版本号。原执行环境提供与该固定Mamba提交匹配的selective-scan CUDA扩展及其site路径，这项二进制构建依赖需按官方固定源码准备。环境清单没有冒充完整可移植二进制环境。

## 私有工件

保留原认证PM16未训练初始化的私有副本，并按公开FLOW_INITIALIZER_AUTHENTICATION记录的文件名与SHA放回以下相对目录。

```text
.cache/viq_only_10lodo_v1/initializations/
.cache/viq_only_10lodo_flow_seed_extension_v1/initializations/
```

2024使用第一个目录，31415与1234使用第二个目录。相应公开认证JSON已随source_snapshot还原。官方Mamba3的新增运算参数沿用原独立初始化键，并与原INITIALIZER_AUTHENTICATION中的三份未训练Mamba3状态SHA核验。三份Direct初始化及其SHA也在本轮公开认证中登记，完整张量留私有归档。

数据沿用原十域576电池私有缓存。原`.cache/viq_only_10lodo_v1/SOURCE_BINDINGS.json`、合法标签支持、十折划分、输入scaler、物理VIQ缓存及相关认证manifest需从已有私有实验归档恢复。具体电池标识和私人路径随私有绑定保存，公开data.py保留固定信号manifest、队列及十折split的哈希检查。

## 执行入口

在完整私有工件已恢复的原实验树中，本轮已有锁对应已经通过的source验收。恢复正在进行的正式训练时，核对锁身份后启动以下入口。

```text
python -m scripts.viq10lodo_mamba3_direct.controller --workers 8
```

控制器按现存完整checkpoint与INTENT/COMMIT记录恢复相同轨迹，先完成30份source训练和独立复算并封存，再统一target。各GPU至多一个本任务worker。使用共享服务器时，应先核实实际进程及显存，保留其他作业。

全新复现须在独立输出目录创建新的执行身份，并保留原锁与历史结果。原prepare入口拒绝覆盖已有执行锁。没有私有数据或认证初始化时，可核验和重建公开源代码，完整实验运行仍依赖这些私有工件。
