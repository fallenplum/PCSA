# Server setup

> **归档说明**：旧服务器环境准备手册；当前服务器方案已暂停。

```bash
git clone <YOUR_PRIVATE_REPOSITORY_URL> battery-tsfm-bdtf-paper
cd battery-tsfm-bdtf-paper
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
export BATTERY_DATA_ROOT=/root/autodl-tmp/battery-tsfm-bdtf-paper/data
python scripts/verify_server_pack.py --archive /root/autodl-tmp/paper_canonical_data_v1.tar.gz --extract-to data
python scripts/audit_server_hardware.py --output audit/SERVER_HARDWARE.json
python scripts/preflight_paper_matrix.py --mode server
```

`<YOUR_PRIVATE_REPOSITORY_URL>` 必须由用户在创建私有远端后替换；仓库中不写入服务器地址、密码或 token。
