# Active Reconstruction Agent · 真机运行源码

面向 RealMan 双臂抓取、主动探索与重建的运行源码；独立网页平台位于 `jason-xzs/active_reconstruction_console`。

初始版本来自已验证的 `pami-realman-ubuntu2404-cpu-20261114` 迁移包，来源和 CPU 默认设备调整见 `source-baseline.json`。这是冻结的真机源码基线；服务器原研究目录及后续未提交的修改不受 GitHub 自动管理。本仓库不含仿真资产、实验结果、日志、相机数据、模型权重或凭据。必要上游源码及许可证保留在 `vendor/`，包括 SAM2。

## 克隆与安装

两个私有仓库应并列克隆；机器人电脑需先登录 GitHub。

```bash
mkdir -p ~/realman-workspace/code
cd ~/realman-workspace/code
git clone https://github.com/jason-xzs/active_reconstruction_agent.git
git clone https://github.com/jason-xzs/active_reconstruction_console.git

# 从受版本管理的源码构建独立部署目录；每次使用新的发布目录。
python3 active_reconstruction_console/scripts/build_robot_bundle.py \
  --destination ../releases/robot-v0.1
```

按照生成目录的 `README.md` 安装系统依赖和 Python 环境。Ubuntu 24.04 默认 Python 3.12、CPU PyTorch、Mesa 软件渲染；安装过程中需要联网。SAM2 等感知权重另行准备。大模型通过远程服务调用；真机运动桥接、标定和运行性能仍需现场验证。

代码编辑在 Git 克隆目录进行，发布目录用于运行冻结版本。平台可直接使用并列源码项目；初始化安装参数见平台说明。两台电脑的同步流程见 [双机开发说明](docs/DUAL_MACHINE.md)。

## 设备与凭据

设备路径和服务地址通过环境变量或本地配置覆盖，不把它们固化成两套代码。实际 `.env`、`*.local.json`、`*.local.env` 与模型调用凭据不提交；配置模板可以提交。使用 `PERCEPTION_DEVICE=cpu` 和部署包的 `env.sh` 配置无 GPU 运行环境。

## 第三方代码

参见 [第三方来源与许可证](docs/third_party.md)。保留 VIGA 的上游文件和 `provenance.json` 校验关系；更新上游依赖时同时复核接口与许可证。
