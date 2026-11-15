# Active Reconstruction Agent · 真机运行源码

面向 RealMan 双臂抓取、主动探索与重建的运行源码；独立网页平台位于 `jason-xzs/active_reconstruction_console`。

当前版本更新至 2026-11-16 的运行源码快照，新增 Codex 任务层、记忆、受检控制程序、资产编辑及相机用途隔离；相对最初 CPU 迁移版的变化见 [本次更新说明](docs/UPDATE_20261116.md)。来源与迁移适配记录在 `source-baseline.json`。服务器原研究目录及后续未提交的修改不受 GitHub 自动管理。本仓库不含仿真资产、实验结果、日志、相机数据、模型权重、论文源码或凭据。必要上游源码及许可证保留在 `vendor/`，包括 SAM2。

研究主线当前为 `gpt-6-sol / medium`，主仿真入口仍在原研究目录。这里发布的是可迁移运行模块；包含 Codex 工具与任务记忆不表示 RealMan 运动桥接已经完成。平台的“VIGA · 已有观测重建”仍调用 VIGA 入口，Codex 闭环启动需要兼容的 Codex CLI 和实际项目执行桥接。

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

## 离线回归

在已安装运行依赖的 Python 环境中安装 `requirements-test.txt`，运行 `python -m pytest -q`。测试使用临时预算账本并阻止非本机网络连接；本机 HTTP 模拟服务用于验证代理协议，不请求真实模型或硬件。
