# PAMI · Active Reconstruction Agent

Part-Aware Mesh Reconstruction through Active Robotic Inspection

本仓库同步研究源码、仿真入口、重建与评价脚本、配置模板和开发文档。2026-11-18 版本从原有精简真机运行版扩展而来，保留了 CPU 匹配默认值、可配置的任务层 Python 解释器和 SAM2 上游源码。源码快照与迁移适配记录在 `source-baseline.json`。

当前主线通过 Codex CLI 保存的 ChatGPT 账号逐动作控制抓取、采集、重建和检查。抓取使用顶部与左腕相机，重建使用顶部与右腕相机。允许使用深度及出厂内参，相机相对位姿从观察中估计。当前需求和实现状态见 [研究契约](configs/research_contract.json)、[当前工作](docs/CURRENT_WORK.md)及 [安装说明](docs/SETUP.md)。

## 克隆与本机配置

```bash
git clone https://github.com/jason-xzs/active_reconstruction_agent.git
cd active_reconstruction_agent
cp configs/runtime.example.env configs/runtime.env
cp configs/real_dual_arm.example.json configs/real_dual_arm.local.json
```

在 `configs/runtime.env` 中填写本机 Python、Blender 和依赖路径，在 `configs/real_dual_arm.local.json` 中填写实际机器人和相机信息。依赖清单为 `requirements-viga.txt`，各后端所需的 Isaac、Blender、上游项目与权重按安装说明另行准备。部分研究脚本保留服务器安装路径和工作区布局，迁移时须检查对应入口的配置。

源码入口可以独立查看帮助。

```bash
python scripts/run_codex_sim.py --help
python scripts/reconstruct_unknown_extrinsics.py --help
python scripts/validate_real_config.py --help
```

## 真机接入位置

真机控制 SDK、设备驱动和闭环执行桥接留待机器人电脑完成。接入位置见下表。

| 内容 | 接入文件 |
| --- | --- |
| 双臂状态与关节轨迹、夹爪、同步相机、受检执行器 | `src/motion/interfaces.py` |
| 机器人参数与三台相机配置模板 | `configs/real_dual_arm.example.json` |
| 配置离线检查 | `scripts/validate_real_config.py` |
| 相机用途隔离 | `src/runtime/camera_roles.py` |
| 未知外参重建输入 | `src/sensing/uncalibrated_input.py` |
| 当前仿真中的逐动作闭环，可供真机执行桥接参考 | `src/runtime/rgb_episode.py` |

现有硬件接口和配置检查器保留旧版标定流程的相机变换字段。未知外参主线接入时，需要在真机适配层处理这些字段的可选性，并将 RGB、深度、内参和来源信息送入 `uncalibrated_input.py` 的输入契约。主线的相机外参及手眼变换由观察估计。机械臂自身的运动学、关节限位和碰撞模型仍由实际硬件提供。

接口导入和配置检查属于离线操作。硬件 SDK、运动桥接、实时监控及设备验证的完成情况由机器人电脑上的接入工作记录。两台电脑的 Git 协作方式见 [双机开发说明](docs/DUAL_MACHINE.md)。独立网页平台位于 `jason-xzs/active_reconstruction_console`。

## 发布范围

环境安装、资产、相机数据、权重、日志、实验结果、论文目录、凭据和测试保留在各自的本地工作区，由 `.gitignore` 排除。原有测试在研究工作区继续用于验证，文档和工作流配置中的测试路径是研究端的验证记录。历史实验链接指向研究工作区中的证据目录。

`src/`、`scripts/`、`prompts/`、配置模板与开发文档随代码同步。原研究目录通过独立快照导出，后续编辑需要再次提交同步。第三方源码及许可证说明见 [third_party.md](docs/third_party.md)。
