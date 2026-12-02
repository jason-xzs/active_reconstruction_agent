# PAMI

**Part-Aware Mesh Reconstruction through Active Robotic Inspection**

本仓库同步主动抓取、观察与部件程序建模的代码。论文、实验结果、图表、冻结实验包、日志、数据和模型权重保存在研究工作区。

## 方法与入口

Agent 根据 RGB-D 观察选择机器人动作与测量，并编写 Blender 程序构建可独立编辑的部件。抓取使用顶部与左腕相机，重建使用顶部与右腕相机；相对位姿按需从观测估计。模型调用默认使用已保存的 Codex 账号与 gpt-6-sol / medium。

| 目录 | 内容 |
|---|---|
| `src/harness/` | 工具接口、上下文管理与任务状态 |
| `src/runtime/` | 机器人执行、反馈与运行记录 |
| `src/geometry/`、`src/sensing/` | 测量、分割、几何与部件处理 |
| `scripts/` | 建模、baseline 适配、离线评测与工具入口 |
| `configs/`、`prompts/` | 配置模板、协议与模型提示 |
| `vendor/` | 保留许可证的第三方依赖 |

## 使用

环境安装见 [SETUP](docs/SETUP.md)，真机接口部署见 [DUAL_MACHINE](docs/DUAL_MACHINE.md)。从 `configs/runtime.example.env` 配置本地环境，不提交本机配置或凭据。

```bash
./run.sh --help

# 使用本地保存的版本记录检查输入，不调用模型。
./run.sh --validated-program --release /path/to/local/release.json --inputs /path/to/inputs.json --output /path/to/new_asset --check-only

# 去掉 --check-only 后使用同一份本地版本记录执行建模。
# 离线检查真机配置模板，不连接设备。
./run.sh --check-real configs/real_dual_arm.example.json
```

`--release` 指向研究工作区保存的源码、环境和校验记录。也可用 `PAMI_PROGRAM_RELEASE` 指定该文件，或保存在 Git 忽略的 `configs/active_program_release.json`。外部安装通过 `RECONSTRUCTION_WORKSPACE` 和 `VIGA_PYTHON` 指定。

保留的历史说明用于追溯接口与开发过程。第三方许可见 [third_party](docs/third_party.md)。
