# Setup

## 环境分离

| 环境 | 用途 | 当前工作区位置 |
| --- | --- | --- |
| Python 3.11 / viga | 图像、几何、模型适配、离线评价 | `/share/personal/xiangzishang/omnisugar/envs/viga/bin/python` |
| Isaac Sim 5.1 / Isaac Lab 2.3 | 机器人与传感器仿真 | `/share/personal/xiangzishang/omnisugar/envs/isaac/bin/python` |
| Blender 4.5.3 | 场景执行、材质烘焙、导出与评价渲染 | `/share/personal/xiangzishang/omnisugar/software/blender-4.5.3-linux-x64/blender` |
| Bun / OpenSCAD | Procedura 官方流程 | 路径由 `scripts/procedura_reconstruct.py` 与 `scripts/openscad_local.sh` 管理 |

不要在 Isaac 的 Python 环境直接升级重建依赖。重建依赖清单为 [requirements-viga.txt](../requirements-viga.txt)；部分数值包尚未完全锁版本，正式实验应保存实际环境导出。

本机 `python` 默认解释器不包含 Pillow/NumPy 等全部依赖。下文的 `python` 应指已激活的相应环境。Blender 与 Isaac 的本机库加载需要 `LD_LIBRARY_PATH` 包含 `omnisugar/envs/isaac/lib`；外部安装按自身系统配置，避免照抄机器绝对路径。

严格单相机入口可用 `--render-device cuda:2` 指定渲染 GPU；物理仍使用 CPU。入口同时设置 Kit 的活动 GPU 并禁用多 GPU，实际设置写入结果的 `renderer.json`，不只依赖启动器的 device 文本。批量入口对应 `robot_protocol.render_device`。共享机器上先检查当前 GPU 使用情况，勿停止其他任务。

严格单相机入口现在先创建私有源码副本再启动 Isaac，延迟导入也来自该副本；结束后核验归档并清理执行副本。输出保留 `source_manifest.json`、`source_snapshot.zip`、`robot_exit.json` 和状态记录。资产、第三方代码和安装依赖仍共享，因此不是完全封闭环境。早期仅有 `source_snapshot/` 的开发任务保存的是启动源码，不能追溯称为隔离执行。

## 配置

以 [runtime.example.env](../configs/runtime.example.env) 为模板配置本地 `configs/runtime.env`。检查 `src/project_paths.py` 的 workspace 解析、IsaacLab、Blender 和上游仓库位置。

`run_codex_sim.py` 默认使用 `--auth chatgpt`，复用 Codex CLI 保存的账号登录；先用 `codex login status` 检查。主线不读取项目密钥，也不启动自定义 API 代理。独立 Codex 建模、分件提议和语义评审同样默认账号模式，可显式设置 `HARNESS_AUTH_MODE=chatgpt`。仅历史 `--auth api-key` 才读取项目 `apikey.txt` 或 `--api-key-file`；旧 API 专用适配器不自动迁移。现有项目经验与实验记录保留，不改动全局登录，不把凭据写进快照或日志。`AGENT_MODEL` 及角色环境变量控制模型配置；对照须冻结模型和推理档位。账号回合未返回的用量记为未知，不能混入旧 API 请求账本。

## 运行入口

- `./run.sh --help`：后台任务、状态、日志、停止及重建后端。
- `scripts/run_rgb_loop.sh`：已使用的 RGB 测量/代码编辑配置。
- `scripts/reconstruct_capture.py`：已有采集记录的重建入口；仍可能调用模型。
- `scripts/rebake_observed_texture.py`：固定几何、已有照片上的离线贴图诊断。
- `scripts/procedura_reconstruct.py`：官方 Procedura 的独立比较和冻结多视图适配。
- `scripts/prepare_capture_dataset.py`：整理数据，不调用模型、不执行机器人。

所有模型调用写入共享用量账本。按用户最新要求，Sol/Astra 的本地请求和 token 额度已取消，历史用量及未知用量保留；服务商限额不受本地设置控制。物理安全、动作次数和有意义的修复轮数仍独立管理。`--prepare-only` 仅准备 Procedura 输入；`--resume` 校验原协议后续接，不清空旧费用。

测试保留在研究工作区执行。当前 GitHub 源码发布按用户要求省略 `tests/`、`pytest.ini` 和 `requirements-test.txt`。文档及工作流配置中的测试路径用于追溯研究端验证。

## 自定义仿真资产

`register_asset.py` 将米制 OBJ 注册为 `asset.json` 和刚体 URDF。图形网格与碰撞网格、质量、摩擦、尺度、初始位置和夹爪尺寸须独立检查。OBJ/GLB 可导入不等于适合稳定抓取。

本轮 `assets/procedura_demo/` 是公开展示模型的静态导入示例；动画已冻结、最长边设置为 160 mm，不是官方 MechBench GT，不计 benchmark 成绩。导出的 USD 可由 `validate_usd_import.py` 在 Isaac 中检查加载；物理与抓取验证另做。
