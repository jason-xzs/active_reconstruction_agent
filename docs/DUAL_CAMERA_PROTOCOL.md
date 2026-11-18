# 固定双相机主线

2026-11-15 用户明确暂停单顶部相机抓取，集中完成以下配置。

| 用途 | 输入 | 决策与执行 |
| --- | --- | --- |
| 抓取 | 顶部＋左腕 RGB-D、标定、机械臂状态 | 主线 Codex CLI 生成受检控制代码；CaP 与旧 Cartesian API 保留可选 |
| 拍摄、持物注册和重建 | 顶部＋右腕 RGB-D | 观察臂和持物臂执行采集动作，模型检查资产并请求编辑或新照片 |
| 执行检查 | 实测关节、夹爪、标定与图像 | IK、限速、碰撞检查、抬升和持物注册；不是另一个抓取策略 |

物理上三台相机，顶部共用；每种用途两台。观察臂在抓前拍摄仍属于重建用途，不能把该图送入抓取决策。抓取不使用固定抓姿或本地候选选择，不增加“粗定位后先靠近再让 Agent 抓”的动作分支。目前动作接口仍包含图像测量的表面中心和确定性执行器，不能声称未经感知处理的端到端像素策略。

## 数据边界

- `manipulation/vision/requests/`：只允许顶部＋左腕。独立掩码、特征地图和位姿状态。
- `vision/requests/`：只允许顶部＋右腕。重建参考在这里初始化，抓前和持物拍摄共享这份重建地图。
- `grasp_policy_inputs.jsonl`：实际抓取模型输入的图像路径、相机列表、状态。
- `reconstruction_observations.jsonl`：只包含重建上下文中的记录；即使同为顶部图，也不能把抓取地图坐标系里的记录直接混入。
- `metadata.json`：相机分工、地图隔离、抓取结果、持物观察数量及失败原因。

参考图过滤同时应用于新图、历史参考和在线建模；不能仅依靠最终导出时过滤。新增右腕图先在独立重建上下文中建立测量参考，不把新观测先塞进地图再用同一观测宣称独立注册通过。

## 主线运行

```bash
PYTHONPATH=src /path/to/reconstruction-env/bin/python scripts/run_codex_sim.py \
  --output experiments/codex_harness/new_teddy --object teddy --model gpt-6-sol --views 2
```

[新框架实现与边界](CODEX_HARNESS_DESIGN.md) · [新协议测评](../experiments/codex_harness/README.md)。

## 可选 CaP 基线

先检查一个对象、一次抓取、一个持物观察的衔接：

```bash
./run.sh --name teddy_dual_code_new --model gpt-5.6-sol \
  --object teddy --sensor-mode rgbd --robot-policy code-as-policies \
  --grasp-cameras top wrist_left --reconstruction-cameras top wrist_right \
  --task full --capture-only --max-grasp-attempts 1 \
  --explore-views 1 --view-hold-steps 24 --max-view-steps 1200
```

历史笛卡尔 API 对照使用 `--robot-policy direct-agent`；这个参数尚未接入 Codex，不能把它的运行标为用户最新定义的 Direct-Agent。在线 Codex 方案见 [接入设计](CODEX_HARNESS_DESIGN.md)。配对比较时保持模型、初态、相机、分辨率、执行器、视角和重试预算相同。采集检查通过后再去掉 `--capture-only`，启用完整建模与检查；一次采集成功不等于资产通过。

不扩展单顶部分支，不在同一失败上无上限重试。先定位可复现原因、离线验证修复，再进行有界复测。被用户叫停或因协议修复中止的运行单独记录，不当成已完成的策略成功或算法失败。

## 当前验收边界

98 项相关离线测试已通过，包括禁止相机在 IPC 前被拒绝、历史参考隔离、抓取地图中的顶部图不能进入重建，以及相对路径和归档路径回放。双相机新协议的物理复测及完整重建验收另记录在 `experiments/dual_camera_modes/`。此前单顶部试验和共享地图试验不能替代这个协议的验证。

`teddy_dual_contract_code_v2` 已通过抓取及独立注册抬升，随后因旧记录的相对路径被重复拼接而异常退出；它没有完成持物拍摄，也没有通过资产验收。路径修复后，在原记录上离线回放找到了 10 个可行观察候选，没有新增 API 调用。新运行在入口统一使用绝对目录；旧记录通过统一解析器读取，不改写原始证据。

修复版 `teddy_dual_contract_code_v3` 已正常完成：1/1 抓取、3/3 持物观察、实际输入审计通过。11 次项目 API 响应，58,193 个已报告 token。46 条重建记录仅来自顶部和右腕；本地 Open3D TSDF 回放新增 API 为 0，固定参考坐标下平均对称表面距离 1.431 mm、F@2 mm 为 0.870。它是一次采集与测量重建验收，`online_model_rounds=0`、完整资产未通过，不能称作 Codex 或 Agent 编辑闭环成功。
