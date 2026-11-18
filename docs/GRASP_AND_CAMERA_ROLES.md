# 抓取策略与相机职责

## 当前可发表的定义

当前推荐的仿真入口是 `scripts/run_single_rgbd_sim.py`。深度点云、局部候选生成、逆运动学、双臂碰撞、下降路径、夹爪闭合和持物验证都在本地确定性代码中完成。启用 `--agent-model` 时，模型只从已经通过这些检查的候选中选择一个。因此准确的 claim 是：

> Agent 选择受测量和安全约束筛选的抓取、观察和停止动作；低层运动和接触验证由确定性工具执行。

`--fixed-grasp` 会完全跳过抓取候选的模型选择，只用于隔离观察策略的对照，不能用于声称 Agent 完整控制抓取。最新 v12 使用过这个开关，是为了先做严格单相机重建 A/B，不是永久删除抓取 Agent。

旧的 `src/simulation.py` 仍保留 Code as Policies 路线。`CodePolicyAgent` 让模型生成受 AST 安全校验的动作程序，程序再调用本地 `grasp_object`、`observe_object` 和 `reorient_and_observe` 工具。它属于“模型提出连续动作程序、工具执行并检查”的路线，当前没有被删除；只是没有与单相机固定抓取实验混在同一个结果中。

## API 调用位置

| 路线 | 文件 | 模型实际做什么 | 本地检查 |
| --- | --- | --- | --- |
| 当前候选选择 | `src/policy/agent_gateway.py` | 在测量可行候选中选 `candidate_id` | 候选唯一性、响应 JSON、当前成员关系 |
| 当前单相机入口 | `scripts/run_single_rgbd_sim.py` | 一次抓取候选选择；每个合法观察视角一次选择 | 深度筛选、IK、碰撞、路径、RGB-D registration |
| 旧 Code as Policies | `src/policy/code_policy.py` | 为 bootstrap、停靠、抓取检查和 explore 生成 Python 动作程序 | AST 白名单、工具参数、双臂安全、接触验证 |
| 视觉感知 | `src/sensing/visual_perception.py` | 仅在需要 RGB grounding 或 mask review 时调用 Responses | SAM2、坐标/相机完整性和观测时间戳 |
| 在线重建 | `scripts/online_model_step.py` / `src/policy/online_reconstruction.py` | 生成和审查 Blender 重建候选 | 只读已采集照片；编辑预算和终止条件 |

抓取臂（左腕）图像可以提供定位、抓取检查和闭环跟踪证据，但不应进入重建融合。双相机协议是“顶部 RGB-D＋右腕 RGB-D”：顶部负责桌面初始定位和抓前参考，左臂负责抓取/转姿，右腕负责持物重建。`src/runtime/observation_roles.py` 给每条记录写入 `camera_role` 和 `reconstruction_eligible`；`src/simulation.py` 默认只允许 `top wrist_right`，并额外写出 `reconstruction_observations.jsonl`。完整传感器审计仍保存在 `observations.jsonl`。

## 两种抓取路线如何比较

1. **纯模型动作路线**：输入图像、机器人状态和任务约束，Code as Policies 生成工具调用。模型不直接写关节角，工具拒绝越界和不安全动作。
2. **测量候选路线**：先由深度和局部几何产生可行接触，再由 Agent 选择候选。该路线更容易复现、计费更低，也能把抓取选择和低层安全验证分开报告。

论文主实验应使用第二种路线，并把第一种作为抓取策略消融；两者都必须报告成功率、动作时长、重规划次数和失败原因，不能把固定抓取结果标成 Agent 抓取结果。
