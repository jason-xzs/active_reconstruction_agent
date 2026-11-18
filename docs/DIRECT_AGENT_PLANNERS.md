# 直接 Agent 抓取与高层 planner 对照

> **2026-11-16需求纠偏：** 本页的已知标定实现／结果属于历史开发记录。当前要求三台相机外参和手眼关系未知，深度允许使用；主入口与最新结论以[需求与状态](REQUIREMENTS_AND_STATUS.md)为准。未评审不能写成验收失败。


> 2026-11-15 定义修正：用户当前所指的 **Direct-Agent 是在线 Codex coding agent＋任务 harness**。现有 `--robot-policy direct-agent` 仍是旧的笛卡尔动作 API 实现，应称作 **Direct-Cartesian-API**，不能用它的结果代表 Codex。Codex 的整体架构、记忆及接入边界见 [CODEX_HARNESS_DESIGN.md](CODEX_HARNESS_DESIGN.md)。旧实现暂保留以读取历史结果；尚未换成 Codex。

这部分参考 **EmbodiedEvo: Self-Evolving Coding Agent For Physical Intelligence**（arXiv:2610.18867）。该工作把 coding agent 放在程序化机器人接口之上：Agent 观察当前场景，生成并执行控制程序，再根据轨迹和失败反馈修改程序；成功经验保存为 Skills，失败原因保存为 Lessons。它不是“每个候选点调用一次模型”的选择器，也不等于 ChatGPT/Codex 产品和另一个 API 必然串联。

## 两个实验版本

### A. 离线代码 Agent

入口是 `src/simulation.py --robot-policy code-as-policies`。`CodePolicyAgent` 调用模型生成 Python 动作程序，保存到 `policies/decision_*.py`，通过 AST 白名单后才能执行。程序调用 `grasp_object`、`observe_object` 和 `reorient_and_observe`；IK、碰撞、夹爪接触和 RGB-D registration 仍由本地工具完成。这个版本对应“模型生成可执行控制代码”的基线。

### B. 历史 Direct-Cartesian-API（不是 Codex）

入口是 `src/simulation.py --robot-policy direct-agent`。抓取阶段模型直接返回 `approach_position_world`、`contact_position_world`、`hand_quaternion_wxyz` 和 `close_gripper`，不接收本地生成的抓取候选。执行器使用 contact pose 作为闭合高度，把等价的 180° 夹爪偏航归一化，然后执行有限值、工作空间、IK、碰撞、下降和 RGB-D 验收。抓取前、持物停车和探索视角使用当前实测可达候选的统一选择适配器；被拒绝的精确视角会从下一轮候选中移除，避免重复失败动作。完整 RGB-D 记录仍保存在实验目录，避免把请求体膨胀成无界历史。

在线 Codex 需要工具协议和可持续的仿真会话，让它自主选择观察、执行控制代码、建模、检查及恢复。仅包裹 B 的动作 API，或在固定阶段替换一次模型请求，并不能完成这一接入。旧 API 可以作为显式声明的对照工具，但不应暗中成为 Codex 模式的决策源。

项目现在提供了 API 无关的外层账本 [`src/runtime/planner_ledger.py`](../src/runtime/planner_ledger.py)。它把每轮固定为 `state/trajectory → failure → patch → isolated execution`，并将成功经验写入 `skills/*.json`、失败原因写入 `lessons/*.json`；`max_iterations` 是硬上限。这个账本是 EmbodiedEvo 式 Codex coding agent 的接口和可审计记录，不会把当前聊天中的 Codex 伪装成已经接管 Isaac，也不会自行执行生成代码。要做在线 Codex 复测，只需让外层进程把结构化状态和失败记录写入账本、在隔离工作区应用补丁，再把执行结果回传；安全约束仍留在仿真执行器内。

## 公平比较

两个版本使用相同相机、初始物体姿态、动作时限和本地安全执行器。报告抓取成功率、首次成功步数、失败阶段、API 请求数和执行时间；重建阶段再固定已成功采集的 RGB-D 记录，单独比较重建误差。固定抓取只用于观察策略隔离，不混入 direct-agent 或 Code as Policies 的主结果。

当前配对 teddy 复测见 [`experiments/agent_mode_comparison/sim_teddy_v1`](../experiments/agent_mode_comparison/sim_teddy_v1/README.md)。两次任务都完成抓取和 3/3 持物观察；失败的 direct-agent 接口回归和抓取尝试保存在该目录的 failure 记录中，不计入最终配对试验分子。
