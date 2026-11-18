# 当前研究状态

## 已经可以复现的结果

- `experiments/c2/closed_loop_mug_v1`：零 API 的仿真 RGB-D C2 闭环。执行顺序是 `reconstruct → verify → acquire → verify → edit → verify → finish`。它验证的是决策和执行接线，不是机器人在线 C2，也不证明整件资产完整。
- `experiments/frozen_sim_repair_v3`：3 个 YCB 对象、2 个预设初态、fixed / angular NBV / Agent 的 18 组单 RGB-D 仿真对照已经结束。结果保留失败分母，不能直接写成 SOTA 或普适成功率。
- `experiments/agent_mode_comparison/sim_teddy_v1`：同一玩偶初态下 Code-as-Policies 和 Direct-Agent 都抓取成功并完成 3/3 持物观察；这是配对开发试验，不是多对象统计。
- 玩偶当前最好展示仍是 [`outputs/teddy_repair/asset_comparison.mp4`](../outputs/teddy_repair/asset_comparison.mp4)。当前成功的单腕 RGB-D 采集视频是 [`experiments/teddy_single_camera/wrist_visibility_planned/rollout.mp4`](../experiments/teddy_single_camera/wrist_visibility_planned/rollout.mp4)。

## 仍未通过的验收

1. 玩偶嘴线、背纹、标签、头侧接缝和脚部缺面没有在一次机器人自主采集结果中全部通过；历史静态近照候选不能替代这个验收。
2. 单相机有成功抓取和持物观察，但没有完成预先声明的全方位物体相对视角扫掠。现有记录的最大方位空档仍约 210°；帧数多只是重复相近方向。一次有序扫掠在第 6 个角度的持物路径无进展，已标记为 partial，未伪装成成功；代码现在给每个持物角度加了 1,800 physics-step 上限，超时会换下一个筛选路线，不再原地耗尽整段任务预算。
3. 陌生 Fusion 装配体目前只有整体表面覆盖结果；5/5 body 的可见表面覆盖通过，但独立部件身份、漏件、错合并和逐件编辑仍未通过。现有严格分件结果为 0/5。
4. Direct-Agent 电钻任务没有通过独立抬升验收；Code-as-Policies 电钻三次抓取也失败。两者不能据此比较策略成功率，当前只有 teddy 的单次配对结果。
5. 当前 Direct-Agent 不是 EmbodiedEvo 式的自修改 Codex coding agent。它输出结构化笛卡尔动作；Code-as-Policies 输出受限控制代码。若要声称 Codex planner，需要增加“读取状态—生成/修改代码—执行—读取失败—保存 skill/lesson”的外层协议。

## 单相机为什么没有自动等同多相机

单个 RGB-D 相机在理论上可以获得多相机同样的信息，但前提是它实际经过相同的物体相对方向、仰角、距离、像素密度和遮挡条件。当前腕部相机运动受持物姿态、腕部关节和双臂安全路径约束，采集记录集中在两个方向簇；顶部相机又主要覆盖上半球。没有注册成功的帧不能计入覆盖，重复帧也不能填补方位空档。因此问题是采集协议和可达路径，不是单相机的成像原理。

## 下一步的唯一必要实现

把单相机协议改成“预声明角度扇区 + 每扇区注册验收 + 路径失败后换可达桥接姿态”，完成一次全方位记录后，再用相同 RGB-D 后端和相同指标重建玩偶与装配体。只有这一步完成，才能把单相机与多相机、fixed、NBV 和 Agent 结果放在同一公平表中。
