> 当前完整说明：[Method README](METHOD_README.md)；实验设计：[Experiments README](EXPERIMENTS_README.md)。下文保留上一阶段架构整理记录。

# 实现架构与边界

PAMI 将观测、机器人操作和可编辑网格维护接在同一条流程里。主结果入口是 [outputs](../outputs/README.md)，研究贡献仍按 C1 系统与 C2 编辑条件决策设计推进；可执行实现不等于研究机制已充分验证。

## 模块与数据流

| 层 | 主要代码 | 职责 |
| --- | --- | --- |
| 启动与预算 | `run.sh`、`runtime/`、`policy/agent_gateway.py` | 后台任务、状态、统一请求账本、限额和协议转换 |
| 观测与定位 | `sensing/`、`reconstruction.load_observations` | RGB/RGB-D、标定、掩码、物体坐标及来源 |
| 动作与策略 | `motion/`、`policy/` | 目标定位、抓取、转姿、补拍、可达性/碰撞检查 |
| 在线资产 | `online_reconstruction.py`、`policy/viga_adapter.py` | 读取允许的证据、生成或编辑代码、执行和保存候选 |
| 几何与外观工具 | `geometry/`、Blender 脚本 | 测量融合、局部拟合、遮挡/深度筛选、来源选择、贴图 |
| 对比和独立评估 | `evaluation/`、`scripts/evaluate_*` | 冻结输入适配、几何/外观/部件检查；GT 仅在评估使用 |
| 当前与历史结果 | `configs/result_catalog.json`、`runtime/result_paths.py` | 真实指标生成索引；历史路径映射，避免硬编码旧成绩 |

流程为：新观测 → 定位/跟踪 → 合法动作 → 再采集 → 候选编辑 → 数据与几何约束检查 → 提交检查点。质量失败必须保留失败原因；不能把进程结束、生成 Blender 文件或平均指标降低当成完整资产通过。

## 本次结构整理

- `outputs/` 只留当前资产及共享 `_control/`；完整原始运行按名称放在 `archive/runs/`。
- `experiments/` 合并为四个入口；完整旧实验在 `archive/experiments/`，旧压缩包在 `archive/bundles/`，四个带历史 ROI/采集约束的脚本在 `archive/tools/`。
- `archive/locations.json` 保存旧前缀到新位置的映射。优先使用现有当前文件；缺失文件按最长前缀查归档。观测加载和重烘焙在内存中解析传感器/光照路径，不修改冻结输入及其哈希。
- `scripts/artifacts.py` 检查碰撞、活动进程与受保护目录，写迁移意图和完成日志，再按原目录重命名。不会自动重跑任务或申请新预算。
- 当前索引读取 catalog 与各候选实际指标，去掉硬编码“17 部件”“最新 0 API”等易过期文字。
- Procedura 冻结包校验图像、标定和哈希；显式续接校验模型与协议，保存前次失败。项目任何子目录都使用同一本 API 账本。

## 仍需实现的闭环

玩偶近照修复已验证局部技术有效，但 ROI 含人工选择，额外静态照片没有机器人可达性、遮挡与跟踪误差。自主缺陷定位、采集/编辑选择、动作执行、留出观测验收和候选晋升尚未接成可重复的新任务。下一阶段应把这些步骤做成明确工具和验收状态，再在新初态运行；不可通过删除来源标记把历史诊断变成自主结果。

C2 的 `motion/edit_conditioned_views.py` 已有归一化有限差分和局部表面误差下降代理；当前 E2 采用理想对应和正交投影。真实图像对应、离散算子选择、可行动作和 E1/E3 尚待实现。见 [机制检查](../experiments/c2/README.md) 与 [实验设计](real_robot_experiments.md)。

18 部件滑台支持按对象编辑，已有局部尺寸编辑不破坏其余部件的证据。未见装配体的完整分解、隐藏结构不确定性、装配配合仍需单独验证。

## 复现与历史

当前导出由 `curated_manifest.json` 记录原始来源。详细旧架构、旧 README 与完整历史技术说明保留在 [清理前快照](../archive/history/pre_cleanup/)。作者摘要保留原文。

历史单次诊断脚本的相对路径假设可能已过期；通过路径查询定位输入并在新输出目录执行。不要重跑历史 `finalize_report.py` 来覆盖当前报告：其中预算哈希与计费断言针对当时的冻结状态。
