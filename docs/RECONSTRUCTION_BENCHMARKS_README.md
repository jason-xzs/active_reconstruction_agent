# 适合本项目的重建数据与主动采集协议

[实验总设计](EXPERIMENTS_README.md) · [表示与精度的文献复核](RECONSTRUCTION_DESIGN_REVIEW.md) · [YCB 开发资产](../data/benchmarks/ycb_pilot/README.md)

MechBench-36 可以保留为程序生成/编辑的补充评测，但缺少参考三维网格，不适合作为本项目毫米级实物重建的唯一主 benchmark。图像基准、资产库和主动重建基准是三种不同资源。

**已落地的选择**：YCB Google 16k 扫描组（12 例，3 开发＋9 保留）＋ Fusion 360 Gallery Assembly 分件开发组（3 例，7/5/15 个 body）。[YCB 数据卡](../data/benchmarks/ycb_sim_v1/README.md) · [Fusion 数据卡](../data/benchmarks/fusion360_pilot/README.md) · [实际执行](../experiments/sim_readiness/README.md)。以下其他库是备选或扩展，并非全部已接入。

## 候选与用途

| 数据/协议 | 提供什么 | 本项目适合测什么 | 主要限制 |
| --- | --- | --- | --- |
| [DTU MVS](https://roboimagedata.compute.dtu.dk/?page_id=36) | 固定标定多视图、激光扫描参考 | RGB 多视图后端、几何误差 | 相机图集固定；扫描参考不是天然完整可抓取/有材质/分件的仿真实体，不能仅导入点云就等价主动实验 |
| [HO3D / YCBInEOAT，BundleSDF 实现](https://github.com/NVlabs/BundleSDF) | 持物/机械操作的 RGB-D 视频、位姿/对象模型及相应评价协议 | 单 RGB-D 跟踪、遮挡恢复与表面重建；非常适合当前失败定位 | 已录视频不能执行新动作；使用其重建/跟踪协议时遵守官方切分和配准方式 |
| [OmniObject3D](https://omniobject3d.github.io/) | 6000 个真实扫描对象、190 类、纹理网格、多视图和实拍视频 | 类别泛化、静态后端；将网格导入仿真可重新采集 | 不是机械装配体分件 GT；完整包约 TB 量级，官方分发入口可能需要登录，优先小型合法子集 |
| [GenNBV](https://github.com/zjwzcx/GenNBV) | 基于 Isaac Gym、Houses3K/OmniObject3D 的主动视角协议，预处理 mesh/GT surface points/URDF | 主动重建已有先例与策略 baseline | 原控制平台是自由移动相机/无人机语境；双臂持物、抓取、碰撞和动作成本需要显式适配，不可直接对原 leaderboard |
| [YCB Object and Model Set](https://ycb-benchmarks.s3.amazonaws.com/index.html) | 日常对象的纹理扫描网格、RGB-D/图像等 | 容易启动的小型 Isaac 主动重建开发集；同时关联真实物体采购/扫描参考 | 完整物体扫描一般没有可信语义部件、装配 mate/参数标签，不能独自支撑部件完整性实验 |
| [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/) | 真实日常对象的纹理网格 | 扩充形状/材质多样性 | 是资产来源，需自定主动协议、物理参数和划分；对象通常非参数化装配体 |
| [Fusion 360 Gallery Assembly](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/docs/assembly.md) | 官方说明 8251 个装配体、154468 个独立零件；部件/装配结构 | 部件完整性、参数/关系编辑、机械结构组 | 必须核对所下载 release 的网格与变换；JoinABLe 的 joint-pair 包不是完整装配体集合；纹理和可抓取尺寸需处理，遵守该数据集许可 |

AIR-Embodied 在原文 IV-A 使用 OmniObject3D 的 50 个对象做仿真，并报告 PSNR/SSIM/LPIPS、Accuracy/Completeness/Chamfer/F-score。GenNBV 使用可渲染网格构建主动视角测试。AURORA 则用六个自备真实对象、扫描仪 GT 和固定操作时间。它们分别提供仿真、主动策略和真机小型测试的先例，任务条件需要保留。

## 固定图片能测什么

固定全部输入图，适合比较重建后端。若允许策略从已录的候选图池逐张选择，可测离散池内的 NBV，但不能声称执行了任意机械臂动作、改变遮挡或验证抓取。测试图片的选择与在线采集池也应分开。

有完整合法网格时，可以在 Isaac 中让策略选择新的相机—物体相对姿态，并获得此前不存在的 RGB-D。这是新的派生主动协议：网格作为模拟实体与独立评价真值，在线 Agent 只接收图像、标定和允许的机器人测量。它不再是原 DTU/HO3D 的固定图片成绩。

## 建议的最小实验集合

- 表面/采集组：独立扫描资产，如 OmniObject3D、YCB、GSO；覆盖纹理稀少、薄结构、自遮挡、非凸形状。
- 机械部件组：具有真实分件/变换记录的独立 CAD 装配体；专门评价漏件、错合并和部件编辑。生成对象数量不能替代标签匹配。
- 真机组：能取得实物及独立扫描/CAD尺寸证据的对象；先固定噪声和尺度，再冻结验收阈值。CAD 打印件仍需核验制造误差。

原 3 个 YCB 对象保留为开发 pilot，另 9 个实例已经下载并预留，尚未进行方法重建。还需验证碰撞/抓取、冻结多个初态和重复、预算与噪声；正式测试门槛仍关闭。若要主张跨类别泛化，应继续扩充并重新冻结类别划分，不能只增加同一对象帧数。

R1 同记录比后端；R2 同后端比固定轨迹、几何 NBV、C2；R3 重新摆放并完整执行，失败留在分母。统一传感器、可用信息、模型版本、时间/调用预算。正常米制结果与 GT 对齐上限诊断分表，正式测试不能按结果修正对象选择。

## 当前实际下载与试验

已经从 YCB 官方 S3 下载 `025_mug`、`035_power_drill`、`051_large_clamp` 的 Google 16k 网格，保存来源和 SHA-256；每例 16384 个三角面。官方页面声明数据 CC-BY-4.0。归一化为最长边 160 mm 的可复现开发夹具，质量 0.15 kg 是仿真假设，不冒充实物参数。原始 OBJ/纹理和变换清单保留。

杯子和电钻已在 Isaac 实际加载、获取单顶部 RGB-D，并执行现有本地抓取流程：杯子在抓取 IK 阶段拒绝；电钻完成动作尝试但实测抬升验证未通过。它们说明通用性缺口发生在重建之前，不能用放宽表面误差门槛修复。夹钳最新也已执行物理试验，在下降阶段因关节目标未达到而停止。三者都没有被写成 Agent 成功或正式 benchmark 成绩。[当前诊断](../experiments/generalization_diagnostic/README.md)。
