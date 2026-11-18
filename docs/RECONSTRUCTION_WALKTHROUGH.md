# 从真实输入到当前玩偶资产

[最新输入图库、实际请求与冻结代码](../experiments/teddy_input_review_v18/index.html) · [原照片与导出资产局部对照](../experiments/diagnosis_v2/portable_photo_comparison_v12/index.html) · [本轮结果与未完成项](../experiments/diagnosis_v2/CONTINUATION_20261114.md)

最新结束的 v18 使用同一 34 图池；原图在 [rgb_all](../experiments/teddy_input_review_v18/rgb_all/)，生成/评审 prompt 在 [prompts](../experiments/teddy_input_review_v18/prompts/)，执行代码在 [agent_code](../experiments/teddy_input_review_v18/agent_code/)。v18 生成 prompt 46,313 字符，评审 22,330 字符；4 次请求的原生裁图/配对图均进入下一次模型请求。完整外观仍未通过，以下 v10/v12 对照作为历史诊断保留。

这个实例使用单右腕 RGB-D 的 **34 张已采纳记录**，包括抓取前桌面图、持物图和通过独立配准的运动关键帧。原采集任务失败，后续是保存数据上的离线修复，不是一次完整自主物理成功。

## 打开哪些文件

| 要看什么 | 位置 |
| --- | --- |
| 全部原始 RGB，未增亮、未补画 | [rgb_all](../experiments/teddy_input_review_v18/rgb_all/) |
| 模型主要看到的 8 个标定裁图及原场景 | [model_inputs](../experiments/teddy_input_review_v18/model_inputs/) |
| 生成和评审系统 prompt | [generator_prompt.txt](../experiments/teddy_input_review_v18/prompts/generator_prompt.txt)、[verifier_prompt.txt](../experiments/teddy_input_review_v18/prompts/verifier_prompt.txt) |
| 实际历史工具调用和代码 | [saved_conversation.md](../experiments/teddy_input_review_v18/prompts/saved_conversation.md)、[agent_code](../experiments/teddy_input_review_v18/agent_code/) |
| 上下文压缩后的发送前请求审计 | [request_audit](../experiments/teddy_input_review_v18/prompts/request_audit/) |
| 该轮实际冻结的流程代码 | [pipeline_code](../experiments/teddy_input_review_v18/pipeline_code/) |
| 修复导出后的 OBJ、GLB、原生 Blender 场景 | [teddy_exact_export_v10](../archive/diagnosis_20261114/teddy_exact_export_v10) |

请求审计记录文字与图片哈希，不含密钥和整段图片 base64。它是发送前记录，不冒充网络抓包或模型注意力证明。`accepted.py` 是最后一次增量编辑，须配合已保存的 `scene.blend`；不能把最后一段代码单独在空场景运行，当作整次重建。

## 实际流程

```mermaid
flowchart LR
    A[单 RGB-D 采集和配准] --> B[34张有效记录]
    B --> C[测量深度融合与初始照片贴图]
    B --> D[8个主要审图视角及按需原生裁图]
    C --> E[GPT检查并提出增量Blender编辑]
    D --> E
    E --> F[执行、渲染与数值检查]
    F --> G[独立模型评审]
    G -->|已有证据足够| E
    G -->|需要新证据，且物理任务仍在运行| A
    G --> H[保留候选或明确失败]
    H --> I[原生场景与便携资产导出]
```

入口是 [online_model_step.py](../scripts/online_model_step.py)，模型/工具适配在 [viga_adapter.py](../src/policy/viga_adapter.py)，编辑轮次在 [online_generation.py](../src/policy/online_generation.py)，实际执行与导出在 [blender_viga_render.py](../scripts/blender_viga_render.py)。物理任务通过 [OnlineReconstructor](../src/policy/online_reconstruction.py) 在评审后选择继续编辑、补拍或停止。上图含物理路径；这里的 v18 是离线记录回放，不能执行补拍。

## 为什么照片有细节，输出却没有

这是“测量后端＋Agent编辑＋数值/视觉检查”的系统。GPT 不会直接将所有原始像素变成三维网格。已实际确认的三处信息损失是：

1. **原生近照没有送达。** 旧上下文清理误删了工具返回的近照，v9 请求的6张全部未进下一次请求。修复后 v10 的5张全部送达：[审计](../archive/diagnosis_20261114/records/v10_acquired_delivery_final.json)。
2. **贴图采样与过滤。** 大三角形原先也只有固定8像素，细线被压缩，UV边缘还存在过滤串色。现按深度/焦距选择贴图密度并增加边缘保护。
3. **导出又损失一次细节。** 原导出器只直接保留 Principled 材质，未识别系统自己生成的单张 Emission 贴图，把8192贴图重采样成3120。新导出器保留受支持的原图与原UV；真实玩偶导出的PNG与原修复PNG **SHA-256完全相同**，几何签名未变：[报告](../archive/diagnosis_20261114/teddy_exact_export_v10/report.json)。复杂shader仍走原烘焙流程。

v12 进一步暴露：**一旦 Agent 加了局部调色节点，通用烘焙又会降到3120。** 当前代码新增验证原图集互不重叠后、保持原 UV 与8192尺寸的 shader 烘焙；这是同分辨率采样，不冒称 PNG 字节保真。另修正贴图块扣除过滤保护区后的实际密度。两者均未自动解决映射问题。局部调色还曾把脚垫颜色扩到毛发，新增对实际改动区域的外观回退检查；[控制变量近照](../experiments/diagnosis_v2/portable_photo_comparison_v12/index.html)仍显示未解决项。

这些修复没有自动解决照片对应误差、遮挡、未观测区域和物理分件。v10 已送达照片，但完整外观仍未通过；保留原主候选与失败记录。

当前另有显式 `native_photo_patch` 工具，将 Agent 选中的原照片裁块直接存入图集空白区域，保留原像素并只更新有深度和可见性支持的三角 UV。它不改几何、不补画，不能覆盖证据不支持的面；[控制变量对照](../experiments/diagnosis_v2/native_photo_patch_comparison_v1/index.html)仅显示局部改善。v15 已自行调用该工具，但终审仍未通过；脚垫新增三角形亮斑等局部问题保留在结果中。

首轮采集也发现了配置与执行不一致：v9 虽设置六个持物视角，Agent 在第一个持物视角后已可选择立即评审。现在默认尊重首轮视角下限；仅采集候选耗尽时开放明确标记的提前评审，后续轮次仍允许 Agent 根据新证据选择评审。`--allow-early-first-review` 可显式启用旧行为。v10 物理任务因动作接口异常终止；v11 又暴露停在同一预备动作上反复选择候选的问题，已行政止损并保留 35 图。照片数量不能替代视角覆盖或质量验收。

当前开发版新增 `inspect_appearance_pair`：按照Agent选中的原生照片、原始坐标裁框和估计相机，渲染当前接受场景，返回照片/重建并排近照。它补上“原图能放大，当前重建却主要看整物小图”的检查缺口；每对图绑定场景哈希，后续编辑后旧图不再进入当前视觉上下文。[实际嘴部近照](../archive/diagnosis_20261114/native_appearance_pair_integration/appearance_pair_inspections/3eeaeea142342de4ab6d/pair_633_374_768_543.png)中，原照片细线较清楚、当前资产仍偏淡，不能因此宣称已修好。此集成裁框沿用v10的Agent选择，调用由开发者触发，未新增拍摄或改变资产。[45项相关回归](../archive/diagnosis_20261114/records/native_pair_regression.log)通过，包含旧渲染随场景变更失效的检查。

## 当前评价口径

先在采集光照下与照片一致，不要求换光照准确。背部原照片本身较暗，不能单凭比参考扫描暗就判失败；嘴线断裂、标签涂抹、伪影仍需检查。已参与重建的照片重投影只能证明重放一致性，不能算留出测试。

导出修复的同几何、同贴图对照中，历史参考图上的嘴部LPIPS从0.273降至0.239，背部从0.388降至0.299；三张全图也改善。这是导出损失诊断，不是新增自主编辑或全面外观通过。[逐项指标](../experiments/diagnosis_v2/exact_export_local_evaluation/scores/metrics.json)

当前仍需完成：嘴部竖线/局部对应与背部映射；复杂装配体正确分件；物理补拍后编辑与终审；实验性局部C2在线有效性及公平系统对照。各项状态见[诊断报告](../experiments/diagnosis_v2/README.md)。


## 11 月 14 日新增定位

- v18 没有调用新增 `depth_coherent`：它选择了程序化脚垫调色。工具在 prompt 中存在不等于被自主采用。模型终审仍认为脚垫有色块；嘴部等区域的模型正面评价也没有替代独立局部验收。
- 原生照片贴片改变了规则 UV 布局，后续调色再次触发低密度导出。新导出验证照片三角形内部是否重叠，将实际 37 个冲突面单独放入空闲贴图块，其余 UV 保留；同段原 Agent 代码回放得到 8192，而旧导出是 3120，顶点与三角面不变。[同照片近照](../experiments/diagnosis_v2/mixed_atlas_comparison_v1/index.html)和[原生/导出对照](../experiments/diagnosis_v2/mixed_native_comparison_v1/index.html)。仍是 shader 采样，不是原 PNG 字节保真。
- 共边射线的数值漏判已修复：只对没有交点的射线做同一面内部最多 1 微米的重试，已有前景遮挡不放行。同代码贴片面数 7532→8140，主要影响脚垫区域，嘴部对照未变化。[近照](../experiments/diagnosis_v2/native_ray_comparison_v1/index.html)。
- 用户要求控制成本后，停止两条没有新增证据的旧循环及批量开发任务的新派发。当前代码还加入了跨调用的同证据编辑计数，以及连续三次无物理进展的运动拒绝停止条件。未开始、行政中断、算法失败分开记录，不改写成功率。
