# HumanWAM Vanilla 预训练数据接入阅读说明与模型方案

这份说明以本地 `HumanNet/humanwam_vanilla` 的当前代码为准。数据接入阶段已经把不同来源的 LeRobot V3 读成 Vanilla 能用的样本，并接通逐来源、逐本体的归一化。下一阶段是在这个入口上接入异宽动作投影、稀疏历史和可开关的 Motion 专家。

## 1. 当前进度和文件清单

来源和启用状态请直接看当前 `configs/pretrain_data_sources.example.yaml`。下文的来源表表示支持范围，实际本体字符串和分片数量以运行清单及各根的 `meta/info.json` 为准。InternData-A1 的当前配方使用 Joint 入口。

七个数据接入文件的初版已包含在 `9d4f104` 中。后续把训练侧入口接回 Vanilla 原有的 `RobotVideoDataset`，在下表单独列出。该提交里的 RobotWin Goal cache、Goal dataset 与测试属于目标图训练路径。

| 文件 | 它负责什么 | 当前工作树相对 `9d4f104` |
| --- | --- | --- |
| [configs/pretrain_data_sources.example.yaml](../configs/pretrain_data_sources.example.yaml) | 数据源清单。配置 `id`、`roots`、`preset`、窗口和字段覆盖。 | 增加 HandsOn 的摄像头、原始手序、52D 和独立路由。 |
| [configs/pretrain_data_idm.example.yaml](../configs/pretrain_data_idm.example.yaml) | 单来源 Vanilla IDM 入口。把 `data.train` 指向 `RobotVideoDataset`，绑定清单、来源、本体、W0 布局和文本缓存。 | 已切换为原有 Dataset 的 manifest 入口。 |
| [RobotVideoDataset 源码](../src/humanwam/datasets/lerobot/robot_video_dataset.py) | 原有训练 Dataset，manifest 模式组装预训练样本，复用视频后端、W0 和文本缓存。 | 新接入 manifest 模式。 |
| [src/humanwam/pretrain_data.py](../src/humanwam/pretrain_data.py) | 数据发现、字段映射、episode 索引、动作编码、活动区间和控制统计。 | 增加多视角映射、HandsOn 手序、Bench2Dex 灵巧手路由，并完善 G2A 分片兼容、Franka 取行回查和 EgoDex 目录发现。 |
| [scripts/compute_pretrain_norm_stats.py](../scripts/compute_pretrain_norm_stats.py) | 与训练共用动作读取逻辑，用 CPU 并行统计，按来源与本体写 JSON。 | 增加进度条、映射查看、启动前的分片契约检查和差异诊断。 |
| [scripts/convert_agibot_g2a_sidecar.py](../scripts/convert_agibot_g2a_sidecar.py) | G2A 离线标注转换。将 `meta/subtasks.parquet` 和数据表逐帧的 `subtask_index` 合并为当前 loader 可读的 `meta/sidecar.json`。 | 已在提交中。 |
| [docs/pretrain_data.md](pretrain_data.md) | 数据接入、sidecar 转换、统计和单路训练的命令。 | 补充进度条说明。 |
| [docs/pretrain_source_mapping.md](pretrain_source_mapping.md) | 人类、真机、仿真和灵巧手的字段映射、相机、idle、Motion 和路由。 | 更新 G2A、HandsOn、Bench2Dex 和路由的说明。 |

## 2. 按一次训练样本的路线读代码

```mermaid
flowchart LR
    A[来源 YAML] --> B[manifest_roots 发现数据根]
    B --> C[meta/info.json 与 preset 解析映射]
    C --> D[Source 读 episode 和有效锚点]
    D --> E[controls 生成 state action mask]
    E --> F[统计脚本 逐来源逐本体计算 z-score]
    E --> G[RobotVideoDataset 读取训练样本]
    F --> G
    G --> H[拼入 RGB 文本和可选监督]
    H --> I[Vanilla IDM 单路启动配方]
```

### 2.1 从 YAML 到列映射

先读 `configs/pretrain_data_sources.example.yaml` 的 `egopro`、`agibot-g2a` 和 `handson` 三项。`id` 用于数据源筛选和统计目录。`preset` 选择一套默认映射，省略时用 `id`。`fields` 覆盖默认值。`robot_type` 通常来自每个根的 `meta/info.json`。例如 `agibot-g2a` 是来源，`g2a` 是本体和预设，`joint/g2a` 是 loader 交出去的默认动作路由。

接着在 `pretrain_data.py` 看 `manifest_roots()`、`discover_data_roots()`、`preset()` 和 `resolve_source_mapping()`。找到 `meta/info.json` 的目录就算一个数据根。扫描会跳过隐藏目录，因此 EgoDex 的 `.lerobot_embodiment_backfill` 无需挪走，正常的 `extra` 数据仍可发现。G2A 等真正落在末级 `data/` 目录的根也能发现。`resolve_source_mapping()` 负责合并 YAML 覆盖、找左右腕视频，并生成默认 `<控制类型>/<robot_type>` 或使用显式 `fields.route`。InternData-A1 的关节映射在 `interndata_preset()`。

### 2.2 从 episode 到训练时刻

读 `resolve_control_contract()` 和 `Source.__init__()`。先读 `meta/episodes`，按 split 和活动区间算可用锚点。对当前默认窗口 `num_frames=33`、`video_stride=4`、`frame_stride=1`，以锚点 `t` 为例：RGB 看 `t + [0,4,…,32]` 共 9 帧，输出 32 个动作。已对齐的原生 action 默认取 `t + [0,…,31]`，外部 retarget pose 默认取 `t + [1,…,32]`。所有偏移都以原始数据帧为单位。改变采样步长、offset 或 fps 会改变物理时间含义。

再读 `_episode_frames()`。常规路径用 episode 元数据定位 Parquet。如果记录的文件只有部分行或指针过期，就按全局 `index` 回查候选分片，再验证 `episode_index` 和局部 `frame_index`。这能恢复可找齐的跨分片 episode。真实缺帧、重复或错位仍会报出 episode 和索引，避免把错误帧对齐成训练样本。

### 2.3 三条动作读取路径

从 `episode_data()` 进入，再读 `controls()`。建议先对一个锚点打印 state、action 和它们的 mask。

| 来源 | 顺着代码看什么 | 模型入口数据 |
| --- | --- | --- |
| EgoPro、EgoPro-body、EgoStand 系列、EgoDex、Hunyuan retarget | `_human_annotations()` 从 `meta/annotations/action.parquet` 取 `human_eef.{left,right}.{pos,rot,grasp,valid}`。当前锚点 pose 作 state，后续 pose 作 action。`encode_eef()` 调整四元数顺序、归一化旋转并同步 mask。 | 左前右后，逐手 `[x,y,z,qw,qx,qy,qz,grasp]`。保留世界参考系。 |
| G2A、A2D、InternData-A1 Joint、RoboChallenge | 主表路线经 `_vector()` 取原生列或按索引拼接。G2A 各分片按 `field_descriptions` 取左右臂和夹爪。`normalization_contract()` 比较的是抽取后的 G2A Joint16 字段布局和时间参数。 | 原生 Joint 目标。G2A `[左 7, 左夹爪, 右 7, 右夹爪]`。不同分片原始宽度和列位置都可以不同。 |
| HandsOn、Bench2Dex | HandsOn 从主表读取 52D，按 `sides: rl` 交换左右两段。`state`、`action` 和逐维 mask 一起交换。Bench2Dex 读各臂手组合的原始列顺序和字段名。 | HandsOn 每手 26D，左前右后。Bench2Dex 原生关节与控制指令，维度按本体。 |

HumanNet 也走主表路线，但会进 EEF16 的 `encode_eef()`。本地模板的 `camera` 和 `order` 仍为空。已提供的 `human_egocentric` 样例主相机是 `observation.images.cam_high`。启用前，在服务器实际清单绑定相机、四元数顺序、手序和参考系。公开语料的对齐描述可以协助核对，但样例 `names: null` 本身无法判断本地版本如何存储四元数和外参方向。已对齐的世界系 retarget 分支继续保留世界系。 [Open-HumanWAM §2.3](https://arxiv.org/html/2611.06817v2#S2.SS3)

### 2.4 idle、多视角、sidecar 和 Motion

- **活动区间。** `RETARGET_EEF_PROFILES` 默认包含 EgoPro、EgoPro-body、EgoStand、EgoStand-body、EgoDex、Hunyuan retarget，以及 EgoPro-body 的兼容拼写 `egopro-pody`。`retarget_activity_bounds()` 只读双腕标注列。`idle_crop()` 用 32 帧窗口，任一侧位置范围的 L2 大于 0.04 标注单位，或平均最短转角速度大于 0.1 rad/s，即标记为活跃。首尾活跃窗之间，活跃窗要占可判定窗至少 70%。同一裁剪用于训练和统计。在指定来源中用 `fields.idle_filter: null` 关闭。
- **多视角。** `video_query()` 用 episode 的视频分片和时间偏移定位。`_pack_w0_views()` 读主相机整个时间窗，左右腕只读锚点，再填进 T 形观测画面。默认 `video.shape = [3,9,384,352]`，`video_view_present` 顺序是 `[main,left,right]`。缺一路腕相机时对应槽填零，未来视频监督只覆盖主相机。`pixel` 布局返回单主相机。
- **sidecar。** G2A 转换脚本把连续相同且有有效文本的 `subtask_index` 合成闭区间。`Source.text()` 按 episode 和锚点查子任务，主任务可回退到 LeRobot 标签。样本带 `subtask` 和 `sidecar_valid`。`include_sidecar_context: true` 才把子任务拼到 prompt，需要相同模板的 UMT5 缓存。缺失时使用主任务，合法动作与 RGB 继续训练。
- **Motion。** 只有 `egopro` 预设读取它，包括该来源下实际声明 `observation.motion` 的分片。`egopro-body` 当前不读。`load_motion` 开启后，样本回传 `motion`、`motion_valid`、`motion_encoding`。现有 mask 是按文件是否可读填充整段，模型阶段若有逐帧或逐点投影有效位，应和它取交集。这个字段目前提供数据，Motion 专家和损失属于下一阶段。
- **可选 3D 监督。** `future_3d_supervision` 回传头相机末帧的 `future_3d_rgb` 和样本有效位，供已有 Future3D/Omega teacher 路径使用。模型侧的 3D 目标是蒸馏特征，读代码可从 `fastwam_idm.py::configure_future_3d()` 和 `future_3d.py` 开始。

### 2.5 归一化和训练交界

`compute_pretrain_norm_stats.py::main()` 先从所有启用根解析分组和契约，再由 worker 经 `control_batches()` 走同一个 `controls()`。以 `(dataset_id, robot_type)` 分组，累计逐维 count、mean、M2，最终输出逐维 train-set z-score 统计。状态按锚点计一次，动作按其实际出现在训练窗中的频次计入。逐维无效位被剔除。进度条的单位是数据根，`--workers` 并行的是根而非单根内部 episode，`--anchor-stride 1` 表示使用全部有效锚点。

`PretrainSources` 用相同的统计契约加载 JSON，归一化后给出 `proprio [1,Ds]` 和 `action [32,Da]`，以及 `proprio_dim_is_pad`、`action_dim_valid`、时间 mask、`dataset_id`、`robot_type`、`route_id`。该样本在单路配置下交给 Vanilla。三个入口名字要分清：

| 概念 | 当前定义 | 用途 |
| --- | --- | --- |
| 归一化分组 | `(dataset_id, robot_type)` | 比如 `norm_stats/id-agibot-g2a/id-g2a.json`，共享模型头时也可以继续分开用统计。 |
| loader 路由 | `route_id` | 表示从数据侧解析出的控制类型与本体。不同来源的 `robot_type` 相同时可能得到相同默认字符串。 |
| 模型投影路由 | `action_tokenizer_source` | Vanilla `FastWAM._batch_action_tokenizer_source()` 读取的字段。下一阶段需要显式映射 loader 输出到模型头，以防同名路由意外共享。 |

服务器上先用实际清单看映射，再算统计。输出目录要和训练配置的 `paths.corpus_norm_stats` 对应。

```bash
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" --show-mapping
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" "$STATS" --dataset agibot-g2a --workers 55
python scripts/train.py --config configs/pretrain_data_idm.local.yaml --print-config
```

单路冒烟时，训练 YAML 里的 `data.train.dataset_id` 和 `robot_type` 必须指向同组。`model.proprio_dim` 用真实 `Ds`，`model.action_dit_config.action_dim` 用真实 `Da`，示例中 `model.video_dit_config.action_dim` 设成相同的 `Da`。输入当前源码的 `action_dim_valid` 已有损失侧入口。需要真实视频和已缓存文本才能验证完整训练，CPU 统计成功只验证了控制读取。

## 3. 按当前数据落地跨本体动作空间

首版保留一套共享 **ActionDiT 主干**，沿用 Vanilla 按来源选线性层的实现，把投影宽度从全局常量改成路由自己的原生宽度。一个路由持有 `P_state: Ds → text_dim`、`P_in: Da → hidden_dim` 和 `P_out: hidden_dim → Da`。每个动作 tick 仍对应一个 token，`Da` 不同不会改变 Transformer token 数。Base Wan2.2 的 ActionDiT 已有 `source_action_encoders`、`source_heads`，`FastWAM` 已有 `source_proprio_encoders`，这些都是起点。它们现在用相同的构造宽度。同宽配置对照可以先做，异宽联合跑起来需要把宽度和路由贯通到采样、训练及部署。 [ActionDiT](../src/humanwam/models/wan22/action_dit.py) · [FastWAM](../src/humanwam/models/wan22/fastwam.py)

HumanWAM-Goal 的公开 native 实现用 `DomainLinear` 选择本体 Joint 投影，再用 `SharedEEFLinear` 处理共享坐标。其内部 64 维里，前 23 维是本体 Joint，中间 19 维给共享线性层（3 维底盘加两手各 8 维 EEF），最后 22 维是填充。输入侧两路投影相加，输出侧拼回对应位置并应用 mask。GR00T 2 的公开架构也使用 per-robot heads 与共享生成 Transformer，并在适配实验中使用目标本体数据。OpenWAM 提供视频与动作专家可组合、可单独适配的参照。这里保留你的实验假设：先训练共享 ActionDiT，再测只换 I/O 投影能在多大程度上迁移。首版用原生宽度与线性层，Goal 式共享 EEF 留给已完成语义对齐的组。 [Goal Base](https://huggingface.co/DAGroup-PKU/HumanWAM-Goal-Base) · [Goal native 源码快照](<C:/Users/17392949190/Documents/ChatGPT/wsa15/tmp/robotwin_augmentation_audit/human/humanwam_goal/src/goalwam/backends/native/model.py:129>) · [GR00T 2 架构](https://research.nvidia.com/labs/gear/gr00t-2/#model-architecture) · [OpenWAM](https://openwam.stanford.edu/)

### 3.1 人类来源

| YAML 条目 | 首版投影分组 | 输入和输出细节 |
| --- | --- | --- |
| `egopro`、`egopro-body` | EEF16。确认两版生成器、腕轴和 grasp 定义一致后，可共用一套 EgoPro 投影。 | 左前右后、`wxyz`、世界系绝对 pose。两个来源的统计仍分别算，重叠录制按原 episode 或视频 ID 去重并同分 split。只有 `egopro` 开 Motion。 |
| `egostand`、`egostand-body` | EEF16。一组 EgoStand 投影，共用条件与上行相同。 | 同样读 retarget `action.parquet`。人类 body 额外字段留在数据中，首版动作接口只用双手 16 维。 |
| `egodex` | 独立 EEF16 投影。 | 取正式 retarget 的双手列。主表的大向量和历史标注副本与当前 action 头无关。 |
| `hunyuan` | 独立 EEF16 投影。 | 按 `hunyuan-retarget` 读外部 pose 并转 `wxyz`。原生 `info.json` 的 `xyzw` 可用于检查该发布的主表，不能代替外部 sidecar 的字段取列。 |
| `openhumanwam-humannet` | 独立 EEF16 投影，按实际启用的转换版本定坐标。 | 从 `observation.state/action` 读 16D。绑定 `cam_high` 后，还需确定手序、四元数、参考系、TCP 与 grasp。相机外参列存在时也要先确认其定义和方向，避免二次变换。 |

首轮跨人类源共享 ActionDiT。若要再共享 EEF 投影，至少要在同一坐标、左右手、腕轴/TCP、位置单位、grasp 语义和动作时序上做对照。可先做 EgoPro 与 body、EgoStand 与 body 两个最接近的组。只差可校准的 grasp 时，可以先共享位姿部分，再为未校准夹爪维保留独立头或有效位。

### 3.2 真机 Joint

清单里的 `agibot-g2a`、`agibot-a2d`、`robochallenge-v2` 都走真机关节训练路线。RoboChallenge 的来源 ID 下再按各分片的本体分组。

| 本体 | 首版计划 |
| --- | --- |
| AgiBot G2A | `Ds=Da=16`，生产按 `field_descriptions` 抽取的 `[左 7, 左夹爪, 右 7, 右夹爪]`。同一个 G2A 头跨其状态打包版本，始终用各自元数据取列。头、腰、底盘留给独立控制接口。 |
| AgiBot A2D | `Ds=Da=16`，从左右 7 关节和两侧 effector 拼成 Joint16。与 G2A 分头。和 InternData-A1 A2D 也先分头，直到关节排列、夹爪、指令单位和控制时序都核对后再比较共享。 |
| RoboChallenge ARX5 | 已提供 V3 样例中 `state/action` 均 7D。作为 `6 joints + 1 gripper` 候选头。正式用作 Joint 监督前需从这份 V3 的转换器、列定义或原始日志确认 `action` 确实是关节命令。 |
| RoboChallenge UR5 | 6 个关节加夹爪，预期 Joint7。独立 UR5 头，实际 `Ds/Da` 和控制目标以转换后的列为准。 |
| RoboChallenge ALOHA | 双臂，每臂 6 关节加夹爪，预期 Joint14。独立头，训练前把左右排列和原始 gripper 单位定下来。 |
| RoboChallenge DOS-W1 | 双臂，每臂 6 关节加夹爪，预期 Joint14。独立头，转换结果确认后登记 `Ds/Da` 和命令顺序。 |

RoboChallenge 的官方 ARX5 转换示例用历史 joint 作 state、当前末端 pose 作 action。你的 7D V3 数据来自另一份转换，宽度为 7 也不足以确认 `action` 的物理语义。若只有实测轨迹，可明确以未来 qpos 作为训练目标并用与部署一致的关节位置控制器做验证。 [Table30v2 的原始本体字段](https://huggingface.co/datasets/RoboChallenge/Table30v2#data-structure) · [官方转换示例](https://huggingface.co/datasets/RoboChallenge/Table30v2/blob/main/convert_to_lerobot.py)

### 3.3 仿真 Joint 与灵巧手

`interndata-a1` 按当前训练分组走 Joint，灵巧手是 `handson` 和 `bench2dex`。InternData-A1 官方发布包含仿真与真实轨迹，这里沿用你的配方归组。下面列的是 loader 支持的具体本体，实际启用子集由服务器根决定。 [InternData-A1 官方数据卡](https://huggingface.co/datasets/InternRobotics/InternData-A1)

| 本体 | 宽度与投影 |
| --- | --- |
| InternData-A1 AgileX Split Aloha | Joint14，`左 6＋夹爪，右 6＋夹爪`。独立头。RoboChallenge ALOHA 先保持自己的头。 |
| InternData-A1 ARX Lift-2 | Joint14，同一排列规则，单独注册。和单臂 ARX5 是不同接口。 |
| InternData-A1 ARX AC One、Piper | 各自 Joint14，各自注册。它们是现有代码支持的别名和本体候选，服务器是否有根由实际清单决定。 |
| InternData-A1 A2D、Genie-1 | 每个本体单独 Joint16，`左 7＋夹爪，右 7＋夹爪`。A2D 的打包列按预设拆。 |
| InternData-A1 Franka、Franka Robotiq | 每个本体单独 Joint8，7 个关节加 1 个夹爪。`frankapanda` 等别名只有在真实关节和夹爪接口一致时合并权重。 |
| HandsOn `rokae_wuji1` | 专用 `dexterous/handson52`。左右各 `掌部 xyz 3＋旋转向量 3＋手指 20`，左前右后。保留世界系和原始控制数值。若后端控制器接收原始右前顺序，在部署解码时同步换回。 |
| Bench2Dex 的每个臂手组合 | 专用 `dexterous/<robot_type>`。本地 `multi_ur5_rh56dfx_with_flange` 样例为 `36/36`，其臂关节列可交错出现，按 `features.*.names` 保留。UR5 + Wuji 及其它手型用各自转换后 `Ds/Da` 和列名登记。如同一 `robot_type` 有不同动作列或模式，也分头。 |

HandsOn 的 Wuji 手掌位姿加手指控制和 Bench2Dex 的臂手关节指令是两个接口。两者分别保留投影、统计和执行解码。Bench2Dex 的 `frame_valid` 与 `action_valid_mask` 都参与监督。 [Bench2Dex 官方项目](https://bench2dex.github.io/) · [HandsOn 官方发布](https://huggingface.co/datasets/Cyan666/HandsOn-Datasets)

### 3.4 怎么把路由接进模型

1. 准备一个模型投影注册表，从实际分组填写 `Ds`、`Da`、控制模式、关节序和时间步长。首版用 `(dataset_id, route_id)` 解析到模型 adapter，再给少数语义一致的组合配置共享映射。这样即使两个来源都发出 `joint/a2d`，也能指定各自投影。沿用现有 `action_tokenizer_source` 接口，只有显式配置的共享才对上同一模型头。
2. 先按 `(模型头, 动作时间契约)` 组织同构 batch。在一个全局训练步让各 rank 使用同类 batch，或为多头的未用参数明确做 DDP 验证。以来源或本体为单位抽样，统计权重按有效数据量设置，先看各路实际覆盖率，再调整混合采样。无需为了 collate 预先为所有数据定义固定控制槽。
3. 改 `action_dit.py` 的输入/输出 `ModuleDict` 和 `fastwam.py` 的 proprio encoder，按路由建 `Ds/Da`。同时逐处替换固定 `self.action_expert.action_dim` 在训练、动作噪声初始化、推理和检查点加载中的用法。`wan_video_dit.py` 若走 action-conditioned 模式，也要走相应投影。理解层首版只看观测与文本，使用不依赖动作维的条件路径。
4. 共享主干继续学各自归一化后动作的 flow matching。有效位在输入侧置零，在输出侧只统计有效动作 token/维，`action_is_pad` 继续屏蔽时间 padding。观测 state 的有效位按样本传给投影。验证与部署按相同 `(dataset_id, robot_type)` 找训练统计，生成后执行逆归一化和本体顺序还原。
5. 用已验证接口初始化 legacy head。异宽或物理意义变化的头单独初始化，ActionDiT blocks 独立复用。后训练优先比较 **冻结共享 ActionDiT 只训目标本体投影**、**再加小范围 LoRA** 和 **全量微调**。固定每个本体的控制频率、数据预算和试验任务，按闭环成功率比较。

## 4. 双流、Motion 和记忆模块怎么接

```mermaid
flowchart LR
    O[当前 RGB 观测] --> P[推演层 现有 3D 加 ActionDiT]
    T[任务文本与可用子任务] --> P
    T --> U
    N[带噪未来 RGB latent] --> U[理解层 观测条件视频去噪]
    O --> U
    H[过去四个稀疏观测] --> V[历史与当前联合 VAE 编码]
    O --> V
    V --> P
    A[加噪原生动作] --> PI[按本体的输入投影]
    PI --> P
    P --> PO[按本体的输出投影]
    P --> G[未来 3D 表征]
    M[带噪未来 Motion latent] --> MS[小型可开关 Motion DiT]
    O --> MS
    MS --> ML[仅有效 EgoPro 的 Motion 损失]
```

- **推演层。** 保留当前 `FastWAMIDM` 的 3D queries、Omega teacher、动作与 3D 的可见性和共享 ActionDiT。移植时只改异宽投影和输入路由。先在原单路配置做固定 seed 对照，再逐个启用新模块。
- **理解层。** 用现有视频专家做带噪未来 RGB 的去噪，条件是当前观测、任务文本、可用的上下文。首版沿用 W0 主视角未来监督与腕部锚帧条件。去噪未来目标的 token 与当前观察条件显式区分，保持动作推理时仅依赖可取得的信息。
- **Motion。** 使用独立的小型 Wan DiT，带噪 Motion latent attend 当前观测。首版只读取有有效 Motion 且编码匹配的 `egopro` 样本，`motion_valid` 为假的样本跳过目标编码和 loss，其他 loss 正常训练。Motion 输出无到 3D 或 action 的前向边。可先用已编码的观测缓存，通过 `detach` 隔离初期 Motion 梯度，再做允许其更新共享观测编码器的消融。后训练关闭开关，同时关闭 loader 的 `load_motion`、专家实例化和该分支的计算。sidecar 缺失只拿掉子任务条件，若以后新增文本监督也只在有效样本上算。
- **记忆。** 按 WSA1.5 的 `history_indices()` 与 `encode_history()` 复用 `joint` 方式。首轮四张历史图，间隔 4 个原始观测 tick，与当前图按时间先后拼成 5 帧，一次因果视频 VAE 编码得到 2 个时间 latent，附对应有效位。短历史用起始帧填充并标记无效。首版用主相机做历史记忆，当前三视角仍由 W0 处理。推演层读历史 KV，理解层和 Motion 先沿用当前观测条件。上线每个控制 tick 更新历史队列，每次重规划构造历史前缀，去噪迭代复用 KV。实现位置是 `pretrain_data.py` 的锚点采样、Vanilla IDM 的观测前缀和推理队列。 [WSA1.5 历史索引](../../../InternVLA-A-series/src/lerobot/policies/wsa1_5/utils/temporal.py) · [WSA1.5 联合编码](../../../InternVLA-A-series/src/lerobot/policies/wsa1_5/modeling_wsa1_5.py)

### 实施顺序与开销

| 顺序 | 改动 | 验收和开销 |
| --- | --- | --- |
| 1 | 用服务器清单解析 `route_id`，从真实样本登记 `(Ds, Da)` 与各路统计，先将 EgoPro、G2A、HandsOn 各自跑通单路。 | 覆盖 16D EEF、16D Joint、52D 灵巧手。核对 HandsOn 左右顺序、G2A 不同片的物理列和每路 loss 的有效位数。 |
| 2 | 注册异宽投影和路由采样，接入 Joint8 或 Joint14 与 Bench2Dex 的实际宽度。 | 以当前 ActionDiT `hidden_dim=1024` 计，仅动作输入/输出的线性权重为 `2 × Da × 1024`。16D 约 3.3 万，52D 约 10.6 万，另计偏置和 `Ds × text_dim` 的 state 投影。主要额外开销在多头参数和优化器，主干 token 数与相同时间 horizon 的单路一致。 |
| 3 | 接 sidecar 文本条件与稀疏记忆。 | sidecar 在固定文本最大长度下主要影响 prompt 缓存。记忆会多一次历史联合 VAE 编码和潜变量前缀。若主相机空间每个时间 latent 有 `S` 个 token，独立保留当前观测并追加两个记忆 latent，推演层额外读约 `2S` 个 token。 |
| 4 | 接 Motion DiT 与其 loss，做预训练开关对照。 | 若启用 Motion 的 batch 比例为 `p`，平均增量约为 `p × (Motion 专家步成本 + 目标 VAE 编码成本)`，以实际有效样本组织为准。后训练用关掉 Motion 的配置检查训练和推理回归。 |

起步配方先用单路训练 YAML 验证各源，混合时以实际有效数据预算调整采样，保留 `window.num_frames=33`、`video_stride=4` 作为对照。新增模块的参数配置和性能由实测决定。建议记录有效动作元素／秒、峰值显存、重规划延迟、视频与 3D loss，并在目标本体上用相同条件跑闭环成功率。这样可以分别量出数据扩展、历史、Motion 和更换投影头带来的收益。
