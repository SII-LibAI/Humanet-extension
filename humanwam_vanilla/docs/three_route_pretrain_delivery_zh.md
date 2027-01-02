# Vanilla 三路 52D 预训练交付清单

本轮把跨本体投影接到已有 `RobotVideoDataset` 和 IDM。模型输入的 state、动作和有效掩码都用 52D。ActionDiT 主干共用，三路各自有一个动作输入线性层、一个动作输出线性层和一个 proprio 投影。模型路由来自 `action_tokenizer_source`，样本仍保留原始 `dataset_id`、`robot_type` 和 `route_id`。

## 已实现

| 模型路由 | 52D 布局 | 数据 |
| --- | --- | --- |
| `human_eef` | 前 16D 为左手、右手的世界系绝对 EEF。每手 `[xyz, qw,qx,qy,qz,grasp]`。余 36D 无效。 | EgoSuite、EgoDex、Hunyuan retarget、已配置世界系还原的 HumanNet。 |
| `robot_joint` | 前 16 槽 `[左 7 关节, 左夹爪, 右 7 关节, 右夹爪]`。缺失关节和余 36 槽无效。单臂进第一个臂块。 | AgiBot G2A/A2D、InternData-A1 Joint、RoboChallenge 的 Joint 转换结果。 |
| `handson` | 52D 原生 `左26＋右26`，逐维采用原始有效位。 | HandsOn `rokae_wuji1`。 |

Joint14 的第 6、14 号槽为空（从零计数），夹爪固定在第 7、15 槽。Joint7 的第 6 槽和第二个臂块为空。Joint8 占满第一个臂块。以上默认映射假定原生向量是关节按控制顺序排列、每臂夹爪在末尾。非通用排列在来源条目的 `fields.joint_slots.state/action` 分别写入每个原生值对应的目标槽号。它只调整模型输入，归一化仍按 `(dataset_id, robot_type)` 在填充前算。关节的接口语义由数据转换方确定，例如 RoboChallenge 需确认实机 `action` 是 Joint 目标。

未标注的动作维、时间 padding 和补齐槽在 IDM 加噪后保持零，损失按有效动作维和有效时间归约。三路配方使用统一的有效维 MSE，每个模型路由有独立损失指标。推理接口可传 `action_tokenizer_source`、`action_dim_valid` 和 `proprio_dim_is_pad`。循环去噪每步屏蔽无效维度。部署时用对应本体的槽映射取回原生维度，执行各自的逆归一化。固定槽是共享输入接口，当前没有额外的机器人本体 embedding。

Bench2Dex 的预设仍在数据入口，当前三路清单将它关闭。统计脚本仍可通过单独清单计算 Bench2Dex 的原生统计。

### HumanNet 世界坐标

公开语料的动作保存在对应目标时刻的头相机坐标系。用发布配方的坐标约定反向变换，`T_W_E(t)=T_W_C(t)·T_C_E(t)`。`observation.cam_extrinsic` 配置为 `xyz+wxyz`、`source_from_camera`，若该字段保存 OpenCV 相机位姿，先右乘轴转换 `diag(1,-1,-1,1)`。state 用锚点外参，未来 action 用各目标帧自己的外参。缺或坏的矩阵会屏蔽相应的位姿监督，grasp 各自沿用原始有效位。人类 retarget 原本在世界坐标，走同一个 EEF 投影时直接使用。 [Open-HumanWAM §2.3，逐目标时刻相机坐标定义](https://arxiv.org/html/2611.06817v2#S2.SS3)

本地使用移动相机的数值样例验证了变换方向、旋转和平移。用户的归档没有可运行的 HumanNet Parquet，因此服务器上的实际 part 需用转换代码或一帧已知姿态核对 `direction`、`axes`、`wxyz` 和左右顺序。当前 YAML 沿用已有 `opencv` 外参配置。若某版外参已使用与 EEF 一致的相机轴，改 `axes: native`。HumanNet 由相机系改世界系后需重算自己的统计。

## 文件和验证

| 文件 | 工作 |
| --- | --- |
| [pretrain_data.py](../src/humanwam/pretrain_data.py) | 用逐根契约读取有效位和统计。新增相机到世界的转换、目标帧外参、多来源 52D 组装及 Joint 槽位。 |
| [robot_video_dataset.py](../src/humanwam/datasets/lerobot/robot_video_dataset.py) | 在原生 manifest 入口传入 `three_route`，经原有视频、W0 和文本处理交给 trainer。 |
| [fastwam_idm.py](../src/humanwam/models/wan22/fastwam_idm.py) | 在加噪及推理循环使用逐维 mask，接到现有三路投影。 |
| [fastwam.py](../src/humanwam/models/wan22/fastwam.py) | 在已有视频 KV 缓存的动作预测路径传递投影路由。 |
| [trainer.py](../src/humanwam/trainer.py) | 配方可让 DDP 跟踪某一步未使用的投影参数。 |
| [三路训练配方](../configs/pretrain_data_three_route.example.yaml) | 注册 `human_eef`、`robot_joint`、`handson` 三对已有 ActionDiT 线性模块，state/action 均设为 52D，启用多来源 manifest。 |
| [来源清单](../configs/pretrain_data_sources.example.yaml) · [HumanNet 单源清单](../configs/pretrain_data_humanwam.yaml) | 显式设置 HumanNet 世界坐标还原。去掉重复的 InternData-A1 条目并让 Hunyuan 自动找腕相机。 |
| [test_three_route_pretrain.py](../tests/test_three_route_pretrain.py) | 测 7/8/14/16D Joint 对齐、相机随时间变化、独立投影和真实 demo 混合 batch。 |

本地 smoke 清单从用户归档取 EgoPro、AgiBot G2A 和 InternData-A1 Split Aloha 的首个 episode，再加入 HandsOn 已转换的小样。可用 `HUMANWAM_THREE_ROUTE_DEMO` 指向相同结构的缩小版清单，`HUMANWAM_THREE_ROUTE_DEMO_STATS` 指向该清单算出的统计。归档原件保持原样。CPU 回归 7 项通过，实际视频 batch 覆盖三路，在小型 ActionDiT 验证了共享主干与三对权重的反向梯度。完整 Wan 权重、多卡和真机 rollout 是下一层验证。

```bash
HUMANWAM_THREE_ROUTE_DEMO=/path/to/demo.yaml \
HUMANWAM_THREE_ROUTE_DEMO_STATS=/path/to/demo_stats \
python -m pytest -q tests/test_three_route_pretrain.py
```

正式运行从 `configs/pretrain_data_three_route.example.yaml` 开始，修改 manifest、UMT5 文件缓存和 stats 输出路径。HumanNet 的统计用与训练同一份数据源配置重算。其它来源的 52D 补齐发生在归一化之后，原窗口和物理定义一致时仍可使用已有的原生统计。训练模型是新 52D I/O 配方，不能把 16D I/O 作为同形状参数直接加载。迁移旧权重时按对应工具加载 ActionDiT 主干，先初始化新的投影。

```bash
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" "$STATS" \
  --dataset openhumanwam-humannet --workers 55 --overwrite
python scripts/train.py --config configs/pretrain_data_three_route.example.yaml --print-config
```

## 后续改动

### 1. sidecar 与 context

1. 以 `Source.text()` 的 `(episode_index, frame_index)` 查询为入口，沿用 G2A 转出的帧区间，确认其它源的 sidecar 字段映射。把 `sidecar_valid` 保留到 collate 后。缺失或重叠区间的样本照常使用主任务。
2. 接入主任务和当前子任务文本的编码。先复用现有 UMT5 缓存命名和 Vanilla context mask，给有子任务的版本离线预计算。第一版可用现有 `include_sidecar_context`，若要对两种条件独立控制，再将子任务做成可选 context 片段。推理中允许外部传子任务；没有条件时应与训练的主任务回退一致。
3. 增加一组同 episode 测试，检查区间边界、缺失回退、混合 batch 和推理无 sidecar。首轮仅使用当前子任务作条件，是否新增文本监督单做实验。

### 2. joint-encode memory

1. 在 manifest 的锚点上采样同一 episode 过去四帧，默认原生间隔 4，即 `[t-16,t-12,t-8,t-4]`。边界处填充并保留历史有效位。保持当前 W0 三视角，用主相机建立第一版历史。
2. 复用 WSA1.5 的联合编码方式，过去四帧与当前帧组成 5 帧，一次因果视频 VAE 编码得到两个时间 latent。将历史 token 与 mask 接到 IDM 推演观测前缀。未来视频和 Motion 目标不能进入历史编码。
3. 推理用固定长度原生帧队列，逐控制 tick 更新，每次重规划算一次历史前缀，后续动作去噪复用 KV。先测试 memory 关时与原行为一致，再对比同一输入的在线与离线 history、缺帧 mask、前缀 token 数与重规划延迟。

Motion 专家和 3D/理解层的结构调整留给后续模型实验。本轮三路配方关闭 Motion 与 sidecar 文字扩展，便于单独验证跨本体投影。
