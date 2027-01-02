# 预训练数据映射表

实际路径和启用项从 `configs/pretrain_data_sources.example.yaml` 复制到你的来源清单里配置。字段映射在 `src/humanwam/pretrain_data.py` 的 `preset()`、`interndata_preset()` 与 `resolve_source_mapping()`。每个统计文件在 `pretrain_data.contract.fields` 记录动作列和处理参数。用 `python scripts/compute_pretrain_norm_stats.py 清单 --show-mapping` 查看各来源和本体的相机映射与 `route`。

动作路由默认是 `<控制类型>/<robot_type>`，例如 `eef16/egopro`、`joint/g2a`、`joint/arx5`。`robot_type` 默认读自 `meta/info.json`，也可以由来源条目覆盖。Bench2Dex 使用 `dexterous/<robot_type>`，HandsOn 显式使用 `fields.route: dexterous/handson52`。加载器把路由以 `route_id` 放进样本，归一化按 `(数据源 ID, robot_type)` 分组。

| 数据来源或预设 | RGB 主相机 | 入口 state / action | 活动区间 | Motion |
| --- | --- | --- | --- | --- |
| **EgoPro** `egopro` | `observation.images.head_left` | 从 `meta/annotations/action.parquet` 按名字读取 `human_eef.{left,right}.{pos,rot,grasp,valid}`。当前锚点作 state，下一采样 tick 起的 pose 作 action。世界坐标不变，将 `xyzw` 转为 `wxyz` | 开 | **唯一 Motion 来源**，读取 `observation.motion`，需要 loader `load_motion: true` |
| EgoPro-body `egopro-body` | `observation.images.head_left` | 同 EgoPro 的手部 EEF16 入口。现有 `egopro-pody` 拼写也能匹配该预设 | 开 | 关闭 |
| EgoStand / EgoStand-body | `observation.images.head_left` | 同 EgoPro 的手部 EEF16 入口 | 开 | 关闭 |
| EgoDex `egodex` | `observation.image` | 从正式 `action.parquet` 取相同双手世界坐标字段。主表的 800D 向量保留在原数据 | 开 | 关闭 |
| Hunyuan，清单 ID `hunyuan` 用 `hunyuan-retarget` 预设 | `observation.images.cam_high` | 从外部 `action.parquet` 取 `human_eef.*`，按未来世界坐标 pose 构造 EEF16 | 开 | 关闭 |
| Hunyuan 原生 `hunyuan` | `observation.images.cam_high` | 备用入口，读取主表左手在前的 `observation.state/action`，将每手 `xyzw` 转成 `wxyz`。同一个源目录在一份清单只选择原生或 retarget 之一 | 关闭 | 关闭 |
| Open-HumanWAM `humannet/part-*` | 从 part 的 `meta/info.json` 在 `fields.camera` 指定 | EEF16，实际 part 决定列名、手别、四元数与参考系。`humanwam` 预设可在清单覆盖 `fields.state/action/order/sides/frame` | 关闭 | 关闭 |
| AgiBot G2A `g2a` | `observation.images.top_head` | 从各分片的 `field_descriptions` 取左右臂关节和夹爪，拼出 Joint16 `[左 7, 左夹爪, 右 7, 右夹爪]`。读入时使用各自的原始列宽和索引，归一化按抽取后的字段顺序合并 | 关闭 | 关闭 |
| 去年版 AgiBot `a2d` | `observation.images.head` | 从 `observation.states.{joint,effector}.position` 和 `actions.{joint,effector}.position` 取同序 Joint16，单独统计 | 关闭 | 关闭 |
| InternData-A1 `interndata-a1` | 优先 `images.rgb.head`，兼容实际声明的 `observation.images.head` 和 `observation.images.image0` | 按 `robot_type` 选下表的原生 Joint。双臂可另选 `interndata-a1-eef`，前提是 part 带左右 TCP、夹爪和头相机外参，输出 EEF16 | 关闭 | 关闭 |
| RoboChallenge V2 `robochallenge` | ARX5 样例用 `observation.images.head`，其它转换版按本体在清单中绑定 | ARX5、UR5、ALOHA、DOS-W1 各自用转换后的 `observation.state/action` Joint 列。ARX5 样例为 7D；其它本体以实际 Parquet 为准 | 关闭 | 关闭 |
| Bench2Dex `bench2dex` | `observation.images.cam_overhead`，实际主视角可覆盖 | 灵巧手本体按 `robot_type` 分路，读取 V3 原生关节状态和控制指令，保持各本体的维度及列顺序，传播 `frame_valid` 和 `action_valid_mask` | 关闭 | 关闭 |

人类 retarget EEF16 每手布局为 `[x,y,z,qw,qx,qy,qz,grasp]`，左手在前。位置和姿态都保留世界参考系，不读取外参来改动作坐标。各类 source 保留独立统计、原 episode、帧号和时间戳，便于同步 sidecar 及视频。原 manifest 中 retarget 项的 `fields.camera_pose` 覆盖需移除；`fields.frame: source_native` 在 retarget 项兼容为 `world`。

## W0 多视角怎么映射

| 来源 | 左腕 / 右腕默认候选键 |
| --- | --- |
| EgoPro、EgoPro-body | `observation.images.left_wrist` / `observation.images.right_wrist` |
| Hunyuan | `observation.images.cam_left_wrist` / `observation.images.cam_right_wrist` |
| AgiBot G2A、A2D | `observation.images.hand_left` / `observation.images.hand_right` |
| InternData-A1 | `images.rgb.hand_left` / `images.rgb.hand_right`。只有 `images.rgb.hand` 的 Franka 数据放左槽，右槽缺失 |
| RoboChallenge V2 | ALOHA、DOS-W1 按左右腕键或 `observation.images.left/right` 匹配。ARX5、UR5 优先用明确的腕部键或 `observation.images.cam_arm`，旧格式可用 `observation.images.left`，单腕放左槽，右槽留空 |
| EgoStand、EgoStand-body、EgoDex 样例 | 仅主视角，左右腕槽都缺失 |
| 手型、任务转换版与其它来源 | 按 `meta/info.json` 的真实视频键用 `fields.wrist_cameras.left/right` 覆盖。未知的 `left/right` 通用键要先确认镜头角色 |

`fields.camera` 覆盖主相机。`fields.wrist_cameras` 下某一侧设为 `null` 可以有意跳过它。Vanilla W0 只看腕相机的锚帧，零值填充的腕槽仍走既有 W0 编码，实际是否读到图像由 `video_view_present` 标记。开启 W0 或改腕相机键不会改变控制值的归一化契约。

## WSA15 活动区间

EgoPro、EgoPro-body、EgoStand、EgoStand-body、EgoDex 和 Hunyuan retarget 默认启用。先用原始 wrist pose 在每条 episode 的连续 32 帧内检测活动。每手位置用三轴变化范围的 L2，初值为 `0.04`（标注单位，沿用 WSA15 预训练配方）。旋转用四元数最短转角的平均角速度，阈值 `0.1 rad/s`。任一有效手的任一信号超过阈值就记为活动。取第一到最后一个活动窗口形成裁剪区间，要求其中有效窗口的活动占比至少为 `70%`。完整但未达到条件的 episode 从该路线的训练窗口中排除，标注覆盖不完整或无法评估的 episode 沿用原始区间和已有的动作掩码。

训练 reader 和归一化脚本使用同一组允许锚点。完整 RGB 和 action 窗必须落在活动区间内，时间索引仍对应原 episode。`fields.idle_filter` 可覆盖 `window`、`position_threshold`、`rotation_threshold_rad_s`、`min_active_ratio`，设为 `null` 可关闭活动裁剪。变更筛选规则后要重新生成该来源的训练统计。

## InternData-A1 的 Joint 映射

| `robot_type` 所属本体 | 原生维度 | 列与排列 |
| --- | --- | --- |
| AgileX Split Aloha、ARX Lift-2、ARX AC One、Piper | 14 | `states/actions.{left,right}_joint.position`（每臂 6）与 `{left,right}_gripper.position`，拼为左臂、左夹爪、右臂、右夹爪 |
| Genie-1、A2D | 16 | 每臂 7 关节＋1 夹爪。独立列按上述顺序拼接。A2D 如果提供压平的 `observation.states.joint.position` 及 `actions.joint.position`，则从前后 7 维拆左右臂，再从对应 `effector.position` 插入左右夹爪 |
| Franka、Franka Robotiq | 8 | `states/actions.joint.position`（7）＋ `states/actions.gripper.position`（1） |

V3 数据卡主列 ARX Lift-2、AgileX Split Aloha、A2D、Franka；官方 A1.5 预训练教程另列 Genie-1 和 ARX AC One，官方旧版示例与本地 WSA schema 也提供 Piper。现有实现识别这些名称及已知大小写、下划线别名。来源根可指向整个 v3 发布目录，按每个 task 根的 `meta/info.json` 选择布局，并按真实 `robot_type` 独立计算统计。同宽本体仍保留独立路由。 [官方数据卡](https://huggingface.co/datasets/InternRobotics/InternData-A1) · [官方预训练教程](https://github.com/InternRobotics/InternVLA-A-series/blob/master/tutorials/pretrain_internvla_a1_5_with_interndata_a1.md)

## 之后添加灵巧手

1. 用现有 HandsOn 或 Bench2Dex 转换脚本生成 LeRobot v3，保留原生 state/action、时间戳与有效位。项目已有 `convert_handson_to_lerobot_v3.py`，输出 palm＋手指 52D，并写逐维 `action_valid_mask`。其他手型按其真实关节或末端语义定义列和维度。
2. 在自己的来源清单增加一条 `preset: native`，使用独立的 `id` 和 `fields.route`。例如 HandsOn 可以这样写，主相机替换为清单里实际声明的键。

```yaml
- id: handson
  preset: native
  enabled: true
  roots: /data/handson-lerobotv3
  fields:
    kind: dexterous
    route: dexterous/handson52
    camera: observation.images.front  # 现有 HandsOn 转换器的主视角
    wrist_cameras:
      left: observation.images.wrist_left
      right: observation.images.wrist_right
    sides: rl  # 原数据右手在前，加载器输出左手在前
    state: [{key: observation.state, width: 52}]
    action: [{key: action, width: 52}]
    action_offset: 0  # 仅适用于 action 已和当前观测配对的数据
```

3. 如有效位列名不同，转换时映射到 `state_valid_mask`、`action_valid_mask` 和可选 `frame_valid`。HandsOn 每手 26 维，加载器把状态、动作和对应有效位一起换成左前右后。运行 `compute_pretrain_norm_stats.py` 时指定 `--dataset handson`。如果已经生成旧顺序的统计，加 `--overwrite` 重算。Wuji 等不同手型分别注册自己的路由、宽度和统计。
4. 数据可先用单路 loader 验证张量、掩码和控制时序。之后做联合训练时，在动作投影层按该 route 增加原生宽度的输入输出头；EEF16 仍用自己的头。灵巧手模型投影留在后续模型阶段。
