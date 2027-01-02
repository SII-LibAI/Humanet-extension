# Vanilla 预训练数据入口

预训练使用 `RobotVideoDataset` 的 `manifest` 入口。`pretrain_data.py` 按来源解析控制字段、锚点、归一化和有效位。`RobotVideoDataset` 用原有的视频解码后端、图像归一化、W0 拼接和文本缓存组装样本。G2A 的紧凑 Joint 视图在读入时按 `field_descriptions` 提取，使用原始 MP4 和 LeRobot v3 episode 索引。

## 1. G2A 转换 sidecar

```bash
python scripts/convert_agibot_g2a_sidecar.py /data/Agibot_2026_Lerobotv3
# 单个数据根也可以指定输出位置
python scripts/convert_agibot_g2a_sidecar.py /data/g2a/task/data --output /tmp/sidecar.json
```

按帧级 `subtask_index` 查表，遇到 ID 变化或无标注标记就切段。`start_frame/end_frame` 是 episode 内帧号，两端都包含。`<no_active_subtask>`、空文本、空值与负 ID 不生成段。输出有每个 episode 的 `episode_index`、`episode_id` 和 `subtasks`，唯一的主任务会写入 `task_instruction`。没有可信的 `confidence`、`hand_used` 等字段便留空。默认向各根的 `meta/sidecar.json` 写入新文件，用 `--overwrite` 更新已存在的文件。

## 2. 配置数据入口

复制 `configs/pretrain_data_sources.example.yaml` 为实际来源清单，填写 `roots` 并启用有数据的条目。不同发布或不同控制契约用不同 `id`。同一 `id` 下不同 LeRobot `robot_type` 各有独立的归一化文件。

[预训练数据映射表](pretrain_source_mapping.md) 给出各来源的相机、state/action、活动筛选、Motion 和 InternData-A1 本体规则，也说明如何追加灵巧手。

`fields.action_offset` 使用原生帧单位。已按观测配对的控制指令默认是 `0`，合成外部 pose 默认从 `frame_stride` 开始。Action 使用完整窗口。`fields.mask_gripper: true` 可去掉尚未校准的 EEF 开口监督。可选 sidecar 默认只作为样本字段返回，主任务用于 Vanilla 文本缓存。显式设 `include_sidecar_context: true` 时，需提前生成含 subtask 的同模板缓存。打开 `load_motion` 后，只有 `egopro` 预设读 Motion，其余来源返回全 False 的 Motion mask。

W0 配方读取主相机的完整 RGB 窗口，左右腕相机各读锚帧，再组为 Vanilla 原生的 T 形画面。默认主相机 `256×352`，每个腕相机 `128×176`，输出 `[3,T,384,352]`。相机缺失时对应腕槽用零值填充，样本返回 `[main,left,right]` 的 `video_view_present`。当前 Vanilla W0 仍编码固定腕槽，`video_view_present` 记录是否有真实画面。未来 RGB 只监督主相机。单视角可用 `video_layout: pixel`。

先看 `src/humanwam/pretrain_data.py` 的 `preset()`、`interndata_preset()` 和 `resolve_source_mapping()`，分别负责默认列、本体布局和配置覆盖。`PretrainSources.read()` 读取一个训练锚点的数值、时间和有效位。再看 `RobotVideoDataset._get_pretrain_sample()`，它组装图像、文本和可选监督。`--show-mapping` 中 Joint 不显示四元数顺序，原生列的宽度从各根的 `meta/info.json` 展开。

## 3. 生成训练统计

在服务器的 `humanwam_vanilla` 仓库根目录运行。

```bash
cp configs/pretrain_data_sources.example.yaml configs/pretrain_data_sources.yaml
```

编辑 `configs/pretrain_data_sources.yaml`。将要统计的来源设为 `enabled: true`，把 `roots` 改成实际数据根或包含多个 V3 根的父目录。根目录是直接包含 `meta/info.json` 的目录。调窗口长度和视频采样间隔时改 `window.num_frames` 和 `window.video_stride`。调动作对齐时用 `fields.action_offset` 和 `fields.frame_stride`。例如服务器只有某几个来源，可保留其他项为 `enabled: false`。

```bash
MANIFEST=configs/pretrain_data_sources.example.yaml
STATS=runs/norm_stats_32

# 先打印通过清单和真实 info.json 解析的列、相机和活动筛选参数
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" --show-mapping --dataset egopro

# 全量，统计所有已启用的来源
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" "$STATS" --workers 55

# 或只算一个本体，使用 info.json 中 robot_type 的原始写法
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" /data/norm_stats/split_aloha \
  --dataset interndata-a1 --robot-type 'AgileX Split Aloha' --workers 8
```

### 计算Humanwam
```bash
MANIFEST=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/HumanNet/humanwam_vanilla/configs/pretrain_data_humanwam.yaml
STATS=runs/norm_stats_32
python scripts/compute_pretrain_norm_stats.py "$MANIFEST" "$STATS" --workers 110
```
默认走 LeRobot 的 `train` split 和全部可用训练锚点，先按数据入口做相同的列重排与坐标处理，再逐维统计。人类 retarget 的 EEF 直接在原世界坐标统计，之前的相机坐标统计需要重算。state 按当前锚点抽样，action 按它实际出现在训练窗口里的频次统计；无效位不参与。按根并行，`--workers` 主要加速同一清单里的多个 task/data 根，统计过程跳过视频、文本缓存与 GPU。输出为 `<输出目录>/id-<来源ID>/id-<robot_type>.json`，特殊路径字符会百分号编码。`--anchor-stride` 大于 1 用于快速试算，正式统计用默认的 `1`。如果要有意覆盖同一目录下已有统计，才加 `--overwrite`。切换动作列、坐标、窗口、活动筛选或动作偏移时重算，单独增加腕相机或切换 W0 不需要重算。训练里把 `paths.corpus_norm_stats` 指向该输出目录。

## Vanilla 单路启动

拷贝 `configs/pretrain_data_idm.example.yaml` 并修改来源 ID、本体、文本缓存、统计目录和路径。沿用 Vanilla 的 Wan UMT5 缓存命名与 128 token 模板。如果动作宽度和默认 16 不同，需要对应修改配置里的 `model.proprio_dim`、`model.video_dit_config.action_dim`、`model.action_dit_config.action_dim`。当前 Vanilla 使用统一动作宽度，配置一次选一组数据。多路数据和各自的原生宽度已经可由数据入口独立读取，后续需要相应的混合采样器、投影和评测适配。示例跑训练冒烟，沿用默认远期 eval 间隔；该数据入口的 rollout 反归一化评测留到模型路由阶段。

```bash
python scripts/train.py --config configs/pretrain_data_idm.local.yaml --print-config
python scripts/train.py --config configs/pretrain_data_idm.local.yaml
```

仅测试读取时可调用 `RobotVideoDataset(manifest=manifest, dataset_id="egopro", video_size=(256, 352))[0]`。省略文本缓存和统计参数可读到未归一化的训练表示。旧的 `humanwam.pretrain_data.PretrainDataset` 配置名仍会转到同一套 `RobotVideoDataset`。原有按固定 `shape_meta` 配置的 Vanilla 训练继续走原入口。Manifest 的锚点由来源适配生成，旧入口的预构建帧或 latent 缓存没有接入这套索引。
