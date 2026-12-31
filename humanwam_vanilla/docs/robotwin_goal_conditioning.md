# HumanWAM-Vanilla + 3D 的 RoboTwin 目标图实验

## 实验范围

启用 `model.goal_image_conditioning=true` 后，每个训练样本和每次动作推理多接收一张**头部相机目标 RGB**。训练复用 HumanWAM-Goal 的 RoboTwin Clean 目标图采样配方。模型沿用当前仓库 W0 IDM 的 EEF16、32 步动作 chunk、1 帧当前头部图像 + 8 帧未来头部目标、当前两个腕部视角和原有 273 个 3D query。

目标 RGB 缩放到现有头部网格的输入尺寸（RoboTwin 配方为 `256×352`），用现有 Wan VAE 和 Video patch embedding 编码。它使用干净的零噪声时间步，占 rollout 之后的独立时间 RoPE 位置。Video、Future3D、Action 可以读取目标图 token，目标图 token 在 MoT 自注意力中只读取目标图 token。原有 token 间的可见关系、3D 教师监督位置、损失和输出维度保持原有定义。目标 token 不参与未来视频去噪损失，也不输出为一帧预测视频。打开后每个打包视频流增加一帧头部 token，默认网格为 `8×11 = 88`。

这是 **Vanilla + 3D 使用官方目标图配方**的实验。沿用当前的模型权重与 EEF 统计量。官方 HumanWAM-Goal 的 Reasoner、joint 控制和归一化文件属于各自的部署流程。

## 准备数据和缓存

1. 训练继续用原来 `<task>/aloha-agilex_clean_50` 的 EEF LeRobotV3、Vanilla 的文本缓存，以及与该数据配置一致的 `dataset_stats.json`。数据目录、动作/状态变换与排序一致时可以复用统计量。
2. 从 Hugging Face 取训练与评测缓存，解压后分别指向带 `COMPLETE.json` 和 `manifest.json` 的根目录。训练的缓存配置选择是可选的，评测的缓存独立使用。 [HumanWAM-Goal-RoboTwin](https://huggingface.co/DAGroup-PKU/HumanWAM-Goal-RoboTwin) · [官方训练配方](https://github.com/DAGroup-PKU/HumanNet/blob/Open-HumanWAM/humanwam_goal/posttrain/README.md)
3. 指定训练缓存时按任务、原始 episode 编号和原始指令配对。每次抽到同一个样本时以 80% 概率用预生成目标，以 20% 概率用该轨迹真实末帧。省略缓存路径或设成 `null` 时全用真实末帧。若指定了缓存却发现数据和指令/episode 不匹配，会报出对应样本。使用公开缓存时建议保留官方 episode 顺序与原始指令，关闭额外指令采样。

```bash
CACHE=/path/to/goal_caches
mkdir -p "$CACHE"
hf download DAGroup-PKU/HumanWAM-Goal-RoboTwin train_goal_cache.tar goal_cache.tar --local-dir "$CACHE"
tar -xf "$CACHE/train_goal_cache.tar" -C "$CACHE"
tar -xf "$CACHE/goal_cache.tar" -C "$CACHE"
```

## 训练

沿用原训练环境、资源路径和参数，在原命令追加以下两项。开一个新的实验目录。用现有 Vanilla + 3D 权重做初始化时传 `--init-checkpoint`。在同一个 goal 实验内断点续训才使用该实验的 `--resume` 与已保存配置。

```bash
# 从 Humanet-extension/humanwam_vanilla 运行
export PYTHON_BIN="$REPO/.venv/train/bin/python"
export DIFFSYNTH_MODEL_BASE_PATH="$ROOT/dataset/model/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NPROC_PER_NODE=8

CONFIG="$REPO/humanwam_vanilla/configs/local/robotwin_omega_eef.yaml"
INIT=/path/to/your/w0-or-w0-3d/step_021480.pt
OMEGA="$ROOT/dataset/model/vggt_omega_1b_256_text.pt"
TRAIN_GOAL_CACHE=/path/to/goal_caches/train_goal_cache

bash scripts/train.sh \
  --config "$CONFIG" --init-checkpoint "$INIT" \
  "model.future_3d.omega_checkpoint_path=$OMEGA" \
  model.redirect_common_files=true \
  model.goal_image_conditioning=true \
  "data.train_goal_cache=$TRAIN_GOAL_CACHE" \
  data.train.object_conditioned_instruction_manifest=null \
  model.teacher_forcing=true \
  batch_size=32 gradient_accumulation_steps=1 \
  num_epochs=10 max_steps=null \
  "paths.output_dir=./runs/robotwin-omega-goal-clean-$(date +%Y%m%d-%H%M%S)"
```

将 `model.teacher_forcing=false` 用于原先的仅噪声训练实验。推理模式仍由 `--parallel-denoising` 或 `--no-parallel-denoising` 控制。启用目标图后，训练日志会记录匹配的 episode 数与目标图来源。目标图会增加一份 VAE 编码和注意力开销，首次提交时可先用现有配置做一小段显存和吞吐检查。

## 单任务评测

沿用原来的 RoboTwin 仿真环境和 Wan 资源路径。启动策略 worker 时使用目标图实验保存的 `config.yaml`、模型权重与 `dataset_stats.json`。

```bash
# 已经 conda activate mot
SIM_PYTHON="$CONDA_PREFIX/bin/python"
POLICY_PYTHON="$REPO/.venv/train/bin/python"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
RUN=/path/to/robotwin-omega-goal-clean-run
STEP=step_020000
GOAL_CACHE=/path/to/goal_caches/goal_cache

CUDA_VISIBLE_DEVICES=0 "$SIM_PYTHON" -u scripts/eval_robotwin.py \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --policy-python "$POLICY_PYTHON" \
  --config "$RUN/config.yaml" \
  --checkpoint "$RUN/checkpoints/weights/$STEP.pt" \
  --stats "$RUN/dataset_stats.json" \
  --goal-cache "$GOAL_CACHE" --phase clean \
  --tasks adjust_bottle --seed 0 --episodes 1 --steps 10 \
  --no-parallel-denoising --save-video --video-fps 30 \
  --output "$RUN/goal-smoke-$(date +%Y%m%d-%H%M%S)"
```

全量八卡时，在现有启动脚本给每卡加 `--goal-cache "$GOAL_CACHE"`，保留 `--seed "$shard"` 与 `--task-file evaluation/robotwin/tasks-50.txt`，删除每卡的 `--episodes "$episodes"`。每个任务的 100 个官方场景由 8 卡分别跑 13、13、13、13、12、12、12、12 个。评测用缓存的原始指令和固定 seed，验证初始三路 RGB、状态和头相机外参后才执行动作。当前评测仍是 EEF32 步规划、执行 24 步，因此结果对应这个实验的控制协议。若初始场景校验失败，先看该分片 `result.json` 的 `candidate_seed`、错误字段和仿真渲染配置。官方缓存仅用于 Aloha 双臂。 [官方缓存评测说明](https://github.com/DAGroup-PKU/HumanNet/tree/Open-HumanWAM/humanwam_goal#robotwin-20-evaluation)

保留原输出目录下每张卡的 `shard-N/result.json`。用如下命令核验并汇总目标图评测，`summary.json` 中每种 phase 单独给出成功率和覆盖。单任务试跑或 `--episodes 1` 用于检查启动或渲染，不计入全量结果。

```bash
"$SIM_PYTHON" scripts/summarize_robotwin.py "$OUT" \
  --goal-cache "$GOAL_CACHE" --output "$OUT/summary.json"
```

## 关闭与移除

原有训练配置可以直接运行。若复用 goal 实验配置，设 `model.goal_image_conditioning=false` 并从评测命令删掉 `--goal-cache`，策略会按以前的规则实例化 Vanilla + 3D 模型和数据集。要复现旧实验结果，使用原实验的权重、配置和统计量。

新增实现放在 `src/humanwam/w0_goal_conditioning.py`、`w0_goal_dataset.py` 和 `robotwin_goal_cache.py`。移除实现时同时撤销 `runtime.py`、`trainer.py`、`robotwin_policy.py` 及评测三个脚本中的目标图接线。Wan、Action、3D、MoT 核心文件未为这项实验改动，权重键与形状未新增。
