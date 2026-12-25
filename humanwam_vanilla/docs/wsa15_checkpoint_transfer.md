# 用 WSA1.5 权重初始化 HumanWAM RoboTwin W0

从 `humanwam_vanilla/` 执行。源使用 WSA1.5 保存的 `checkpoints/<step>/pretrained_model`，里面需要有同次保存的 `config.json` 和 `model.safetensors`。目标 YAML 使用实际要跑的 RoboTwin 配置。

| 模式 | 迁移 | 初始化 |
|---|---|---|
| `video` | 完整的 WSA1.5 RGB DiT，包括 patch embedding、文本和时间投影、Transformer blocks、RGB velocity head | 整个 HumanWAM ActionDiT、proprio 投影，以及启用时的 HumanWAM 3D 学生分支 |
| `video-action` | 同上，另加载 WSA1.5 ActionDiT 的文本和时间投影及 Transformer blocks | 机器人和 Ego 的动作输入投影、输出 head、配置中的其他动作接口、proprio 投影，以及启用时的 HumanWAM 3D 学生分支 |

WSA1.5 的 Action I/O 有其自己的动作维度，目标使用 HumanWAM YAML 的动作维度来初始化。两个实验使用同一个目标配置和 `--seed` 时，动作 I/O、proprio 和 3D 学生的随机初始化相同。

~~~bash
cd /inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/humanwam_vanilla
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=/inspire/hdd/global_user/zhangjianing-253108140206/Humanet-extension/.venv/train/bin/python
TARGET=configs/local/robotwin_omega_eef.yaml
PRETRAIN=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/outputs/wsa1_5_midtrain_from-humanwam/2026_12_15_16_59_59/checkpoints/010000/pretrained_model
ACTION_TRAINED=/inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/outputs/wsa1_5_midtrain_from-humanwam/2026_12_15_16_59_59/checkpoints/050000/pretrained_model

"$PYTHON_BIN" scripts/convert_wsa15_checkpoint.py \
  --source "$PRETRAIN" --target-config "$TARGET" --mode video \
  --seed 42 --output /inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/humanet_checkpoints_from_wsa/wsa15_midtrain5w_init/pretrain.pt

"$PYTHON_BIN" scripts/convert_wsa15_checkpoint.py \
  --source "$ACTION_TRAINED" --target-config "$TARGET" --mode video-action \
  --seed 42 --output /inspire/hdd/global_user/zhangjianing-253108140206/dataset/model/humanet_checkpoints_from_wsa/wsa15_midtrain5w_init/midtrain.pt
~~~

要单独比较 Action backbone 的作用，两条命令都使用同一个 `ACTION_TRAINED` 源，这样两个实验的 Video 权重也一样。只含 Video 的 Stage-1 checkpoint 可以用于 `video`。

输出是原生 HumanWAM 的 weights-only `.pt`。在原训练命令中，将 `--init-checkpoint "$INIT"` 的路径换成生成的 `.pt`，每个实验使用独立输出目录。3D 开启时仍要按原配置传训练教师权重。输出的参数 dtype 取目标 YAML 的 `mixed_precision`，使用 CPU 生成并写盘。

边界

- 只支持与 packed W0 的 Wan RGB 和 Action 键及形状严格匹配的 WSA1.5 checkpoint。工具还检查层数、注意力头数和头维度。缺失、尺寸不匹配以及未识别的权重会报错。
- WSA1.5 RGB LoRA checkpoint 先用源配置的 rank 和 alpha 合并为普通线性权重。完整文件需要包含原始 RGB 权重及所有适配器张量。
- VAE、UMT5、tokenizer 和 VGGT-Omega 教师继续由 HumanWAM 按自己的设置加载。WSA1.5 的 Motion、3D、动作 schema、归一化、优化器和调度器均独立。转换后的模型遵循 HumanWAM 的注意力关系、时间步调度和两阶段推理。
- 开启目标 3D 时，输出会包含新的 3D 学生权重。关闭时不构造该分支。两个实验应使用同一份目标配置及相同的训练参数覆盖。
